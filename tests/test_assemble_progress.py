"""Regression tests for assembly progress reporting."""
import csv
import hashlib
import io
import json
import math
import struct
import wave
import subprocess
import sys
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from assemble_voxnovel_incremental import (
    Progress,
    build_ffmpeg_command,
    calculate_aac_bitrate,
    progress_line,
)


class AacBitrateTests(unittest.TestCase):
    def test_24khz_mono_is_capped_at_144_kbps(self):
        self.assertEqual(calculate_aac_bitrate(24_000, 1), 144_000)

    def test_24khz_stereo_keeps_preferred_192_kbps(self):
        self.assertEqual(calculate_aac_bitrate(24_000, 2), 192_000)

    def test_low_sample_rate_mono_is_capped_to_encoder_limit(self):
        self.assertEqual(calculate_aac_bitrate(16_000, 1), 96_000)

    def test_44100_hz_mono_keeps_preferred_192_kbps(self):
        self.assertEqual(calculate_aac_bitrate(44_100, 1), 192_000)

    def test_22050_hz_mono_preserves_non_whole_kbps_encoder_limit(self):
        self.assertEqual(calculate_aac_bitrate(22_050, 1), 132_300)

    def test_non_positive_audio_parameters_are_rejected(self):
        for sample_rate, channels, preferred_bitrate in (
            (0, 1, 192_000),
            (24_000, 0, 192_000),
            (24_000, 1, 0),
        ):
            with self.subTest(
                sample_rate=sample_rate,
                channels=channels,
                preferred_bitrate=preferred_bitrate,
            ):
                with self.assertRaises(ValueError):
                    calculate_aac_bitrate(sample_rate, channels, preferred_bitrate)

    def test_ffmpeg_command_preserves_exact_capped_bitrate(self):
        command = build_ffmpeg_command(
            Path("clips.txt"),
            Path("chapters.ffmeta"),
            Path("book.m4b"),
            sample_rate=22_050,
            channels=1,
        )
        bitrate_index = command.index("-b:a")
        self.assertEqual(command[bitrate_index + 1], "132300")


class ProgressFormattingTests(unittest.TestCase):
    def test_zero_progress(self):
        self.assertEqual(progress_line("Test", 0, 10), "Test: [----------------------------]   0.0% (0/10)")

    def test_half_progress(self):
        self.assertEqual(progress_line("Test", 5, 10), "Test: [##############--------------]  50.0% (5/10)")

    def test_completion(self):
        self.assertTrue(progress_line("Test", 10, 10).endswith("100.0% (10/10)"))

    def test_clamps_overflow(self):
        self.assertTrue(progress_line("Test", 12, 10).endswith("100.0% (12/10)"))

    def test_zero_total_is_safe(self):
        self.assertTrue(progress_line("Test", 0, 0).endswith("0.0% (0/0)"))

    def test_non_tty_progress_is_logged(self):
        stream = io.StringIO()
        with patch("sys.stderr", stream):
            progress = Progress("Checking", 4)
            progress.update(1)
            progress.update(2)
            progress.update(4)
        lines = stream.getvalue().splitlines()
        self.assertTrue(lines[0].startswith("Checking:"))
        self.assertTrue(lines[-1].endswith("100.0% (4/4)"))

    def test_small_book_end_to_end_with_ffmpeg(self):
        if not all(shutil.which(tool) for tool in ("ffmpeg", "ffprobe")):
            self.skipTest("ffmpeg and ffprobe are required for the assembly integration test")
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            clips = root / "clips"
            output = root / "output"
            clips.mkdir()
            rows = [
                {"audio_id": "audio_1_1", "chapter": 1, "chapter_title": "Opening", "Text": "First.", "voice_actor": "Narrator", "Start Location": 1},
                {"audio_id": "audio_2_1", "chapter": 2, "chapter_title": "Next", "Text": "Second.", "voice_actor": "Narrator", "Start Location": 2},
            ]
            manifest_rows = {}
            for index, row in enumerate(rows, start=1):
                wav_path = clips / f"{row['audio_id']}.wav"
                subprocess.run(
                    ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi",
                     "-i", f"sine=frequency={400 + index * 100}:duration=0.25",
                     "-c:a", "pcm_s16le", str(wav_path)],
                    check=True,
                )
                manifest_rows[row["audio_id"]] = {
                    "status": "generated",
                    "chapter": row["chapter"],
                    "chapter_title": row["chapter_title"],
                    "wav_sha256": hashlib.sha256(wav_path.read_bytes()).hexdigest(),
                }
            book_csv = root / "book.csv"
            with book_csv.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            (clips / "manifest.json").write_text(json.dumps({"rows": manifest_rows}), encoding="utf-8")
            pause_config = root / "pause-config.json"
            pause_config.write_text(json.dumps({"inter_row_pause_ms": 50}), encoding="utf-8")

            script_path = Path(__file__).resolve().parents[1] / "assemble_voxnovel_incremental.py"
            result = subprocess.run(
                [sys.executable, str(script_path), "--book-csv", str(book_csv),
                 "--clips-dir", str(clips), "--output-dir", str(output),
                 "--title", "Integration Test Book", "--author", "Test Author",
                 "--pause-config", str(pause_config)],
                text=True, capture_output=True, check=False,
            )
            self.assertEqual(result.returncode, 0, msg=result.stdout + result.stderr)
            self.assertIn("Validating clips:", result.stderr)
            self.assertIn("Encoding audiobook:", result.stderr)
            m4b = output / "Integration_Test_Book.m4b"
            self.assertTrue(m4b.is_file())
            probe = subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries",
                 "format_tags=title,artist:chapter=tags", "-of", "json", str(m4b)],
                text=True, capture_output=True, check=True,
            )
            metadata = json.loads(probe.stdout)
            self.assertEqual(metadata["format"]["tags"]["title"], "Integration Test Book")
            self.assertEqual(metadata["format"]["tags"]["artist"], "Test Author")
            self.assertEqual(len(metadata.get("chapters", [])), 2)

    def test_float32_clips_keep_matching_float_silence_and_decoded_timeline(self):
        if not all(shutil.which(tool) for tool in ("ffmpeg", "ffprobe")):
            self.skipTest("ffmpeg and ffprobe are required for the assembly integration test")
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            clips = root / "clips"
            output = root / "output"
            clips.mkdir()
            rows = [
                {"audio_id": "float_1", "chapter": 1, "chapter_title": "Float", "Text": "First.", "voice_actor": "Narrator", "Start Location": 1},
                {"audio_id": "float_2", "chapter": 1, "chapter_title": "Float", "Text": "Second.", "voice_actor": "Narrator", "Start Location": 2},
            ]
            manifest_rows = {}
            for index, row in enumerate(rows, start=1):
                wav_path = clips / f"{row['audio_id']}.wav"
                subprocess.run(
                    ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi",
                     "-i", f"sine=frequency={400 + index * 100}:duration=0.4:sample_rate=24000",
                     "-c:a", "pcm_f32le", str(wav_path)],
                    check=True,
                )
                manifest_rows[row["audio_id"]] = {
                    "status": "generated",
                    "chapter": row["chapter"],
                    "chapter_title": row["chapter_title"],
                    "wav_sha256": hashlib.sha256(wav_path.read_bytes()).hexdigest(),
                }
            (clips / "manifest.json").write_text(json.dumps({"rows": manifest_rows}), encoding="utf-8")
            pause_config = root / "pause-config.json"
            pause_config.write_text(json.dumps({"inter_row_pause_ms": 400}), encoding="utf-8")
            book_csv = root / "book.csv"
            with book_csv.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)

            script_path = Path(__file__).resolve().parents[1] / "assemble_voxnovel_incremental.py"
            result = subprocess.run(
                [sys.executable, str(script_path), "--book-csv", str(book_csv),
                 "--clips-dir", str(clips), "--output-dir", str(output),
                 "--title", "Float Format Regression", "--author", "Test Author",
                 "--pause-config", str(pause_config)],
                text=True, capture_output=True, check=False,
            )
            self.assertEqual(result.returncode, 0, msg=result.stdout + result.stderr)
            m4b = output / "Float_Format_Regression.m4b"
            self.assertTrue(m4b.is_file())

            # Inspect decoded samples, not just the M4B container duration. AAC
            # priming/padding adds a small amount to decoded duration, so use a
            # tolerance while checking that the inter-row region is genuinely silent.
            decoded_wav = root / "decoded.wav"
            subprocess.run(
                ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(m4b),
                 "-map", "0:a:0", "-c:a", "pcm_s16le", str(decoded_wav)],
                check=True,
            )
            with wave.open(str(decoded_wav), "rb") as decoded:
                self.assertEqual(decoded.getnchannels(), 1)
                sample_rate = decoded.getframerate()
                frame_count = decoded.getnframes()
                samples = struct.unpack("<" + "h" * frame_count, decoded.readframes(frame_count))

            expected_duration = 0.4 + 0.4 + 0.4
            decoded_duration = frame_count / sample_rate
            self.assertGreater(decoded_duration, expected_duration - 0.05)
            self.assertLess(decoded_duration, expected_duration + 0.08)

            def rms(start_seconds, end_seconds):
                start = round(start_seconds * sample_rate)
                end = round(end_seconds * sample_rate)
                window = samples[start:end]
                self.assertTrue(window, "Decoded audio window unexpectedly empty")
                return math.sqrt(sum(value * value for value in window) / len(window))

            self.assertGreater(rms(0.08, 0.30), 1000, "First speech clip is missing")
            self.assertLess(rms(0.50, 0.72), 150, "Inter-row pause contains unexpected audio")
            self.assertGreater(rms(0.90, 1.12), 1000, "Second speech clip is missing")

    def test_mixed_pcm_codecs_are_rejected_before_assembly(self):
        if not all(shutil.which(tool) for tool in ("ffmpeg", "ffprobe")):
            self.skipTest("ffmpeg and ffprobe are required for the assembly integration test")
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            clips = root / "clips"
            output = root / "output"
            clips.mkdir()
            rows = [
                {"audio_id": "float_clip", "chapter": 1, "chapter_title": "Mixed", "Text": "Float.", "voice_actor": "Narrator", "Start Location": 1},
                {"audio_id": "integer_clip", "chapter": 1, "chapter_title": "Mixed", "Text": "Integer.", "voice_actor": "Narrator", "Start Location": 2},
            ]
            manifest_rows = {}
            for row, codec in zip(rows, ("pcm_f32le", "pcm_s16le")):
                wav_path = clips / f"{row['audio_id']}.wav"
                subprocess.run(
                    ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi",
                     "-i", "sine=frequency=500:duration=0.25:sample_rate=24000",
                     "-c:a", codec, str(wav_path)],
                    check=True,
                )
                manifest_rows[row["audio_id"]] = {
                    "status": "generated",
                    "chapter": row["chapter"],
                    "chapter_title": row["chapter_title"],
                    "wav_sha256": hashlib.sha256(wav_path.read_bytes()).hexdigest(),
                }
            (clips / "manifest.json").write_text(json.dumps({"rows": manifest_rows}), encoding="utf-8")
            book_csv = root / "book.csv"
            with book_csv.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)

            script_path = Path(__file__).resolve().parents[1] / "assemble_voxnovel_incremental.py"
            result = subprocess.run(
                [sys.executable, str(script_path), "--book-csv", str(book_csv),
                 "--clips-dir", str(clips), "--output-dir", str(output)],
                text=True, capture_output=True, check=False,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Audio format mismatch", result.stderr)
            self.assertFalse((output / "Audiobook.m4b").exists())


    def test_ignore_hash_mismatch_skips_only_hash_check(self):
        if not all(shutil.which(tool) for tool in ("ffmpeg", "ffprobe")):
            self.skipTest("ffmpeg and ffprobe are required for the assembly integration test")
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            clips = root / "clips"
            clips.mkdir()
            row = {
                "audio_id": "hash_clip",
                "chapter": 1,
                "chapter_title": "Hash Check",
                "Text": "A test sentence.",
                "voice_actor": "Narrator",
                "Start Location": 1,
            }
            wav_path = clips / "hash_clip.wav"
            subprocess.run(
                ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi",
                 "-i", "sine=frequency=500:duration=0.25:sample_rate=24000",
                 "-c:a", "pcm_s16le", str(wav_path)],
                check=True,
            )
            manifest_rows = {
                "hash_clip": {
                    "status": "generated",
                    "chapter": 1,
                    "chapter_title": "Hash Check",
                    "wav_sha256": "0" * 64,
                }
            }
            manifest_path = clips / "manifest.json"
            manifest_path.write_text(json.dumps({"rows": manifest_rows}), encoding="utf-8")
            book_csv = root / "book.csv"
            with book_csv.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(row))
                writer.writeheader()
                writer.writerow(row)

            script_path = Path(__file__).resolve().parents[1] / "assemble_voxnovel_incremental.py"

            def run_assembly(title, output_dir, *extra_args):
                return subprocess.run(
                    [sys.executable, str(script_path),
                     "--book-csv", str(book_csv),
                     "--clips-dir", str(clips),
                     "--output-dir", str(output_dir),
                     "--title", title,
                     *extra_args],
                    text=True, capture_output=True, check=False,
                )

            strict_output = root / "strict"
            strict = run_assembly("Hash Strict", strict_output)
            self.assertNotEqual(strict.returncode, 0)
            self.assertIn("hash does not match manifest", strict.stderr)
            self.assertFalse((strict_output / "Hash_Strict.m4b").exists())

            override_output = root / "override"
            override = run_assembly(
                "Hash Override", override_output, "--ignore-hash-mismatch"
            )
            self.assertEqual(override.returncode, 0, msg=override.stdout + override.stderr)
            self.assertIn("Ignoring clip WAV SHA-256 checks only", override.stderr)
            self.assertTrue((override_output / "Hash_Override.m4b").is_file())

            # The short alias must not disable other manifest validation.
            manifest_rows["hash_clip"]["chapter"] = 2
            manifest_path.write_text(json.dumps({"rows": manifest_rows}), encoding="utf-8")
            metadata_output = root / "metadata_mismatch"
            metadata_mismatch = run_assembly(
                "Metadata Check", metadata_output, "--ignore-hash"
            )
            self.assertNotEqual(metadata_mismatch.returncode, 0)
            self.assertIn("Chapter mismatch for hash_clip", metadata_mismatch.stderr)
            self.assertFalse((metadata_output / "Metadata_Check.m4b").exists())


if __name__ == "__main__":
    unittest.main()
