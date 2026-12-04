"""Tests for the non-destructive voice-reference inventory utility."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from subprocess import CompletedProcess
from unittest.mock import patch

from scripts.voice_library import inventory


class MeasurementParsingTests(unittest.TestCase):
    def test_parses_volume_and_closed_silence(self):
        stderr = """
[silencedetect] silence_start: 0.000
[silencedetect] silence_end: 1.250 | silence_duration: 1.250
[Parsed_volumedetect] mean_volume: -18.5 dB
[Parsed_volumedetect] max_volume: -0.05 dB
"""
        result = inventory.parse_ffmpeg_measurements(stderr, 10.0)
        self.assertEqual(result["mean_volume_dbfs"], -18.5)
        self.assertEqual(result["peak_volume_dbfs"], -0.05)
        self.assertEqual(result["silence_percent"], 12.5)

    def test_counts_trailing_silence_at_end_of_file(self):
        result = inventory.parse_ffmpeg_measurements(
            "[silencedetect] silence_start: 8.5\n", 10.0
        )
        self.assertEqual(result["silence_percent"], 15.0)

    def test_missing_volume_measurements_remain_unknown(self):
        result = inventory.parse_ffmpeg_measurements("", 0.0)
        self.assertIsNone(result["mean_volume_dbfs"])
        self.assertIsNone(result["peak_volume_dbfs"])
        self.assertIsNone(result["silence_percent"])


class ReferenceInspectionTests(unittest.TestCase):
    def test_inspection_records_technical_facts_and_review_flags(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            profile = root / "candidate-01"
            profile.mkdir()
            audio = profile / "sample.wav"
            audio.write_bytes(b"fixture-audio")

            probe_json = {
                "streams": [{
                    "codec_type": "audio",
                    "codec_name": "pcm_s16le",
                    "sample_rate": "24000",
                    "channels": 1,
                    "channel_layout": "mono",
                    "bits_per_raw_sample": "16",
                    "duration": "4.0",
                }],
                "format": {"duration": "4.0"},
            }
            def fake_run(command, **kwargs):
                if command[0] == "ffprobe":
                    return CompletedProcess(command, 0, json.dumps(probe_json), "")
                return CompletedProcess(
                    command, 0, "",
                    "[silencedetect] silence_start: 0.0\n"
                    "[silencedetect] silence_end: 1.5 | silence_duration: 1.5\n"
                    "[Parsed_volumedetect] mean_volume: -18.0 dB\n"
                    "[Parsed_volumedetect] max_volume: -0.05 dB\n",
                )

            with patch.object(inventory.subprocess, "run", side_effect=fake_run):
                row = inventory.inspect_reference(audio, root)

            self.assertEqual(row["profile_id"], "candidate-01")
            self.assertEqual(row["reference_file"], "candidate-01/sample.wav")
            self.assertEqual(row["duration_seconds"], 4.0)
            self.assertEqual(row["sample_rate_hz"], "24000")
            self.assertEqual(row["channels"], 1)
            self.assertEqual(row["silence_percent"], 37.5)
            self.assertEqual(
                row["review_flags"],
                "shorter_than_8s;silence_at_least_35_percent;peak_near_0dbfs",
            )
            self.assertEqual(row["listening_review_status"], "not_reviewed")
            self.assertEqual(row["probe_status"], "ok")
            self.assertEqual(len(row["sha256"]), 64)

    def test_missing_audio_stream_is_not_silently_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audio = root / "sample.wav"
            audio.write_bytes(b"fixture-audio")
            completed = CompletedProcess(
                ["ffprobe"], 0, json.dumps({"streams": [], "format": {}}), ""
            )
            with patch.object(inventory.subprocess, "run", return_value=completed):
                with self.assertRaisesRegex(RuntimeError, "No audio stream"):
                    inventory.inspect_reference(audio, root)


class DirectoryInventoryTests(unittest.TestCase):
    def test_scans_supported_extensions_and_ignores_other_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "voice-a").mkdir()
            (root / "voice-b").mkdir()
            (root / "voice-a" / "a.wav").write_bytes(b"a")
            (root / "voice-b" / "b.mp3").write_bytes(b"b")
            (root / "voice-b" / "notes.txt").write_text("not audio", encoding="utf-8")

            def fake_inspect(path, directory, ffprobe, ffmpeg):
                return {
                    "profile_id": path.parent.name,
                    "reference_file": path.relative_to(directory).as_posix(),
                    "probe_status": "ok",
                }

            with patch.object(inventory, "inspect_reference", side_effect=fake_inspect):
                rows = inventory.inventory_directory(root)

            self.assertEqual(
                [row["reference_file"] for row in rows],
                ["voice-a/a.wav", "voice-b/b.mp3"],
            )

    def test_missing_directory_is_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(FileNotFoundError, "does not exist"):
                inventory.inventory_directory(Path(tmp) / "missing")


if __name__ == "__main__":
    unittest.main()
