"""Tests for SoundFile-based assembly I/O and safe fragment-work resumption."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from voxnovel_fragment_audio import (
    find_resumable_fragment_work_dir,
    read_wav_channels_first,
    write_fragment_work_metadata,
    write_silent_wav,
    write_wav_channels_first,
)


class FragmentAudioIoTests(unittest.TestCase):
    def test_mono_float_wav_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "source.wav"
            output = Path(temp_dir) / "nested" / "output.wav"
            audio = np.linspace(-0.4, 0.4, 2400, dtype=np.float32)[None, :]

            write_wav_channels_first(source, audio, 24000)
            decoded, sample_rate = read_wav_channels_first(source)
            write_wav_channels_first(output, decoded, sample_rate)

            actual, actual_rate = read_wav_channels_first(output)
            self.assertEqual(actual_rate, 24000)
            self.assertEqual(actual.shape, (1, 2400))
            np.testing.assert_array_equal(actual, audio)
            self.assertEqual(sf.info(output).subtype, "FLOAT")

    def test_silent_placeholder_uses_same_float_wav_encoding_as_combined_clips(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "audio_silent.wav"
            write_silent_wav(output)

            info = sf.info(output)
            self.assertEqual(info.format, "WAV")
            self.assertEqual(info.subtype, "FLOAT")
            self.assertEqual(info.samplerate, 24000)
            self.assertEqual(info.channels, 1)
            self.assertEqual(info.frames, 2400)
            samples, sample_rate = sf.read(
                output, dtype="float32", always_2d=True
            )
            self.assertEqual(sample_rate, 24000)
            self.assertEqual(samples.shape, (2400, 1))
            self.assertTrue(np.all(samples == 0.0))

    def test_stereo_pcm_input_is_read_channel_first(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "stereo.wav"
            audio = np.zeros((2, 1200), dtype=np.float32)
            audio[0, 100] = 0.5
            audio[1, 200] = -0.25
            sf.write(path, audio.T, 22050, subtype="PCM_16")

            decoded, sample_rate = read_wav_channels_first(path)
            self.assertEqual(sample_rate, 22050)
            self.assertEqual(decoded.shape, (2, 1200))
            self.assertAlmostEqual(float(decoded[0, 100]), 0.5, places=4)
            self.assertAlmostEqual(float(decoded[1, 200]), -0.25, places=4)

    def test_empty_audio_is_rejected_before_writing(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "empty.wav"
            with self.assertRaisesRegex(ValueError, "Expected non-empty"):
                write_wav_channels_first(
                    path, np.zeros((1, 0), dtype=np.float32), 24000
                )
            self.assertFalse(path.exists())

    def test_failed_work_dir_resumes_only_for_matching_fingerprint(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / ".work"
            work_dir = root / "audio_1_1"
            work_dir.mkdir(parents=True)
            identity = {"fingerprint": "abc123", "fragments": ["One sentence."]}
            previous = {
                "status": "failed",
                "fingerprint": "abc123",
                "work_directory": str(work_dir),
            }

            result = find_resumable_fragment_work_dir(
                root, "audio_1_1", previous, identity
            )

            self.assertEqual(result, work_dir.resolve())
            self.assertTrue((work_dir / "work.json").is_file())

    def test_keyboard_interrupt_work_dir_resumes_from_matching_sidecar(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / ".work"
            work_dir = root / "audio_1_1"
            identity = {
                "audio_id": "audio_1_1",
                "fingerprint": "same",
                "fragments": ["First.", "Second."],
            }
            write_fragment_work_metadata(work_dir, identity)

            result = find_resumable_fragment_work_dir(
                root, "audio_1_1", {}, identity
            )

            self.assertEqual(result, work_dir.resolve())

    def test_work_dir_with_mismatched_sidecar_is_not_reused(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / ".work"
            work_dir = root / "audio_1_1"
            write_fragment_work_metadata(
                work_dir,
                {"audio_id": "audio_1_1", "fingerprint": "old"},
            )

            result = find_resumable_fragment_work_dir(
                root,
                "audio_1_1",
                {},
                {"audio_id": "audio_1_1", "fingerprint": "new"},
            )

            self.assertIsNone(result)

    def test_failed_work_dir_with_different_fingerprint_is_not_reused(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / ".work"
            work_dir = root / "audio_1_1"
            work_dir.mkdir(parents=True)
            previous = {
                "status": "failed",
                "fingerprint": "old",
                "work_directory": str(work_dir),
            }

            result = find_resumable_fragment_work_dir(
                root,
                "audio_1_1",
                previous,
                {"fingerprint": "new"},
            )

            self.assertIsNone(result)
            self.assertFalse((work_dir / "work.json").exists())

    def test_manifest_path_outside_work_root_is_not_reused(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            base = Path(temp_dir)
            root = base / ".work"
            outside = base / "outside"
            outside.mkdir()
            previous = {
                "status": "failed",
                "fingerprint": "same",
                "work_directory": str(outside),
            }

            result = find_resumable_fragment_work_dir(
                root, "audio_1_1", previous, {"fingerprint": "same"}
            )

            self.assertIsNone(result)


if __name__ == "__main__":
    unittest.main()
