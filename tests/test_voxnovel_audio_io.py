"""Regression tests for WAV formats emitted by the TTS backends and combiner."""
from __future__ import annotations

import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np
import soundfile as sf

from voxnovel_audio_io import valid_wav, wav_duration, wav_info


class WavValidationTests(unittest.TestCase):
    def test_float32_wav_is_valid_even_when_stdlib_wave_rejects_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "combined_float.wav"
            sample_rate = 24000
            audio = np.linspace(-0.25, 0.25, sample_rate // 4, dtype=np.float32)
            sf.write(path, audio, sample_rate, format="WAV", subtype="FLOAT")

            # torchaudio.save(float32) writes IEEE-float PCM by default. This
            # is a valid, playable WAV but wave in the supported Python 3.10
            # runtime cannot parse its format tag.
            with self.assertRaises(wave.Error):
                with wave.open(str(path), "rb"):
                    pass

            self.assertTrue(valid_wav(path))
            self.assertEqual(wav_info(path), (len(audio), sample_rate, 1))
            self.assertAlmostEqual(wav_duration(path), 0.25, places=4)

    def test_wave_format_extensible_pcm_is_valid(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "extensible.wav"
            sample_rate = 22050
            audio = np.zeros((sample_rate // 5, 2), dtype=np.float32)
            sf.write(path, audio, sample_rate, format="WAVEX", subtype="PCM_16")

            info = sf.info(path)
            self.assertEqual(info.format, "WAVEX")
            self.assertTrue(valid_wav(path))
            self.assertEqual(wav_info(path), (len(audio), sample_rate, 2))
            self.assertAlmostEqual(wav_duration(path), 0.2, places=4)

    def test_non_wav_audio_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "not_really_wav.wav"
            sf.write(
                path,
                np.zeros(2400, dtype=np.float32),
                24000,
                format="FLAC",
                subtype="PCM_16",
            )
            self.assertFalse(valid_wav(path))
            with self.assertRaisesRegex(ValueError, "Expected a WAV/WAVEX"):
                wav_info(path)


if __name__ == "__main__":
    unittest.main()
