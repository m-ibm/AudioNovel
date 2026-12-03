"""WAV metadata and validation that support PCM and floating-point WAV files.

The stdlib :mod:`wave` reader on Python 3.10/3.11 only accepts PCM WAV.
Audio written by torchaudio from float32 tensors may be IEEE-float WAV, and
WAVE_FORMAT_EXTENSIBLE is also common. SoundFile/lib­sndfile understands these
valid WAV variants without decoding the full clip.
"""
from __future__ import annotations

from pathlib import Path

import soundfile as sf


_WAV_FORMATS = {"WAV", "WAVEX"}


def wav_info(path: Path) -> tuple[int, int, int]:
    """Return frames, sample rate and channels for a WAV/WAVEX file."""
    info = sf.info(str(path))
    if info.format.upper() not in _WAV_FORMATS:
        raise ValueError(f"Expected a WAV/WAVEX file, got {info.format!r}: {path}")
    return int(info.frames), int(info.samplerate), int(info.channels)


def valid_wav(path: Path) -> bool:
    """Return whether path is a readable, non-empty mono/stereo WAV."""
    try:
        if not path.is_file() or path.stat().st_size <= 44:
            return False
        frames, sample_rate, channels = wav_info(path)
        return frames > 0 and sample_rate > 0 and channels in (1, 2)
    except (OSError, RuntimeError, TypeError, ValueError):
        return False


def wav_duration(path: Path) -> float:
    """Return duration in seconds, rejecting files without usable audio frames."""
    frames, sample_rate, _ = wav_info(path)
    if frames <= 0 or sample_rate <= 0:
        raise RuntimeError(f"Invalid WAV duration metadata: {path}")
    return float(frames) / float(sample_rate)
