"""TorchCodec-independent audio I/O and resumable fragment-work helpers.

SoundFile handles generic WAV loading and saving for every incremental TTS
engine. TorchAudio remains available for its model/pipeline and resampling APIs,
but no audio file decoder/encoder is needed for incremental rendering.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf


def read_wav_channels_first(path: str | Path) -> tuple[np.ndarray, int]:
    """Read WAV audio as contiguous float32 [channels, frames] plus sample rate."""
    samples, sample_rate = sf.read(
        str(path), dtype="float32", always_2d=True
    )
    if samples.ndim != 2 or samples.shape[0] == 0 or samples.shape[1] == 0:
        raise ValueError(f"Empty or invalid WAV audio: {path}")
    return np.ascontiguousarray(samples.T), int(sample_rate)


def write_wav_channels_first(
    path: str | Path, samples: Any, sample_rate: int
) -> None:
    """Write [channels, frames] float audio as a 32-bit-float WAV.

    This preserves the float32 sample representation previously emitted by
    torchaudio.save(float32), without invoking TorchCodec.
    """
    if hasattr(samples, "detach"):
        samples = samples.detach().cpu().numpy()
    audio = np.asarray(samples, dtype=np.float32)
    if audio.ndim != 2 or audio.shape[0] == 0 or audio.shape[1] == 0:
        raise ValueError(f"Expected non-empty [channels, frames] audio, got {audio.shape}")
    rate = int(sample_rate)
    if rate <= 0:
        raise ValueError(f"Invalid sample rate: {sample_rate!r}")

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    sf.write(
        str(destination),
        audio.T,
        rate,
        format="WAV",
        subtype="FLOAT",
    )


def write_silent_wav(
    output_path: str | Path,
    *,
    sample_rate: int = 24000,
    duration_seconds: float = 0.10,
) -> None:
    """Write a short mono silence WAV using the same float32 encoding as row clips."""
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    if duration_seconds <= 0:
        raise ValueError("duration_seconds must be positive")

    frame_count = max(1, round(sample_rate * duration_seconds))
    silence = np.zeros((1, frame_count), dtype=np.float32)
    write_wav_channels_first(output_path, silence, sample_rate)


def write_fragment_work_metadata(work_dir: Path, identity: dict[str, Any]) -> None:
    """Atomically persist the exact synthesis identity associated with fragments."""
    work_dir.mkdir(parents=True, exist_ok=True)
    path = work_dir / "work.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(identity, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def find_resumable_fragment_work_dir(
    work_root: Path,
    audio_id: str,
    previous_entry: dict[str, Any],
    identity: dict[str, Any],
) -> Path | None:
    """Find a partial work directory only when its synthesis identity matches.

    A failed manifest entry can authorize migration of an older work directory
    that predates work.json, because its stored fingerprint identifies the row.
    Newer interrupted attempts are resumed from work.json even if KeyboardInterrupt
    prevented the manifest from being updated.
    """
    resolved_root = work_root.resolve()
    previous_status = previous_entry.get("status")
    candidate: Path

    if previous_status == "failed":
        if previous_entry.get("fingerprint") != identity.get("fingerprint"):
            return None
        raw_path = str(previous_entry.get("work_directory") or "").strip()
        if not raw_path:
            return None
        candidate = Path(raw_path).expanduser().resolve()
        if candidate.parent != resolved_root:
            return None
        if candidate.name != audio_id and not candidate.name.startswith(audio_id + "_"):
            return None
    else:
        candidate = (resolved_root / audio_id).resolve()

    if not candidate.is_dir():
        return None

    metadata_path = candidate / "work.json"
    if metadata_path.is_file():
        try:
            stored_identity = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if stored_identity != identity:
            return None
    elif previous_status == "failed":
        # A matching manifest fingerprint is the compatibility proof for
        # fragments created before the sidecar was introduced.
        write_fragment_work_metadata(candidate, identity)
    else:
        # Without either the old manifest fingerprint or a sidecar, reuse would
        # be speculative. Keep the directory untouched and start a new attempt.
        return None

    return candidate
