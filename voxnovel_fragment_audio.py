"""TorchCodec-independent audio I/O and resumable fragment-work helpers.

The incremental renderer uses SoundFile for generic fragment assembly. TorchAudio
remains available for XTTS-specific forced alignment, but Pocket/Kokoro/OpenVoice
assembly does not need TorchCodec.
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
    path: str | Path, samples: np.ndarray, sample_rate: int
) -> None:
    """Write float32 [channels, frames] audio as a 32-bit-float WAV.

    SoundFile's FLOAT subtype preserves the previous torchaudio.save(float32)
    output representation without routing through TorchCodec.
    """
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
    """Return a failed row's work dir only when its stored fingerprint matches.

    Existing failures pre-dating work.json are eligible too: their manifest
    fingerprint is the authoritative identity, so a matching fingerprint lets
    us add the sidecar before reusing any fragment WAVs.
    """
    if previous_entry.get("status") != "failed":
        return None
    if previous_entry.get("fingerprint") != identity.get("fingerprint"):
        return None

    raw_path = str(previous_entry.get("work_directory") or "").strip()
    if not raw_path:
        return None
    candidate = Path(raw_path).expanduser().resolve()
    resolved_root = work_root.resolve()

    # Only accept a direct child belonging to this audio_id. Never follow an
    # arbitrary manifest path outside OUTPUT/.work.
    if candidate.parent != resolved_root:
        return None
    if candidate.name != audio_id and not candidate.name.startswith(audio_id + "_"):
        return None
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
    else:
        write_fragment_work_metadata(candidate, identity)

    return candidate
