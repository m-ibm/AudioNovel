#!/usr/bin/env python3
"""Build a non-destructive technical inventory of local voice references.

The tool never modifies source audio. Subjective quality and engine compatibility
must be recorded separately in voice_library/profiles.csv after listening tests.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

AUDIO_SUFFIXES = {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".opus", ".aiff", ".aif"}
COLUMNS = [
    "profile_id", "reference_file", "sha256", "duration_seconds", "codec",
    "sample_rate_hz", "channels", "channel_layout", "bits_per_sample",
    "mean_volume_dbfs", "peak_volume_dbfs", "silence_percent", "review_flags",
    "listening_review_status", "probe_status", "error",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _run(command: list[str], tool_name: str) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(command, check=True, capture_output=True, text=True)
    except FileNotFoundError as exc:
        raise RuntimeError(f"{tool_name} was not found on PATH") from exc
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or exc.stdout or str(exc)).strip()
        raise RuntimeError(f"{tool_name} failed: {detail}") from exc


def _optional_float(value: str | None) -> float | None:
    if value is None or value.strip().lower() in {"", "-inf", "inf", "nan"}:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def parse_ffmpeg_measurements(stderr: str, duration_seconds: float) -> dict[str, float | None]:
    """Parse volumedetect and silencedetect output from a single FFmpeg pass."""
    mean_match = re.search(r"mean_volume:\\s*(-?\\d+(?:\\.\\d+)?)\\s*dB", stderr)
    peak_match = re.search(r"max_volume:\\s*(-?\\d+(?:\\.\\d+)?)\\s*dB", stderr)
    mean_volume = _optional_float(mean_match.group(1)) if mean_match else None
    peak_volume = _optional_float(peak_match.group(1)) if peak_match else None

    silence_total = 0.0
    open_silence_start: float | None = None
    for line in stderr.splitlines():
        start_match = re.search(r"silence_start:\\s*(-?\\d+(?:\\.\\d+)?)", line)
        if start_match and open_silence_start is None:
            open_silence_start = float(start_match.group(1))
        end_match = re.search(r"silence_end:\\s*(-?\\d+(?:\\.\\d+)?).*?silence_duration:\\s*(-?\\d+(?:\\.\\d+)?)", line)
        if end_match and open_silence_start is not None:
            silence_total += max(0.0, float(end_match.group(2)))
            open_silence_start = None

    if open_silence_start is not None:
        silence_total += max(0.0, duration_seconds - open_silence_start)

    silence_percent = (
        min(100.0, max(0.0, silence_total / duration_seconds * 100.0))
        if duration_seconds > 0 else None
    )
    return {
        "mean_volume_dbfs": mean_volume,
        "peak_volume_dbfs": peak_volume,
        "silence_percent": silence_percent,
    }


def inspect_reference(path: Path, root: Path, ffprobe: str = "ffprobe",
                      ffmpeg: str = "ffmpeg") -> dict[str, Any]:
    """Probe one audio file and measure volume/silence without rewriting it."""
    probe = _run(
        [
            ffprobe, "-v", "error", "-show_streams", "-show_format",
            "-of", "json", str(path),
        ],
        "ffprobe",
    )
    try:
        metadata = json.loads(probe.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"ffprobe returned invalid JSON for {path}") from exc

    audio_stream = next(
        (stream for stream in metadata.get("streams", [])
         if stream.get("codec_type") == "audio"),
        None,
    )
    if audio_stream is None:
        raise RuntimeError(f"No audio stream found in {path}")

    format_info = metadata.get("format", {})
    duration = _optional_float(
        str(audio_stream.get("duration") or format_info.get("duration") or "")
    )
    if duration is None or duration <= 0:
        raise RuntimeError(f"Could not determine a positive audio duration for {path}")

    measured = _run(
        [
            ffmpeg, "-hide_banner", "-nostats", "-i", str(path),
            "-af", "silencedetect=noise=-50dB:d=0.1,volumedetect",
            "-f", "null", "-",
        ],
        "ffmpeg",
    )
    levels = parse_ffmpeg_measurements(measured.stderr, duration)
    flags: list[str] = []
    if duration < 8.0:
        flags.append("shorter_than_8s")
    silence_percent = levels["silence_percent"]
    if silence_percent is not None and silence_percent >= 35.0:
        flags.append("silence_at_least_35_percent")
    peak = levels["peak_volume_dbfs"]
    if peak is not None and peak >= -0.1:
        flags.append("peak_near_0dbfs")

    try:
        relative_file = path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        relative_file = path.name
    parts = Path(relative_file).parts
    profile_id = parts[0] if len(parts) > 1 else path.stem

    return {
        "profile_id": profile_id,
        "reference_file": relative_file,
        "sha256": sha256_file(path),
        "duration_seconds": round(duration, 3),
        "codec": audio_stream.get("codec_name", ""),
        "sample_rate_hz": audio_stream.get("sample_rate", ""),
        "channels": audio_stream.get("channels", ""),
        "channel_layout": audio_stream.get("channel_layout", ""),
        "bits_per_sample": (
            audio_stream.get("bits_per_raw_sample")
            or audio_stream.get("bits_per_sample")
            or ""
        ),
        "mean_volume_dbfs": levels["mean_volume_dbfs"],
        "peak_volume_dbfs": levels["peak_volume_dbfs"],
        "silence_percent": (
            round(silence_percent, 2) if silence_percent is not None else ""
        ),
        "review_flags": ";".join(flags),
        "listening_review_status": "not_reviewed",
        "probe_status": "ok",
        "error": "",
    }


def inventory_directory(root: Path, ffprobe: str = "ffprobe",
                        ffmpeg: str = "ffmpeg") -> list[dict[str, Any]]:
    if not root.is_dir():
        raise FileNotFoundError(f"Voice reference directory does not exist: {root}")
    paths = sorted(
        (path for path in root.rglob("*")
         if path.is_file() and path.suffix.lower() in AUDIO_SUFFIXES),
        key=lambda path: path.as_posix().casefold(),
    )
    rows: list[dict[str, Any]] = []
    for path in paths:
        try:
            rows.append(inspect_reference(path, root, ffprobe=ffprobe, ffmpeg=ffmpeg))
        except (OSError, RuntimeError) as exc:
            relative = path.relative_to(root).as_posix()
            parts = Path(relative).parts
            rows.append({
                "profile_id": parts[0] if len(parts) > 1 else path.stem,
                "reference_file": relative,
                "sha256": sha256_file(path) if path.is_file() else "",
                "duration_seconds": "",
                "codec": "",
                "sample_rate_hz": "",
                "channels": "",
                "channel_layout": "",
                "bits_per_sample": "",
                "mean_volume_dbfs": "",
                "peak_volume_dbfs": "",
                "silence_percent": "",
                "review_flags": "",
                "listening_review_status": "not_reviewed",
                "probe_status": "error",
                "error": str(exc),
            })
    return rows


def write_inventory(rows: list[dict[str, Any]], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--voices-dir", type=Path, default=Path("tortoise/voices"))
    parser.add_argument(
        "--output", type=Path,
        default=Path("Working_files/voice_library/reference-inventory.csv"),
    )
    parser.add_argument("--ffprobe", default="ffprobe", help="ffprobe executable")
    parser.add_argument("--ffmpeg", default="ffmpeg", help="ffmpeg executable")
    args = parser.parse_args(argv)

    try:
        rows = inventory_directory(args.voices_dir, ffprobe=args.ffprobe, ffmpeg=args.ffmpeg)
        if not rows:
            print(f"No supported audio references found under {args.voices_dir}", file=sys.stderr)
            return 2
        write_inventory(rows, args.output)
    except (OSError, RuntimeError) as exc:
        print(f"Voice inventory failed: {exc}", file=sys.stderr)
        return 2

    errors = sum(row["probe_status"] != "ok" for row in rows)
    print(f"Wrote {len(rows)} reference rows to {args.output} ({errors} probe errors)")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
