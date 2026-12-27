#!/usr/bin/env python3
"""Measure Pocket TTS voice naturalness with NISQA-TTS (UTMOSv2 is optional).

The default eight text fixtures are the same controlled English samples used by
pocket_cadence_benchmark.py. A custom sample set can be supplied with repeated
--text options or a blank-line-separated --text-file.

Rendered WAVs and predictor scores are cached in an assessment-specific output
folder. An existing valid WAV at the exact voice/text/repeat path is reused;
corrupt existing WAVs are not overwritten unless --force-render is supplied.
Registry updates are opt-in and require complete NISQA-TTS scores for every
requested clip. UTMOSv2 is calculated only when explicitly requested.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
import re
import sys
import tempfile
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments import analyze_pocket_voice_metrics as metric_tools
from experiments import pocket_cadence_benchmark as benchmark

SCRIPT_VERSION = 2
DEFAULT_REGISTRY = Path("voice_library/voice_registry.json")
DEFAULT_OUTPUT_DIR = Path("Working_files/pocket_voice_naturalness")

CLIP_FIELDS = [
    "row_key",
    "voice_actor",
    "sample_id",
    "category",
    "repeat",
    "word_count",
    "duration_seconds",
    "wav_path",
    "wav_sha256",
    "utmosv2_mos",
    "nisqa_tts_naturalness",
]
VOICE_FIELDS = [
    "voice_actor",
    "status",
    "expected_clips",
    "renders_with_wav",
    "utmosv2_scored_clips",
    "utmosv2_mos_median",
    "utmosv2_mos_p25",
    "utmosv2_mos_p75",
    "nisqa_tts_scored_clips",
    "nisqa_tts_naturalness_median",
    "nisqa_tts_naturalness_p25",
    "nisqa_tts_naturalness_p75",
]


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_write_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(value)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    finally:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    atomic_write_text(
        path,
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
    )


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"CSV has no header: {path}")
        return list(reader)


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    finally:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass


def is_finite(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def quantile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * p
    low = int(math.floor(position))
    high = int(math.ceil(position))
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def resolve_path(path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def load_registry(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Voice registry not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    profiles = data.get("profiles")
    if not isinstance(profiles, dict):
        raise ValueError(f"Invalid profiles mapping in {path}")
    return data, profiles


def has_usable_local_reference(reference: dict[str, Any]) -> bool:
    """Match the project's local reference-file and legacy-folder conventions."""
    declared_files = reference.get("files")
    if isinstance(declared_files, list):
        for item in declared_files:
            relative = item.get("path") if isinstance(item, dict) else item
            if not relative:
                continue
            candidate = resolve_path(Path(str(relative)))
            if candidate.is_file() and candidate.suffix.lower() in {".wav", ".mp3"}:
                return True

    local_reference = reference.get("local_path")
    if not local_reference:
        return False
    candidate = resolve_path(Path(str(local_reference)))
    if candidate.is_file():
        return True
    if candidate.is_dir():
        return any(
            path.is_file() and path.suffix.lower() in {".wav", ".mp3"}
            for path in candidate.iterdir()
        )
    return False


def select_voice_ids(
    profiles: dict[str, Any],
    requested: list[str] | None = None,
    *,
    all_approved: bool = False,
) -> list[str]:
    """Select explicit IDs or every approved, generation-passed Pocket profile."""
    if all_approved:
        selected = sorted(benchmark.approved_pocket_ids(profiles))
    else:
        selected = list(dict.fromkeys(
            str(voice).strip() for voice in (requested or []) if str(voice).strip()
        ))
    if not selected:
        raise ValueError("No Pocket voices selected.")

    for voice_id in selected:
        profile = profiles.get(voice_id)
        if profile is None:
            raise ValueError(f"Voice {voice_id!r} is not present in voice_registry.json.")
        pocket = profile.get("engines", {}).get("pocket", {})
        if pocket.get("generation_test") == "failed":
            raise ValueError(f"Refusing to score {voice_id!r}: Pocket generation_test is failed.")
        if pocket.get("user_review") == "rejected":
            raise ValueError(f"Refusing to score {voice_id!r}: Pocket user_review is rejected.")
        reference = profile.get("reference", {})
        local_reference = reference.get("local_path")
        if not local_reference:
            raise ValueError(f"Voice {voice_id!r} has no reference.local_path in the registry.")
        if not has_usable_local_reference(reference):
            reference_path = resolve_path(Path(str(local_reference)))
            raise FileNotFoundError(
                f"Reference for {voice_id!r} has no usable local audio file: {reference_path}"
            )
    return selected


def load_voice_ids_file(path: Path) -> list[str]:
    """Read IDs with comma/whitespace separators and optional # comments."""
    voice_ids: list[str] = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            voice_ids.extend(item for item in re.split(r"[\s,]+", line) if item)
    return list(dict.fromkeys(voice_ids))


def build_samples(
    cli_texts: list[str] | None = None,
    text_file: Path | None = None,
) -> tuple[list[dict[str, str]], str]:
    if cli_texts and text_file:
        raise ValueError("Use either --text or --text-file, not both.")

    if text_file:
        raw = text_file.read_text(encoding="utf-8-sig")
        texts = [part.strip() for part in re.split(r"\n\s*\n", raw.strip()) if part.strip()]
        source = "text_file"
    elif cli_texts:
        texts = [text.strip() for text in cli_texts if text.strip()]
        source = "command_line"
    else:
        return [dict(sample) for sample in benchmark.SAMPLES], "default_fixtures"

    if not texts:
        raise ValueError("The supplied custom text input contains no non-empty samples.")

    samples: list[dict[str, str]] = []
    for index, text in enumerate(texts, start=1):
        digest = sha256_bytes(text.encode("utf-8"))[:10]
        samples.append({
            "id": f"T{index:03d}_{digest}",
            "category": "custom_text",
            "expected_cadence": "User-supplied text.",
            "text": text,
        })
    return samples, source


def sample_set_hash(samples: list[dict[str, str]]) -> str:
    payload = [{"id": row["id"], "text": row["text"]} for row in samples]
    return sha256_bytes(
        json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    )


def package_version(distribution: str) -> str:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def assessment_id(
    text_hash: str,
    repeats: int,
    utmos_domain: str | None,
    utmos_version: str | None,
    nisqa_checkpoint_hash: str,
    *,
    utmos_enabled: bool = False,
) -> str:
    payload = {
        "script_version": SCRIPT_VERSION,
        "text_set_sha256": text_hash,
        "repeats_per_text": repeats,
        "utmosv2_enabled": utmos_enabled,
        "utmosv2_domain": utmos_domain if utmos_enabled else None,
        "utmosv2_package_version": utmos_version if utmos_enabled else None,
        "nisqa_checkpoint_sha256": nisqa_checkpoint_hash,
    }
    encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
    return sha256_bytes(encoded)[:16]


def read_existing_clip_scores(path: Path) -> dict[str, dict[str, str]]:
    rows = read_csv(path)
    records: dict[str, dict[str, str]] = {}
    for row in rows:
        key = str(row.get("row_key") or "").strip()
        if not key or key in records:
            raise ValueError(f"Existing clip score CSV has an empty or duplicate row_key: {key!r}")
        records[key] = row
    return records


def render_clips(
    voice_ids: list[str],
    samples: list[dict[str, str]],
    repeats: int,
    output_dir: Path,
    registry_path: Path,
    tts_python: Path | None,
    force_render: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any], list[str]]:
    """Render/reuse exact text-and-voice paths; never replace corrupt files implicitly."""
    profiles = load_registry(registry_path)[1]
    voice_assets_dir = output_dir / ".voice_assets"
    print("Preparing Pocket reference assets...", flush=True)
    from voxnovel_tts_engine import JsonlTTSWorker, prepare_reference_assets

    voice_assets = prepare_reference_assets(
        PROJECT_ROOT, voice_ids, voice_assets_dir, "pocket"
    )
    worker = JsonlTTSWorker(
        PROJECT_ROOT, "pocket", "cpu", voice_assets, python=tts_python
    )

    manifest_path = output_dir / "render_manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("assessment_id") != output_dir.name:
            worker.close()
            raise ValueError(
                f"Render manifest belongs to a different assessment: {manifest_path}"
            )
    else:
        manifest = {
            "script_version": SCRIPT_VERSION,
            "assessment_id": output_dir.name,
            "engine": "pocket",
            "worker_info": worker.info,
            "text_samples": samples,
            "repeats_per_text": repeats,
            "entries": {},
        }

    entries: dict[str, dict[str, Any]] = manifest.setdefault("entries", {})
    work: list[dict[str, Any]] = []
    failures: list[str] = []
    planned = len(voice_ids) * len(samples) * repeats
    index = 0
    try:
        for voice_id in voice_ids:
            for sample in samples:
                for repeat in range(1, repeats + 1):
                    index += 1
                    sample_id = sample["id"]
                    row_key = f"{voice_id}::{sample_id}::r{repeat}"
                    output_path = (
                        output_dir
                        / "audio"
                        / benchmark.safe_component(voice_id)
                        / benchmark.safe_component(sample_id)
                        / f"repeat_{repeat:02d}.wav"
                    )
                    output_path.parent.mkdir(parents=True, exist_ok=True)
                    error = ""
                    response: dict[str, Any] = {}

                    if output_path.is_file() and not force_render:
                        try:
                            duration, sample_rate = benchmark.wav_duration(output_path)
                            if duration <= 0:
                                raise ValueError("WAV has zero duration.")
                            print(
                                f"[{index}/{planned}] SKIP {voice_id} {sample_id} "
                                f"repeat {repeat} (existing WAV)",
                                flush=True,
                            )
                        except Exception as exc:
                            error = (
                                f"Existing WAV is unreadable; left untouched. "
                                f"Use --force-render to replace it. {type(exc).__name__}: {exc}"
                            )
                    else:
                        print(
                            f"[{index}/{planned}] RENDER {voice_id} {sample_id} "
                            f"repeat {repeat}",
                            flush=True,
                        )
                        try:
                            response = worker.synthesize(
                                sample["text"], voice_id, "en", output_path
                            )
                            if not output_path.is_file():
                                raise FileNotFoundError(
                                    f"Pocket worker returned without creating {output_path}"
                                )
                            duration, sample_rate = benchmark.wav_duration(output_path)
                            if duration <= 0:
                                raise ValueError("Generated WAV has zero duration.")
                        except Exception as exc:
                            error = f"{type(exc).__name__}: {exc}"

                    if error:
                        failures.append(f"{row_key}: {error}")
                        entries[row_key] = {
                            "status": "failed",
                            "voice_actor": voice_id,
                            "sample_id": sample_id,
                            "repeat": repeat,
                            "output_file": str(output_path.relative_to(output_dir)),
                            "error": error,
                        }
                        atomic_json(manifest_path, manifest)
                        print(f"  ERROR: {error}", file=sys.stderr, flush=True)
                        continue

                    digest = sha256_file(output_path)
                    words = benchmark.word_count(sample["text"])
                    entry = {
                        "status": "generated",
                        "voice_actor": voice_id,
                        "sample_id": sample_id,
                        "category": sample.get("category", ""),
                        "repeat": repeat,
                        "text": sample["text"],
                        "word_count": words,
                        "output_file": str(output_path.relative_to(output_dir)),
                        "duration_seconds": round(duration, 4),
                        "sample_rate": sample_rate,
                        "wav_sha256": digest,
                        "generation_seconds": round(
                            float(response.get("generation_seconds", 0.0)), 3
                        ) if response else 0.0,
                        "model": response.get("model", "Pocket TTS") if response else "Pocket TTS",
                        "cache_status": "reused_existing_path" if not response else "rendered",
                    }
                    entries[row_key] = entry
                    work.append({
                        "row_key": row_key,
                        "voice_actor": voice_id,
                        "sample_id": sample_id,
                        "category": sample.get("category", ""),
                        "repeat": str(repeat),
                        "word_count": words,
                        "duration_seconds": duration,
                        "wav_path": output_path,
                        "wav_sha256": digest,
                    })
                    atomic_json(manifest_path, manifest)
    finally:
        worker_info = worker.info
        worker.close()

    manifest["worker_info"] = worker_info
    manifest["selected_voices_this_run"] = voice_ids
    atomic_json(manifest_path, manifest)
    return work, worker_info, failures


def clip_score_sort_key(row: dict[str, Any]) -> tuple[str, str, int]:
    """Order legacy cache rows safely even when optional columns are blank."""
    repeat_value = str(row.get("repeat") or "").strip()
    if repeat_value.isdigit():
        repeat = int(repeat_value)
    else:
        match = re.search(r"::r(\d+)$", str(row.get("row_key") or ""))
        repeat = int(match.group(1)) if match else 0
    return (
        str(row.get("voice_actor") or "").casefold(),
        str(row.get("sample_id") or ""),
        repeat,
    )


def merge_and_write_clip_scores(
    path: Path,
    selected_voices: list[str],
    work: list[dict[str, Any]],
    utmos_scores: dict[str, float],
    nisqa_scores: dict[str, float],
    existing_by_key: dict[str, dict[str, str]],
) -> list[dict[str, Any]]:
    selected = set(selected_voices)
    merged = [
        dict(row) for key, row in existing_by_key.items()
        if str(row.get("voice_actor") or "") not in selected
    ]
    for item in work:
        old = existing_by_key.get(item["row_key"], {})
        same_wav = str(old.get("wav_sha256") or "").lower() == item["wav_sha256"].lower()
        row: dict[str, Any] = {
            "row_key": item["row_key"],
            "voice_actor": item["voice_actor"],
            "sample_id": item["sample_id"],
            "category": item["category"],
            "repeat": item["repeat"],
            "word_count": item["word_count"],
            "duration_seconds": round(float(item["duration_seconds"]), 4),
            "wav_path": str(item["wav_path"]),
            "wav_sha256": item["wav_sha256"],
            "utmosv2_mos": old.get("utmosv2_mos", "") if same_wav else "",
            "nisqa_tts_naturalness": old.get("nisqa_tts_naturalness", "") if same_wav else "",
        }
        if item["row_key"] in utmos_scores:
            row["utmosv2_mos"] = utmos_scores[item["row_key"]]
        if item["row_key"] in nisqa_scores:
            row["nisqa_tts_naturalness"] = nisqa_scores[item["row_key"]]
        merged.append(row)

    merged.sort(key=clip_score_sort_key)
    write_csv(path, merged, CLIP_FIELDS)
    return merged


def summarize_voice_scores(
    clip_rows: list[dict[str, Any]],
    expected_clips: int,
    *,
    require_utmos: bool = True,
) -> list[dict[str, Any]]:
    by_voice: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in clip_rows:
        voice = str(row.get("voice_actor") or "").strip()
        if voice:
            by_voice[voice].append(row)

    summaries: list[dict[str, Any]] = []
    for voice, rows in sorted(by_voice.items()):
        utmos = [float(row["utmosv2_mos"]) for row in rows if is_finite(row.get("utmosv2_mos"))]
        nisqa = [
            float(row["nisqa_tts_naturalness"])
            for row in rows if is_finite(row.get("nisqa_tts_naturalness"))
        ]
        renders = len(rows)
        complete = (
            renders == expected_clips
            and len(nisqa) == expected_clips
            and (not require_utmos or len(utmos) == expected_clips)
        )
        row: dict[str, Any] = {
            "voice_actor": voice,
            "status": "complete" if complete else "partial",
            "expected_clips": expected_clips,
            "renders_with_wav": renders,
            "utmosv2_scored_clips": len(utmos),
            "utmosv2_mos_median": round(median(utmos), 5) if utmos else "",
            "utmosv2_mos_p25": round(quantile(utmos, 0.25), 5) if utmos else "",
            "utmosv2_mos_p75": round(quantile(utmos, 0.75), 5) if utmos else "",
            "nisqa_tts_scored_clips": len(nisqa),
            "nisqa_tts_naturalness_median": round(median(nisqa), 5) if nisqa else "",
            "nisqa_tts_naturalness_p25": round(quantile(nisqa, 0.25), 5) if nisqa else "",
            "nisqa_tts_naturalness_p75": round(quantile(nisqa, 0.75), 5) if nisqa else "",
        }
        summaries.append(row)
    return summaries


def make_registry_naturalness_record(
    summary: dict[str, Any],
    assessment: dict[str, Any],
) -> dict[str, Any]:
    """Build a raw-score record; NISQA-TTS is mandatory and UTMOSv2 is opt-in."""
    if int(summary.get("nisqa_tts_scored_clips") or 0) < 1:
        raise ValueError("A registry naturalness record requires NISQA-TTS scores.")

    utmos_record: dict[str, Any] = {
        "model": "UTMOSv2",
        "status": "not_requested",
    }
    if assessment.get("utmosv2_requested"):
        if not is_finite(summary.get("utmosv2_mos_median")):
            raise ValueError("UTMOSv2 was requested but no complete UTMOSv2 median is available.")
        utmos_record = {
            "model": "UTMOSv2",
            "status": "complete",
            "domain": assessment.get("utmosv2_domain"),
            "package_version": assessment.get("utmosv2_package_version"),
            "mos_median": float(summary["utmosv2_mos_median"]),
            "mos_p25": float(summary["utmosv2_mos_p25"]),
            "mos_p75": float(summary["utmosv2_mos_p75"]),
            "scored_clips": int(summary["utmosv2_scored_clips"]),
        }

    return {
        "schema_version": 1,
        "evaluation_id": assessment["evaluation_id"],
        "assessment": dict(assessment),
        "utmosv2": utmos_record,
        "nisqa_tts": {
            "model": "NISQA-TTS",
            "checkpoint_sha256": assessment["nisqa_checkpoint_sha256"],
            "naturalness_median": float(summary["nisqa_tts_naturalness_median"]),
            "naturalness_p25": float(summary["nisqa_tts_naturalness_p25"]),
            "naturalness_p75": float(summary["nisqa_tts_naturalness_p75"]),
            "scored_clips": int(summary["nisqa_tts_scored_clips"]),
        },
    }


def update_registry_file(
    registry_path: Path,
    selected_voices: list[str],
    summaries: dict[str, dict[str, Any]],
    assessment: dict[str, Any],
) -> tuple[list[str], list[str]]:
    registry, profiles = load_registry(registry_path)
    updated: list[str] = []
    skipped: list[str] = []
    for voice_id in selected_voices:
        summary = summaries.get(voice_id)
        if not summary or summary.get("status") != "complete":
            skipped.append(voice_id)
            continue
        profile = profiles.get(voice_id)
        if profile is None:
            raise ValueError(f"Voice {voice_id!r} disappeared from registry {registry_path}.")
        engines = profile.setdefault("engines", {})
        pocket = engines.setdefault("pocket", {})
        naturalness = pocket.get("naturalness")
        if not isinstance(naturalness, dict):
            naturalness = {"latest": None, "history": []}
        elif "latest" not in naturalness:
            # Preserve a pre-schema naturalness record if one was added manually.
            naturalness = {"latest": dict(naturalness), "history": []}

        history = list(naturalness.get("history") or [])
        previous = naturalness.get("latest")
        new_record = make_registry_naturalness_record(summary, assessment)
        if previous and previous.get("evaluation_id") != new_record["evaluation_id"]:
            history.append(previous)
        naturalness["latest"] = new_record
        naturalness["history"] = history[-20:]
        pocket["naturalness"] = naturalness
        updated.append(voice_id)

    if updated:
        atomic_json(registry_path, registry)
    return updated, skipped


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--all", action="store_true",
                        help="Score every approved, generation-passed, non-rejected Pocket profile.")
    source.add_argument("--voices", nargs="+",
                        help="Specific registry voice IDs to score.")
    source.add_argument("--voices-file", type=Path,
                        help="Text file with one or more voice IDs (whitespace/comma separated).")

    parser.add_argument("--voice-registry", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--text", action="append",
                        help="Custom utterance to synthesize; repeat for multiple utterances.")
    parser.add_argument("--text-file", type=Path,
                        help="Custom text file; blank-line-separated paragraphs become separate samples.")
    parser.add_argument("--repeats", type=int, default=2,
                        help="Pocket renders per text and voice (default: 2).")
    parser.add_argument("--tts-python", type=Path, default=None,
                        help="Optional Pocket worker Python interpreter override.")
    parser.add_argument("--nisqa-repo", type=Path, default=None,
                        help="Local clone of gabrielmittag/NISQA.")
    parser.add_argument("--nisqa-weights", type=Path, default=None,
                        help="Local NISQA-TTS checkpoint file, e.g. nisqa_tts.tar.")
    parser.add_argument("--nisqa-python", default=sys.executable,
                        help="Python interpreter for NISQA (default: current interpreter).")
    parser.add_argument("--nisqa-batch-size", type=int, default=4)
    parser.add_argument("--nisqa-workers", type=int, default=0)
    parser.add_argument("--with-utmosv2", action="store_true",
                        help="Also calculate UTMOSv2; disabled by default (naturalness uses NISQA-TTS only).")
    parser.add_argument("--utmos-domain", default="somos", choices=[
        "sarulab", "bvcc", "blizzard2008", "blizzard2009", "blizzard2010-EH1",
        "blizzard2010-EH2", "blizzard2010-ES1", "blizzard2010-ES3", "blizzard2011", "somos",
    ])
    parser.add_argument("--utmos-batch-size", type=int, default=8)
    parser.add_argument("--force-render", action="store_true",
                        help="Explicitly regenerate expected WAVs, including existing valid files.")
    parser.add_argument("--update-registry", action="store_true",
                        help="Write complete NISQA-TTS results (and UTMOSv2 only when requested) into engines.pocket.naturalness.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Show selected voices, texts, and render count without loading TTS or metric models.")
    args = parser.parse_args()

    if args.repeats < 1:
        parser.error("--repeats must be at least 1")
    if args.nisqa_batch_size < 1 or args.utmos_batch_size < 1:
        parser.error("Metric batch sizes must be at least 1.")
    if bool(args.text) and args.text_file:
        parser.error("Use either --text or --text-file, not both.")

    registry_path = resolve_path(args.voice_registry)
    output_root = resolve_path(args.output_dir)
    try:
        registry, profiles = load_registry(registry_path)
        requested = args.voices
        if args.voices_file:
            requested = load_voice_ids_file(resolve_path(args.voices_file))
        voice_ids = select_voice_ids(profiles, requested, all_approved=args.all)
        text_file = resolve_path(args.text_file) if args.text_file else None
        samples, text_source = build_samples(args.text, text_file)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        parser.error(str(exc))

    expected_clips = len(samples) * args.repeats
    planned = len(voice_ids) * expected_clips
    print(f"Pocket voices selected: {len(voice_ids)}")
    print(f"Text samples: {len(samples)} ({text_source})")
    print(f"Repeats per text: {args.repeats}")
    print(f"Expected renders: {planned}")
    print("Voices: " + ", ".join(voice_ids))
    if args.dry_run:
        return 0

    if not args.nisqa_repo or not args.nisqa_weights:
        parser.error("NISQA-TTS scoring requires both --nisqa-repo and --nisqa-weights.")
    nisqa_repo = resolve_path(args.nisqa_repo)
    nisqa_weights = resolve_path(args.nisqa_weights)
    if not (nisqa_repo / "run_predict.py").is_file():
        parser.error(f"NISQA run_predict.py not found under {nisqa_repo}")
    if not nisqa_weights.is_file():
        parser.error(f"NISQA checkpoint not found: {nisqa_weights}")
    if args.with_utmosv2 and importlib.util.find_spec("utmosv2") is None:
        parser.error("UTMOSv2 was requested but is not installed in this Python environment.")

    nisqa_hash = sha256_file(nisqa_weights)
    utmos_version = package_version("utmosv2") if args.with_utmosv2 else None
    text_hash = sample_set_hash(samples)
    eval_id = assessment_id(
        text_hash,
        args.repeats,
        args.utmos_domain if args.with_utmosv2 else None,
        utmos_version,
        nisqa_hash,
        utmos_enabled=args.with_utmosv2,
    )
    run_dir = output_root / eval_id
    run_dir.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    work, worker_info, render_failures = render_clips(
        voice_ids,
        samples,
        args.repeats,
        run_dir,
        registry_path,
        resolve_path(args.tts_python) if args.tts_python else None,
        args.force_render,
    )
    print(f"Usable WAVs: {len(work)} / {planned}")

    clip_scores_path = run_dir / "clip_scores.csv"
    existing_by_key = read_existing_clip_scores(clip_scores_path)
    utmos_pending = [
        item for item in work
        if args.with_utmosv2 and not (
            is_finite(existing_by_key.get(item["row_key"], {}).get("utmosv2_mos"))
            and str(existing_by_key[item["row_key"]].get("wav_sha256") or "").lower()
                == item["wav_sha256"].lower()
        )
    ]
    nisqa_pending = [
        item for item in work
        if not (
            is_finite(existing_by_key.get(item["row_key"], {}).get("nisqa_tts_naturalness"))
            and str(existing_by_key[item["row_key"]].get("wav_sha256") or "").lower()
                == item["wav_sha256"].lower()
        )
    ]

    utmos_scores: dict[str, float] = {}
    nisqa_scores: dict[str, float] = {}
    utmos_info: dict[str, Any] = {
        "status": (
            ("reused_cached_scores" if not utmos_pending else "not_run")
            if args.with_utmosv2 else "not_requested"
        )
    }
    nisqa_info: dict[str, Any] = {
        "status": "reused_cached_scores" if not nisqa_pending else "not_run"
    }

    if utmos_pending:
        utmos_model, load_status = metric_tools.load_utmosv2()
        if utmos_model is None:
            utmos_info = {"status": "failed", "error": load_status}
            print(f"ERROR: UTMOSv2 unavailable: {load_status}", file=sys.stderr)
        else:
            try:
                print(f"Scoring {len(utmos_pending)} clips with UTMOSv2...", flush=True)
                utmos_scores, utmos_info = metric_tools.score_utmosv2_batch(
                    utmos_model, utmos_pending, args.utmos_domain, args.utmos_batch_size
                )
                utmos_info["package_version"] = utmos_version
            except Exception as exc:
                utmos_info = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
                print(f"ERROR: UTMOSv2 failed: {utmos_info['error']}", file=sys.stderr)

    if nisqa_pending:
        try:
            print(f"Scoring {len(nisqa_pending)} clips with NISQA-TTS...", flush=True)
            nisqa_scores, nisqa_info = metric_tools.run_nisqa(
                nisqa_pending,
                run_dir / "predictor_logs",
                nisqa_repo,
                nisqa_weights,
                args.nisqa_python,
                args.nisqa_batch_size,
                args.nisqa_workers,
            )
        except Exception as exc:
            nisqa_info = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
            print(f"ERROR: NISQA-TTS failed: {nisqa_info['error']}", file=sys.stderr)

    # Existing per-clip predictions are reused only when the exact WAV hash matches.
    clip_rows = merge_and_write_clip_scores(
        clip_scores_path,
        voice_ids,
        work,
        utmos_scores,
        nisqa_scores,
        existing_by_key,
    )
    summaries = summarize_voice_scores(
        clip_rows, expected_clips, require_utmos=args.with_utmosv2
    )
    write_csv(run_dir / "voice_scores.csv", summaries, VOICE_FIELDS)

    summary_by_voice = {row["voice_actor"]: row for row in summaries}
    selected_summaries = [summary_by_voice[v] for v in voice_ids if v in summary_by_voice]
    complete_selected = [
        row for row in selected_summaries if row.get("status") == "complete"
    ]
    incomplete_selected = [
        row for row in selected_summaries if row.get("status") != "complete"
    ]

    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    assessment = {
        "evaluation_id": eval_id,
        "tool": "experiments/pocket_voice_naturalness.py",
        "script_version": SCRIPT_VERSION,
        "evaluated_at_utc": timestamp,
        "text_source": text_source,
        "text_set_sha256": text_hash,
        "text_count": len(samples),
        "repeats_per_text": args.repeats,
        "expected_clips_per_voice": expected_clips,
        "utmosv2_requested": bool(args.with_utmosv2),
        "utmosv2_domain": args.utmos_domain if args.with_utmosv2 else None,
        "utmosv2_package_version": utmos_version,
        "predictors": ["nisqa_tts"] + (["utmosv2"] if args.with_utmosv2 else []),
        "nisqa_checkpoint_sha256": nisqa_hash,
        "pocket_tts_versions": worker_info.get("versions", {}),
    }

    updated_registry: list[str] = []
    skipped_registry: list[str] = []
    if args.update_registry:
        updated_registry, skipped_registry = update_registry_file(
            registry_path, voice_ids, summary_by_voice, assessment
        )
        print(
            f"Registry updated for {len(updated_registry)} complete voices; "
            f"{len(skipped_registry)} selected voices skipped (incomplete/no scores)."
        )

    run_metadata = {
        "script_version": SCRIPT_VERSION,
        "evaluation_id": eval_id,
        "registry_path": str(registry_path),
        "output_dir": str(run_dir),
        "voices_selected": voice_ids,
        "text_source": text_source,
        "text_set_sha256": text_hash,
        "text_count": len(samples),
        "repeats_per_text": args.repeats,
        "expected_clips_per_voice": expected_clips,
        "planned_renders": planned,
        "usable_wavs": len(work),
        "render_failures": render_failures,
        "utmosv2": utmos_info,
        "nisqa_tts": nisqa_info,
        "registry_update_requested": bool(args.update_registry),
        "registry_updated_voices": updated_registry,
        "registry_skipped_voices": skipped_registry,
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "files": ["render_manifest.json", "clip_scores.csv", "voice_scores.csv", "run.json"],
    }
    atomic_json(run_dir / "run.json", run_metadata)

    print(f"Voice scores: {run_dir / 'voice_scores.csv'}")
    for row in selected_summaries:
        utmos_label = (
            f"UTMOSv2={row['utmosv2_mos_median']} "
            f"({row['utmosv2_scored_clips']}/{expected_clips}), "
            if args.with_utmosv2 else "UTMOSv2=not requested, "
        )
        print(
            f"  {row['voice_actor']}: {utmos_label}"
            f"NISQA-TTS={row['nisqa_tts_naturalness_median']} "
            f"({row['nisqa_tts_scored_clips']}/{expected_clips}) "
            f"[{row['status']}]"
        )
    if render_failures or incomplete_selected:
        required_metric_label = "NISQA-TTS and UTMOSv2" if args.with_utmosv2 else "NISQA-TTS"
        print(
            f"Some selected voices lack complete WAVs or {required_metric_label} scores. "
            "Their registry entries were not updated.",
            file=sys.stderr,
        )
        return 1
    if (args.with_utmosv2 and utmos_info.get("status") == "failed") or nisqa_info.get("status") == "failed":
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
