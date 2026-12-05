#!/usr/bin/env python3
"""Generate comparable multi-sentence samples for curated voices and TTS engines.

Run with the repository's XTTS Python environment. Pocket, OpenVoice and XTTS
are invoked through the same production incremental renderer used for books.
"""
from __future__ import annotations

import argparse
from fnmatch import fnmatchcase
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from typing import Any

from scripts.voice_library.registry import (
    ENGINES,
    load_registry,
    save_registry,
    update_engine_result,
)
from scripts.voice_library.runtime import resolve_profile_reference_files

REGISTRY_PATH = ROOT / "voice_library" / "voice_registry.json"
REFERENCE_ROOT = ROOT / "voice_library" / "references"
AUDITION_ROOT = ROOT / "Working_files" / "voice_library" / "auditions"
SENTENCES_PATH = ROOT / "voice_library" / "audition_sentences.json"
RENDERER = ROOT / "voxnovel_incremental.py"

INDEX_FIELDS = [
    "profile_id", "engine", "sentence_id", "text", "output_wav",
    "generation_status", "generation_error",
]


def load_sentences() -> list[dict[str, str]]:
    value = json.loads(SENTENCES_PATH.read_text(encoding="utf-8"))
    sentences = value.get("sentences")
    if not isinstance(sentences, list) or len(sentences) < 3:
        raise ValueError(f"Audition script must contain at least 3 sentences: {SENTENCES_PATH}")
    for item in sentences:
        if not item.get("id") or not item.get("text"):
            raise ValueError("Every audition sentence needs non-empty id and text")
    return sentences


def download_reference(profile: dict[str, Any]) -> list[Path]:
    """Resolve all profile references, downloading only missing pinned assets."""
    return resolve_profile_reference_files(ROOT, profile)


def sha256_file(path: Path) -> str:
    import hashlib
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def select_profiles(
    registry: dict[str, Any],
    engines: list[str],
    profile_ids: list[str],
    limit: int,
    all_profiles: bool,
) -> list[dict[str, Any]]:
    """Select exact IDs or glob patterns, intersected with the requested engines."""
    if limit < 1 and not all_profiles:
        raise ValueError("--limit must be at least 1")

    candidate_sets = [
        set(registry["engines"][engine]["auto_candidate_profile_ids"])
        for engine in engines
    ]
    common_candidates = set.intersection(*candidate_sets) if candidate_sets else set()

    # Original profiles are auditionable explicitly while they remain pending,
    # but a profile the user has already rejected for any requested engine is
    # excluded from wildcard sampling. Exact IDs still require an eligible state.
    def is_not_rejected(profile_id: str) -> bool:
        states = registry["profiles"][profile_id].get("engines", {})
        return all(
            states.get(engine, {}).get("user_review") != "rejected"
            and states.get(engine, {}).get("generation_test") != "failed"
            for engine in engines
        )

    external_candidates = {
        profile_id for profile_id in common_candidates
        if is_not_rejected(profile_id)
    }
    legacy_candidates = {
        profile_id for profile_id, profile in registry["profiles"].items()
        if profile.get("profile_type") == "legacy" and is_not_rejected(profile_id)
    }
    eligible = external_candidates | legacy_candidates

    if profile_ids:
        ids: list[str] = []
        used_pattern = False
        for token in profile_ids:
            is_pattern = any(char in token for char in "*?[")
            if is_pattern:
                used_pattern = True
                matches = sorted(
                    profile_id for profile_id in eligible
                    if fnmatchcase(profile_id, token)
                )
                if not matches:
                    existing_matches = sorted(
                        profile_id for profile_id in registry["profiles"]
                        if fnmatchcase(profile_id, token)
                    )
                    detail = (
                        f" Matching profiles exist but none are eligible: {', '.join(existing_matches[:10])}"
                        if existing_matches else " No profile IDs match this pattern."
                    )
                    raise ValueError(f"No eligible profiles match --profile-id {token!r}.{detail}")
                ids.extend(matches)
            else:
                if token not in registry["profiles"]:
                    raise ValueError(f"Unknown profile ID: {token}")
                if token not in eligible:
                    raise ValueError(
                        f"Profile {token!r} is not eligible for audition on "
                        f"{', '.join(engines)} (it may be rejected or not be an automatic-pass candidate)."
                    )
                ids.append(token)

        ids = list(dict.fromkeys(ids))
        if used_pattern and not all_profiles:
            ids = ids[:limit]
    else:
        ids = sorted(common_candidates)
        if not all_profiles:
            ids = ids[:limit]

    if not ids:
        raise ValueError(
            "No eligible profiles selected. Run the Kyutai audit first, or pass --profile-id."
        )
    return [registry["profiles"][profile_id] for profile_id in ids]


def write_book_csv(
    path: Path,
    profiles: list[dict[str, Any]],
    sentences: list[dict[str, str]],
    actor_dirs: dict[str, Path],
    run_token: str,
) -> dict[str, list[str]]:
    rows: list[dict[str, str]] = []
    row_ids_by_profile: dict[str, list[str]] = {}
    for profile in profiles:
        profile_id = profile["profile_id"]
        actor = actor_dirs[profile_id].name
        row_ids: list[str] = []
        for sentence in sentences:
            audio_id = f"{run_token}_{profile_id}_{sentence['id']}"
            audio_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", audio_id)
            row_ids.append(audio_id)
            rows.append({
                "Text": sentence["text"],
                "Speaker": profile_id,
                "audio_id": audio_id,
                "voice_actor": actor,
                "language": "en",
            })
        row_ids_by_profile[profile_id] = row_ids

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["Text", "Speaker", "audio_id", "voice_actor", "language"],
        )
        writer.writeheader()
        writer.writerows(rows)
    return row_ids_by_profile


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=["all", *ENGINES], default="all")
    parser.add_argument("--profile-id", action="append", default=[],
                        help="Profile ID or quoted glob pattern (e.g. 'unmute*'); may be repeated.")
    parser.add_argument("--limit", type=int, default=5,
                        help="Maximum matches returned by each run (also caps glob expansions; default: 5).")
    parser.add_argument("--all", action="store_true",
                        help="Generate samples for every automatic-pass candidate.")
    parser.add_argument("--model", default="tts_models/multilingual/multi-dataset/xtts_v2")
    parser.add_argument("--xtts-device", choices=["auto", "cpu", "cuda", "mps"], default="auto",
                        help="Device passed to XTTS; Pocket and OpenVoice run on CPU.")
    args = parser.parse_args(argv)
    if args.limit < 1 and not args.all and not args.profile_id:
        parser.error("--limit must be at least 1")

    engines = list(ENGINES) if args.engine == "all" else [args.engine]
    registry = load_registry(REGISTRY_PATH)
    profiles = select_profiles(
        registry, engines, args.profile_id, args.limit, args.all
    )
    sentences = load_sentences()
    run_token = uuid.uuid4().hex[:10]
    voice_root = ROOT / "tortoise" / "voices"
    voice_root.mkdir(parents=True, exist_ok=True)

    actor_dirs: dict[str, Path] = {}
    downloaded: dict[str, list[Path]] = {}
    created_dirs: list[Path] = []
    index_rows: list[dict[str, str]] = []
    book_csv = AUDITION_ROOT / f"book-{run_token}.csv"

    try:
        for profile in profiles:
            profile_id = profile["profile_id"]
            downloaded[profile_id] = download_reference(profile)
            actor_name = f"vlaud_{profile_id.replace('-', '_')}_{run_token}"
            actor_dir = voice_root / actor_name
            actor_dir.mkdir(parents=False, exist_ok=False)
            created_dirs.append(actor_dir)
            for reference_index, reference_path in enumerate(downloaded[profile_id], start=1):
                suffix = reference_path.suffix.lower() or ".wav"
                (actor_dir / f"{reference_index}{suffix}").symlink_to(reference_path)
            actor_dirs[profile_id] = actor_dir

        row_ids_by_profile = write_book_csv(
            book_csv, profiles, sentences, actor_dirs, run_token
        )

        for engine in engines:
            output_dir = AUDITION_ROOT / engine
            command = [
                sys.executable,
                str(RENDERER),
                "--book-csv", str(book_csv),
                "--output-dir", str(output_dir),
                "--tts-engine", engine,
                "--language", "en",
                "--no-padding",
                "--model", args.model,
                "--device", args.xtts_device if engine == "xtts" else "cpu",
            ]
            print("\nRunning:", " ".join(command), flush=True)
            completed = subprocess.run(command, cwd=str(ROOT), check=False)
            try:
                manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
                manifest_rows = manifest.get("rows", {})
            except (OSError, json.JSONDecodeError):
                manifest_rows = {}

            for profile in profiles:
                profile_id = profile["profile_id"]
                row_ids = row_ids_by_profile[profile_id]
                generated = all(
                    manifest_rows.get(row_id, {}).get("status") == "generated"
                    and (output_dir / f"{row_id}.wav").is_file()
                    for row_id in row_ids
                )
                status = "passed" if generated else "failed"
                error = "" if generated else (
                    f"renderer_exit={completed.returncode}; "
                    "one or more sentence WAVs are missing or not manifest-complete"
                )
                update_engine_result(
                    registry, profile_id, engine, generation_test=status
                )
                for sentence, row_id in zip(sentences, row_ids):
                    wav_path = output_dir / f"{row_id}.wav"
                    row_status = (
                        "generated" if manifest_rows.get(row_id, {}).get("status") == "generated"
                        and wav_path.is_file() else "failed"
                    )
                    index_rows.append({
                        "profile_id": profile_id,
                        "engine": engine,
                        "sentence_id": sentence["id"],
                        "text": sentence["text"],
                        "output_wav": str(wav_path.relative_to(ROOT)),
                        "generation_status": row_status,
                        "generation_error": error if row_status == "failed" else "",
                    })
            save_registry(registry, REGISTRY_PATH)

            # Persist an index after each engine so a later failure cannot lose
            # the samples already generated by earlier engines.
            index_path = AUDITION_ROOT / f"audition-index-{run_token}.csv"
            index_path.parent.mkdir(parents=True, exist_ok=True)
            with index_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=INDEX_FIELDS)
                writer.writeheader()
                writer.writerows(index_rows)

            print(
                f"{engine}: renderer exit={completed.returncode}; "
                f"index={index_path}",
                flush=True,
            )

    finally:
        for actor_dir in created_dirs:
            shutil.rmtree(actor_dir, ignore_errors=True)
        book_csv.unlink(missing_ok=True)

    save_registry(registry, REGISTRY_PATH)
    failures = sum(row["generation_status"] == "failed" for row in index_rows)
    print(f"Generated audition rows: {len(index_rows) - failures}; failed rows: {failures}")
    print(f"Audition WAVs: {AUDITION_ROOT}")
    print(f"Registry updated: {REGISTRY_PATH}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
