#!/usr/bin/env python3
"""Assign approved voice-library profiles to speakers in a prepared book.csv."""
from __future__ import annotations

import argparse
import csv
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

from scripts.voice_library.assignment import (
    AssignmentError,
    TIER_LABELS,
    plan_assignments,
    speaker_genders,
    speaker_importance,
)
from scripts.voice_library.registry import ENGINES, load_registry


def read_book(path: Path) -> tuple[list[str], list[dict[str, Any]]]:
    if not path.is_file():
        raise FileNotFoundError(f"book.csv not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise AssignmentError(f"book.csv has no header: {path}")
        missing = {"Speaker", "Text"} - set(reader.fieldnames)
        if missing:
            raise AssignmentError(
                "book.csv is missing required column(s) for importance-based voice assignment: "
                + ", ".join(sorted(missing))
            )
        fieldnames = list(reader.fieldnames)
        rows = list(reader)
    if not rows:
        raise AssignmentError(f"book.csv contains no data rows: {path}")
    return fieldnames, rows


def write_book(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tts-engine", required=True, choices=ENGINES,
                        help="Engine whose per-profile approval state must be respected")
    parser.add_argument("--book-csv", type=Path, default=Path("Working_files/Book/book.csv"))
    parser.add_argument("--registry", type=Path, default=Path("voice_library/voice_registry.json"))
    parser.add_argument("--force", action="store_true",
                        help="Reassign every speaker, ignoring existing voice_actor values")
    parser.add_argument("--override", action="append", default=[], metavar="SPEAKER=PROFILE_ID",
                        help="Explicitly assign one speaker; may be repeated and overrides automatic selection")
    parser.add_argument("--dry-run", action="store_true", help="Print the plan without modifying book.csv")
    args = parser.parse_args(argv)

    project_root = Path.cwd().resolve()
    book_path = args.book_csv if args.book_csv.is_absolute() else project_root / args.book_csv
    registry_path = args.registry if args.registry.is_absolute() else project_root / args.registry

    try:
        fieldnames, rows = read_book(book_path)
        registry = load_registry(registry_path)
        genders = speaker_genders(rows)
        ranked_speakers, importance_ranks, word_counts = speaker_importance(rows, genders)
        assignments, warnings = plan_assignments(
            rows, registry["profiles"], args.tts_engine, project_root,
            force=args.force, overrides=args.override,
        )

        for column in (
            "voice_actor",
            "voice_assignment_engine",
            "voice_assignment_tier",
            "voice_assignment_importance_rank",
            "voice_assignment_word_count",
        ):
            if column not in fieldnames:
                fieldnames.append(column)

        for row in rows:
            speaker = str(row.get("Speaker", "") or "").strip()
            actor, tier = assignments[speaker]
            row["voice_actor"] = actor
            row["voice_assignment_engine"] = args.tts_engine
            row["voice_assignment_tier"] = tier
            row["voice_assignment_importance_rank"] = importance_ranks.get(speaker, "")
            row["voice_assignment_word_count"] = word_counts.get(speaker, 0)

        print(f"Voice assignment plan for {book_path} ({args.tts_engine}):")
        print("Speakers are ranked by total spoken words across the full book; rank is within assigned_gender.")
        for rank, speaker in enumerate(ranked_speakers, start=1):
            actor, tier = assignments[speaker]
            description = TIER_LABELS.get(tier, tier.replace("_", " "))
            gender_rank = importance_ranks.get(speaker)
            rank_text = f"gender-rank {gender_rank}" if gender_rank is not None else "gender-rank unknown"
            print(
                f"  {rank}. {speaker} ({word_counts[speaker]} words; {rank_text}) "
                f"-> {actor} [{description}]"
            )
        for warning in warnings:
            print(f"WARNING: {warning}", file=sys.stderr)

        if args.dry_run:
            print("Dry run: book.csv was not modified.")
        else:
            write_book(book_path, fieldnames, rows)
            print(f"Updated {book_path} with {len(assignments)} speaker assignments.")
        return 0
    except (AssignmentError, FileNotFoundError, OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
