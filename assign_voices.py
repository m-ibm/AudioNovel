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
    canonicalize_speaker_rows,
    plan_assignments,
    load_machine_quality_ranks,
    resolve_speaker_aliases,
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



def format_cast_table(
    ranked_speakers: list[str],
    members_by_canonical: dict[str, list[str]],
    word_counts: dict[str, int],
    genders: dict[str, str | None],
    assignments: dict[str, tuple[str, str]],
) -> str:
    """Render a stable, column-aligned cast/assignment table."""
    table_rows: list[tuple[str, str, str, str, str, str]] = []
    for number, speaker in enumerate(ranked_speakers, start=1):
        aliases = [name for name in members_by_canonical.get(speaker, []) if name != speaker]
        display_name = speaker
        if aliases:
            display_name += " (aka " + ", ".join(aliases) + ")"
        gender = genders.get(speaker)
        gender_label = {"male": "Male", "female": "Female"}.get(gender, "Unknown")
        actor, tier = assignments[speaker]
        reused = tier.startswith("reused_")
        tier_key = tier.removeprefix("reused_") if reused else tier
        tier_label = TIER_LABELS.get(tier_key, tier_key.replace("_", " "))
        if reused:
            tier_label = "REUSED — " + tier_label
        table_rows.append((
            str(number), display_name, f"{word_counts.get(speaker, 0):,}",
            gender_label, actor, tier_label,
        ))

    headers = ("No.", "Character", "Words", "Gender", "Assigned voice", "Tier")
    widths = [
        max(len(headers[0]), max((len(row[0]) for row in table_rows), default=0)),
        max(len(headers[1]), max((len(row[1]) for row in table_rows), default=0)),
        max(len(headers[2]), max((len(row[2]) for row in table_rows), default=0)),
        max(len(headers[3]), max((len(row[3]) for row in table_rows), default=0)),
        max(len(headers[4]), max((len(row[4]) for row in table_rows), default=0)),
        max(len(headers[5]), max((len(row[5]) for row in table_rows), default=0)),
    ]
    def render(values: tuple[str, ...]) -> str:
        return (
            f"{values[0]:>{widths[0]}}  "
            f"{values[1]:<{widths[1]}}  "
            f"{values[2]:>{widths[2]}}  "
            f"{values[3]:<{widths[3]}}  "
            f"{values[4]:<{widths[4]}}  "
            f"{values[5]:<{widths[5]}}"
        )
    lines = [render(headers), render(tuple("-" * width for width in widths))]
    lines.extend(render(row) for row in table_rows)
    return "\n".join(lines)

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tts-engine", required=True, choices=ENGINES,
                        help="Engine whose per-profile approval state must be respected")
    parser.add_argument("--book-csv", type=Path, default=Path("Working_files/Book/book.csv"))
    parser.add_argument("--registry", type=Path, default=Path("voice_library/voice_registry.json"))
    parser.add_argument(
        "--pocket-priority",
        choices=("user_rating", "machine_quality"),
        default="user_rating",
        help="Pocket candidate ordering: the existing user-rating tiers or the cumulative machine-quality rank.",
    )
    parser.add_argument(
        "--pocket-machine-quality-csv",
        type=Path,
        default=Path("voice_library/pocket_machine_quality.csv"),
        help="Cumulative ranking CSV used with --pocket-priority machine_quality.",
    )
    parser.add_argument("--force", action="store_true",
                        help="Reassign every speaker, ignoring existing voice_actor values")
    parser.add_argument("--override", action="append", default=[], metavar="SPEAKER=PROFILE_ID",
                        help="Explicitly assign one speaker; may be repeated and overrides automatic selection")
    parser.add_argument("--alias", action="append", default=[], metavar="ALIAS=CANONICAL",
                        help="Treat two Speaker labels as one identity; may be repeated")
    parser.add_argument("--dry-run", action="store_true", help="Print the plan without modifying book.csv")
    args = parser.parse_args(argv)

    project_root = Path.cwd().resolve()
    book_path = args.book_csv if args.book_csv.is_absolute() else project_root / args.book_csv
    registry_path = args.registry if args.registry.is_absolute() else project_root / args.registry

    try:
        fieldnames, rows = read_book(book_path)
        registry = load_registry(registry_path)
        alias_map = resolve_speaker_aliases(rows, args.alias)
        canonical_rows = canonicalize_speaker_rows(rows, alias_map)
        genders = speaker_genders(canonical_rows)
        ranked_speakers, importance_ranks, word_counts = speaker_importance(
            canonical_rows, genders
        )
        machine_quality_ranks = None
        if args.pocket_priority == "machine_quality":
            if args.tts_engine != "pocket":
                raise AssignmentError("--pocket-priority machine_quality requires --tts-engine pocket")
            quality_path = (
                args.pocket_machine_quality_csv
                if args.pocket_machine_quality_csv.is_absolute()
                else project_root / args.pocket_machine_quality_csv
            )
            machine_quality_ranks = load_machine_quality_ranks(quality_path)
        assignments, warnings = plan_assignments(
            rows, registry["profiles"], args.tts_engine, project_root,
            force=args.force, overrides=args.override, aliases=args.alias,
            pocket_priority=args.pocket_priority,
            machine_quality_ranks=machine_quality_ranks,
        )
        members_by_canonical: dict[str, list[str]] = {
            speaker: [] for speaker in ranked_speakers
        }
        for original, canonical in alias_map.items():
            members_by_canonical[canonical].append(original)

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
            canonical = alias_map[speaker]
            actor, tier = assignments[speaker]
            row["voice_actor"] = actor
            row["voice_assignment_engine"] = args.tts_engine
            row["voice_assignment_tier"] = tier
            row["voice_assignment_importance_rank"] = importance_ranks.get(canonical, "")
            row["voice_assignment_word_count"] = word_counts.get(canonical, 0)

        print(f"Voice assignment plan for {book_path} ({args.tts_engine}):")
        if args.tts_engine == "pocket":
            print(f"Pocket candidate priority: {args.pocket_priority}.")
        print("Characters are ranked by combined full-book spoken-word totals; gender rank is within each gender pool.")
        print(format_cast_table(
            ranked_speakers, members_by_canonical, word_counts, genders, assignments
        ))
        for warning in warnings:
            print(f"WARNING: {warning}", file=sys.stderr)

        if args.dry_run:
            print("Dry run: book.csv was not modified.")
        else:
            write_book(book_path, fieldnames, rows)
            print(f"Updated {book_path} with {len(ranked_speakers)} character identities across {len(rows)} rows.")
        return 0
    except (AssignmentError, FileNotFoundError, OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
