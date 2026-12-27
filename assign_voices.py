#!/usr/bin/env python3
"""Assign approved voice-library profiles to speakers in a prepared book.csv."""
from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from scripts.voice_library.assignment import (
    AssignmentError,
    TIER_LABELS,
    canonicalize_speaker_rows,
    has_usable_reference,
    is_engine_eligible,
    load_machine_quality_ranks,
    plan_assignments,
    profile_gender,
    resolve_fixed_assignments,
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


def read_audition_cast(
    path: Path,
    priority: str,
    speakers: list[str],
    profiles: dict[str, dict[str, Any]],
    engine: str,
    project_root: Path,
    genders: dict[str, str | None],
    fixed_assignments: dict[str, str],
) -> dict[str, tuple[str, str]]:
    """Load and validate one audition cast without running the static allocator."""
    if not path.is_file():
        raise AssignmentError(f"Audition cast file not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"cast_priority", "speaker", "voice_actor"}
        if not reader.fieldnames or required - set(reader.fieldnames):
            missing = required - set(reader.fieldnames or [])
            raise AssignmentError(
                f"{path} is missing required column(s): {', '.join(sorted(missing))}"
            )
        rows = [
            row for row in reader
            if str(row.get("cast_priority", "") or "").strip() == priority
        ]

    by_speaker: dict[str, dict[str, str]] = {}
    for row in rows:
        speaker = str(row.get("speaker", "") or "").strip()
        if not speaker:
            raise AssignmentError(f"{path} contains an audition row with an empty speaker.")
        if speaker in by_speaker:
            raise AssignmentError(f"{path} contains duplicate cast rows for {speaker!r}.")
        by_speaker[speaker] = row

    missing_speakers = sorted(set(speakers) - set(by_speaker))
    extra_speakers = sorted(set(by_speaker) - set(speakers))
    if missing_speakers or extra_speakers:
        details = []
        if missing_speakers:
            details.append("missing: " + ", ".join(missing_speakers))
        if extra_speakers:
            details.append("unexpected: " + ", ".join(extra_speakers))
        raise AssignmentError(
            f"Audition cast {path} does not match book.csv speaker identities ({'; '.join(details)})."
        )

    assignments: dict[str, tuple[str, str]] = {}
    for speaker in speakers:
        row = by_speaker[speaker]
        actor = str(row.get("voice_actor", "") or "").strip()
        fixed_actor = fixed_assignments.get(speaker)
        if fixed_actor is not None and actor != fixed_actor:
            raise AssignmentError(
                f"Audition cast attempted to change fixed assignment {speaker!r}={fixed_actor!r} "
                f"to {actor!r}."
            )
        if actor and fixed_actor is None:
            profile = profiles.get(actor)
            if profile is None:
                raise AssignmentError(
                    f"Audition cast selected unregistered voice {actor!r} for {speaker!r}."
                )
            if not is_engine_eligible(actor, profile, engine) or not has_usable_reference(project_root, profile):
                raise AssignmentError(
                    f"Audition cast selected voice {actor!r}, which is not eligible or has no usable {engine} reference."
                )
            speaker_gender = genders.get(speaker)
            actor_gender = profile_gender(actor, profile, engine)
            if speaker_gender not in {"male", "female"} or actor_gender != speaker_gender:
                raise AssignmentError(
                    f"Audition cast selected gender-mismatched voice {actor!r} for {speaker!r} "
                    f"(role={speaker_gender or 'unknown'}, voice={actor_gender or 'unknown'})."
                )
        assignment_kind = str(row.get("assignment_kind", "") or "")
        if not actor:
            tier = "auditions_unassigned"
        elif fixed_actor is not None:
            tier = "fixed_assignment"
        elif assignment_kind == "reused_farthest_chapter_gap":
            tier = "auditions_reused"
        else:
            tier = f"auditions_{priority}"
        assignments[speaker] = (actor, tier)
    return assignments


def run_auditions_for_assignment(
    project_root: Path,
    book_path: Path,
    registry_path: Path,
    pause_config_path: Path,
    output_dir: Path,
    priority: str,
    aliases: list[str],
    fixed_assignments: dict[str, str],
    acting_weight: float,
    min_target_wpm: float,
    max_target_wpm: float,
) -> None:
    """Run the standalone audition script for an assignment-selected strategy."""
    mode = priority.removeprefix("auditions_")
    command = [
        sys.executable,
        str(project_root / "experiments" / "auditions.py"),
        "--book-csv", str(book_path),
        "--voice-registry", str(registry_path),
        "--pause-config", str(pause_config_path),
        "--output-dir", str(output_dir),
        "--priority", mode,
        "--render",
        "--assignment-mode",
    ]
    command.extend(arg for alias in aliases for arg in ("--alias", alias))
    command.extend(
        arg
        for speaker, actor in sorted(fixed_assignments.items(), key=lambda item: item[0].casefold())
        for arg in ("--fixed-assignment", f"{speaker}={actor}")
    )
    command.extend((
        "--acting-weight", str(acting_weight),
        "--min-target-wpm", str(min_target_wpm),
        "--max-target-wpm", str(max_target_wpm),
    ))
    print("Running Pocket auditions: " + " ".join(command), flush=True)
    try:
        subprocess.run(command, cwd=project_root, check=True)
    except subprocess.CalledProcessError as exc:
        raise AssignmentError(
            f"Audition script failed with exit status {exc.returncode}; book.csv was not modified."
        ) from exc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tts-engine", required=True, choices=ENGINES,
                        help="Engine whose per-profile approval state must be respected")
    parser.add_argument("--book-csv", type=Path, default=Path("Working_files/Book/book.csv"))
    parser.add_argument("--registry", type=Path, default=Path("voice_library/voice_registry.json"))
    parser.add_argument(
        "--priority",
        choices=("user_rating", "machine_quality", "auditions_pace", "auditions_acting", "auditions_blend"),
        default="user_rating",
        help="Voice allocation strategy; audition priorities run the corresponding Pocket audition cast.",
    )
    parser.add_argument(
        "--machine-quality-csv", "--pocket-machine-quality-csv",
        dest="machine_quality_csv", type=Path,
        default=Path("voice_library/pocket_machine_quality.csv"),
        help="Cumulative ranking CSV used with --priority machine_quality.",
    )
    parser.add_argument("--auditions-dir", type=Path, default=Path("Working_files/auditions"),
                        help="Persistent audition outputs/cache directory.")
    parser.add_argument("--pause-config", type=Path, default=Path("pause_defaults.json"),
                        help="Punctuation-pause configuration passed to the audition script.")
    parser.add_argument("--acting-weight", type=float, default=50.0,
                        help="Acting share in auditions_blend (default: 50).")
    parser.add_argument("--min-target-wpm", type=float, default=155.0,
                        help="Minimum gross WPM used by audition pace scoring (default: 155).")
    parser.add_argument("--max-target-wpm", type=float, default=165.0,
                        help="Maximum gross WPM used by audition pace scoring; 0 disables the upper bound (default: 165).")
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
    auditions_dir = args.auditions_dir if args.auditions_dir.is_absolute() else project_root / args.auditions_dir
    pause_config_path = args.pause_config if args.pause_config.is_absolute() else project_root / args.pause_config

    try:
        fieldnames, rows = read_book(book_path)
        registry = load_registry(registry_path)
        alias_map = resolve_speaker_aliases(rows, args.alias)
        canonical_rows = canonicalize_speaker_rows(rows, alias_map)
        genders = speaker_genders(canonical_rows)
        ranked_speakers, importance_ranks, word_counts = speaker_importance(
            canonical_rows, genders
        )
        if not 0.0 <= args.acting_weight <= 100.0:
            raise AssignmentError("--acting-weight must be between 0 and 100.")
        if args.min_target_wpm <= 0 or args.max_target_wpm < 0 or (
            args.max_target_wpm > 0 and args.max_target_wpm < args.min_target_wpm
        ):
            raise AssignmentError("--min-target-wpm must be positive and --max-target-wpm must be 0 or at least the minimum.")

        audition_priority = args.priority.startswith("auditions_")
        machine_quality_ranks = None
        if audition_priority:
            if args.tts_engine != "pocket":
                raise AssignmentError("Audition priorities require --tts-engine pocket.")
            fixed_assignments, fixed_warnings = resolve_fixed_assignments(
                rows, registry["profiles"], args.tts_engine, project_root,
                force=args.force, overrides=args.override, aliases=args.alias,
            )
            mode = args.priority.removeprefix("auditions_")
            run_auditions_for_assignment(
                project_root, book_path, registry_path, pause_config_path,
                auditions_dir, args.priority, args.alias, fixed_assignments,
                args.acting_weight, args.min_target_wpm, args.max_target_wpm,
            )
            canonical_assignments = read_audition_cast(
                auditions_dir / f"cast_suggestions_{mode}.csv",
                mode, ranked_speakers, registry["profiles"], args.tts_engine,
                project_root, genders, fixed_assignments,
            )
            override_speakers = {
                alias_map[value.partition("=")[0].strip()]
                for value in args.override
                if "=" in value and value.partition("=")[0].strip() in alias_map
            }
            for speaker, actor in fixed_assignments.items():
                if speaker in override_speakers:
                    tier = "manual_override"
                else:
                    old_tier = next((
                        str(row.get("voice_assignment_tier", "") or "").strip()
                        for row in canonical_rows
                        if str(row.get("Speaker", "") or "").strip() == speaker
                        and str(row.get("voice_assignment_tier", "") or "").strip()
                    ), "")
                    tier = old_tier or "preserved_existing"
                canonical_assignments[speaker] = (actor, tier)
            assignments = {
                original: canonical_assignments[canonical]
                for original, canonical in alias_map.items()
            }
            warnings = fixed_warnings
        else:
            if args.priority == "machine_quality":
                if args.tts_engine != "pocket":
                    raise AssignmentError("--priority machine_quality requires --tts-engine pocket")
                quality_path = (
                    args.machine_quality_csv
                    if args.machine_quality_csv.is_absolute()
                    else project_root / args.machine_quality_csv
                )
                machine_quality_ranks = load_machine_quality_ranks(quality_path)
            assignments, warnings = plan_assignments(
                rows, registry["profiles"], args.tts_engine, project_root,
                force=args.force, overrides=args.override, aliases=args.alias,
                pocket_priority=args.priority,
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
        print(f"Priority: {args.priority}.")
        if audition_priority:
            print(f"Audition outputs/cache: {auditions_dir}")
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
