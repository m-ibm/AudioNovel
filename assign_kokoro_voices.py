#!/usr/bin/env python3
"""Prepare voice_actor identities for the incremental renderer's Kokoro preset path.

Kokoro does not consume cloned-reference profile IDs. The renderer selects its
preset voice by full-book word count, so this step writes a stable actor key
with a .M/.F suffix and leaves actual preset selection to voxnovel_incremental.py.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any


class AssignmentError(ValueError):
    pass


def normalize_gender(value: object) -> str | None:
    value = str(value or "").strip().casefold()
    if value in {"male", "m"}:
        return "M"
    if value in {"female", "f"}:
        return "F"
    if value in {"unknown", "u", ""}:
        return None
    raise AssignmentError(
        f"Unrecognized assigned_gender {value!r}; expected Male/Female/M/F/Unknown"
    )


def resolve_aliases(speakers: list[str], values: list[str]) -> dict[str, str]:
    aliases: dict[str, str] = {}
    for raw in values:
        alias, separator, canonical = raw.partition("=")
        alias, canonical = alias.strip(), canonical.strip()
        if not separator or not alias or not canonical:
            raise AssignmentError(f"Invalid --alias {raw!r}; expected ALIAS=CANONICAL")
        if alias == canonical:
            raise AssignmentError(f"Alias cannot refer to itself: {alias!r}")
        if alias not in speakers or canonical not in speakers:
            raise AssignmentError(
                f"Alias {raw!r} refers to a label not present in book.csv"
            )
        if alias in aliases and aliases[alias] != canonical:
            raise AssignmentError(f"Conflicting aliases for {alias!r}")
        aliases[alias] = canonical

    resolved: dict[str, str] = {}
    for speaker in speakers:
        path: list[str] = []
        current = speaker
        while current in aliases:
            if current in path:
                cycle = " -> ".join(path + [current])
                raise AssignmentError(f"Alias cycle detected: {cycle}")
            path.append(current)
            current = aliases[current]
        resolved[speaker] = current
    return resolved


def read_book(path: Path) -> tuple[list[str], list[dict[str, Any]]]:
    if not path.is_file():
        raise FileNotFoundError(f"book.csv not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise AssignmentError(f"book.csv has no header: {path}")
        missing = {"Speaker", "Text", "assigned_gender"} - set(reader.fieldnames)
        if missing:
            raise AssignmentError("book.csv is missing required column(s): " + ", ".join(sorted(missing)))
        fieldnames = list(reader.fieldnames)
        rows = list(reader)
    if not rows:
        raise AssignmentError(f"book.csv contains no rows: {path}")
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--book-csv", type=Path, default=Path("Working_files/Book/book.csv"))
    parser.add_argument("--alias", action="append", default=[], metavar="ALIAS=CANONICAL",
                        help="Treat two Speaker labels as one Kokoro identity; may be repeated")
    parser.add_argument("--dry-run", action="store_true", help="Print actor assignments without modifying book.csv")
    args = parser.parse_args()

    path = args.book_csv.expanduser().resolve()
    try:
        fieldnames, rows = read_book(path)
        speakers = list(dict.fromkeys(str(row.get("Speaker", "") or "").strip() for row in rows))
        if any(not speaker for speaker in speakers):
            raise AssignmentError("book.csv contains an empty Speaker label")
        aliases = resolve_aliases(speakers, args.alias)

        gender_by_canonical: dict[str, set[str | None]] = defaultdict(set)
        words_by_canonical: dict[str, int] = defaultdict(int)
        for row_number, row in enumerate(rows, start=2):
            speaker = str(row.get("Speaker", "") or "").strip()
            canonical = aliases[speaker]
            gender_by_canonical[canonical].add(normalize_gender(row.get("assigned_gender")))
            words_by_canonical[canonical] += len(str(row.get("Text", "") or "").split())

        genders: dict[str, str] = {}
        for speaker in sorted(words_by_canonical, key=str.casefold):
            values = gender_by_canonical[speaker]
            known = {value for value in values if value is not None}
            if len(known) > 1:
                raise AssignmentError(
                    f"Alias group {speaker!r} has conflicting assigned_gender values: "
                    + ", ".join(sorted(known))
                )
            if not known:
                raise AssignmentError(
                    f"Kokoro needs a Male/Female gender for {speaker!r}; "
                    "set assigned_gender or a --gender-override during CSV export"
                )
            genders[speaker] = next(iter(known))

        rank_by_speaker: dict[str, int] = {}
        for gender in ("F", "M"):
            ranked = [speaker for speaker in words_by_canonical if genders[speaker] == gender]
            ranked.sort(key=lambda speaker: (-words_by_canonical[speaker], speaker.casefold()))
            for rank, speaker in enumerate(ranked, start=1):
                rank_by_speaker[speaker] = rank

        for column in (
            "voice_actor", "voice_assignment_engine", "voice_assignment_tier",
            "voice_assignment_importance_rank", "voice_assignment_word_count",
        ):
            if column not in fieldnames:
                fieldnames.append(column)

        for row in rows:
            speaker = str(row.get("Speaker", "") or "").strip()
            canonical = aliases[speaker]
            actor = f"{canonical}.{genders[canonical]}"
            row["voice_actor"] = actor
            row["voice_assignment_engine"] = "kokoro"
            row["voice_assignment_tier"] = "kokoro_preset_ranked"
            row["voice_assignment_importance_rank"] = rank_by_speaker[canonical]
            row["voice_assignment_word_count"] = words_by_canonical[canonical]

        table = sorted(words_by_canonical, key=lambda speaker: (genders[speaker], rank_by_speaker[speaker]))
        print(f"Kokoro preset actor assignments for {path}:")
        for speaker in table:
            suffix = genders[speaker]
            aliases_for_speaker = [name for name in speakers if aliases[name] == speaker and name != speaker]
            label = speaker + (" (aka " + ", ".join(aliases_for_speaker) + ")" if aliases_for_speaker else "")
            print(f"  {rank_by_speaker[speaker]:>3}  {label}  {words_by_canonical[speaker]:>8,} words  {suffix}")

        if args.dry_run:
            print("Dry run: book.csv was not modified.")
        else:
            write_book(path, fieldnames, rows)
            print(f"Updated {path} with Kokoro actor keys and assignment metadata.")
        return 0
    except (AssignmentError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
