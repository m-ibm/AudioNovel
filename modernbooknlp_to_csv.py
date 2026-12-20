#!/usr/bin/env python3
"""Build book.csv from ModernBookNLP outputs and the original Chapter_Book.txt.

Narration and dialogue text are sliced directly from source character offsets.
The exporter preserves source punctuation, paragraph boundaries and chapter
boundaries; it does not reconstruct prose by joining token words.
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path
from typing import Any

import nltk
import pandas as pd

from generate_chapters import (
    chapter_source_intervals,
    paragraph_ranges,
    read_token_positions,
    write_chapter_map_from_positions,
)

BOOK_COLUMNS = [
    "Text",
    "Start Location",
    "End Location",
    "Is Quote",
    "Speaker",
    "chapter",
    "chapter_title",
    "language",
    "assigned_gender",
    "audio_id",
]


class ExportError(ValueError):
    """Raised when ModernBookNLP inputs cannot be mapped safely to source text."""


def is_pronoun(word: Any) -> bool:
    tagged_word = nltk.pos_tag([str(word)])
    return "PRP" in tagged_word[0][1] or "PRP$" in tagged_word[0][1]


def get_gender(pronoun: str | None) -> str:
    if pronoun in {"he", "him", "his"}:
        return "Male"
    if pronoun in {"she", "her", "hers"}:
        return "Female"
    return "Unknown"


def read_token_offsets(tokens_file: Path, source_text: str) -> dict[int, tuple[int, int]]:
    """Read token spans and verify that they align exactly to the supplied source."""
    required = {"token_ID_within_document", "byte_onset", "byte_offset", "word"}
    offsets: dict[int, tuple[int, int]] = {}
    with tokens_file.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t", quoting=csv.QUOTE_NONE)
        try:
            header = next(reader)
        except StopIteration as exc:
            raise ExportError(f"ModernBookNLP token file is empty: {tokens_file}") from exc
        missing = required - set(header)
        if missing:
            raise ExportError(
                f"{tokens_file.name} is missing token column(s): {', '.join(sorted(missing))}"
            )
        indexes = {name: header.index(name) for name in required}
        max_index = max(indexes.values())
        previous_id: int | None = None
        for line_number, row in enumerate(reader, start=2):
            if not row:
                continue
            if len(row) <= max_index:
                raise ExportError(
                    f"Malformed token row {line_number} in {tokens_file}: "
                    f"found {len(row)} columns, expected at least {max_index + 1}"
                )
            try:
                token_id = int(row[indexes["token_ID_within_document"]])
                start = int(row[indexes["byte_onset"]])
                end = int(row[indexes["byte_offset"]])
            except (TypeError, ValueError) as exc:
                raise ExportError(
                    f"Invalid token offset on row {line_number} in {tokens_file}: {row!r}"
                ) from exc
            if previous_id is not None and token_id <= previous_id:
                raise ExportError(
                    f"Token IDs are not strictly increasing at row {line_number} in {tokens_file}"
                )
            if start < 0 or end <= start or end > len(source_text):
                raise ExportError(
                    f"Invalid source-character span {start}:{end} for token {token_id} "
                    f"on row {line_number}; source length is {len(source_text)}"
                )
            token_word = row[indexes["word"]]
            if source_text[start:end] != token_word:
                raise ExportError(
                    f"Source text does not match ModernBookNLP token {token_id} at "
                    f"{start}:{end}: expected {token_word!r}, found {source_text[start:end]!r}. "
                    "Use the exact Chapter_Book.txt that produced these .tokens files."
                )
            offsets[token_id] = (start, end)
            previous_id = token_id
    if not offsets:
        raise ExportError(f"No token offsets found in {tokens_file}")
    return offsets


def read_modernbooknlp_tsv(path: Path) -> pd.DataFrame:
    """Read ModernBookNLP TSV without silently skipping malformed records."""
    try:
        return pd.read_csv(path, sep="\t", dtype=object, keep_default_na=False)
    except Exception as exc:
        raise ExportError(f"Could not parse ModernBookNLP TSV {path}: {exc}") from exc


def quote_source_span(
    row: pd.Series,
    token_offsets: dict[int, tuple[int, int]],
    source_text: str,
) -> tuple[int, int]:
    try:
        first_id = int(row["quote_start"])
        last_id = int(row["quote_end"])
    except (TypeError, ValueError, KeyError) as exc:
        raise ExportError(f"Quotation has invalid token boundaries: {row.to_dict()!r}") from exc
    if last_id < first_id:
        raise ExportError(f"Quotation has reversed token range {first_id}..{last_id}")
    if first_id not in token_offsets or last_id not in token_offsets:
        raise ExportError(
            f"Quotation token range {first_id}..{last_id} is missing from .tokens"
        )
    start = token_offsets[first_id][0]
    end = token_offsets[last_id][1]
    if not (0 <= start < end <= len(source_text)):
        raise ExportError(
            f"Quotation token range {first_id}..{last_id} maps outside source text: {start}:{end}"
        )
    return start, end


def chapter_for_source_position(
    position: int,
    chapter_intervals: list[tuple[int, int, int]],
) -> int | None:
    for chapter, start, end in chapter_intervals:
        if start <= position < end:
            return chapter
    return None


def process_quotes_file(
    quotes_file: Path,
    entities_file: Path,
    source_text: str,
    token_offsets: dict[int, tuple[int, int]],
    chapter_intervals: list[tuple[int, int, int]],
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Keep legacy speaker/gender heuristics but source-slice quotation text."""
    quotes = read_modernbooknlp_tsv(quotes_file)
    entities = read_modernbooknlp_tsv(entities_file)
    required_quotes = {"char_id", "mention_phrase", "quote_start", "quote_end"}
    missing = required_quotes - set(quotes.columns)
    if missing:
        raise ExportError(
            f"{quotes_file.name} is missing column(s): {', '.join(sorted(missing))}"
        )
    required_entities = {"COREF", "text"}
    missing = required_entities - set(entities.columns)
    if missing:
        raise ExportError(
            f"{entities_file.name} is missing column(s): {', '.join(sorted(missing))}"
        )

    character_info: dict[Any, dict[str, Any]] = {}
    for _, row in quotes.iterrows():
        char_id = row["char_id"]
        mention = str(row["mention_phrase"])
        info = character_info.setdefault(
            char_id, {"names": {}, "pronouns": {}, "quote_count": 0}
        )
        if is_pronoun(mention):
            key = mention.casefold()
            info["pronouns"][key] = info["pronouns"].get(key, 0) + 1
        else:
            info["names"][mention] = info["names"].get(mention, 0) + 1
        info["quote_count"] += 1

    for _, row in entities.iterrows():
        coref = row["COREF"]
        if coref not in character_info:
            continue
        name = str(row["text"])
        info = character_info[coref]
        if is_pronoun(name):
            key = name.casefold()
            info["pronouns"][key] = info["pronouns"].get(key, 0) + 1
        else:
            info["names"][name] = info["names"].get(name, 0) + 1

    gender_by_speaker: dict[str, str] = {"Narrator": "Unknown"}
    for char_id, info in character_info.items():
        most_likely_name = (
            max(info["names"].items(), key=lambda item: item[1])[0]
            if info["names"] else "Unknown"
        )
        most_common_pronoun = (
            max(info["pronouns"].items(), key=lambda item: item[1])[0]
            if info["pronouns"] else None
        )
        gender = get_gender(most_common_pronoun)
        suffix = ".M" if gender == "Male" else ".F" if gender == "Female" else ".?"
        speaker = f"{char_id}:{most_likely_name}{suffix}"
        info["formatted_speaker"] = speaker
        gender_by_speaker[speaker] = gender

    rows: list[dict[str, Any]] = []
    for _, row in quotes.iterrows():
        start, end = quote_source_span(row, token_offsets, source_text)
        chapter = chapter_for_source_position(start, chapter_intervals)
        if chapter is None:
            # Quotes in a detected title-page preamble are not book dialogue.
            continue
        info = character_info[row["char_id"]]
        # Retain the legacy one-quote narrator convention. Speaker inference is
        # deliberately outside this structural export correction.
        speaker = "Narrator" if info["quote_count"] == 1 else info["formatted_speaker"]
        rows.append({
            "Text": source_text[start:end],
            "Start Location": start,
            "End Location": end,
            "Is Quote": "True",
            "Speaker": speaker,
            "chapter": chapter,
        })

    return pd.DataFrame(rows, columns=[
        "Text", "Start Location", "End Location", "Is Quote", "Speaker", "chapter"
    ]), gender_by_speaker


def narration_rows_for_range(
    source_text: str,
    start: int,
    end: int,
    chapter: int,
) -> list[dict[str, Any]]:
    """Split a narration interval at original paragraph separators."""
    result: list[dict[str, Any]] = []
    for paragraph_start, paragraph_end in paragraph_ranges(source_text, start, end):
        while paragraph_start < paragraph_end and source_text[paragraph_start].isspace():
            paragraph_start += 1
        while paragraph_end > paragraph_start and source_text[paragraph_end - 1].isspace():
            paragraph_end -= 1
        if paragraph_start >= paragraph_end:
            continue
        text = source_text[paragraph_start:paragraph_end]
        if not re.search(r"\w", text, flags=re.UNICODE):
            continue
        result.append({
            "Text": text,
            "Start Location": paragraph_start,
            "End Location": paragraph_end,
            "Is Quote": "False",
            "Speaker": "Narrator",
            "chapter": chapter,
        })
    return result


def process_nonquotes_file(
    source_text: str,
    chapter_intervals: list[tuple[int, int, int]],
    quote_rows: pd.DataFrame,
) -> pd.DataFrame:
    """Subtract dialogue spans and emit source-faithful narration paragraphs."""
    quotes_by_chapter: dict[int, list[tuple[int, int]]] = {}
    for _, row in quote_rows.iterrows():
        chapter = int(row["chapter"])
        quotes_by_chapter.setdefault(chapter, []).append(
            (int(row["Start Location"]), int(row["End Location"]))
        )

    rows: list[dict[str, Any]] = []
    for chapter, chapter_start, chapter_end in chapter_intervals:
        cursor = chapter_start
        spans = sorted(quotes_by_chapter.get(chapter, []))
        previous_quote_end = chapter_start
        for quote_start, quote_end in spans:
            if quote_start < chapter_start or quote_end > chapter_end:
                raise ExportError(
                    f"Dialogue span {quote_start}:{quote_end} crosses chapter {chapter} boundary"
                )
            if quote_start < previous_quote_end:
                raise ExportError(
                    f"Overlapping ModernBookNLP quotation spans near source offset {quote_start}"
                )
            if cursor < quote_start:
                rows.extend(narration_rows_for_range(
                    source_text, cursor, quote_start, chapter
                ))
            cursor = max(cursor, quote_end)
            previous_quote_end = quote_end
        if cursor < chapter_end:
            rows.extend(narration_rows_for_range(
                source_text, cursor, chapter_end, chapter
            ))

    return pd.DataFrame(rows, columns=[
        "Text", "Start Location", "End Location", "Is Quote", "Speaker", "chapter"
    ])


def load_chapter_titles(path: Path) -> dict[int, dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t", quoting=csv.QUOTE_NONE)
        required = {"chapter", "start_token_id", "chapter_title"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ExportError(
                f"{path.name} is missing chapter column(s): {', '.join(sorted(missing))}"
            )
        result: dict[int, dict[str, str]] = {}
        previous = 0
        for row in reader:
            try:
                chapter = int(row["chapter"])
                int(row["start_token_id"])
            except (TypeError, ValueError) as exc:
                raise ExportError(f"Invalid chapter-map row in {path}: {row!r}") from exc
            if chapter != previous + 1:
                raise ExportError(
                    f"Chapter numbers in {path} must be consecutive starting at 1"
                )
            result[chapter] = {
                "chapter_title": (
                    str(row.get("chapter_title", "") or "").strip()
                    or f"Chapter {chapter}"
                ),
                "heading_text": str(row.get("heading_text", "") or "").strip(),
            }
            previous = chapter
    if not result:
        raise ExportError(f"Chapter map is empty: {path}")
    return result

def resolve_output_path(output: Path) -> tuple[Path, Path]:
    output = output.expanduser().resolve()
    if output.is_dir() or output.suffix.casefold() != ".csv":
        return output / "book.csv", output
    return output, output.parent


def parse_gender_overrides(values: list[str]) -> dict[str, str]:
    result: dict[str, str] = {}
    allowed = {
        "male": "Male", "m": "Male",
        "female": "Female", "f": "Female",
        "unknown": "Unknown", "?": "Unknown", "u": "Unknown",
    }
    for raw in values:
        speaker, separator, gender_value = raw.partition("=")
        gender = allowed.get(gender_value.strip().casefold())
        if not separator or not speaker.strip() or gender is None:
            raise ExportError(
                f"Invalid --gender-override {raw!r}; expected SPEAKER=Male|Female|Unknown"
            )
        result[speaker.strip()] = gender
    return result


def validate_non_overlapping_rows(rows: pd.DataFrame) -> None:
    """Fail rather than write output rows with overlapping source spans."""
    ordered = rows.sort_values(
        by=["Start Location", "End Location"], kind="stable"
    )
    previous_end: int | None = None
    for _, row in ordered.iterrows():
        start = int(row["Start Location"])
        end = int(row["End Location"])
        if start < 0 or end <= start:
            raise ExportError(f"Invalid output source span {start}:{end}")
        if previous_end is not None and start < previous_end:
            raise ExportError(f"Output source spans overlap at {start}:{end}")
        previous_end = end


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modernbooknlp-dir", type=Path, required=True)
    parser.add_argument("--book-id", default="Book")
    parser.add_argument("--chapters-file", type=Path)
    parser.add_argument(
        "--input-text", type=Path, required=True,
        help="Exact Chapter_Book.txt used for this run; required for faithful text/offset export",
    )
    parser.add_argument(
        "--include-preamble", action="store_true",
        help="Retain a short, title-like block before the first chapter marker as chapter 1",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("Working_files/Book/book.csv"),
        help="book.csv path or output directory",
    )
    parser.add_argument("--language", default="en")
    parser.add_argument("--gender-override", action="append", default=[], metavar="SPEAKER=GENDER")
    args = parser.parse_args()

    if not args.book_id or not re.fullmatch(r"[A-Za-z0-9_.-]+", args.book_id):
        raise ExportError(
            "--book-id may contain only letters, digits, underscore, period and hyphen"
        )
    if not args.language.strip():
        raise ExportError("--language cannot be empty")

    modern_dir = args.modernbooknlp_dir.expanduser().resolve()
    quotes_file = modern_dir / f"{args.book_id}.quotes"
    entities_file = modern_dir / f"{args.book_id}.entities"
    tokens_file = modern_dir / f"{args.book_id}.tokens"
    chapters_file = (
        args.chapters_file.expanduser().resolve()
        if args.chapters_file else modern_dir / f"{args.book_id}.chapters.tsv"
    )
    for path in (quotes_file, entities_file, tokens_file):
        if not path.is_file():
            raise FileNotFoundError(f"Required ModernBookNLP output not found: {path}")

    source_path = args.input_text.expanduser().resolve()
    if not source_path.is_file():
        raise FileNotFoundError(f"Chapter text file not found: {source_path}")
    source_text = source_path.read_text(encoding="utf-8")
    if not source_text:
        raise ExportError(f"Chapter text file is empty: {source_path}")

    token_positions = read_token_positions(tokens_file)
    token_offsets = read_token_offsets(tokens_file, source_text)

    # Preserve EPUB-derived chapter labels from Phase 1/2 while regenerating
    # token starts from this run's .tokens file.
    source_metadata = source_path.with_name(source_path.stem + ".chapters.tsv")
    metadata_source = (
        source_metadata
        if source_metadata.is_file()
        else chapters_file if chapters_file.is_file() else None
    )
    write_chapter_map_from_positions(
        source_text,
        token_positions,
        chapters_file,
        args.include_preamble,
        metadata_source,
    )
    chapter_metadata = load_chapter_titles(chapters_file)
    chapter_intervals = chapter_source_intervals(
        source_text, args.include_preamble, chapter_metadata
    )
    if len(chapter_metadata) != len(chapter_intervals):
        raise ExportError(
            f"Chapter map has {len(chapter_metadata)} chapters but the source has "
            f"{len(chapter_intervals)} content chapters"
        )

    book_csv, output_dir = resolve_output_path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    quotes_df, gender_by_speaker = process_quotes_file(
        quotes_file, entities_file, source_text, token_offsets, chapter_intervals
    )
    non_quotes_df = process_nonquotes_file(source_text, chapter_intervals, quotes_df)

    quotes_csv = output_dir / "quotes.csv"
    non_quotes_csv = output_dir / "non_quotes.csv"
    quotes_df.to_csv(quotes_csv, index=False)
    non_quotes_df.to_csv(non_quotes_csv, index=False)

    combined = pd.concat([quotes_df, non_quotes_df], ignore_index=True)
    if combined.empty:
        raise ExportError("No audiobook text remains after source/chapter filtering")
    combined["Start Location"] = combined["Start Location"].astype(int)
    combined["End Location"] = combined["End Location"].astype(int)
    combined = combined.sort_values(
        by=["Start Location", "End Location"], kind="stable"
    ).reset_index(drop=True)

    # Assert every Text exactly matches its source span.
    for _, row in combined.iterrows():
        start, end = int(row["Start Location"]), int(row["End Location"])
        if source_text[start:end] != row["Text"]:
            raise ExportError(
                f"Internal source alignment failure for output span {start}:{end}"
            )
    validate_non_overlapping_rows(combined)

    overrides = parse_gender_overrides(args.gender_override)
    actual_speakers = set(combined["Speaker"].astype(str))
    unused = sorted(set(overrides) - actual_speakers)
    if unused:
        raise ExportError(
            "Gender overrides refer to speakers not present in this book: "
            + ", ".join(unused)
        )

    chapters = [int(value) for value in combined["chapter"].tolist()]
    speakers = [str(value) for value in combined["Speaker"].tolist()]
    combined["chapter_title"] = [
        chapter_metadata.get(chapter, {}).get("chapter_title", f"Chapter {chapter}")
        for chapter in chapters
    ]
    combined["language"] = args.language.strip()
    combined["assigned_gender"] = [
        overrides.get(speaker, gender_by_speaker.get(speaker, "Unknown"))
        for speaker in speakers
    ]
    combined["audio_id"] = [
        f"audio_{index}_{chapter}" for index, chapter in enumerate(chapters)
    ]
    combined = combined[BOOK_COLUMNS]
    combined.to_csv(book_csv, index=False)

    dialogue_count = int((combined["Is Quote"] == "True").sum())
    narration_count = int((combined["Is Quote"] == "False").sum())
    print(f"Saved quotes.csv to {quotes_csv}")
    print(f"Saved non_quotes.csv to {non_quotes_csv}")
    print(f"Saved book.csv to {book_csv}")
    print(
        f"Rows: {len(combined):,}; dialogue: {dialogue_count:,}; "
        f"narration: {narration_count:,}; chapters: {combined['chapter'].nunique():,}; "
        f"speakers: {combined['Speaker'].nunique():,}"
    )
    print(
        "Start Location and End Location are half-open source-character offsets "
        "into the supplied Chapter_Book.txt."
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ExportError, OSError, KeyError, RuntimeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
