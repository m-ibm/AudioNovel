#!/usr/bin/env python3
"""Build VoxNovel's book.csv by extracting the legacy GUI conversion steps.

This intentionally uses the legacy quote/entity speaker heuristic and the
legacy token-ID-based narration reconstruction. It does not use token byte
positions, the ModernBookNLP .book JSON, or a new identity-resolution model.
"""
from __future__ import annotations

import argparse
import bisect
import csv
import re
import sys
from pathlib import Path
from typing import Any

import nltk
import numpy as np
import pandas as pd

from generate_chapters import (
    marker_token_ids as find_marker_token_ids,
    read_token_positions,
    write_chapter_map_from_positions,
)

CHAPTER_DELIMITER = "NEWCHAPTERABC"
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
    """Raised when the legacy conversion inputs cannot be processed."""


def is_pronoun(word: Any) -> bool:
    """Keep the original GUI's NLTK POS-tag test for pronouns."""
    tagged_word = nltk.pos_tag([word])
    return "PRP" in tagged_word[0][1] or "PRP$" in tagged_word[0][1]


def get_gender(pronoun: str | None) -> str:
    """Keep the original GUI's pronoun-to-gender mapping."""
    if pronoun in ["he", "him", "his"]:
        return "Male"
    if pronoun in ["she", "her", "hers"]:
        return "Female"
    return "Unknown"


def load_chapter_map(path: Path) -> tuple[list[int], dict[int, str]]:
    """Read Phase 2's token-ID chapter boundaries."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Chapter map not found: {path}. Generate it from Chapter_Book.txt and the existing .tokens file with generate_chapters.py, or rerun CSV export with --input-text."
        )
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t", quoting=csv.QUOTE_NONE)
        required = {"chapter", "start_token_id", "chapter_title"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ExportError(
                f"{path.name} is missing chapter column(s): {', '.join(sorted(missing))}"
            )
        rows = list(reader)
    if not rows:
        raise ExportError(f"Chapter map is empty: {path}")
    starts: list[int] = []
    titles: dict[int, str] = {}
    previous_start: int | None = None
    previous_chapter = 0
    for row in rows:
        try:
            chapter = int(row["chapter"])
            start_token_id = int(row["start_token_id"])
        except (TypeError, ValueError) as exc:
            raise ExportError(f"Invalid chapter map row in {path}: {row!r}") from exc
        if chapter != previous_chapter + 1:
            raise ExportError(
                f"Chapter numbers in {path} must be consecutive starting at 1; "
                f"found {chapter} after {previous_chapter}"
            )
        if previous_start is not None and start_token_id < previous_start:
            raise ExportError(f"Chapter token boundaries are not in order in {path}")
        starts.append(start_token_id)
        titles[chapter] = str(row.get("chapter_title", "") or "").strip() or f"Chapter {chapter}"
        previous_start = start_token_id
        previous_chapter = chapter
    return starts, titles


def chapter_for_token(token_id: int, chapter_starts: list[int]) -> int:
    """Return the 1-based chapter containing a ModernBookNLP token ID."""
    return max(1, bisect.bisect_right(chapter_starts, int(token_id)))


def process_quotes_file(
    quotes_file: Path,
    entities_file: Path,
    chapter_starts: list[int],
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Extract the original quote/speaker conversion from gui_run.py."""
    df_quotes = pd.read_csv(quotes_file, delimiter="\t")
    df_entities = pd.read_csv(entities_file, delimiter="\t")

    character_info: dict[Any, dict[str, Any]] = {}

    for _, row in df_quotes.iterrows():
        char_id = row["char_id"]
        mention = row["mention_phrase"]
        if char_id not in character_info:
            character_info[char_id] = {"names": {}, "pronouns": {}, "quote_count": 0}
        if is_pronoun(mention):
            character_info[char_id]["pronouns"].setdefault(mention.lower(), 0)
            character_info[char_id]["pronouns"][mention.lower()] += 1
        else:
            character_info[char_id]["names"].setdefault(mention, 0)
            character_info[char_id]["names"][mention] += 1
        character_info[char_id]["quote_count"] += 1

    for _, row in df_entities.iterrows():
        coref = row["COREF"]
        name = row["text"]
        if coref in character_info:
            if is_pronoun(name):
                character_info[coref]["pronouns"].setdefault(name.lower(), 0)
                character_info[coref]["pronouns"][name.lower()] += 1
            else:
                character_info[coref]["names"].setdefault(name, 0)
                character_info[coref]["names"][name] += 1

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
        gender_suffix = ".M" if gender == "Male" else ".F" if gender == "Female" else ".?"
        info["formatted_speaker"] = f"{char_id}:{most_likely_name}{gender_suffix}"
        info["most_likely_name"] = most_likely_name
        info["gender"] = gender
        gender_by_speaker[info["formatted_speaker"]] = gender

    quote_rows: list[dict[str, Any]] = []
    for _, row in df_quotes.iterrows():
        char_id = row["char_id"]
        quote_text = row["quote"]
        start_id = int(row["quote_start"])
        end_id = int(row["quote_end"])
        if end_id < start_id:
            raise ExportError(f"Quotation has reversed token range {start_id}..{end_id}")
        for boundary in chapter_starts[1:]:
            if start_id < boundary <= end_id:
                raise ExportError(
                    f"Chapter boundary at token {boundary} falls inside quotation "
                    f"{start_id}..{end_id}; cannot assign that quotation to one chapter"
                )
        if not re.search("[a-zA-Z0-9]", quote_text):
            print(f"Removing row with text: {quote_text}")
            continue
        if character_info[char_id]["quote_count"] == 1:
            formatted_speaker = "Narrator"
        else:
            formatted_speaker = (
                character_info[char_id]["formatted_speaker"]
                if char_id in character_info else "Unknown"
            )
        quote_rows.append({
            "Text": quote_text,
            "Start Location": start_id,
            "End Location": end_id,
            "Is Quote": "True",
            "Speaker": formatted_speaker,
            "chapter": chapter_for_token(start_id, chapter_starts),
        })

    return pd.DataFrame(quote_rows, columns=[
        "Text", "Start Location", "End Location", "Is Quote", "Speaker", "chapter"
    ]), gender_by_speaker


def process_nonquotes_file(
    quotes_file: Path,
    tokens_file: Path,
    chapter_starts: list[int],
    excluded_token_ids: set[int] | None = None,
) -> pd.DataFrame:
    """Extract legacy narration reconstruction, split at Phase 2 chapter starts."""
    df_quotes = pd.read_csv(quotes_file, delimiter="\t")
    # The original GUI used QUOTE_NONE because token words/lemmas can contain
    # literal double quotes. Keep that behavior to parse ModernBookNLP's TSV.
    df_tokens = pd.read_csv(
        tokens_file,
        delimiter="\t",
        on_bad_lines="skip",
        quoting=csv.QUOTE_NONE,
    )
    if excluded_token_ids:
        df_tokens = df_tokens[
            ~df_tokens["token_ID_within_document"].isin(excluded_token_ids)
        ].copy()

    last_end_id = 0
    nonquotes_data: list[list[Any]] = []
    for _, row in df_quotes.iterrows():
        start_id = int(row["quote_start"])
        end_id = int(row["quote_end"])
        filtered_tokens = df_tokens[
            (df_tokens["token_ID_within_document"] > last_end_id)
            & (df_tokens["token_ID_within_document"] < start_id)
        ].copy()
        if not filtered_tokens.empty:
            filtered_tokens["chapter"] = filtered_tokens["token_ID_within_document"].apply(
                lambda token_id: chapter_for_token(int(token_id), chapter_starts)
            )
            groups = list(filtered_tokens.groupby("chapter", sort=False))
            segment_start_location = last_end_id
            for group_index, (chapter, token_group) in enumerate(groups):
                words_chunk = " ".join(
                    [str(token_row["word"]) for _, token_row in token_group.iterrows()]
                )
                words_chunk = (
                    words_chunk.replace(" n't", "n't")
                    .replace(" n’", "n’")
                    .replace(" ’", "’")
                    .replace(" ,", ",")
                    .replace(" .", ".")
                    .replace(" n’t", "n’t")
                )
                words_chunk = re.sub(r" (?=[^a-zA-Z0-9\\s])", "", words_chunk)
                if group_index + 1 < len(groups):
                    next_group = groups[group_index + 1][1]
                    segment_end_location = int(next_group["token_ID_within_document"].iloc[0])
                else:
                    segment_end_location = start_id
                if words_chunk:
                    nonquotes_data.append([
                        words_chunk, segment_start_location, segment_end_location,
                        "False", "Narrator", int(chapter),
                    ])
                segment_start_location = int(token_group["token_ID_within_document"].iloc[-1])
        last_end_id = end_id

    return pd.DataFrame(nonquotes_data, columns=[
        "Text", "Start Location", "End Location", "Is Quote", "Speaker", "chapter"
    ])

def process_text(text: str) -> str:
    """Extract the original GUI's final text cleanup rules."""
    text = re.sub(r" (?=[^a-zA-Z0-9\s])", "", text)
    return (
        text.replace(" n’t", "n’t")
        .replace("[", "(")
        .replace("]", ")")
        .replace("gon na", "gonna")
        .replace("—————–", "")
        .replace(" n't", "n't")
    )


def clean_csv_text(path: Path) -> None:
    df = pd.read_csv(path)
    if "Text" in df.columns:
        df["Text"] = df["Text"].apply(lambda value: process_text(str(value)))
        df.to_csv(path, index=False)


def process_and_split_csv(df: pd.DataFrame, split_string: str) -> pd.DataFrame:
    """Extract the old GUI chapter-marker split operation."""
    new_rows: list[pd.Series] = []
    for _, row in df.iterrows():
        text = row["Text"]
        if isinstance(text, str) and split_string in text:
            split_index = text.find(split_string)
            parts = text.split(split_string)
            for part_index, part in enumerate(parts):
                new_row = row.copy()
                start_location = row["Start Location"]
                if part_index == 0:
                    new_row["Text"] = part
                    new_row["End Location"] = start_location + split_index
                else:
                    new_row["Text"] = split_string + part
                    new_row["Start Location"] = start_location + split_index
                    new_row["End Location"] = (
                        start_location + split_index + len(split_string) + len(part)
                    )
                    split_index += len(split_string) + len(part)
                new_rows.append(new_row)
        else:
            new_rows.append(row)
    if not new_rows:
        return df.iloc[0:0].copy()
    return pd.DataFrame(new_rows).reset_index(drop=True)


def resolve_output_path(output: Path) -> tuple[Path, Path]:
    """Return (book.csv path, output directory); directory-form --output is accepted."""
    output = output.expanduser().resolve()
    if output.is_dir() or output.suffix.casefold() != ".csv":
        output_dir = output
        return output_dir / "book.csv", output_dir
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--modernbooknlp-dir", type=Path, required=True,
        help="Directory containing the matching .quotes, .entities and .tokens files",
    )
    parser.add_argument("--book-id", default="Book", help="ModernBookNLP output filename prefix")
    parser.add_argument("--chapters-file", type=Path, help="Chapter map path (default: <modernbooknlp-dir>/<book-id>.chapters.tsv)")
    parser.add_argument(
        "--input-text", type=Path,
        help="Original Chapter_Book.txt; used to generate a missing chapter map and suppress marker tokens in older .tokens runs",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("Working_files/Book/book.csv"),
        help="book.csv path or output directory (directory form writes book.csv inside it)",
    )
    parser.add_argument("--language", default="en", help="Language value added to every book.csv row")
    parser.add_argument(
        "--gender-override", action="append", default=[], metavar="SPEAKER=GENDER",
        help="Override the legacy inferred gender for a speaker; repeatable",
    )
    args = parser.parse_args()

    if not args.book_id or not re.fullmatch(r"[A-Za-z0-9_.-]+", args.book_id):
        raise ExportError("--book-id may contain only letters, digits, underscore, period and hyphen")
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

    excluded_marker_tokens: set[int] = set()
    source_text = None
    token_positions = None
    if args.input_text:
        source_text_path = args.input_text.expanduser().resolve()
        if not source_text_path.is_file():
            raise FileNotFoundError(f"Chapter text file not found: {source_text_path}")
        source_text = source_text_path.read_text(encoding="utf-8")
        token_positions = read_token_positions(tokens_file)
        excluded_marker_tokens = find_marker_token_ids(source_text, token_positions)

    if not chapters_file.is_file():
        if source_text is None or token_positions is None:
            raise FileNotFoundError(
                f"Chapter map not found: {chapters_file}. To create it for this existing run, "
                f"pass --input-text /path/to/Chapter_Book.txt to the CSV exporter."
            )
        chapter_count = write_chapter_map_from_positions(source_text, token_positions, chapters_file)
        print(f"Generated missing chapter map: {chapters_file} ({chapter_count} chapters)")

    book_csv, output_dir = resolve_output_path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    quotes_csv = output_dir / "quotes.csv"
    non_quotes_csv = output_dir / "non_quotes.csv"

    chapter_starts, chapter_titles = load_chapter_map(chapters_file)
    quotes_df, gender_by_speaker = process_quotes_file(
        quotes_file, entities_file, chapter_starts
    )
    non_quotes_df = process_nonquotes_file(
        quotes_file, tokens_file, chapter_starts, excluded_marker_tokens
    )
    quotes_df.to_csv(quotes_csv, index=False)
    non_quotes_df.to_csv(non_quotes_csv, index=False)
    # The legacy GUI cleanup runs over both intermediate CSVs as well as the
    # merged book.csv; keep those intermediate artifacts in the same state.
    clean_csv_text(quotes_csv)
    clean_csv_text(non_quotes_csv)

    # This is the legacy merge: concatenate, drop rows without a start token ID,
    # cast that ID to int, and sort by it.
    quotes_df = pd.read_csv(quotes_csv)
    non_quotes_df = pd.read_csv(non_quotes_csv)
    combined_df = pd.concat([quotes_df, non_quotes_df], ignore_index=True)
    combined_df.replace("None", np.nan, inplace=True)
    combined_df.dropna(subset=["Start Location"], inplace=True)
    if combined_df.empty:
        raise ExportError("The legacy conversion produced no rows with a Start Location")
    combined_df["Start Location"] = combined_df["Start Location"].astype(int)
    sorted_df = combined_df.sort_values(by="Start Location", kind="stable").reset_index(drop=True)

    # Text cleanup remains the original GUI rule. Chapter assignments have
    # already been placed on quote/narration rows from the Phase 2 token map.
    sorted_df["Text"] = sorted_df["Text"].apply(lambda value: process_text(str(value)))
    sorted_df = sorted_df[
        sorted_df["Text"].notna() & (sorted_df["Text"].astype(str) != "")
    ].copy().reset_index(drop=True)

    overrides = parse_gender_overrides(args.gender_override)
    actual_speakers = set(sorted_df["Speaker"].astype(str))
    unused = sorted(set(overrides) - actual_speakers)
    if unused:
        raise ExportError("Gender overrides refer to speakers not present in this book: " + ", ".join(unused))

    chapters = [int(value) for value in sorted_df["chapter"].tolist()]
    chapter_title_values = [
        chapter_titles.get(chapter, f"Chapter {chapter}") for chapter in chapters
    ]
    assigned_genders = [
        overrides.get(str(speaker), gender_by_speaker.get(str(speaker), "Unknown"))
        for speaker in sorted_df["Speaker"].tolist()
    ]
    audio_ids = [f"audio_{index}_{chapter}" for index, chapter in enumerate(chapters)]

    sorted_df["chapter"] = chapters
    sorted_df["chapter_title"] = chapter_title_values
    sorted_df["language"] = args.language.strip()
    sorted_df["assigned_gender"] = assigned_genders
    sorted_df["audio_id"] = audio_ids
    sorted_df = sorted_df[BOOK_COLUMNS]
    sorted_df.to_csv(book_csv, index=False)

    print(f"Saved quotes.csv to {quotes_csv}")
    print(f"Saved non_quotes.csv to {non_quotes_csv}")
    print(f"Saved book.csv to {book_csv}")
    print(
        f"Rows: {len(sorted_df):,}; chapters: {sorted_df['chapter'].nunique():,}; "
        f"speakers: {sorted_df['Speaker'].nunique():,}"
    )
    print("Start Location and End Location are legacy ModernBookNLP token IDs, not byte offsets.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ExportError, OSError, KeyError, RuntimeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
