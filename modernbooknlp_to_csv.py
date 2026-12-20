#!/usr/bin/env python3
"""Build VoxNovel's row-oriented book.csv from ModernBookNLP artifacts.

The exporter uses token byte offsets to slice the original Chapter_Book.txt.
This preserves the source's original punctuation, spacing, Unicode and quote
characters instead of rebuilding text by joining ModernBookNLP token strings.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

MARKER = b"NEWCHAPTERABC"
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
    """Raised when ModernBookNLP artifacts cannot safely be aligned to source text."""


@dataclass(frozen=True)
class TokenSpan:
    token_id: int
    byte_onset: int
    byte_offset: int


@dataclass(frozen=True)
class QuoteSpan:
    byte_onset: int
    byte_offset: int
    char_id: str | None
    quote_number: int


def read_tsv(path: Path, required: Iterable[str]) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required ModernBookNLP output not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        fields = set(reader.fieldnames or [])
        missing = sorted(set(required) - fields)
        if missing:
            raise ExportError(
                f"{path.name} is missing required column(s): {', '.join(missing)}"
            )
        return [row for row in reader]


def as_int(value: object, label: str, path: Path) -> int:
    try:
        return int(str(value).strip())
    except (TypeError, ValueError) as exc:
        raise ExportError(f"Invalid {label} value {value!r} in {path}") from exc


def normalize_char_id(value: object) -> str | None:
    value = "" if value is None else str(value).strip()
    if not value or value.casefold() in {"none", "null", "nan"}:
        return None
    return value


def load_tokens(path: Path, source_size: int) -> dict[int, TokenSpan]:
    rows = read_tsv(path, {"token_ID_within_document", "byte_onset", "byte_offset"})
    tokens: dict[int, TokenSpan] = {}
    previous_onset = -1
    for row in rows:
        token_id = as_int(row["token_ID_within_document"], "token_ID_within_document", path)
        onset = as_int(row["byte_onset"], "byte_onset", path)
        offset = as_int(row["byte_offset"], "byte_offset", path)
        if token_id in tokens:
            raise ExportError(f"Duplicate token ID {token_id} in {path}")
        if onset < 0 or offset <= onset or offset > source_size:
            raise ExportError(
                f"Invalid byte range [{onset}, {offset}) for token {token_id}; "
                f"source is {source_size} bytes"
            )
        if onset < previous_onset:
            raise ExportError(f"Token byte offsets are not in document order in {path}")
        previous_onset = onset
        tokens[token_id] = TokenSpan(token_id, onset, offset)
    if not tokens:
        raise ExportError(f"No tokens were found in {path}")
    return tokens


def gender_from_label(value: object) -> str:
    label = str(value or "").strip().casefold()
    if label in {"male", "m", "he/him/his"}:
        return "Male"
    if label in {"female", "f", "she/her"}:
        return "Female"
    return "Unknown"


def parse_gender_overrides(values: list[str]) -> dict[str, str]:
    result: dict[str, str] = {}
    for raw in values:
        speaker, separator, gender = raw.partition("=")
        speaker = speaker.strip()
        if not separator or not speaker:
            raise ExportError(
                f"Invalid --gender-override {raw!r}; expected SPEAKER=Male|Female|Unknown"
            )
        normalized = gender_from_label(gender)
        if normalized == "Unknown" and gender.strip().casefold() not in {
            "unknown", "u", ""}:
            raise ExportError(
                f"Invalid gender {gender!r} for {speaker!r}; expected Male, Female or Unknown"
            )
        if speaker in result and result[speaker] != normalized:
            raise ExportError(f"Conflicting gender overrides for speaker {speaker!r}")
        result[speaker] = normalized
    return result


def load_book_character_data(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required ModernBookNLP output not found: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ExportError(f"Could not read ModernBookNLP character data {path}: {exc}") from exc
    characters = payload.get("characters") if isinstance(payload, dict) else None
    if not isinstance(characters, list):
        raise ExportError(f"{path.name} must contain a top-level 'characters' array")

    result: dict[str, dict[str, Any]] = {}
    for character in characters:
        if not isinstance(character, dict) or character.get("id") is None:
            continue
        char_id = normalize_char_id(character.get("id"))
        if char_id is None:
            continue
        mentions = character.get("mentions") or {}
        proper = mentions.get("proper") or []
        name = ""
        if isinstance(proper, list):
            ranked = sorted(
                (item for item in proper if isinstance(item, dict) and str(item.get("n", "")).strip()),
                key=lambda item: (-int(item.get("c", 0) or 0), str(item.get("n", "")).casefold()),
            )
            if ranked:
                name = " ".join(str(ranked[0]["n"]).split())

        gender = "Unknown"
        gender_source = "unknown"
        gender_data = character.get("g")
        if isinstance(gender_data, dict):
            inference = gender_data.get("inference")
            argmax = gender_data.get("argmax")
            if argmax is None and isinstance(inference, dict) and inference:
                argmax = max(inference.items(), key=lambda item: item[1])[0]
            gender = gender_from_label(argmax)
            if gender != "Unknown":
                gender_source = "ModernBookNLP gender inference"

        result[char_id] = {
            "name": name,
            "gender": gender,
            "gender_source": gender_source,
        }
    return result


def load_entity_fallbacks(path: Path) -> tuple[dict[str, Counter[str]], dict[str, Counter[str]]]:
    rows = read_tsv(path, {"COREF", "prop", "cat", "text"})
    proper_names: dict[str, Counter[str]] = defaultdict(Counter)
    pronouns: dict[str, Counter[str]] = defaultdict(Counter)
    for row in rows:
        char_id = normalize_char_id(row.get("COREF"))
        if char_id is None or str(row.get("cat", "")).strip().upper() != "PER":
            continue
        text = " ".join(str(row.get("text", "")).split())
        prop = str(row.get("prop", "")).strip().upper()
        if not text:
            continue
        if prop == "PROP":
            proper_names[char_id][text] += 1
        elif prop == "PRON":
            pronouns[char_id][text.casefold()] += 1
    return proper_names, pronouns


def infer_binary_pronoun_gender(pronouns: Counter[str]) -> str:
    male = sum(pronouns.get(item, 0) for item in ("he", "him", "his"))
    female = sum(pronouns.get(item, 0) for item in ("she", "her", "hers"))
    if male > female:
        return "Male"
    if female > male:
        return "Female"
    return "Unknown"


def load_quotes(path: Path, tokens: dict[int, TokenSpan], source_size: int) -> list[QuoteSpan]:
    rows = read_tsv(path, {"quote_start", "quote_end", "char_id"})
    quotes: list[QuoteSpan] = []
    previous_end = -1
    for number, row in enumerate(rows, start=1):
        start_id = as_int(row["quote_start"], "quote_start", path)
        end_id = as_int(row["quote_end"], "quote_end", path)
        if end_id < start_id:
            raise ExportError(f"Quote {number} has reversed token bounds in {path}")
        if start_id not in tokens or end_id not in tokens:
            raise ExportError(
                f"Quote {number} references token range {start_id}..{end_id}, "
                "but one or both token IDs are missing from the .tokens file"
            )
        start = tokens[start_id].byte_onset
        end = tokens[end_id].byte_offset
        if start < previous_end:
            raise ExportError(
                f"Quote spans overlap or are not in document order at quote {number}"
            )
        if end > source_size:
            raise ExportError(f"Quote {number} extends past the end of the source text")
        previous_end = end
        quotes.append(QuoteSpan(start, end, normalize_char_id(row.get("char_id")), number))
    return quotes


def trim_span(source: bytes, start: int, end: int) -> tuple[str, int, int] | None:
    if end <= start:
        return None
    try:
        text = source[start:end].decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ExportError(
            f"Byte range [{start}, {end}) is not valid UTF-8; token offsets do not match the source"
        ) from exc
    trimmed = text.strip()
    if not trimmed:
        return None
    leading_text = text[: len(text) - len(text.lstrip())]
    trailing_text = text[len(text.rstrip()) :]
    trimmed_start = start + len(leading_text.encode("utf-8"))
    trimmed_end = end - len(trailing_text.encode("utf-8"))
    return trimmed, trimmed_start, trimmed_end


def build_rows(
    source: bytes,
    quotes: list[QuoteSpan],
    speaker_names: dict[str, str],
    speaker_genders: dict[str, str],
    language: str,
) -> tuple[list[dict[str, Any]], Counter[str]]:
    rows: list[dict[str, Any]] = []
    chapter = 1
    unknown_quote_speakers = 0
    quote_counts: Counter[str] = Counter()

    def append_segment(start: int, end: int, speaker: str, gender: str, is_quote: bool) -> None:
        trimmed = trim_span(source, start, end)
        if trimmed is None:
            return
        text, text_start, text_end = trimmed
        rows.append({
            "Text": text,
            "Start Location": text_start,
            "End Location": text_end,
            "Is Quote": "True" if is_quote else "False",
            "Speaker": speaker,
            "chapter": chapter,
            "chapter_title": f"Chapter {chapter}",
            "language": language,
            "assigned_gender": gender,
            "audio_id": "",
        })
        if is_quote:
            quote_counts[speaker] += 1

    def append_narration_with_chapter_markers(start: int, end: int) -> None:
        nonlocal chapter
        position = start
        while True:
            marker_position = source.find(MARKER, position, end)
            if marker_position < 0:
                append_segment(position, end, "Narrator", "Unknown", False)
                break
            append_segment(position, marker_position, "Narrator", "Unknown", False)
            chapter += 1
            position = marker_position + len(MARKER)

    cursor = 0
    for quote in quotes:
        append_narration_with_chapter_markers(cursor, quote.byte_onset)
        if source.find(MARKER, quote.byte_onset, quote.byte_offset) >= 0:
            raise ExportError(
                f"Quote {quote.quote_number} crosses a NEWCHAPTERABC marker; "
                "cannot assign it safely to one chapter"
            )
        if quote.char_id is None:
            unknown_quote_speakers += 1
            speaker = f"UNKNOWN_QUOTE_{unknown_quote_speakers:06d}"
            gender = "Unknown"
        else:
            speaker = speaker_names.get(quote.char_id, f"UNKNOWN_{quote.char_id}")
            gender = speaker_genders.get(quote.char_id, "Unknown")
        append_segment(quote.byte_onset, quote.byte_offset, speaker, gender, True)
        cursor = quote.byte_offset

    append_narration_with_chapter_markers(cursor, len(source))

    for index, row in enumerate(rows):
        row["audio_id"] = f"audio_{index}_{row['chapter']}"
    return rows, quote_counts


def write_csv_atomic(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-text", type=Path, required=True,
                        help="Original Chapter_Book.txt used as ModernBookNLP input")
    parser.add_argument("--modernbooknlp-dir", type=Path, required=True,
                        help="Directory containing <book-id>.tokens/.entities/.quotes/.book")
    parser.add_argument("--book-id", default="Book", help="ModernBookNLP output file prefix")
    parser.add_argument("--output", type=Path, default=Path("Working_files/Book/book.csv"))
    parser.add_argument("--language", default="en", help="Language column to write for every row")
    parser.add_argument("--gender-override", action="append", default=[], metavar="SPEAKER=GENDER",
                        help="Override inferred gender for a speaker; repeatable")
    parser.add_argument("--speaker-report", type=Path,
                        help="Optional speaker summary CSV; defaults to <output-stem>.speakers.csv")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    source_path = args.input_text.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    result_dir = args.modernbooknlp_dir.expanduser().resolve()
    prefix = args.book_id
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", prefix):
        raise ExportError("--book-id may contain only letters, digits, underscore, period and hyphen")
    if not source_path.is_file():
        raise FileNotFoundError(f"Input text does not exist: {source_path}")
    if not args.language.strip():
        raise ExportError("--language cannot be empty")

    source = source_path.read_bytes()
    if not source:
        raise ExportError(f"Input text is empty: {source_path}")
    try:
        source.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ExportError(f"Input text is not valid UTF-8: {source_path}") from exc

    tokens_path = result_dir / f"{prefix}.tokens"
    entities_path = result_dir / f"{prefix}.entities"
    quotes_path = result_dir / f"{prefix}.quotes"
    book_path = result_dir / f"{prefix}.book"

    tokens = load_tokens(tokens_path, len(source))
    proper_fallbacks, pronoun_fallbacks = load_entity_fallbacks(entities_path)
    character_data = load_book_character_data(book_path)
    quotes = load_quotes(quotes_path, tokens, len(source))

    speaker_names: dict[str, str] = {}
    speaker_genders_by_id: dict[str, str] = {}
    speaker_rows: dict[str, dict[str, Any]] = {}
    # Only create speaker labels for clusters that actually appear as quote speakers.
    # The .entities/.book artifacts also describe people who never speak.
    all_ids = {quote.char_id for quote in quotes if quote.char_id is not None}
    for char_id in all_ids:
        data = character_data.get(char_id, {})
        name = str(data.get("name", "") or "").strip()
        if not name and proper_fallbacks.get(char_id):
            name = proper_fallbacks[char_id].most_common(1)[0][0]
        if name:
            speaker = f"{char_id}:{name}"
        else:
            speaker = f"UNKNOWN_{char_id}"
        gender = str(data.get("gender", "Unknown"))
        gender_source = str(data.get("gender_source", "unknown"))
        if gender == "Unknown":
            pronoun_gender = infer_binary_pronoun_gender(pronoun_fallbacks.get(char_id, Counter()))
            if pronoun_gender != "Unknown":
                gender = pronoun_gender
                gender_source = "entity pronoun counts"
        speaker_names[char_id] = speaker
        speaker_genders_by_id[char_id] = gender
        speaker_rows[speaker] = {
            "Speaker": speaker,
            "assigned_gender": gender,
            "character_id": char_id,
            "display_name": name,
            "gender_source": gender_source,
            "quote_count": 0,
        }

    overrides = parse_gender_overrides(args.gender_override)
    rows, quote_counts = build_rows(
        source,
        quotes,
        speaker_names,
        speaker_genders_by_id,
        args.language.strip(),
    )
    if not rows:
        raise ExportError("The ModernBookNLP outputs produced no text rows")

    actual_speakers = {row["Speaker"] for row in rows}
    unused_overrides = sorted(set(overrides) - actual_speakers)
    if unused_overrides:
        raise ExportError("Gender overrides refer to speakers not present in this book: " + ", ".join(unused_overrides))

    for row in rows:
        speaker = row["Speaker"]
        if speaker in overrides:
            row["assigned_gender"] = overrides[speaker]
        if speaker not in speaker_rows:
            speaker_rows[speaker] = {
                "Speaker": speaker,
                "assigned_gender": row["assigned_gender"],
                "character_id": "",
                "display_name": "",
                "gender_source": "unresolved quote attribution" if speaker.startswith("UNKNOWN_QUOTE_") else "unresolved character name",
                "quote_count": 0,
            }
        speaker_rows[speaker]["assigned_gender"] = row["assigned_gender"]

    for speaker, count in quote_counts.items():
        if speaker in speaker_rows:
            speaker_rows[speaker]["quote_count"] = count

    report_path = (
        args.speaker_report.expanduser().resolve()
        if args.speaker_report
        else output_path.with_name(output_path.stem + ".speakers.csv")
    )
    write_csv_atomic(output_path, rows, BOOK_COLUMNS)
    report_fields = ["Speaker", "assigned_gender", "character_id", "display_name", "gender_source", "quote_count"]
    report_rows = sorted(speaker_rows.values(), key=lambda row: row["Speaker"].casefold())
    write_csv_atomic(report_path, report_rows, report_fields)

    quote_rows = sum(1 for row in rows if row["Is Quote"] == "True")
    narrator_rows = sum(1 for row in rows if row["Speaker"] == "Narrator")
    unknown_speakers = sum(1 for speaker in speaker_rows if speaker.startswith("UNKNOWN_"))
    chapters = max(int(row["chapter"]) for row in rows)
    print(f"Created {output_path}")
    print(f"Rows: {len(rows):,} ({quote_rows:,} quotations; {narrator_rows:,} narrator passages)")
    print(f"Chapter-marker groups: {chapters:,}; speaker labels: {len(speaker_rows):,}; unknown labels: {unknown_speakers:,}")
    print(f"Speaker report: {report_path}")
    print("Text was sliced from the original Chapter_Book.txt using ModernBookNLP token byte offsets.")
    print("Unknown quote attributions are kept separate as UNKNOWN_QUOTE_000001, etc.; they are not merged into Narrator.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ExportError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
