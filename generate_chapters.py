#!/usr/bin/env python3
"""Generate a ModernBookNLP .chapters.tsv from Chapter_Book.txt and .tokens.

This metadata-only command does not run ModernBookNLP. It maps each
NEWCHAPTERABC marker in the original text to the first token after that marker.
"""
from __future__ import annotations

import argparse
import bisect
import csv
import re
from pathlib import Path

MARKER = "NEWCHAPTERABC"
CHAPTER_COLUMNS = ["chapter", "start_token_id", "chapter_title"]


def read_token_positions(tokens_path: Path) -> list[tuple[int, int]]:
    """Read (document token ID, source-character onset) pairs from .tokens."""
    with tokens_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t", quoting=csv.QUOTE_NONE)
        try:
            header = next(reader)
        except StopIteration as exc:
            raise RuntimeError(f"ModernBookNLP token file is empty: {tokens_path}") from exc
        required = {"token_ID_within_document", "byte_onset"}
        missing = required - set(header)
        if missing:
            raise RuntimeError(
                f"{tokens_path.name} is missing token columns: {', '.join(sorted(missing))}"
            )
        token_index = header.index("token_ID_within_document")
        onset_index = header.index("byte_onset")
        positions: list[tuple[int, int]] = []
        for line_number, row in enumerate(reader, start=2):
            if not row:
                continue
            if len(row) <= max(token_index, onset_index):
                raise RuntimeError(
                    f"Malformed token row {line_number} in {tokens_path}: "
                    f"found {len(row)} columns, expected at least {max(token_index, onset_index) + 1}"
                )
            try:
                positions.append((int(row[token_index]), int(row[onset_index])))
            except (TypeError, ValueError) as exc:
                raise RuntimeError(
                    f"Invalid token ID/source position on row {line_number} in {tokens_path}: {row!r}"
                ) from exc

    if not positions:
        raise RuntimeError(f"No tokens found in ModernBookNLP output: {tokens_path}")
    token_ids = [token_id for token_id, _ in positions]
    source_starts = [source_start for _, source_start in positions]
    if any(right <= left for left, right in zip(token_ids, token_ids[1:])):
        raise RuntimeError(f"Token IDs are not strictly increasing in {tokens_path}")
    if any(right < left for left, right in zip(source_starts, source_starts[1:])):
        raise RuntimeError(f"Token source positions are not in document order in {tokens_path}")
    return positions


def marker_spans(source_text: str) -> list[tuple[int, int]]:
    """Return source-character [start, end) ranges for all chapter markers."""
    return [
        (match.start(), match.end())
        for match in re.finditer(re.escape(MARKER), source_text)
    ]


def build_chapter_rows(
    source_text: str,
    token_positions: list[tuple[int, int]],
) -> list[dict[str, object]]:
    """Map every marker to the first token after it; markerless text is one chapter."""
    if not token_positions:
        raise RuntimeError("Cannot create a chapter map without ModernBookNLP tokens")
    source_starts = [source_start for _, source_start in token_positions]
    chapter_rows: list[dict[str, object]] = [{
        "chapter": 1,
        "start_token_id": token_positions[0][0],
        "chapter_title": "Chapter 1",
    }]
    previous_start = token_positions[0][0]
    for chapter_number, (_, marker_end) in enumerate(marker_spans(source_text), start=2):
        token_index = bisect.bisect_left(source_starts, marker_end)
        next_token_id = (
            token_positions[token_index][0]
            if token_index < len(token_positions)
            else token_positions[-1][0] + 1
        )
        if next_token_id < previous_start:
            raise RuntimeError(
                f"Chapter marker {chapter_number - 1} maps before the previous chapter boundary"
            )
        chapter_rows.append({
            "chapter": chapter_number,
            "start_token_id": next_token_id,
            "chapter_title": f"Chapter {chapter_number}",
        })
        previous_start = next_token_id
    return chapter_rows


def marker_token_ids(
    source_text: str,
    token_positions: list[tuple[int, int]],
) -> set[int]:
    """Identify tokens inside marker text, for cleaning pre-masking .tokens runs."""
    spans = marker_spans(source_text)
    if not spans:
        return set()
    excluded: set[int] = set()
    span_index = 0
    for token_id, source_start in token_positions:
        while span_index < len(spans) and source_start >= spans[span_index][1]:
            span_index += 1
        if span_index >= len(spans):
            break
        marker_start, marker_end = spans[span_index]
        if marker_start <= source_start < marker_end:
            excluded.add(token_id)
    return excluded


def write_chapter_map_from_positions(
    source_text: str,
    token_positions: list[tuple[int, int]],
    output_path: Path,
) -> int:
    """Write the chapter TSV from already-parsed token positions."""
    rows = build_chapter_rows(source_text, token_positions)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(output_path.name + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=CHAPTER_COLUMNS,
                delimiter="\t",
                lineterminator="\n",
            )
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(output_path)
    finally:
        temporary.unlink(missing_ok=True)
    return len(rows)


def write_chapter_map(source_text: str, tokens_path: Path, output_path: Path) -> int:
    """Write <book-id>.chapters.tsv without running ModernBookNLP."""
    return write_chapter_map_from_positions(
        source_text, read_token_positions(tokens_path), output_path
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-text", required=True, type=Path,
                        help="Original Chapter_Book.txt containing NEWCHAPTERABC markers")
    parser.add_argument("--tokens-file", required=True, type=Path,
                        help="Matching existing ModernBookNLP .tokens file")
    parser.add_argument("--output", type=Path,
                        help="Output .chapters.tsv (default: beside the .tokens file)")
    args = parser.parse_args()

    source_path = args.input_text.expanduser().resolve()
    tokens_path = args.tokens_file.expanduser().resolve()
    output_path = (
        args.output.expanduser().resolve()
        if args.output
        else tokens_path.with_suffix(".chapters.tsv")
    )
    if not source_path.is_file():
        raise FileNotFoundError(f"Chapter text file not found: {source_path}")
    if not tokens_path.is_file():
        raise FileNotFoundError(f"ModernBookNLP token file not found: {tokens_path}")
    source_text = source_path.read_text(encoding="utf-8")
    if not source_text.strip():
        raise ValueError(f"Chapter text file is empty: {source_path}")
    positions = read_token_positions(tokens_path)
    count = write_chapter_map_from_positions(source_text, positions, output_path)
    print(f"Wrote {output_path} ({count} chapters from {len(marker_spans(source_text))} markers).")
    print("No ModernBookNLP inference was run; existing .tokens data was reused.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
