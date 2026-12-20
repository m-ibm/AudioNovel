#!/usr/bin/env python3
"""Run the official ModernBookNLP quotation-attribution pipeline on a book.

The NEWCHAPTERABC marker used by VoxNovel is replaced with equal-length spaces
before tokenization so it is not treated as book text. Phase 2 also writes a
.chapters.tsv sidecar mapping each original marker to the first token in the
following chapter, so downstream stages retain chapter boundaries.
"""
from __future__ import annotations
import argparse
import csv
import json
import re
from pathlib import Path
import tempfile

MARKER = "NEWCHAPTERABC"


def read_token_positions(tokens_path: Path) -> list[tuple[int, int]]:
    """Read token IDs and source-character offsets from ModernBookNLP TSV.

    The current spaCy adapter writes tok.idx (a Python string index) in the
    legacy byte_onset column. QUOTE_NONE is required because token strings can
    contain literal double quotes.
    """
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
                    f"found {len(row)} columns"
                )
            try:
                positions.append((int(row[token_index]), int(row[onset_index])))
            except (TypeError, ValueError) as exc:
                raise RuntimeError(
                    f"Invalid token ID/source position on row {line_number} in {tokens_path}: {row!r}"
                ) from exc
    if not positions:
        raise RuntimeError(f"No tokens found in ModernBookNLP output: {tokens_path}")
    if positions != sorted(positions, key=lambda item: item[0]):
        raise RuntimeError(f"Token IDs are not in document order in {tokens_path}")
    if positions != sorted(positions, key=lambda item: item[1]):
        raise RuntimeError(f"Token source positions are not in document order in {tokens_path}")
    return positions


def build_chapter_rows(
    source_text: str,
    token_positions: list[tuple[int, int]],
) -> list[dict[str, object]]:
    """Map original chapter markers to the first token after each marker."""
    if not token_positions:
        raise RuntimeError("Cannot create a chapter map without ModernBookNLP tokens")
    chapter_rows: list[dict[str, object]] = [{
        "chapter": 1,
        "start_token_id": token_positions[0][0],
        "chapter_title": "Chapter 1",
    }]
    previous_start = token_positions[0][0]
    marker_positions = [
        match.start() for match in re.finditer(re.escape(MARKER), source_text)
    ]
    for chapter_number, marker_start in enumerate(marker_positions, start=2):
        marker_end = marker_start + len(MARKER)
        next_token_id = next(
            (token_id for token_id, token_start in token_positions if token_start >= marker_end),
            token_positions[-1][0] + 1,
        )
        if next_token_id < previous_start:
            raise RuntimeError(
                f"Chapter marker {chapter_number - 1} maps before the previous boundary"
            )
        chapter_rows.append({
            "chapter": chapter_number,
            "start_token_id": next_token_id,
            "chapter_title": f"Chapter {chapter_number}",
        })
        previous_start = next_token_id
    return chapter_rows


def write_chapter_map(source_text: str, tokens_path: Path, output_path: Path) -> int:
    """Write <book-id>.chapters.tsv as a standalone Phase 2 output artifact."""
    token_positions = read_token_positions(tokens_path)
    rows = build_chapter_rows(source_text, token_positions)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(output_path.name + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["chapter", "start_token_id", "chapter_title"],
                delimiter="\t",
                lineterminator="\n",
            )
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(output_path)
    finally:
        temporary.unlink(missing_ok=True)
    return len(rows)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--book-id", default="Book")
    p.add_argument("--pipeline", default="entity,quote,supersense,event,coref")
    p.add_argument("--model", choices=["big", "small"], default="big")
    p.add_argument("--model-path", type=Path, default=Path.home() / "booknlp_models")
    p.add_argument("--model-params-json", default="{}", help="Additional ModernBookNLP constructor parameters as JSON")
    a = p.parse_args()
    source = a.input.resolve()
    if not source.is_file(): raise FileNotFoundError(source)
    raw_bytes = source.read_bytes()
    raw = raw_bytes.decode("utf-8")
    if not raw.strip(): raise ValueError(f"Input book is empty: {source}")
    marker_count = raw.count(MARKER)
    # Replace chapter marker with equal-length ASCII spaces. This keeps source
    # character positions stable while ensuring the artificial marker is not
    # analyzed as a token/entity. The original chapter positions are mapped
    # separately after ModernBookNLP writes its token file.
    cleaned = raw.replace(MARKER, " " * len(MARKER)).encode("utf-8")
    a.output = a.output.resolve()
    a.output.mkdir(parents=True, exist_ok=True)
    (Path.cwd() / "examples").mkdir(parents=True, exist_ok=True)
    try:
        params = json.loads(a.model_params_json)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid --model-params-json: {exc}") from exc
    if not isinstance(params, dict): raise ValueError("--model-params-json must encode an object")
    params.update({"pipeline": a.pipeline, "model": a.model, "model_path": str(a.model_path), "modern_qa": True, "direct_qa": False})
    # Do not ask ModernBookNLP to run its older direct quotation attribution.
    from booknlp.english.english_booknlp import EnglishBookNLP
    with tempfile.NamedTemporaryFile("wb", suffix=".txt", prefix="modernbooknlp_", delete=False) as f:
        temp_input = Path(f.name)
        f.write(cleaned)
    try:
        print(f"ModernBookNLP input: {source}", flush=True)
        print(f"Output: {a.output}; book id: {a.book_id}", flush=True)
        print(f"Model parameters: {json.dumps(params, ensure_ascii=False)}", flush=True)
        processor = EnglishBookNLP(params)
        processor.process(str(temp_input), str(a.output), a.book_id)
        expected = [a.output / f"{a.book_id}.{suffix}" for suffix in ("tokens", "entities", "quotes", "book")]
        missing = [str(x) for x in expected if not x.is_file()]
        if missing: raise RuntimeError("ModernBookNLP did not produce expected outputs: " + ", ".join(missing))
        chapter_path = a.output / f"{a.book_id}.chapters.tsv"
        chapter_count = write_chapter_map(raw, a.output / f"{a.book_id}.tokens", chapter_path)
        if chapter_count != marker_count + 1:
            raise RuntimeError(
                f"Chapter map contains {chapter_count} chapters, but the input contains "
                f"{marker_count} {MARKER} markers"
            )
        print(
            "ModernBookNLP completed; generated .tokens, .entities, .quotes, .book "
            f"and .chapters.tsv ({chapter_count} chapters).",
            flush=True,
        )
    finally:
        temp_input.unlink(missing_ok=True)
    return 0

if __name__ == "__main__": raise SystemExit(main())
