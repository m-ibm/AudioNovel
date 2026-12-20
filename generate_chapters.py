#!/usr/bin/env python3
"""Generate a ModernBookNLP .chapters.tsv from Chapter_Book.txt and .tokens.

This metadata-only command does not run ModernBookNLP. It maps each content
chapter to its first retained token. A short, title-like preamble before the
first marker is excluded by default; use --include-preamble to retain it.
Pass --epub to read chapter labels from the EPUB navigation structure; an exact
matching heading line is omitted from audio.
"""
from __future__ import annotations

import argparse
import bisect
import csv
import posixpath
import re
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import unquote

MARKER = "NEWCHAPTERABC"
CHAPTER_COLUMNS = ["chapter", "start_token_id", "chapter_title", "heading_text"]
PARAGRAPH_BREAK_RE = re.compile(
    r"\r?\n[ \t\u00a0]*\r?\n(?:[ \t\u00a0]*\r?\n)*"
)
METADATA_CUE_RE = re.compile(
    r"\b(?:isbn|copyright|all rights reserved|published by|publisher|"
    r"first edition|second edition|printed in|library of congress)\b",
    re.IGNORECASE,
)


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


def is_front_matter_preamble(source_text: str, include_preamble: bool = False) -> bool:
    """Conservatively recognize a short title/metadata block before marker 1.

    Detection is intentionally content-generic. It requires a short pre-marker
    block with no sentence-ending punctuation and either an explicit publication
    metadata cue or title-page-like capitalization. A short prose opening is
    not excluded merely because it precedes the first marker.
    """
    if include_preamble:
        return False
    spans = marker_spans(source_text)
    if not spans:
        return False
    preamble = source_text[:spans[0][0]].strip()
    if not preamble:
        return False
    if len(preamble) > 300:
        return False

    words = re.findall(r"[^\W_]+(?:['’][^\W_]+)?", preamble, flags=re.UNICODE)
    if not 5 <= len(words) <= 40:
        return False
    if re.search(r"[.!?…][\"'”’)]*(?:\s|$)", preamble):
        return False
    if METADATA_CUE_RE.search(preamble):
        return True

    letters = [char for char in preamble if char.isalpha()]
    if not letters:
        return False
    uppercase_ratio = sum(char.isupper() for char in letters) / len(letters)
    return uppercase_ratio >= 0.28



def _xml_local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1].casefold()


def _element_text(element: ET.Element) -> str:
    return " ".join("".join(element.itertext()).split())


def _toc_tree_from_list(parent: ET.Element) -> list[tuple[str, list]]:
    """Return a nested label tree from EPUB 3 navigation list items."""
    results: list[tuple[str, list]] = []
    for item in list(parent):
        if _xml_local_name(item.tag) != "li":
            continue
        nested_lists = [
            child for child in list(item)
            if _xml_local_name(child.tag) in {"ol", "ul"}
        ]
        labels = [
            child for child in list(item)
            if _xml_local_name(child.tag) in {"a", "span"}
        ]
        label = _element_text(labels[0]) if labels else ""
        children = [
            node
            for nested in nested_lists
            for node in _toc_tree_from_list(nested)
        ]
        results.append((label, children))
    return results


def _toc_tree_from_ncx(parent: ET.Element) -> list[tuple[str, list]]:
    """Return a nested label tree from legacy NCX navPoint elements."""
    results: list[tuple[str, list]] = []
    for point in list(parent):
        if _xml_local_name(point.tag) != "navpoint":
            continue
        label = next(
            (child for child in point.iter() if _xml_local_name(child.tag) == "text"),
            None,
        )
        title = _element_text(label) if label is not None else ""
        children = _toc_tree_from_ncx(point)
        results.append((title, children))
    return results


def _toc_titles_at_matching_level(
    tree: list[tuple[str, list]],
    chapter_count: int,
) -> list[str]:
    """Choose the navigation depth whose entries map one-to-one to chapters."""
    level = tree
    while level:
        if len(level) == chapter_count and all(label for label, _ in level):
            return [label for label, _ in level]
        level = [
            child
            for _label, children in level
            for child in children
        ]
    return []

def read_epub_chapter_metadata(
    epub_path: Path | None,
    chapter_count: int,
) -> dict[int, dict[str, str]]:
    """Read chapter labels/headings directly from the EPUB navigation structure.

    No prose is inspected to infer headings. If the EPUB has no unambiguous
    chapter-level TOC mapping, return an empty mapping and preserve source text.
    """
    if epub_path is None:
        return {}
    if not epub_path.is_file():
        raise FileNotFoundError(f"EPUB not found: {epub_path}")

    try:
        with zipfile.ZipFile(epub_path) as archive:
            container = ET.fromstring(archive.read("META-INF/container.xml"))
            rootfile = next(
                node for node in container.iter()
                if _xml_local_name(node.tag) == "rootfile"
                and node.attrib.get("full-path")
            )
            opf_path = rootfile.attrib["full-path"]
            opf = ET.fromstring(archive.read(opf_path))

            manifest: dict[str, dict[str, str]] = {}
            spine_toc_id = ""
            for element in opf.iter():
                local = _xml_local_name(element.tag)
                if local == "item":
                    item_id = element.attrib.get("id", "")
                    if item_id:
                        manifest[item_id] = {
                            "href": element.attrib.get("href", ""),
                            "media_type": element.attrib.get("media-type", ""),
                            "properties": element.attrib.get("properties", ""),
                        }
                elif local == "spine":
                    spine_toc_id = element.attrib.get("toc", "")

            base_dir = posixpath.dirname(opf_path)

            def read_manifest_item(item: dict[str, str]) -> ET.Element:
                href = unquote(item["href"].split("#", 1)[0])
                archive_path = posixpath.normpath(posixpath.join(base_dir, href))
                return ET.fromstring(archive.read(archive_path))

            titles: list[str] = []
            nav_items = [
                item for item in manifest.values()
                if "nav" in item.get("properties", "").split()
            ]
            if nav_items:
                nav_root = read_manifest_item(nav_items[0])
                nav_elements = [
                    element for element in nav_root.iter()
                    if _xml_local_name(element.tag) == "nav"
                ]
                toc_nav = next(
                    (
                        element for element in nav_elements
                        if any(
                            key.rsplit("}", 1)[-1].casefold() == "type"
                            and "toc" in value.split()
                            for key, value in element.attrib.items()
                        )
                    ),
                    nav_elements[0] if nav_elements else None,
                )
                if toc_nav is not None:
                    toc_list = next(
                        (
                            element for element in toc_nav.iter()
                            if _xml_local_name(element.tag) in {"ol", "ul"}
                        ),
                        None,
                    )
                    if toc_list is not None:
                        titles = _toc_titles_at_matching_level(
                            _toc_tree_from_list(toc_list), chapter_count
                        )

            if not titles and spine_toc_id in manifest:
                ncx_root = read_manifest_item(manifest[spine_toc_id])
                nav_map = next(
                    (element for element in ncx_root.iter()
                     if _xml_local_name(element.tag) == "navmap"),
                    None,
                )
                if nav_map is not None:
                    titles = _toc_titles_at_matching_level(
                        _toc_tree_from_ncx(nav_map), chapter_count
                    )

    except (OSError, KeyError, StopIteration, zipfile.BadZipFile, ET.ParseError) as exc:
        raise RuntimeError(f"Could not read EPUB navigation metadata from {epub_path}: {exc}") from exc

    if len(titles) != chapter_count:
        print(
            f"EPUB TOC contains {len(titles)} chapter-level entries, while Chapter_Book.txt "
            f"contains {chapter_count} chapter groups. Chapter titles/headings will "
            "not be inferred from text.",
        )
        return {}

    metadata: dict[int, dict[str, str]] = {}
    for chapter, title in enumerate(titles, start=1):
        normalized_title = " ".join(title.split()).strip()
        if re.fullmatch(r"(?:chapter\s*)?\d+", normalized_title, flags=re.IGNORECASE):
            chapter_title = f"Chapter {chapter}"
            # Keep the original EPUB label as heading evidence even when the
            # display title needs the "Chapter N" fallback.
            heading_text = normalized_title
        else:
            chapter_title = normalized_title or f"Chapter {chapter}"
            heading_text = normalized_title
        metadata[chapter] = {
            "chapter_title": chapter_title,
            "heading_text": heading_text,
        }
    return metadata

def chapter_metadata_for_layout(
    source_text: str,
    include_preamble: bool,
    metadata: dict[int, dict[str, str]] | None,
) -> dict[int, dict[str, str]]:
    """Shift EPUB chapter labels when an excluded preamble is explicitly retained."""
    result = metadata or {}
    marker_count = len(marker_spans(source_text))
    if (
        include_preamble
        and marker_count > 0
        and set(result) == set(range(1, marker_count + 1))
    ):
        return {chapter + 1: value for chapter, value in result.items()}
    return result

def expected_chapter_count(source_text: str, include_preamble: bool = False) -> int:
    """Return the chapter count implied by markers and the preamble policy."""
    marker_count = len(marker_spans(source_text))
    if is_front_matter_preamble(source_text, include_preamble):
        return marker_count
    return marker_count + 1


def chapter_for_position(
    source_text: str,
    source_position: int,
    include_preamble: bool = False,
) -> int | None:
    """Return the 1-based content chapter at a source position.

    Returns None for excluded front matter. Markers delimit the text groups:
    when a preamble is excluded, the group after the first marker is chapter 1.
    """
    spans = marker_spans(source_text)
    exclude_preamble = is_front_matter_preamble(source_text, include_preamble)
    if exclude_preamble and source_position < spans[0][1]:
        return None
    marker_ends = [end for _, end in spans]
    completed_markers = bisect.bisect_right(marker_ends, source_position)
    if exclude_preamble:
        return max(1, completed_markers)
    return max(1, completed_markers + 1)


def paragraph_ranges(source_text: str, start: int, end: int) -> list[tuple[int, int]]:
    """Split a source interval at the NBSP/blank-line paragraph separators."""
    if start >= end:
        return []
    result: list[tuple[int, int]] = []
    cursor = start
    for match in PARAGRAPH_BREAK_RE.finditer(source_text, start, end):
        if match.start() > cursor:
            result.append((cursor, match.start()))
        cursor = match.end()
    if cursor < end:
        result.append((cursor, end))
    return result


def _token_at_or_after(
    source_position: int,
    source_starts: list[int],
    token_positions: list[tuple[int, int]],
) -> int:
    index = bisect.bisect_left(source_starts, source_position)
    if index < len(token_positions):
        return token_positions[index][0]
    return token_positions[-1][0] + 1


def build_chapter_rows(
    source_text: str,
    token_positions: list[tuple[int, int]],
    include_preamble: bool = False,
    chapter_metadata: dict[int, dict[str, str]] | None = None,
) -> list[dict[str, object]]:
    """Map each content chapter to its first retained source token."""
    if not token_positions:
        raise RuntimeError("Cannot create a chapter map without ModernBookNLP tokens")
    metadata = chapter_metadata_for_layout(
        source_text, include_preamble, chapter_metadata
    )
    source_starts = [source_start for _, source_start in token_positions]
    intervals = chapter_source_intervals(
        source_text, include_preamble, metadata
    )
    rows: list[dict[str, object]] = []
    for chapter, source_start, _source_end in intervals:
        next_token_id = _token_at_or_after(
            source_start, source_starts, token_positions
        )
        entry = metadata.get(chapter, {})
        rows.append({
            "chapter": chapter,
            "start_token_id": next_token_id,
            "chapter_title": entry.get("chapter_title") or f"Chapter {chapter}",
            "heading_text": entry.get("heading_text", ""),
        })

    expected = expected_chapter_count(source_text, include_preamble)
    if len(rows) != expected:
        raise RuntimeError(
            f"Internal chapter-map count mismatch: produced {len(rows)}, expected {expected}"
        )
    return rows


def chapter_source_intervals(
    source_text: str,
    include_preamble: bool = False,
    chapter_metadata: dict[int, dict[str, str]] | None = None,
) -> list[tuple[int, int, int]]:
    """Return (chapter, source_start, source_end) ranges excluding markers.

    A leading heading is excluded only when the source EPUB sidecar explicitly
    supplies its heading text and that exact text occupies the first content
    line of the chapter. This function does not classify headings from prose.
    """
    spans = marker_spans(source_text)
    metadata = chapter_metadata_for_layout(
        source_text, include_preamble, chapter_metadata
    )
    exclude_preamble = is_front_matter_preamble(source_text, include_preamble)
    if exclude_preamble and spans:
        starts = [spans[0][1]] + [end for _, end in spans[1:]]
        ends = [start for start, _ in spans[1:]] + [len(source_text)]
    else:
        starts = [0] + [end for _, end in spans]
        ends = [start for start, _ in spans] + [len(source_text)]

    intervals: list[tuple[int, int, int]] = []
    for chapter, (start, end) in enumerate(zip(starts, ends), start=1):
        while start < end and source_text[start].isspace():
            start += 1

        heading_text = metadata.get(chapter, {}).get("heading_text", "").strip()
        if heading_text:
            line_end = source_text.find("\n", start, end)
            if line_end < 0:
                line_end = end
            first_line = source_text[start:line_end].strip(" \t\u00a0\r")
            if first_line.casefold() == heading_text.casefold():
                start = line_end
                while start < end and source_text[start].isspace():
                    start += 1

        while end > start and source_text[end - 1].isspace():
            end -= 1
        intervals.append((chapter, start, end))
    return intervals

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
    include_preamble: bool = False,
    chapter_metadata: dict[int, dict[str, str]] | None = None,
) -> int:
    """Write the chapter TSV from already-parsed token positions."""
    rows = build_chapter_rows(
        source_text, token_positions, include_preamble, chapter_metadata
    )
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


def write_chapter_map(
    source_text: str,
    tokens_path: Path,
    output_path: Path,
    include_preamble: bool = False,
    chapter_metadata: dict[int, dict[str, str]] | None = None,
) -> int:
    """Write <book-id>.chapters.tsv without running ModernBookNLP."""
    return write_chapter_map_from_positions(
        source_text,
        read_token_positions(tokens_path),
        output_path,
        include_preamble,
        chapter_metadata,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-text",
        required=True,
        type=Path,
        help="Original Chapter_Book.txt containing NEWCHAPTERABC markers",
    )
    parser.add_argument(
        "--tokens-file",
        required=True,
        type=Path,
        help="Matching existing ModernBookNLP .tokens file",
    )
    parser.add_argument("--output", type=Path, help="Output .chapters.tsv (default: beside the .tokens file)")
    parser.add_argument(
        "--epub", type=Path,
        help="Optional source EPUB; reads its TOC for chapter titles and heading metadata",
    )
    parser.add_argument(
        "--include-preamble",
        action="store_true",
        help="Keep a title-like text block before the first chapter marker as chapter 1",
    )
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
    epub_path = args.epub.expanduser().resolve() if args.epub else None
    # EPUB TOC chapter entries correspond to content chapters after the
    # default front-matter exclusion. If --include-preamble is requested,
    # the builder shifts those labels to chapters 2..N+1.
    epub_chapter_count = expected_chapter_count(source_text, include_preamble=False)
    chapter_metadata = read_epub_chapter_metadata(epub_path, epub_chapter_count)
    count = write_chapter_map_from_positions(
        source_text, positions, output_path, args.include_preamble, chapter_metadata
    )
    print(
        f"Wrote {output_path} ({count} chapters from "
        f"{len(marker_spans(source_text))} markers)."
    )
    print("No ModernBookNLP inference was run; existing .tokens data was reused.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
