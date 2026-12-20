#!/usr/bin/env python3
"""Phase 1: reproduce VoxNovel's legacy EPUB -> Chapter_Book.txt preparation.

This script intentionally does NOT import or run BookNLP / ModernBookNLP.
It reproduces the text preparation sequence used by create_chapter_labeled_book()
plus the preceding Calibre EPUB -> TXT conversion and number normalization.
It also restores the legacy NBSP-only paragraph separator and removes the
Calibre-generated title/author banner only when it matches the source EPUB's
own title and creator metadata.

Default output (from the repository root):
    Working_files/Book/Chapter_Book.txt

For an exact comparison with a previously generated file, pass:
    --verify-against Working_files/Book/Chapter_Book.txt

The optional --typo-correction-command is an integration hook. It must be a
command containing {input} and {output} placeholders. The command reads the
uncorrected Chapter_Book text from {input} and writes its corrected result to
{output}. The correction command is run only when explicitly supplied.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import unicodedata
from pathlib import Path

MARKER = "NEWCHAPTERABC"
NUMBER_PATTERN = re.compile(r"\b\d{1,3}(,\d{3})+\b")
CHAPTER_FILE_PATTERN = re.compile(r"chapter_(\d+)\.txt")
CHAPTER_METADATA_COLUMNS = ["chapter", "chapter_title", "heading_text"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert an EPUB to Chapter_Book.txt using the existing VoxNovel "
            "Calibre -> TXT -> EPUB -> HTML-text extraction process, with "
            "legacy paragraph spacers restored. BookNLP/ModernBookNLP is "
            "deliberately a separate phase."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("epub", type=Path, help="Source EPUB")
    parser.add_argument(
        "--output", type=Path,
        default=Path("Working_files/Book/Chapter_Book.txt"),
        help="Destination text file; defaults to the Phase 2 input path",
    )
    parser.add_argument(
        "--ebook-convert", default="ebook-convert",
        help="Calibre ebook-convert executable or full path",
    )
    parser.add_argument(
        "--verify-against", type=Path,
        help="Compare the uncorrected extraction byte-for-byte with this existing file. "
             "On mismatch, the destination is left untouched.",
    )
    parser.add_argument(
        "--typo-correction-command",
        help=(
            "Optional command to correct typos after extraction. The command must "
            "contain both {input} and {output}; it must read the source file and "
            "write a corrected UTF-8 text file. Example: 'python my_corrector.py "
            "--input {input} --output {output}'."
        ),
    )
    parser.add_argument(
        "--keep-intermediates", action="store_true",
        help="Keep the temporary Calibre TXT/EPUB and extracted chapter files",
    )
    return parser.parse_args()


def resolve_executable(value: str) -> str:
    candidate = Path(value).expanduser()
    if candidate.is_file():
        return str(candidate.resolve())
    found = shutil.which(value)
    if found:
        return found
    raise FileNotFoundError(
        f"Could not find Calibre's 'ebook-convert' executable ({value!r}). "
        "The byte-compatible legacy path requires Calibre; the epub2txt fallback "
        "used by the old no-Calibre path did not create Chapter_Book.txt."
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def first_byte_difference(left: bytes, right: bytes) -> int | None:
    limit = min(len(left), len(right))
    for index in range(limit):
        if left[index] != right[index]:
            return index
    return None if len(left) == len(right) else limit


def convert_with_calibre(executable: str, source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    command = [executable, str(source), str(destination)]
    print("Running:", shlex.join(command), flush=True)
    subprocess.run(command, check=True)
    if not destination.is_file():
        raise RuntimeError(f"Calibre completed without creating its output: {destination}")


def remove_commas_from_thousands(text_path: Path) -> None:
    """Reproduce process_large_numbers_in_txt() from the legacy scripts."""
    # The legacy function reads and writes in text mode. Use UTF-8 explicitly
    # (the original target was macOS, whose default text encoding is UTF-8).
    with text_path.open("r", encoding="utf-8", newline=None) as stream:
        content = stream.read()
    updated = NUMBER_PATTERN.sub(lambda match: match.group(0).replace(",", ""), content)
    with text_path.open("w", encoding="utf-8", newline=None) as stream:
        stream.write(updated)


def read_epub_title_author(epub_path: Path) -> tuple[str | None, str | None]:
    """Read source EPUB metadata used to identify Calibre's synthetic banner."""
    try:
        from ebooklib import epub
    except ImportError as exc:
        raise RuntimeError(
            "Missing Phase 1 Python dependency. Install with: "
            "python -m pip install EbookLib beautifulsoup4"
        ) from exc

    book = epub.read_epub(str(epub_path))

    def first_metadata_value(namespace: str, name: str) -> str | None:
        values = book.get_metadata(namespace, name)
        for value, _attrs in values:
            candidate = str(value).strip()
            if candidate:
                return candidate
        return None

    return first_metadata_value("DC", "title"), first_metadata_value("DC", "creator")



def space_em_dash_before_opening_quote(text: str) -> str:
    """Separate an em dash from an immediately following opening quotation mark.

    For example, And—“Look,” becomes And — “Look,”. This keeps the dash
    outside the following quotation when ModernBookNLP tokenizes the text.
    The rule is limited to em dashes immediately before opening quotes.
    """
    return re.sub(
        r'(?P<before>\S)[ \t]*—[ \t]*(?P<quote>["“‘])',
        r'\g<before> — \g<quote>',
        text,
    )


def flatten_epub_toc_leaf_titles(toc: object) -> list[str]:
    """Return EPUB TOC leaf titles in navigation order, without parsing prose."""
    titles: list[str] = []

    def visit(entries: object) -> None:
        if entries is None:
            return
        if isinstance(entries, (list, tuple)):
            # EbookLib represents nested TOC entries as (parent, children).
            if (
                isinstance(entries, tuple)
                and len(entries) == 2
                and not isinstance(entries[0], (str, bytes))
            ):
                parent, children = entries
                if children:
                    visit(children)
                else:
                    title = str(getattr(parent, "title", "") or "").strip()
                    if title:
                        titles.append(title)
                return
            for entry in entries:
                visit(entry)
            return

        title = str(getattr(entries, "title", "") or "").strip()
        children = getattr(entries, "children", None)
        if children:
            visit(children)
        elif title:
            titles.append(title)

    visit(toc)
    return titles


def normalize_epub_chapter_title(title: str, chapter_number: int) -> tuple[str, str]:
    """Preserve complete EPUB chapter labels; normalize number-only labels."""
    value = " ".join(title.split()).strip()
    if re.fullmatch(r"(?:chapter\s*)?\d+", value, flags=re.IGNORECASE):
        return f"Chapter {chapter_number}", ""
    return value or f"Chapter {chapter_number}", value


def read_epub_chapter_metadata(
    epub_path: Path,
    chapter_count: int,
) -> list[dict[str, object]]:
    """Read chapter labels from the source EPUB TOC when it maps unambiguously.

    TOC labels are used only when their leaf-entry count exactly matches the
    chapter groups emitted by the existing extractor. No chapter labels are
    inferred from the extracted text.
    """
    try:
        from ebooklib import epub
    except ImportError as exc:
        raise RuntimeError(
            "Missing Phase 1 Python dependency. Install with: "
            "python -m pip install EbookLib beautifulsoup4"
        ) from exc

    book = epub.read_epub(str(epub_path))
    toc_titles = flatten_epub_toc_leaf_titles(getattr(book, "toc", None))
    if len(toc_titles) != chapter_count:
        print(
            "Warning: EPUB TOC has "
            f"{len(toc_titles)} leaf entries but text extraction produced "
            f"{chapter_count} chapter groups. Keeping generic chapter titles; "
            "no chapter names will be guessed from text.",
            file=sys.stderr,
        )
        return [
            {
                "chapter": number,
                "chapter_title": f"Chapter {number}",
                "heading_text": "",
            }
            for number in range(1, chapter_count + 1)
        ]

    result = []
    for number, title in enumerate(toc_titles, start=1):
        chapter_title, heading_text = normalize_epub_chapter_title(title, number)
        result.append({
            "chapter": number,
            "chapter_title": chapter_title,
            "heading_text": heading_text,
        })
    return result


def write_chapter_metadata(path: Path, rows: list[dict[str, object]]) -> None:
    """Atomically write source-EPUB chapter labels beside Chapter_Book.txt."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=CHAPTER_METADATA_COLUMNS,
                delimiter="\t",
                lineterminator="\n",
            )
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)

def normalized_metadata_text(value: str) -> str:
    """Normalize typography/diacritics for conservative metadata comparison."""
    value = unicodedata.normalize("NFKD", value)
    value = "".join(char for char in value if not unicodedata.combining(char))
    value = value.replace("&", " and ").casefold()
    return " ".join(re.findall(r"[a-z0-9]+", value))


def remove_calibre_title_author_banner(
    text: str, title: str | None, author: str | None
) -> tuple[str, bool]:
    """Remove only a first-line title+author banner matching source EPUB metadata.

    Calibre's TXT -> EPUB conversion can prepend a line in the form
    '<book title> - <author>'. A title-only or approximate match is deliberately
    not removed: without both metadata fields there is not enough evidence that
    the line is a generated banner rather than genuine book content.
    """
    if not title or not author:
        return text, False

    author_candidates = [author]
    # Some EPUBs store creator names as "Family, Given" while Calibre renders
    # them as "Given Family". Accept that common metadata ordering as well.
    if "," in author:
        author_candidates.append(" ".join(part.strip() for part in reversed(author.split(","))))
    expected_signatures = {
        normalized_metadata_text(f"{title} {candidate}")
        for candidate in author_candidates
        if candidate.strip()
    }
    expected_signatures.discard("")
    if not expected_signatures:
        return text, False

    offset = 0
    for line in text.splitlines(keepends=True):
        content = line.strip()
        if content:
            if normalized_metadata_text(content) not in expected_signatures:
                return text, False
            # The matching line is the first non-empty content. Remove its
            # surrounding leading/trailing blank-line padding, which belongs
            # to the generated banner block rather than the book text.
            remainder = text[offset + len(line):].lstrip("\r\n")
            return remainder, True
        offset += len(line)

    return text, False


def restore_nbsp_paragraph_separators(text: str) -> str:
    """Insert a standalone NBSP line at each text-to-text newline boundary.

    The legacy Chapter_Book.txt convention uses '\n\u00a0\n' as a
    paragraph spacer. The current Calibre conversion may emit either one LF or
    a run of LFs at the same boundary. Insert the NBSP after the first LF and
    preserve any additional blank-line padding. This does not infer or merge
    paragraphs, so extra line boundaries emitted by Calibre remain present.
    """
    return re.sub(
        r"(?<=\S)\n+(?=\S)",
        lambda match: "\n\u00a0\n" + "\n" * (len(match.group(0)) - 1),
        text,
    )


def normalize_extracted_chapters(
    chapter_dir: Path, title: str | None, author: str | None
) -> tuple[int, bool]:
    """Restore separators and, when proven by metadata, remove Calibre banner."""
    chapter_files = sorted(
        (item for item in chapter_dir.iterdir() if item.is_file() and item.name.endswith(".txt")),
        key=lambda item: chapter_sort_key(item.name),
    )
    banner_removed = False
    for index, chapter_file in enumerate(chapter_files):
        with chapter_file.open("r", encoding="utf-8", newline=None) as stream:
            text = stream.read()
        if index == 0:
            text, banner_removed = remove_calibre_title_author_banner(text, title, author)
        text = restore_nbsp_paragraph_separators(text)
        text = space_em_dash_before_opening_quote(text)
        with chapter_file.open("w", encoding="utf-8", newline=None) as stream:
            stream.write(text)
    return len(chapter_files), banner_removed


def extract_chapter_text_with_legacy_rules(epub_path: Path, chapter_dir: Path) -> int:
    """Apply the original EbookLib + BeautifulSoup chapter grouping rules."""
    try:
        import ebooklib
        from ebooklib import epub
        from bs4 import BeautifulSoup
    except ImportError as exc:
        raise RuntimeError(
            "Missing Phase 1 Python dependency. Install with: "
            "python -m pip install EbookLib beautifulsoup4"
        ) from exc

    chapter_dir.mkdir(parents=True, exist_ok=True)
    book = epub.read_epub(str(epub_path))
    previous_filename: Path | None = None
    chapter_counter = 0

    for item in book.get_items():
        if item.get_type() != ebooklib.ITEM_DOCUMENT:
            continue

        # Keep the legacy extraction call: no separator is passed to get_text().
        # Paragraph separators are normalized later, after document grouping.
        soup = BeautifulSoup(item.get_content(), "html.parser")
        text = soup.get_text()

        if not text.strip():
            continue

        # Preserve the legacy 2,300-character grouping heuristic. Short
        # non-empty document items are appended to the previous text file.
        if len(text) < 2300 and previous_filename is not None:
            with previous_filename.open("a", encoding="utf-8", newline=None) as stream:
                stream.write("\n" + text)
        else:
            previous_filename = chapter_dir / f"chapter_{chapter_counter}.txt"
            chapter_counter += 1
            with previous_filename.open("w", encoding="utf-8", newline=None) as stream:
                stream.write(text)

    return chapter_counter


def chapter_sort_key(filename: str) -> int:
    match = CHAPTER_FILE_PATTERN.search(filename)
    return int(match.group(1)) if match else 0


def combine_chapters(chapter_dir: Path, output_path: Path) -> int:
    """Concatenate chapter_N.txt files using the legacy marker/spacer layout."""
    chapter_files = sorted(
        (item for item in chapter_dir.iterdir() if item.is_file() and item.name.endswith(".txt")),
        key=lambda item: chapter_sort_key(item.name),
    )
    if not chapter_files:
        raise RuntimeError(
            "No non-empty text documents were extracted from the converted EPUB. "
            "Check the source EPUB and Calibre conversion output."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline=None) as output:
        for index, chapter_file in enumerate(chapter_files):
            with chapter_file.open("r", encoding="utf-8", newline=None) as source:
                chapter_text = source.read()
            if index < len(chapter_files) - 1:
                # The converted HTML text no longer carries the legacy NBSP
                # spacer at the end of each chapter group. Insert it after the
                # first trailing newline (if present), before the remaining
                # blank-line padding, then write the chapter marker unchanged.
                trailing_newline_start = len(chapter_text.rstrip("\n"))
                if trailing_newline_start < len(chapter_text):
                    first_newline_end = trailing_newline_start + 1
                    chapter_text = (
                        chapter_text[:first_newline_end]
                        + "\u00a0\n"
                        + chapter_text[first_newline_end:]
                    )
                    output.write(chapter_text)
                    output.write("\nNEWCHAPTERABC\n")
                else:
                    output.write(chapter_text)
                    output.write("\n\u00a0\nNEWCHAPTERABC\n")
            else:
                output.write(chapter_text)
    return len(chapter_files)


def run_optional_typo_correction(command_template: str, source: Path, destination: Path) -> None:
    if "{input}" not in command_template or "{output}" not in command_template:
        raise ValueError(
            "--typo-correction-command must contain both {input} and {output} placeholders"
        )
    command = [
        part.replace("{input}", str(source.resolve())).replace(
            "{output}", str(destination.resolve())
        )
        for part in shlex.split(command_template)
    ]
    if not command:
        raise ValueError("--typo-correction-command is empty")
    print("Running optional typo correction:", shlex.join(command), flush=True)
    subprocess.run(command, check=True)
    if not destination.is_file() or destination.stat().st_size == 0:
        raise RuntimeError("The typo-correction command did not create a non-empty output file")

    corrected = destination.read_text(encoding="utf-8")
    original = source.read_text(encoding="utf-8")
    if corrected.count(MARKER) != original.count(MARKER):
        raise RuntimeError(
            "The typo-correction step changed or removed NEWCHAPTERABC markers. "
            "Refusing to publish this output because Phase 2 relies on those boundaries."
        )


def verify_byte_identity(generated_path: Path, reference_path: Path) -> None:
    if not reference_path.is_file():
        raise FileNotFoundError(f"Byte-comparison reference does not exist: {reference_path}")
    generated = generated_path.read_bytes()
    expected = reference_path.read_bytes()
    if generated == expected:
        print(
            f"BYTE-IDENTICAL: {generated_path.stat().st_size:,} bytes; "
            f"SHA-256 {hashlib.sha256(generated).hexdigest()}"
        )
        return

    offset = first_byte_difference(generated, expected)
    raise RuntimeError(
        "Byte-for-byte verification FAILED. Destination was not replaced. "
        f"Generated: {len(generated):,} bytes, SHA-256 {hashlib.sha256(generated).hexdigest()}; "
        f"reference: {len(expected):,} bytes, SHA-256 {hashlib.sha256(expected).hexdigest()}; "
        f"first differing byte: {offset}."
    )


def main() -> int:
    args = parse_args()
    source = args.epub.expanduser().resolve()
    output = args.output.expanduser().resolve()
    reference = args.verify_against.expanduser().resolve() if args.verify_against else None

    if not source.is_file():
        raise FileNotFoundError(f"Input EPUB does not exist: {source}")
    if source.suffix.lower() != ".epub":
        raise ValueError(f"Expected an .epub input, got: {source.name}")

    executable = resolve_executable(args.ebook_convert)
    output.parent.mkdir(parents=True, exist_ok=True)

    temp_parent = output.parent
    temp_root = Path(tempfile.mkdtemp(prefix=".epub_to_txt_", dir=str(temp_parent)))
    try:
        # Keep the source basename for the temporary TXT, matching the old
        # input.epub -> input.txt -> temp.epub conversion sequence.
        converted_txt = temp_root / f"{source.stem}.txt"
        intermediate_epub = temp_root / "temp.epub"
        chapter_dir = temp_root / "temp_ebook"
        uncorrected_output = temp_root / "Chapter_Book.uncorrected.txt"
        corrected_output = temp_root / "Chapter_Book.corrected.txt"

        print(f"Input EPUB: {source}")
        print(f"Output:     {output}")
        convert_with_calibre(executable, source, converted_txt)
        remove_commas_from_thousands(converted_txt)
        convert_with_calibre(executable, converted_txt, intermediate_epub)

        source_title, source_author = read_epub_title_author(source)
        chapter_files_created = extract_chapter_text_with_legacy_rules(intermediate_epub, chapter_dir)
        chapter_metadata = read_epub_chapter_metadata(source, chapter_files_created)
        normalized_count, title_banner_removed = normalize_extracted_chapters(
            chapter_dir, source_title, source_author
        )
        if normalized_count != chapter_files_created:
            raise RuntimeError(
                f"Internal normalization count mismatch: processed {normalized_count} chapter files, "
                f"expected {chapter_files_created}"
            )
        if title_banner_removed:
            print(
                "Removed the leading Calibre title/author banner because it matched "
                f"the source EPUB metadata: {source_title} — {source_author}"
            )
        else:
            print(
                "No removable title/author banner identified from source EPUB metadata; "
                "the opening text was retained."
            )
        print("Restored standalone NBSP lines at text-block boundaries.")
        chapter_count = combine_chapters(chapter_dir, uncorrected_output)
        if chapter_count != chapter_files_created:
            raise RuntimeError(
                f"Internal extraction count mismatch: wrote {chapter_count} chapter files, "
                f"expected {chapter_files_created}"
            )

        marker_count = uncorrected_output.read_text(encoding="utf-8").count(MARKER)
        print(
            f"Extracted {chapter_files_created} text groups; "
            f"inserted {marker_count} {MARKER} chapter delimiters."
        )

        # Verification is deliberately performed before optional corrections:
        # it validates only the legacy extraction itself.
        if reference is not None:
            if args.typo_correction_command:
                raise ValueError(
                    "Do not combine --verify-against with --typo-correction-command: "
                    "verification is intended to validate the uncorrected legacy extraction."
                )
            verify_byte_identity(uncorrected_output, reference)

        publish_source = uncorrected_output
        if args.typo_correction_command:
            run_optional_typo_correction(
                args.typo_correction_command, uncorrected_output, corrected_output
            )
            publish_source = corrected_output

        # Reapply the boundary normalization after optional typo correction,
        # making it an invariant of the final Phase 1 text.
        normalized_publish = temp_root / "Chapter_Book.normalized.txt"
        normalized_text = space_em_dash_before_opening_quote(
            publish_source.read_text(encoding="utf-8")
        )
        normalized_publish.write_text(normalized_text, encoding="utf-8")
        publish_source = normalized_publish

        # Publish atomically. The existing Chapter_Book.txt survives conversion,
        # optional correction, or verification failures.
        publish_temp = output.with_name(output.name + ".tmp")
        shutil.copyfile(publish_source, publish_temp)
        os.replace(publish_temp, output)
        chapter_metadata_path = output.with_name(output.stem + ".chapters.tsv")
        write_chapter_metadata(chapter_metadata_path, chapter_metadata)

        print(f"Phase 1 complete: {output}")
        print(f"EPUB chapter metadata: {chapter_metadata_path}")
        print(f"Bytes: {output.stat().st_size:,}")
        print(f"SHA-256: {sha256_file(output)}")
        if args.typo_correction_command:
            print("Optional typo correction: applied")
        else:
            print("Optional typo correction: not run")
        print("ModernBookNLP was not run.")
        print("Phase 2 input: this Chapter_Book.txt file")
        return 0
    finally:
        if args.keep_intermediates:
            print(f"Intermediate files kept in: {temp_root}")
        else:
            shutil.rmtree(temp_root, ignore_errors=True)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        raise SystemExit(130)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
