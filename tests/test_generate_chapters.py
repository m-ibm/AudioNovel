from __future__ import annotations

import csv
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import generate_chapters as chapters


class GenerateChaptersTests(unittest.TestCase):
    def write_tokens(self, path: Path, rows: list[tuple[int, int, str]]) -> None:
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(
                handle, delimiter="\t", lineterminator="\n", quoting=csv.QUOTE_NONE
            )
            writer.writerow(["token_ID_within_document", "word", "byte_onset"])
            for token_id, onset, word in rows:
                writer.writerow([token_id, word, onset])

    def test_standalone_cli_reuses_tokens_and_maps_legacy_marker_token(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "Chapter_Book.txt"
            tokens = root / "Book.tokens"
            source.write_text("éx\nNEWCHAPTERABC\nAfter", encoding="utf-8")
            marker_start = source.read_text(encoding="utf-8").index(chapters.MARKER)
            marker_end = marker_start + len(chapters.MARKER)
            self.write_tokens(tokens, [
                (0, 0, "éx"),
                (1, marker_start, chapters.MARKER),
                (2, marker_end + 1, "After"),
            ])
            argv = [
                "generate_chapters.py",
                "--input-text", str(source),
                "--tokens-file", str(tokens),
            ]
            with patch("sys.argv", argv):
                self.assertEqual(chapters.main(), 0)

            output = root / "Book.chapters.tsv"
            with output.open("r", encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle, delimiter="\t"))
            self.assertEqual([row["chapter"] for row in rows], ["1", "2"])
            self.assertEqual([row["start_token_id"] for row in rows], ["0", "2"])
            self.assertEqual([row["heading_text"] for row in rows], ["", ""])
            positions = chapters.read_token_positions(tokens)
            self.assertEqual(
                chapters.marker_token_ids(source.read_text(encoding="utf-8"), positions),
                {1},
            )


    def test_reads_chapter_titles_from_epub_navigation_without_extra_sidecar(self) -> None:
        source = "Front matter title and publisher\nNEWCHAPTERABC\nChapter One\nBody one.\nNEWCHAPTERABC\nChapter Two: The Crossing\nBody two."
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            epub = root / "source.epub"
            with zipfile.ZipFile(epub, "w") as archive:
                archive.writestr(
                    "META-INF/container.xml",
                    '<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
                    '<rootfiles><rootfile full-path="OEBPS/content.opf"/></rootfiles></container>',
                )
                archive.writestr(
                    "OEBPS/content.opf",
                    '<package xmlns="http://www.idpf.org/2007/opf">'
                    '<manifest><item id="nav" href="nav.xhtml" '
                    'media-type="application/xhtml+xml" properties="nav"/></manifest>'
                    '<spine/></package>',
                )
                archive.writestr(
                    "OEBPS/nav.xhtml",
                    '<html xmlns="http://www.w3.org/1999/xhtml" '
                    'xmlns:epub="http://www.idpf.org/2007/ops"><body>'
                    '<nav epub:type="toc"><ol><li><a href="part1.xhtml">Part One</a>'
                    '<ol><li><a href="ch1.xhtml">Chapter One</a>'
                    '<ol><li><a href="section1.xhtml">The Discovery</a></li>'
                    '<li><a href="section2.xhtml">The Interview</a></li></ol></li>'
                    '<li><a href="ch2.xhtml">Chapter Two: The Crossing</a></li></ol>'
                    '</li></ol></nav></body></html>',
                )

            metadata = chapters.read_epub_chapter_metadata(epub, 2)
            self.assertEqual(metadata, {
                1: {"chapter_title": "Chapter One", "heading_text": "Chapter One"},
                2: {
                    "chapter_title": "Chapter Two: The Crossing",
                    "heading_text": "Chapter Two: The Crossing",
                },
            })
            spans = chapters.marker_spans(source)
            positions = [
                (0, 0),
                (1, spans[0][1] + 1),
                (2, source.index("Body one")),
                (3, spans[1][1] + 1),
                (4, source.index("Body two")),
            ]
            rows = chapters.build_chapter_rows(
                source, positions, chapter_metadata=metadata
            )
            self.assertEqual(
                [row["chapter_title"] for row in rows],
                ["Chapter One", "Chapter Two: The Crossing"],
            )
            intervals = chapters.chapter_source_intervals(
                source, chapter_metadata=metadata
            )
            self.assertTrue(source[intervals[0][1]:intervals[0][2]].startswith("Body one"))
            self.assertTrue(source[intervals[1][1]:intervals[1][2]].startswith("Body two"))


    def test_reads_legacy_epub_ncx_toc(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            epub = Path(temp) / "legacy.epub"
            with zipfile.ZipFile(epub, "w") as archive:
                archive.writestr(
                    "META-INF/container.xml",
                    '<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
                    '<rootfiles><rootfile full-path="OEBPS/content.opf"/></rootfiles></container>',
                )
                archive.writestr(
                    "OEBPS/content.opf",
                    '<package xmlns="http://www.idpf.org/2007/opf">'
                    '<manifest><item id="ncx" href="toc.ncx" '
                    'media-type="application/x-dtbncx+xml"/></manifest>'
                    '<spine toc="ncx"/></package>',
                )
                archive.writestr(
                    "OEBPS/toc.ncx",
                    '<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/">'
                    '<navMap>'
                    '<navPoint id="c1"><navLabel><text>Chapter One</text></navLabel>'
                    '<content src="ch1.xhtml"/></navPoint>'
                    '<navPoint id="c2"><navLabel><text>Chapter Two: The Crossing</text></navLabel>'
                    '<content src="ch2.xhtml"/></navPoint>'
                    '</navMap></ncx>',
                )

            metadata = chapters.read_epub_chapter_metadata(epub, 2)
            self.assertEqual(
                [metadata[index]["chapter_title"] for index in (1, 2)],
                ["Chapter One", "Chapter Two: The Crossing"],
            )

    def test_numeric_toc_title_is_kept_as_heading_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            epub = Path(temp) / "numeric.epub"
            with zipfile.ZipFile(epub, "w") as archive:
                archive.writestr(
                    "META-INF/container.xml",
                    '<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
                    '<rootfiles><rootfile full-path="OEBPS/content.opf"/></rootfiles></container>',
                )
                archive.writestr(
                    "OEBPS/content.opf",
                    '<package xmlns="http://www.idpf.org/2007/opf">'
                    '<manifest><item id="nav" href="nav.xhtml" '
                    'media-type="application/xhtml+xml" properties="nav"/></manifest>'
                    '<spine/></package>',
                )
                archive.writestr(
                    "OEBPS/nav.xhtml",
                    '<html xmlns="http://www.w3.org/1999/xhtml" '
                    'xmlns:epub="http://www.idpf.org/2007/ops"><body>'
                    '<nav epub:type="toc"><ol><li><a href="ch1.xhtml">29</a></li></ol></nav>'
                    '</body></html>',
                )

            metadata = chapters.read_epub_chapter_metadata(epub, 1)
            self.assertEqual(metadata, {
                1: {"chapter_title": "Chapter 1", "heading_text": "29"},
            })
            source = "29\nThe chapter begins."
            intervals = chapters.chapter_source_intervals(
                source, chapter_metadata=metadata
            )
            self.assertEqual(source[intervals[0][1]:intervals[0][2]], "The chapter begins.")

    def test_only_epub_metadata_can_exclude_an_exact_chapter_heading(self) -> None:
        source = (
            "EXAMPLE NOVEL BY A WRITER PUBLISHED BY EXAMPLE PRESS\n"
            "NEWCHAPTERABC\n"
            "Chapter One\n"
            "Body one begins.\n"
            "NEWCHAPTERABC\n"
            "Chapter Two\n"
            "Body two begins.\n"
        )
        self.assertTrue(chapters.is_front_matter_preamble(source))
        self.assertEqual(chapters.expected_chapter_count(source), 2)
        spans = chapters.marker_spans(source)
        positions = [
            (0, 0),
            (1, spans[0][1] + 1),
            (2, source.index("Body one")),
            (3, spans[1][1] + 1),
            (4, source.index("Body two")),
        ]

        without_epub_metadata = chapters.chapter_source_intervals(source)
        self.assertTrue(
            source[without_epub_metadata[0][1]:without_epub_metadata[0][2]]
            .startswith("Chapter One")
        )

        metadata = {
            1: {"chapter_title": "Chapter One", "heading_text": "Chapter One"},
            2: {"chapter_title": "Chapter Two", "heading_text": "Chapter Two"},
        }
        rows = chapters.build_chapter_rows(source, positions, chapter_metadata=metadata)
        self.assertEqual([row["chapter"] for row in rows], [1, 2])
        self.assertEqual([row["start_token_id"] for row in rows], [2, 4])
        self.assertEqual(
            [row["chapter_title"] for row in rows],
            ["Chapter One", "Chapter Two"],
        )
        intervals = chapters.chapter_source_intervals(
            source, chapter_metadata=metadata
        )
        self.assertTrue(
            source[intervals[0][1]:intervals[0][2]].startswith("Body one")
        )
        self.assertTrue(
            source[intervals[1][1]:intervals[1][2]].startswith("Body two")
        )

    def test_heading_text_that_does_not_match_epub_metadata_is_not_removed(self) -> None:
        source = "Chapter Twenty-Nine\nOpening body text."
        intervals = chapters.chapter_source_intervals(
            source,
            chapter_metadata={
                1: {
                    "chapter_title": "Chapter Twenty-Nine (A Different TOC Label)",
                    "heading_text": "Chapter Twenty-Nine (A Different TOC Label)",
                }
            },
        )
        self.assertEqual(
            source[intervals[0][1]:intervals[0][2]],
            source,
        )

    def test_include_preamble_shifts_epub_chapter_titles_after_preamble(self) -> None:
        source = (
            "EXAMPLE NOVEL BY A WRITER PUBLISHED BY EXAMPLE PRESS\n"
            "NEWCHAPTERABC\n"
            "Chapter One\nBody one.\n"
            "NEWCHAPTERABC\n"
            "Chapter Two\nBody two."
        )
        spans = chapters.marker_spans(source)
        positions = [
            (0, 0),
            (1, spans[0][1] + 1),
            (2, source.index("Body one")),
            (3, spans[1][1] + 1),
            (4, source.index("Body two")),
        ]
        metadata = {
            1: {"chapter_title": "Chapter One", "heading_text": "Chapter One"},
            2: {"chapter_title": "Chapter Two", "heading_text": "Chapter Two"},
        }
        rows = chapters.build_chapter_rows(
            source, positions, include_preamble=True, chapter_metadata=metadata
        )
        self.assertEqual(
            [row["chapter_title"] for row in rows],
            ["Chapter 1", "Chapter One", "Chapter Two"],
        )
        self.assertEqual([row["start_token_id"] for row in rows], [0, 2, 4])

    def test_markerless_text_produces_one_chapter(self) -> None:
        rows = chapters.build_chapter_rows("A short book.", [(0, 0), (1, 2)])
        self.assertEqual(rows, [{
            "chapter": 1,
            "start_token_id": 0,
            "chapter_title": "Chapter 1",
            "heading_text": "",
        }])
        self.assertEqual(chapters.chapter_source_intervals("A short book."), [
            (1, 0, len("A short book."))
        ])

    def test_short_prose_before_first_marker_is_not_automatically_dropped(self) -> None:
        source = "A short opening sentence.\nNEWCHAPTERABC\nThen the book."
        self.assertFalse(chapters.is_front_matter_preamble(source))
        self.assertEqual(chapters.expected_chapter_count(source), 2)


if __name__ == "__main__":
    unittest.main()
