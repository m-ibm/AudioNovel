from __future__ import annotations

import csv
import tempfile
import unittest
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
            positions = chapters.read_token_positions(tokens)
            self.assertEqual(
                chapters.marker_token_ids(source.read_text(encoding="utf-8"), positions),
                {1},
            )

    def test_generic_title_page_preamble_and_chapter_headings_are_excluded(self) -> None:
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
        rows = chapters.build_chapter_rows(source, positions)
        self.assertEqual([row["chapter"] for row in rows], [1, 2])
        self.assertEqual([row["start_token_id"] for row in rows], [2, 4])
        intervals = chapters.chapter_source_intervals(source)
        self.assertEqual([row[0] for row in intervals], [1, 2])
        self.assertTrue(source[intervals[0][1]:intervals[0][2]].startswith("Body one"))
        self.assertTrue(source[intervals[1][1]:intervals[1][2]].startswith("Body two"))

    def test_compound_spelled_chapter_heading_is_excluded(self) -> None:
        source = "Chapter Twenty-Nine\nOpening body text."
        intervals = chapters.chapter_source_intervals(source)
        self.assertEqual(len(intervals), 1)
        self.assertEqual(
            source[intervals[0][1]:intervals[0][2]],
            "Opening body text.",
        )

    def test_markerless_text_produces_one_chapter(self) -> None:
        rows = chapters.build_chapter_rows("A short book.", [(0, 0), (1, 2)])
        self.assertEqual(rows, [{
            "chapter": 1,
            "start_token_id": 0,
            "chapter_title": "Chapter 1",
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
