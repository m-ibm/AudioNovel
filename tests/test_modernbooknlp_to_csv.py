from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import modernbooknlp_to_csv as exporter


class ModernBookNLPToCsvSourceStructureTests(unittest.TestCase):
    SOURCE = (
        "EXAMPLE NOVEL BY A WRITER PUBLISHED BY EXAMPLE PRESS\n"
        "NEWCHAPTERABC\n"
        "Chapter One\n"
        "\u00a0\n"
        "Opening paragraph.\n"
        "\u00a0\n"
        "“Hi!”\n"
        "\u00a0\n"
        "Middle paragraph.\n"
        "NEWCHAPTERABC\n"
        "Chapter Two\n"
        "\u00a0\n"
        "Second chapter text.\n"
        "\u00a0\n"
        "“Bye.”"
    )

    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.modern = self.root / "modern"
        self.modern.mkdir()
        self.source_file = self.root / "Chapter_Book.txt"
        self.source_file.write_text(self.SOURCE, encoding="utf-8")
        self.write_inputs()

    def write_inputs(self) -> None:
        words = []
        for match in __import__("re").finditer(r"\S+", self.SOURCE):
            word = match.group(0)
            if word == "NEWCHAPTERABC":
                continue  # ModernBookNLP receives an equal-length whitespace mask.
            words.append((word, match.start(), match.end()))

        token_ids = {}
        tokens_path = self.modern / "Book.tokens"
        with tokens_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(
                handle, delimiter="\t", lineterminator="\n", quoting=csv.QUOTE_NONE
            )
            writer.writerow([
                "token_ID_within_document", "word", "byte_onset", "byte_offset"
            ])
            for token_id, (word, start, end) in enumerate(words):
                writer.writerow([token_id, word, start, end])
                token_ids[word] = token_id

        with (self.modern / "Book.quotes").open(
            "w", encoding="utf-8", newline=""
        ) as handle:
            writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
            writer.writerow([
                "quote_start", "quote_end", "mention_phrase", "char_id"
            ])
            writer.writerow([
                token_ids["“Hi!”"], token_ids["“Hi!”"], "Alex", 1
            ])
            writer.writerow([
                token_ids["“Bye.”"], token_ids["“Bye.”"], "Alex", 1
            ])

        with (self.modern / "Book.entities").open(
            "w", encoding="utf-8", newline=""
        ) as handle:
            writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
            writer.writerow(["COREF", "text"])
            writer.writerow([1, "Alex"])
            writer.writerow([1, "he"])

        # An intentionally stale sidecar reproduces the old marker+1 chapter
        # policy. Export must regenerate it from Chapter_Book.txt.
        with (self.modern / "Book.chapters.tsv").open(
            "w", encoding="utf-8", newline=""
        ) as handle:
            writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
            writer.writerow(["chapter", "start_token_id", "chapter_title"])
            writer.writerow([1, 0, "Chapter 1"])
            writer.writerow([2, 1, "Chapter 2"])
            writer.writerow([3, 2, "Chapter 3"])

        # Phase 1 emits exact chapter labels from the source EPUB TOC.
        with self.source_file.with_name("Chapter_Book.chapters.tsv").open(
            "w", encoding="utf-8", newline=""
        ) as handle:
            writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
            writer.writerow(["chapter", "chapter_title", "heading_text"])
            writer.writerow([1, "Chapter One", "Chapter One"])
            writer.writerow([2, "Chapter Two: The Crossing", "Chapter Two"])

    @staticmethod
    def fake_pos_tag(words):
        word = words[0]
        tag = "PRP" if str(word).casefold() in {
            "he", "him", "his", "she", "her", "hers"
        } else "NN"
        return [(word, tag)]

    def run_export(self, output: Path, extra: list[str] | None = None) -> int:
        argv = [
            "modernbooknlp_to_csv.py",
            "--modernbooknlp-dir", str(self.modern),
            "--book-id", "Book",
            "--input-text", str(self.source_file),
            "--output", str(output),
            "--language", "en",
        ] + (extra or [])
        with patch("sys.argv", argv), patch.object(
            exporter.nltk, "pos_tag", side_effect=self.fake_pos_tag
        ):
            return exporter.main()

    def read_csv(self, path: Path, delimiter: str = ",") -> list[dict[str, str]]:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            return list(csv.DictReader(handle, delimiter=delimiter))

    def test_source_text_paragraphs_and_chapters_are_preserved(self) -> None:
        output_dir = self.root / "Book_output"
        self.assertEqual(self.run_export(output_dir), 0)
        rows = self.read_csv(output_dir / "book.csv")

        dialogue = [row for row in rows if row["Is Quote"] == "True"]
        narration = [row for row in rows if row["Is Quote"] == "False"]
        self.assertEqual(len(dialogue), 2)
        self.assertEqual(len(narration), 3)
        self.assertEqual(
            [row["Text"] for row in dialogue],
            ["“Hi!”", "“Bye.”"],
        )
        self.assertEqual(
            [row["Text"] for row in narration],
            [
                "Opening paragraph.",
                "Middle paragraph.",
                "Second chapter text.",
            ],
        )
        self.assertEqual([row["chapter"] for row in rows], [
            "1", "1", "1", "2", "2"
        ])
        self.assertFalse(any("EXAMPLE NOVEL" in row["Text"] for row in rows))

        for row in rows:
            start = int(row["Start Location"])
            end = int(row["End Location"])
            self.assertEqual(self.SOURCE[start:end], row["Text"])
            self.assertGreater(end, start)

        spans = sorted(
            (int(row["Start Location"]), int(row["End Location"]))
            for row in rows
        )
        self.assertTrue(all(
            spans[index][1] <= spans[index + 1][0]
            for index in range(len(spans) - 1)
        ))
        self.assertEqual([row["audio_id"] for row in rows], [
            f"audio_{index}_{row['chapter']}" for index, row in enumerate(rows)
        ])

        chapter_map = self.read_csv(self.modern / "Book.chapters.tsv", delimiter="\t")
        self.assertEqual([row["chapter"] for row in chapter_map], ["1", "2"])
        self.assertEqual(
            [row["chapter_title"] for row in chapter_map],
            ["Chapter One", "Chapter Two: The Crossing"],
        )
        self.assertEqual(
            [row["heading_text"] for row in chapter_map],
            ["Chapter One", "Chapter Two"],
        )
        self.assertEqual(
            [row["chapter_title"] for row in rows],
            ["Chapter One", "Chapter One", "Chapter One", "Chapter Two: The Crossing", "Chapter Two: The Crossing"],
        )

    def test_preamble_can_be_retained_explicitly(self) -> None:
        output = self.root / "with_preamble.csv"
        self.assertEqual(self.run_export(output, ["--include-preamble"]), 0)
        rows = self.read_csv(output)
        self.assertTrue(any("EXAMPLE NOVEL" in row["Text"] for row in rows))
        self.assertEqual({row["chapter"] for row in rows}, {"1", "2", "3"})

    def test_malformed_token_row_is_not_silently_skipped(self) -> None:
        tokens_path = self.modern / "Book.tokens"
        with tokens_path.open("a", encoding="utf-8") as handle:
            handle.write("malformed\trow\n")
        with self.assertRaises(exporter.ExportError):
            exporter.read_token_offsets(tokens_path, self.SOURCE)


    def test_token_offsets_reject_a_different_source_text(self) -> None:
        with self.assertRaises(exporter.ExportError):
            exporter.read_token_offsets(
                self.modern / "Book.tokens",
                self.SOURCE.replace("Opening paragraph", "Changed paragraph"),
            )

    def test_quote_token_range_missing_from_tokens_is_an_error(self) -> None:
        with self.assertRaises(exporter.ExportError):
            exporter.quote_source_span(
                {
                    "quote_start": "9999",
                    "quote_end": "9999",
                },
                {},
                self.SOURCE,
            )


if __name__ == "__main__":
    unittest.main()
