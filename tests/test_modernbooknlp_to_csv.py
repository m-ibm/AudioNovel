from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import modernbooknlp_to_csv as exporter


class ModernBookNLPToCsvChapterTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.modern = self.root / "modern"
        self.modern.mkdir()

    def write_tsv(self, name: str, header: list[str], rows: list[list[object]]) -> Path:
        path = self.modern / name
        with path.open("w", encoding="utf-8", newline="") as handle:
            handle.write("\t".join(header) + "\n")
            for row in rows:
                handle.write("\t".join(str(value) for value in row) + "\n")
        return path

    def make_inputs(self) -> None:
        self.write_tsv(
            "Book.quotes",
            ["quote_start", "quote_end", "mention_start", "mention_end", "mention_phrase", "char_id", "quote"],
            [
                [3, 5, 0, 0, "Alex", 1, "“Hi!”"],
                [9, 11, 0, 0, "he", 1, "“Bye.”"],
            ],
        )
        self.write_tsv(
            "Book.entities",
            ["COREF", "start_token", "end_token", "prop", "cat", "text"],
            [[1, 0, 0, "PROP", "PER", "Alex"], [1, 0, 0, "PRON", "PER", "he"]],
        )
        # Literal quote token is intentionally unescaped, as in actual
        # ModernBookNLP output. The legacy reader uses QUOTE_NONE.
        token_rows = [
            [0, 0, 0, 0, "Opening", "opening", 0, 7, "NOUN", "NN", "ROOT", 0, "O"],
            [0, 0, 1, 1, "Intro", "intro", 8, 13, "NOUN", "NN", "ROOT", 0, "O"],
            [0, 0, 2, 2, "before", "before", 14, 20, "ADV", "RB", "advmod", 0, "O"],
            [0, 0, 3, 3, "“", '"', 21, 22, "PUNCT", '"', "punct", 0, "O"],
            [0, 0, 4, 4, "Hi", "hi", 22, 24, "INTJ", "UH", "ROOT", 3, "O"],
            [0, 0, 5, 5, "!”", '"', 24, 26, "PUNCT", '"', "punct", 3, "O"],
            [0, 0, 6, 6, "MiddleOne", "middleone", 27, 36, "NOUN", "NN", "ROOT", 3, "O"],
            [0, 0, 7, 7, "MiddleTwo", "middletwo", 37, 46, "NOUN", "NN", "ROOT", 3, "O"],
            [0, 0, 8, 8, '"', '"', 47, 48, "PUNCT", '"', "punct", 3, "O"],
            [0, 0, 9, 9, "“", '"', 49, 50, "PUNCT", '"', "punct", 3, "O"],
            [0, 0, 10, 10, "Bye", "bye", 50, 53, "INTJ", "UH", "ROOT", 9, "O"],
            [0, 0, 11, 11, ".”", '"', 53, 55, "PUNCT", '"', "punct", 9, "O"],
        ]
        self.write_tsv(
            "Book.tokens",
            ["paragraph_ID", "sentence_ID", "token_ID_within_sentence", "token_ID_within_document", "word", "lemma", "byte_onset", "byte_offset", "POS_tag", "fine_POS_tag", "dependency_relation", "syntactic_head_ID", "event"],
            token_rows,
        )
        self.write_tsv(
            "Book.chapters.tsv",
            ["chapter", "start_token_id", "chapter_title"],
            [[1, 0, "Chapter 1"], [2, 7, "Chapter 2"]],
        )

    @staticmethod
    def fake_pos_tag(words):
        word = words[0]
        tag = "PRP" if str(word).casefold() in {"he", "him", "his", "she", "her", "hers"} else "NN"
        return [(word, tag)]

    def run_export(self, output: Path, extra: list[str] | None = None) -> int:
        argv = [
            "modernbooknlp_to_csv.py",
            "--modernbooknlp-dir", str(self.modern),
            "--book-id", "Book",
            "--output", str(output),
            "--language", "en",
        ] + (extra or [])
        with patch("sys.argv", argv), patch.object(exporter.nltk, "pos_tag", side_effect=self.fake_pos_tag):
            return exporter.main()

    def test_exports_token_id_chapters_and_keeps_literal_double_quote_token(self) -> None:
        self.make_inputs()
        output_dir = self.root / "Book_output"
        self.assertEqual(self.run_export(output_dir), 0)
        self.assertTrue((output_dir / "quotes.csv").is_file())
        self.assertTrue((output_dir / "non_quotes.csv").is_file())
        with (output_dir / "book.csv").open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual([int(row["chapter"]) for row in rows], [1, 1, 1, 2, 2])
        self.assertEqual([row["chapter_title"] for row in rows], [
            "Chapter 1", "Chapter 1", "Chapter 1", "Chapter 2", "Chapter 2"
        ])
        self.assertEqual([row["Speaker"] for row in rows], [
            "Narrator", "1:Alex.M", "Narrator", "Narrator", "1:Alex.M"
        ])
        self.assertEqual(rows[1]["assigned_gender"], "Male")
        self.assertEqual([row["audio_id"] for row in rows], [
            "audio_0_1", "audio_1_1", "audio_2_1", "audio_3_2", "audio_4_2"
        ])
        middle = [row for row in rows if row["Text"].startswith("Middle")]
        self.assertEqual(len(middle), 2)
        self.assertEqual([int(row["chapter"]) for row in middle], [1, 2])


    def test_regenerates_missing_map_from_older_tokens_and_suppresses_marker_text(self) -> None:
        self.make_inputs()
        (self.modern / "Book.chapters.tsv").unlink()

        # Simulate an older run that sent NEWCHAPTERABC to ModernBookNLP and
        # emitted it as two tokens. The text offsets still identify the marker.
        token_rows = [
            [0, 0, 0, 0, "Opening", "opening", 0, 7, "NOUN", "NN", "ROOT", 0, "O"],
            [0, 0, 1, 1, "Intro", "intro", 8, 13, "NOUN", "NN", "ROOT", 0, "O"],
            [0, 0, 2, 2, "before", "before", 14, 20, "ADV", "RB", "advmod", 0, "O"],
            [0, 0, 3, 3, "“", '"', 21, 22, "PUNCT", '"', "punct", 0, "O"],
            [0, 0, 4, 4, "Hi", "hi", 22, 24, "INTJ", "UH", "ROOT", 3, "O"],
            [0, 0, 5, 5, "!”", '"', 24, 26, "PUNCT", '"', "punct", 3, "O"],
            [0, 0, 6, 6, "NEWCHAPTER", "newchapter", 27, 37, "PROPN", "NNP", "ROOT", 3, "O"],
            [0, 0, 7, 7, "ABC", "abc", 37, 40, "PROPN", "NNP", "ROOT", 3, "O"],
            [0, 0, 8, 8, "Middle", "middle", 47, 53, "NOUN", "NN", "ROOT", 3, "O"],
            [0, 0, 9, 9, "“", '"', 54, 55, "PUNCT", '"', "punct", 3, "O"],
            [0, 0, 10, 10, "Bye", "bye", 55, 58, "INTJ", "UH", "ROOT", 9, "O"],
            [0, 0, 11, 11, ".”", '"', 58, 60, "PUNCT", '"', "punct", 9, "O"],
        ]
        self.write_tsv(
            "Book.tokens",
            ["paragraph_ID", "sentence_ID", "token_ID_within_sentence", "token_ID_within_document", "word", "lemma", "byte_onset", "byte_offset", "POS_tag", "fine_POS_tag", "dependency_relation", "syntactic_head_ID", "event"],
            token_rows,
        )
        source = self.root / "Chapter_Book.txt"
        source.write_text("x" * 27 + "NEWCHAPTERABC" + " " * 7 + "Middle “Bye.”", encoding="utf-8")

        output_dir = self.root / "old_run_output"
        self.assertEqual(self.run_export(output_dir, ["--input-text", str(source)]), 0)
        chapter_map = self.modern / "Book.chapters.tsv"
        self.assertTrue(chapter_map.is_file())
        with chapter_map.open("r", encoding="utf-8", newline="") as handle:
            chapter_rows = list(csv.DictReader(handle, delimiter="\t"))
        self.assertEqual([row["start_token_id"] for row in chapter_rows], ["0", "8"])

        with (output_dir / "book.csv").open("r", encoding="utf-8-sig", newline="") as handle:
            book_rows = list(csv.DictReader(handle))
        self.assertFalse(any("NEWCHAPTER" in row["Text"] or row["Text"] == "ABC" for row in book_rows))
        middle_rows = [row for row in book_rows if row["Text"] == "Middle"]
        self.assertEqual(len(middle_rows), 1)
        self.assertEqual(middle_rows[0]["chapter"], "2")

    def test_missing_chapter_map_is_a_clear_error(self) -> None:
        self.make_inputs()
        (self.modern / "Book.chapters.tsv").unlink()
        with self.assertRaises(FileNotFoundError):
            self.run_export(self.root / "out")

    def test_explicit_chapter_map_path_is_supported(self) -> None:
        self.make_inputs()
        output = self.root / "custom.csv"
        self.assertEqual(
            self.run_export(output, ["--chapters-file", str(self.modern / "Book.chapters.tsv")]),
            0,
        )
        self.assertTrue(output.is_file())


if __name__ == "__main__":
    unittest.main()
