from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

import modernbooknlp_to_csv as exporter


class ModernBookNLPToCsvTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.modern = self.root / "modern"
        self.modern.mkdir()

    def write_tsv(self, name: str, header: list[str], rows: list[list[object]]) -> Path:
        path = self.modern / name
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
            writer.writerow(header)
            writer.writerows(rows)
        return path

    def make_inputs(self) -> None:
        self.write_tsv(
            "Book.quotes",
            ["quote_start", "quote_end", "mention_start", "mention_end", "mention_phrase", "char_id", "quote"],
            [
                [2, 4, 0, 0, "Alex", 1, "“ Hi ! ”"],
                [7, 9, 0, 0, "Alex", 1, "“ Bye . ”"],
                [11, 12, 0, 0, "Beth", 2, "“ Yes ! ”"],
            ],
        )
        self.write_tsv(
            "Book.entities",
            ["COREF", "start_token", "end_token", "prop", "cat", "text"],
            [[1, 0, 0, "PROP", "PER", "Alex"], [1, 0, 0, "PRON", "PER", "he"]],
        )
        # ModernBookNLP writes literal quote tokens without CSV escaping.
        token_lines = [
            "paragraph_ID\tsentence_ID\ttoken_ID_within_sentence\ttoken_ID_within_document\tword\tlemma\tbyte_onset\tbyte_offset\tPOS_tag\tfine_POS_tag\tdependency_relation\tsyntactic_head_ID\tevent",
            "0\t0\t0\t0\tStart\tstart\t0\t5\tNOUN\tNN\tROOT\t0\tO",
            "0\t0\t1\t1\tBefore\tbefore\t6\t12\tADV\tRB\tadvmod\t0\tO",
            "0\t0\t2\t2\t“\t“\t13\t16\tPUNCT\t\"\tpunct\t0\tO",
            "0\t0\t3\t3\tHi\thi\t17\t19\tINTJ\tUH\tROOT\t2\tO",
            "0\t0\t4\t4\t”\t”\t20\t23\tPUNCT\t\"\tpunct\t2\tO",
            "0\t0\t5\t5\tAfter\tafter\t24\t29\tADV\tRB\tadvmod\t2\tO",
            '0\t0\t6\t6\t"\t"\t30\t31\tPUNCT\t"\tpunct\t2\tO',
            "0\t0\t7\t7\t“\t“\t32\t35\tPUNCT\t\"\tpunct\t2\tO",
            "0\t0\t8\t8\tBye\tbye\t36\t39\tINTJ\tUH\tROOT\t7\tO",
            "0\t0\t9\t9\t”\t”\t40\t43\tPUNCT\t\"\tpunct\t7\tO",
            "0\t0\t10\t10\tThen\tthen\t44\t48\tADV\tRB\tadvmod\t7\tO",
            "0\t0\t11\t11\t“\t“\t49\t52\tPUNCT\t\"\tpunct\t7\tO",
            "0\t0\t12\t12\tYes\tyes\t53\t56\tINTJ\tUH\tROOT\t11\tO",
        ]
        (self.modern / "Book.tokens").write_text("\n".join(token_lines) + "\n", encoding="utf-8")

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

    def test_extracts_legacy_token_id_conversion_and_quote_none_tokens(self) -> None:
        self.make_inputs()
        out_dir = self.root / "Book_v4"
        self.assertEqual(self.run_export(out_dir), 0)
        self.assertTrue((out_dir / "quotes.csv").is_file())
        self.assertTrue((out_dir / "non_quotes.csv").is_file())
        with (out_dir / "book.csv").open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual([row["Start Location"] for row in rows], ["0", "2", "4", "7", "9", "11"])
        self.assertEqual([row["Speaker"] for row in rows], [
            "Narrator", "1:Alex.M", "Narrator", "1:Alex.M", "Narrator", "Narrator"
        ])
        self.assertEqual(rows[1]["assigned_gender"], "Male")
        self.assertEqual(rows[0]["assigned_gender"], "Unknown")
        self.assertEqual([row["audio_id"] for row in rows], [f"audio_{i}_0" for i in range(6)])
        self.assertEqual({row["language"] for row in rows}, {"en"})
        self.assertEqual({row["chapter"] for row in rows}, {"0"})
        self.assertTrue(any('"' in row["Text"] for row in rows))

    def test_gender_override_is_applied_to_the_legacy_speaker_label(self) -> None:
        self.make_inputs()
        out_dir = self.root / "result"
        self.assertEqual(self.run_export(out_dir, ["--gender-override", "1:Alex.M=Female"]), 0)
        with (out_dir / "book.csv").open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(rows[1]["assigned_gender"], "Female")

    def test_csv_path_form_is_supported(self) -> None:
        self.make_inputs()
        output = self.root / "custom.csv"
        self.assertEqual(self.run_export(output), 0)
        self.assertTrue(output.is_file())

    def test_tokens_are_read_with_quote_none_including_unescaped_double_quote(self) -> None:
        self.make_inputs()
        tokens = pd.read_csv(
            self.modern / "Book.tokens", delimiter="\t", on_bad_lines="skip", quoting=csv.QUOTE_NONE
        )
        self.assertEqual(tokens.loc[tokens.token_ID_within_document == 6, "word"].iloc[0], '"')
        self.assertEqual(tokens.loc[tokens.token_ID_within_document == 6, "lemma"].iloc[0], '"')


if __name__ == "__main__":
    unittest.main()
