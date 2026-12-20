from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

import modernbooknlp_process as processor


class ModernBookNLPProcessChapterTests(unittest.TestCase):
    def test_writes_chapter_token_boundaries_and_handles_quote_tokens(self) -> None:
        source = 'First café.\nNEWCHAPTERABC\nSecond “chapter”.\nNEWCHAPTERABC\nThird.'
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            tokens = root / "Book.tokens"
            chapter_map = root / "Book.chapters.tsv"
            lines = [
                "paragraph_ID\tsentence_ID\ttoken_ID_within_sentence\ttoken_ID_within_document\tword\tlemma\tbyte_onset\tbyte_offset\tPOS_tag",
                "0\t0\t0\t0\tFirst\tfirst\t0\t5\tNOUN",
                "0\t0\t1\t1\tcafé\tcafé\t6\t10\tNOUN",
                "0\t0\t2\t2\t.\t.\t10\t11\tPUNCT",
                '0\t0\t3\t3\t“\t"\t33\t34\tPUNCT',
                "0\t0\t4\t4\tchapter\tchapter\t34\t41\tNOUN",
                "0\t0\t5\t5\t”\t”\t41\t42\tPUNCT",
                "0\t0\t6\t6\tThird\tthird\t59\t64\tNOUN",
            ]
            tokens.write_text("\n".join(lines) + "\n", encoding="utf-8")
            count = processor.write_chapter_map(source, tokens, chapter_map)
            self.assertEqual(count, 3)
            with chapter_map.open("r", encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle, delimiter="\t"))
            self.assertEqual([r["chapter"] for r in rows], ["1", "2", "3"])
            self.assertEqual([r["start_token_id"] for r in rows], ["0", "3", "6"])
            self.assertEqual([r["chapter_title"] for r in rows], ["Chapter 1", "Chapter 2", "Chapter 3"])
            self.assertEqual([r["heading_text"] for r in rows], ["", "", ""])

    def test_markerless_text_still_writes_one_chapter(self) -> None:
        rows = processor.build_chapter_rows("A short book.", [(0, 0), (1, 2)])
        self.assertEqual(rows, [{
            "chapter": 1,
            "start_token_id": 0,
            "chapter_title": "Chapter 1",
            "heading_text": "",
        }])


if __name__ == "__main__":
    unittest.main()
