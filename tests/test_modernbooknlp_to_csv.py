from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import modernbooknlp_to_csv as exporter


class ModernBookNLPToCsvTests(unittest.TestCase):
    def write_tsv(self, path: Path, fields: list[str], rows: list[dict[str, object]]) -> None:
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)

    def test_preserves_source_text_offsets_and_chapter_boundaries(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source_path = root / "Chapter_Book.txt"
            output_dir = root / "modern"
            output_dir.mkdir()
            output_path = root / "book.csv"

            source_text = 'Narration α. “Hi!” Then. NEWCHAPTERABC “Bye.” Tail.'
            source = source_text.encode("utf-8")
            source_path.write_bytes(source)

            pieces = ["Narration", "α", ".", "“", "Hi", "!", "”", "Then", ".", "“", "Bye", ".", "”", "Tail", "."]
            token_rows = []
            cursor = 0
            for token_id, piece in enumerate(pieces, start=10):
                char_index = source_text.index(piece, cursor)
                end_index = char_index + len(piece)
                onset = len(source_text[:char_index].encode("utf-8"))
                offset = len(source_text[:end_index].encode("utf-8"))
                token_rows.append({
                    "token_ID_within_document": token_id,
                    "byte_onset": onset,
                    "byte_offset": offset,
                })
                cursor = end_index
            self.write_tsv(
                output_dir / "Book.tokens",
                ["token_ID_within_document", "byte_onset", "byte_offset"],
                token_rows,
            )

            quote_rows = [
                {"quote_start": 13, "quote_end": 16, "char_id": "7"},
                {"quote_start": 19, "quote_end": 22, "char_id": "None"},
            ]
            self.write_tsv(
                output_dir / "Book.quotes",
                ["quote_start", "quote_end", "char_id"],
                quote_rows,
            )
            self.write_tsv(
                output_dir / "Book.entities",
                ["COREF", "prop", "cat", "text"],
                [{"COREF": "7", "prop": "PROP", "cat": "PER", "text": "Alex"}],
            )
            (output_dir / "Book.book").write_text(
                json.dumps({"characters": [{
                    "id": 7,
                    "g": {"inference": {"he/him/his": 0.9, "she/her": 0.1}, "argmax": "he/him/his"},
                    "mentions": {"proper": [{"c": 3, "n": "Alex"}]},
                }]}),
                encoding="utf-8",
            )

            argv = [
                "modernbooknlp_to_csv.py",
                "--input-text", str(source_path),
                "--modernbooknlp-dir", str(output_dir),
                "--output", str(output_path),
            ]
            with patch("sys.argv", argv):
                self.assertEqual(exporter.main(), 0)

            with output_path.open("r", encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.DictReader(handle))

            self.assertEqual([row["Text"] for row in rows], [
                "Narration α.", "“Hi!”", "Then.", "“Bye.”", "Tail."
            ])
            self.assertEqual([row["chapter"] for row in rows], ["1", "1", "1", "2", "2"])
            self.assertEqual([row["Speaker"] for row in rows], [
                "Narrator", "7:Alex", "Narrator", "UNKNOWN_QUOTE_000001", "Narrator"
            ])
            self.assertEqual(rows[1]["assigned_gender"], "Male")
            self.assertEqual(rows[3]["assigned_gender"], "Unknown")
            self.assertEqual(len({row["audio_id"] for row in rows}), len(rows))
            for row in rows:
                start, end = int(row["Start Location"]), int(row["End Location"])
                self.assertEqual(source[start:end].decode("utf-8"), row["Text"])

    def test_uses_entity_proper_name_and_pronoun_fallback_when_book_omits_cluster(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source_path = root / "Chapter_Book.txt"
            modern_dir = root / "modern"
            modern_dir.mkdir()
            source_text = '“Hello.”'
            source_path.write_text(source_text, encoding="utf-8")
            self.write_tsv(
                modern_dir / "Book.tokens",
                ["token_ID_within_document", "byte_onset", "byte_offset"],
                [
                    {"token_ID_within_document": 0, "byte_onset": 0, "byte_offset": 3},
                    {"token_ID_within_document": 1, "byte_onset": 3, "byte_offset": 8},
                    {"token_ID_within_document": 2, "byte_onset": 8, "byte_offset": 9},
                    {"token_ID_within_document": 3, "byte_onset": 9, "byte_offset": 12},
                ],
            )
            self.write_tsv(
                modern_dir / "Book.quotes",
                ["quote_start", "quote_end", "char_id"],
                [{"quote_start": 0, "quote_end": 3, "char_id": "42"}],
            )
            self.write_tsv(
                modern_dir / "Book.entities",
                ["COREF", "prop", "cat", "text"],
                [
                    {"COREF": "42", "prop": "PROP", "cat": "PER", "text": "Morgan"},
                    {"COREF": "42", "prop": "PRON", "cat": "PER", "text": "she"},
                ],
            )
            (modern_dir / "Book.book").write_text('{"characters": []}', encoding="utf-8")
            output = root / "book.csv"
            argv = ["modernbooknlp_to_csv.py", "--input-text", str(source_path),
                    "--modernbooknlp-dir", str(modern_dir), "--output", str(output)]
            with patch("sys.argv", argv):
                self.assertEqual(exporter.main(), 0)
            with output.open("r", encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(rows[0]["Speaker"], "42:Morgan")
            self.assertEqual(rows[0]["assigned_gender"], "Female")

    def test_rejects_invalid_byte_offsets(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            token_path = root / "Book.tokens"
            self.write_tsv(
                token_path,
                ["token_ID_within_document", "byte_onset", "byte_offset"],
                [{"token_ID_within_document": 1, "byte_onset": 1, "byte_offset": 3}],
            )
            with self.assertRaises(exporter.ExportError):
                exporter.load_tokens(token_path, source_size=2)

    def test_rejects_gender_override_for_nonexistent_speaker(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source_path = root / "Chapter_Book.txt"
            modern_dir = root / "modern"
            modern_dir.mkdir()
            source_path.write_text("“Hello.”", encoding="utf-8")
            self.write_tsv(
                modern_dir / "Book.tokens",
                ["token_ID_within_document", "byte_onset", "byte_offset"],
                [
                    {"token_ID_within_document": 0, "byte_onset": 0, "byte_offset": 3},
                    {"token_ID_within_document": 1, "byte_onset": 3, "byte_offset": 8},
                    {"token_ID_within_document": 2, "byte_onset": 8, "byte_offset": 9},
                    {"token_ID_within_document": 3, "byte_onset": 9, "byte_offset": 12},
                ],
            )
            self.write_tsv(
                modern_dir / "Book.quotes",
                ["quote_start", "quote_end", "char_id"],
                [{"quote_start": 0, "quote_end": 3, "char_id": "None"}],
            )
            self.write_tsv(modern_dir / "Book.entities", ["COREF", "prop", "cat", "text"], [])
            (modern_dir / "Book.book").write_text('{"characters": []}', encoding="utf-8")
            argv = ["modernbooknlp_to_csv.py", "--input-text", str(source_path),
                    "--modernbooknlp-dir", str(modern_dir), "--gender-override", "missing=Female"]
            with patch("sys.argv", argv):
                with self.assertRaises(exporter.ExportError):
                    exporter.main()


if __name__ == "__main__":
    unittest.main()
