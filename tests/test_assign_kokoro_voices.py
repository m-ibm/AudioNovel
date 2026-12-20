from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import assign_kokoro_voices


class AssignKokoroVoicesTests(unittest.TestCase):
    def test_creates_gender_suffixed_actor_keys_and_ranks_full_book(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "book.csv"
            rows = [
                {"Text": "one two three four", "Speaker": "7:Alex", "assigned_gender": "Male"},
                {"Text": "one two", "Speaker": "Narrator", "assigned_gender": "Female"},
                {"Text": "one two three", "Speaker": "Narrator", "assigned_gender": "Female"},
            ]
            with path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            argv = ["assign_kokoro_voices.py", "--book-csv", str(path)]
            with patch("sys.argv", argv):
                self.assertEqual(assign_kokoro_voices.main(), 0)
            with path.open("r", encoding="utf-8-sig", newline="") as handle:
                result = list(csv.DictReader(handle))
            self.assertEqual(result[0]["voice_actor"], "7:Alex.M")
            self.assertEqual(result[1]["voice_actor"], "Narrator.F")
            self.assertEqual(result[2]["voice_actor"], "Narrator.F")
            self.assertEqual(result[0]["voice_assignment_engine"], "kokoro")
            self.assertEqual(result[0]["voice_assignment_word_count"], "4")
            self.assertEqual(result[1]["voice_assignment_word_count"], "5")

    def test_unknown_gender_is_not_guessed(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "book.csv"
            with path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["Text", "Speaker", "assigned_gender"])
                writer.writeheader()
                writer.writerow({"Text": "Hello", "Speaker": "UNKNOWN_1", "assigned_gender": "Unknown"})
            argv = ["assign_kokoro_voices.py", "--book-csv", str(path)]
            with patch("sys.argv", argv):
                self.assertEqual(assign_kokoro_voices.main(), 1)


if __name__ == "__main__":
    unittest.main()
