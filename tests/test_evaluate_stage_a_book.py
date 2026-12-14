import csv
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "typo_correction"))
from evaluate_stage_a_book import build_reference_edits, score


class FakeSpellChecker:
    def __init__(self, known=(), candidates=None):
        self.known_words = set(known)
        self.candidate_map = candidates or {}

    def known(self, words):
        return {word for word in words if word in self.known_words}

    def candidates(self, word):
        return self.candidate_map.get(word, set())


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            "Text", "Start Location", "End Location", "chapter"
        ])
        writer.writeheader()
        writer.writerows(rows)


class BookReferenceEvaluationTests(unittest.TestCase):
    def test_alignment_uses_source_offsets_and_ignores_punctuation_spacing(self):
        source = "Before. I folowed him, and we caled. After."
        start = source.index("I folowed")
        end = source.index(". After.") + 1
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "book.csv"
            write_csv(path, [{
                "Text": "I followed him and we called.",
                "Start Location": start, "End Location": end, "chapter": 1,
            }])
            spell = FakeSpellChecker(candidates={
                "folowed": {"followed"}, "caled": {"called"}
            })
            edits, complex_edits, spans = build_reference_edits(source, path, spell)
        self.assertEqual([(x["source"], x["target"], x["eligibility"]) for x in edits], [
            ("folowed", "followed", "eligible"), ("caled", "called", "eligible")
        ])
        self.assertEqual(complex_edits, [])
        self.assertEqual(spans, [(start, end)])

    def test_stage_a_scope_filters_short_capitalized_and_known_words(self):
        source = "al Wel cal Tel folowed."
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "book.csv"
            write_csv(path, [{
                "Text": "all Well call Tell followed.",
                "Start Location": 0, "End Location": len(source), "chapter": 1,
            }])
            spell = FakeSpellChecker(
                known={"cal"}, candidates={"folowed": {"followed"}}
            )
            edits, _, _ = build_reference_edits(source, path, spell)
        by_pair = {(x["source"], x["target"]): x["eligibility"] for x in edits}
        self.assertEqual(by_pair[("al", "all")], "shorter_than_3_characters")
        self.assertEqual(by_pair[("Wel", "Well")], "capitalized_or_mixed_case")
        self.assertEqual(by_pair[("cal", "call")], "source_is_dictionary_known")
        self.assertEqual(by_pair[("Tel", "Tell")], "capitalized_or_mixed_case")
        self.assertEqual(by_pair[("folowed", "followed")], "eligible")

    def test_token_count_changes_are_reported_not_scored_as_word_corrections(self):
        source = "The gudcop arrived."
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "book.csv"
            write_csv(path, [{
                "Text": "The good cop arrived.",
                "Start Location": 0, "End Location": len(source), "chapter": 2,
            }])
            edits, complex_edits, _ = build_reference_edits(source, path)
        self.assertEqual(edits, [])
        self.assertEqual(len(complex_edits), 1)
        self.assertEqual(complex_edits[0]["source_words"], ["gudcop"])
        self.assertEqual(complex_edits[0]["reference_words"], ["good", "cop"])

    def test_score_uses_exact_offset_and_replacement(self):
        gold = [
            {"offset": 10, "target": "followed", "source": "folowed", "length": 7},
            {"offset": 20, "target": "called", "source": "caled", "length": 5},
        ]
        predictions = [
            {"offset": 10, "replacement": "followed"},
            {"offset": 30, "replacement": "wall"},
        ]
        result = score(gold, predictions)
        self.assertEqual((result["true_positives"], result["false_positives"],
                          result["false_negatives"]), (1, 1, 1))
        self.assertEqual((result["precision"], result["recall"], result["f1"]),
                         (0.5, 0.5, 0.5))

    def test_invalid_source_offsets_fail_closed(self):
        source = "one sentence"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "book.csv"
            write_csv(path, [{
                "Text": source, "Start Location": 0,
                "End Location": len(source) + 1, "chapter": 1,
            }])
            with self.assertRaises(ValueError):
                build_reference_edits(source, path)


if __name__ == "__main__":
    unittest.main(verbosity=2)
