import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from book_text_preprocessing import (
    normalize_em_dash_quote_spacing,
    preprocess_book_text,
    prepare_chapter_book_file,
    correct_obvious_typos,
)


class FakeSpellChecker:
    def __init__(self, candidates=None, frequencies=None, known=()):
        self._candidates = candidates or {}
        self._frequencies = frequencies or {}
        self._known = set(known)

    def known(self, words):
        return {word for word in words if word in self._known}

    def candidates(self, word):
        return self._candidates.get(word, set())

    def word_usage_frequency(self, word):
        return self._frequencies.get(word, 0.0)


class BookTextPreprocessingTests(unittest.TestCase):
    def test_opening_quote_dash_is_separated(self):
        self.assertEqual(normalize_em_dash_quote_spacing("shrug—“they continued"),
                         "shrug — “they continued")

    def test_closing_quote_dash_is_separated(self):
        self.assertEqual(normalize_em_dash_quote_spacing("hers”—pointing away"),
                         "hers” — pointing away")

    def test_existing_spaces_are_not_duplicated(self):
        text = "hers” — pointing; shrug — “they"
        self.assertEqual(normalize_em_dash_quote_spacing(text), text)

    def test_only_quote_adjacent_em_dashes_are_changed(self):
        text = "word—word and word — word"
        self.assertEqual(normalize_em_dash_quote_spacing(text), text)

    def test_normalization_is_idempotent(self):
        first = normalize_em_dash_quote_spacing("shrug—“they”—pointing")
        self.assertEqual(normalize_em_dash_quote_spacing(first), first)

    def test_clear_one_edit_typo_is_corrected(self):
        spell = FakeSpellChecker(
            candidates={"folowed": {"followed", "folded"}},
            frequencies={"followed": 0.002, "folded": 0.0001},
        )
        corrected, changes = correct_obvious_typos(
            "the witness folowed him.", spellchecker=spell
        )
        self.assertEqual(corrected, "the witness followed him.")
        self.assertEqual(changes[0]["original"], "folowed")
        self.assertEqual(changes[0]["replacement"], "followed")
        self.assertIn("witness folowed him", changes[0]["context"])

    def test_ambiguous_candidates_are_not_corrected(self):
        spell = FakeSpellChecker(
            candidates={"wrold": {"world", "would"}},
            frequencies={"world": 0.001, "would": 0.0008},
        )
        corrected, changes = correct_obvious_typos(
            "a wrold of difference", spellchecker=spell
        )
        self.assertEqual(corrected, "a wrold of difference")
        self.assertEqual(changes, [])

    def test_short_titlecase_and_protected_words_are_untouched(self):
        spell = FakeSpellChecker(
            candidates={"cal": {"call"}, "borlu": {"borla"}, "beszel": {"bezel"}},
            frequencies={"call": 0.01, "borla": 0.0001, "bezel": 0.002},
        )
        corrected, changes = correct_obvious_typos(
            "cal Borlu and beszel", vocabulary=["beszel"], spellchecker=spell
        )
        self.assertEqual(corrected, "cal Borlu and beszel")
        self.assertEqual(changes, [])

    def test_optional_vocabulary_file_protects_invented_terms(self):
        spell = FakeSpellChecker(
            candidates={"ulqoma": {"qoma"}},
            frequencies={"qoma": 0.001},
        )
        with tempfile.TemporaryDirectory() as directory:
            vocab = Path(directory) / "vocabulary.txt"
            vocab.write_text("ulqoma # invented place\n", encoding="utf-8")
            corrected, changes = correct_obvious_typos(
                "the ulqoma district", vocabulary_path=vocab, spellchecker=spell
            )
        self.assertEqual(corrected, "the ulqoma district")
        self.assertEqual(changes, [])

    def test_pipeline_order_and_idempotence(self):
        spell = FakeSpellChecker(
            candidates={"folowed": {"followed"}},
            frequencies={"followed": 0.002},
        )
        original = "The man folowed—“the route.”"
        processed, report = preprocess_book_text(original, spellchecker=spell)
        self.assertEqual(processed, "The man followed — “the route.”")
        self.assertEqual(report["dash_quote_spacing_changes"], 1)
        self.assertEqual(len(report["typo_corrections"]), 1)
        repeated, report_again = preprocess_book_text(processed, spellchecker=spell)
        self.assertEqual(repeated, processed)
        self.assertEqual(report_again["typo_corrections"], [])
        self.assertEqual(report_again["dash_quote_spacing_changes"], 0)

    def test_file_copy_preserves_source_and_writes_audit_report(self):
        spell = FakeSpellChecker(
            candidates={"folowed": {"followed"}},
            frequencies={"followed": 0.002},
        )
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.txt"
            output = Path(directory) / "Working_files" / "Book" / "Chapter_Book.txt"
            source.write_text("the folowed path—“ahead.”", encoding="utf-8")
            result = prepare_chapter_book_file(source, output, spellchecker=spell)
            self.assertEqual(Path(result), output)
            self.assertEqual(source.read_text(encoding="utf-8"),
                             "the folowed path—“ahead.”")
            self.assertEqual(output.read_text(encoding="utf-8"),
                             "the followed path — “ahead.”")
            report = json.loads(
                Path(str(output) + ".preprocessing.json").read_text(encoding="utf-8")
            )
            self.assertEqual(report["typo_corrections"][0]["replacement"], "followed")


if __name__ == "__main__":
    unittest.main(verbosity=2)
