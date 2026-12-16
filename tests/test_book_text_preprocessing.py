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
    DictionaryUnionSpellChecker,
    _is_apostrophe_fragment,
    _is_hyphen_fragment,
)


class FakeSpellChecker:
    def __init__(self, candidates=None, known=()):
        self._candidates = candidates or {}
        self._known = set(known)

    def known(self, words):
        return {word for word in words if word in self._known}

    def candidates(self, word):
        return self._candidates.get(word, set())

    def word_usage_frequency(self, word):
        return 0.0


class FakeToken:
    def __init__(self, text, idx, pos, tag=""):
        self.text = text
        self.idx = idx
        self.pos_ = pos
        self.tag_ = tag


class FakeNLP:
    """Deterministic POS fixture; production uses en_core_web_sm."""
    def __init__(self, candidate_pos=None, to_tag="IN"):
        self.candidate_pos = candidate_pos or {}
        self.to_tag = to_tag

    def __call__(self, text):
        import re
        tokens = []
        for match in re.finditer(r"[A-Za-z]+|[^\w\s]", text):
            word = match.group(0)
            lower = word.casefold()
            if lower in self.candidate_pos:
                pos = self.candidate_pos[lower]
            elif lower in {"i", "you", "we", "they", "he", "she", "it"}:
                pos = "PRON"
            elif lower in {"the", "a", "an", "this", "that"}:
                pos = "DET"
            elif lower in {"to", "in", "on", "at", "of", "with", "from"}:
                pos = "ADP"
            elif word.isalpha():
                pos = "NOUN"
            else:
                pos = "PUNCT"
            tag = self.to_tag if lower == "to" else ""
            tokens.append(FakeToken(word, match.start(), pos, tag))
        return tokens

    def pipe(self, texts, batch_size=64):
        return [self(text) for text in texts]


class BookTextPreprocessingTests(unittest.TestCase):
    def test_apostrophe_fragments_are_detected_but_possessives_are_not(self):
        import re
        for value in ("couldn't", "isn’t", "shouldn’t"):
            matches = list(re.finditer(r"[A-Za-z]+", value))
            fragments = [m for m in matches if m.group().isalpha()]
            self.assertTrue(_is_apostrophe_fragment(value, fragments[0].start(), fragments[0].end()))
            self.assertTrue(_is_apostrophe_fragment(value, fragments[1].start(), fragments[1].end()))
        possessive = "dogs' collars"
        dog = re.search(r"dogs", possessive)
        self.assertFalse(_is_apostrophe_fragment(possessive, dog.start(), dog.end()))

    def test_hyphenated_fragments_are_detected(self):
        text = "bric-a-brac describ-able glad-handers standalone"
        import re
        matches = list(re.finditer(r"[A-Za-z]+", text))
        hyphenated = [m.group() for m in matches
                      if _is_hyphen_fragment(text, m.start(), m.end())]
        self.assertEqual(hyphenated, [
            "bric", "a", "brac", "describ", "able", "glad", "handers"
        ])
        standalone = re.search(r"standalone", text)
        self.assertFalse(_is_hyphen_fragment(text, standalone.start(), standalone.end()))

    def test_hyphenated_fragments_never_reach_stage_a_spellchecker(self):
        class TrackingSpellChecker(FakeSpellChecker):
            def __init__(self):
                super().__init__(candidates={
                    "bric": {"brick"}, "describ": {"describe"},
                    "handers": {"handlers"}, "folowed": {"followed"},
                })
                self.lookups = []

            def known(self, words):
                self.lookups.extend(words)
                return super().known(words)

            def candidates(self, word):
                self.lookups.append(word)
                return super().candidates(word)

        spell = TrackingSpellChecker()
        corrected, changes = correct_obvious_typos(
            "I found bric-a-brac, describ-able glad-handers; I folowed him.",
            spellchecker=spell, pos_tagger=FakeNLP({"followed": "VERB"})
        )
        self.assertIn("bric-a-brac", corrected)
        self.assertIn("describ-able", corrected)
        self.assertIn("glad-handers", corrected)
        self.assertIn("I followed him.", corrected)
        self.assertEqual([c["original"] for c in changes], ["folowed"])
        self.assertNotIn("bric", spell.lookups)
        self.assertNotIn("describ", spell.lookups)
        self.assertNotIn("handers", spell.lookups)

    def test_contraction_fragments_never_reach_spellchecker(self):
        class TrackingSpellChecker(FakeSpellChecker):
            def __init__(self):
                super().__init__(candidates={"couldn": {"could", "couldn"}})
                self.lookups = []

            def known(self, words):
                self.lookups.extend(words)
                return set()

            def candidates(self, word):
                self.lookups.append(word)
                return super().candidates(word)

        spell = TrackingSpellChecker()
        corrected, changes = correct_obvious_typos(
            "I couldn't go.", spellchecker=spell, pos_tagger=FakeNLP()
        )
        self.assertEqual(corrected, "I couldn't go.")
        self.assertEqual(changes, [])
        self.assertNotIn("couldn", spell.lookups)
        self.assertNotIn("t", spell.lookups)

    def test_union_spellchecker_combines_known_words_and_deduplicates_candidates(self):
        us = FakeSpellChecker(
            candidates={"speling": {"spelling", "spieling"}},
            known={"color"},
        )
        gb = FakeSpellChecker(
            candidates={"speling": {"spelling", "spilling"}},
            known={"colour"},
        )
        combined = DictionaryUnionSpellChecker([us, gb])
        self.assertEqual(combined.known(["color", "colour", "colur"]), {"color", "colour"})
        self.assertEqual(combined.candidates("speling"),
                         {"spelling", "spieling", "spilling"})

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

    def test_short_word_tel_is_corrected_by_expected_pos(self):
        spell = FakeSpellChecker(candidates={"tel": {"tell", "ten"}})
        nlp = FakeNLP({"tell": "VERB", "ten": "NUM"})
        corrected, changes = correct_obvious_typos(
            "I tel him the story.", spellchecker=spell, pos_tagger=nlp
        )
        self.assertEqual(corrected, "I tell him the story.")
        self.assertEqual(changes[0]["expected_pos"], ["VERB"])
        self.assertEqual(changes[0]["original"], "tel")

    def test_short_word_cal_is_corrected_by_expected_pos(self):
        spell = FakeSpellChecker(candidates={"cal": {"call", "can"}})
        nlp = FakeNLP({"call": "VERB", "can": "AUX"})
        corrected, changes = correct_obvious_typos(
            "They cal the guard.", spellchecker=spell, pos_tagger=nlp
        )
        self.assertEqual(corrected, "They call the guard.")
        self.assertEqual(len(changes), 1)

    def test_prepositional_to_does_not_force_a_verb_candidate(self):
        spell = FakeSpellChecker(candidates={"cal": {"call"}})
        nlp = FakeNLP({"call": "VERB"}, to_tag="IN")
        corrected, changes = correct_obvious_typos(
            "She walked to cal.", spellchecker=spell, pos_tagger=nlp
        )
        self.assertEqual(corrected, "She walked to cal.")
        self.assertEqual(changes, [])

    def test_infinitive_to_allows_a_verb_candidate(self):
        spell = FakeSpellChecker(candidates={"cal": {"call"}})
        nlp = FakeNLP({"call": "VERB"}, to_tag="TO")
        corrected, changes = correct_obvious_typos(
            "I want to cal him.", spellchecker=spell, pos_tagger=nlp
        )
        self.assertEqual(corrected, "I want to call him.")
        self.assertEqual(len(changes), 1)

    def test_same_pos_candidates_remain_ambiguous(self):
        spell = FakeSpellChecker(candidates={"tel": {"tell", "telt"}})
        nlp = FakeNLP({"tell": "VERB", "telt": "VERB"})
        corrected, changes = correct_obvious_typos(
            "I tel him.", spellchecker=spell, pos_tagger=nlp
        )
        self.assertEqual(corrected, "I tel him.")
        self.assertEqual(changes, [])

    def test_no_strong_contextual_pos_means_no_correction(self):
        spell = FakeSpellChecker(candidates={"folowed": {"followed"}})
        nlp = FakeNLP({"followed": "VERB"})
        corrected, changes = correct_obvious_typos(
            "The witness folowed him.", spellchecker=spell, pos_tagger=nlp
        )
        self.assertEqual(corrected, "The witness folowed him.")
        self.assertEqual(changes, [])

    def test_known_valid_word_is_not_examined(self):
        spell = FakeSpellChecker(candidates={"form": {"from"}}, known={"form"})
        corrected, changes = correct_obvious_typos(
            "I form the room.", spellchecker=spell, pos_tagger=FakeNLP({"from": "ADP"})
        )
        self.assertEqual(corrected, "I form the room.")
        self.assertEqual(changes, [])

    def test_capitalized_and_protected_words_are_untouched(self):
        spell = FakeSpellChecker(candidates={"borlu": {"borla"}, "beszel": {"bezel"}})
        corrected, changes = correct_obvious_typos(
            "I saw Borlu and beszel.", vocabulary=["beszel"],
            spellchecker=spell, pos_tagger=FakeNLP({"borla": "VERB", "bezel": "VERB"})
        )
        self.assertEqual(corrected, "I saw Borlu and beszel.")
        self.assertEqual(changes, [])

    def test_optional_vocabulary_file_protects_invented_terms(self):
        spell = FakeSpellChecker(candidates={"ulqoma": {"qoma"}})
        with tempfile.TemporaryDirectory() as directory:
            vocab = Path(directory) / "vocabulary.txt"
            vocab.write_text("ulqoma # invented place\n", encoding="utf-8")
            corrected, changes = correct_obvious_typos(
                "I saw ulqoma.", vocabulary_path=vocab, spellchecker=spell,
                pos_tagger=FakeNLP({"qoma": "VERB"})
            )
        self.assertEqual(corrected, "I saw ulqoma.")
        self.assertEqual(changes, [])

    def test_pipeline_order_idempotence_and_valid_word_scope_log(self):
        spell = FakeSpellChecker(candidates={"folowed": {"followed"}})
        nlp = FakeNLP({"followed": "VERB"})
        original = "I folowed—“the route.”"
        processed, report = preprocess_book_text(
            original, spellchecker=spell, pos_tagger=nlp,
            correction_strategy="stage_a",
        )
        self.assertEqual(processed, "I followed — “the route.”")
        self.assertEqual(report["dash_quote_spacing_changes"], 1)
        self.assertEqual(len(report["typo_corrections"]), 1)
        self.assertIn("valid_word_substitution_errors", report["limitations"])
        repeated, report_again = preprocess_book_text(
            processed, spellchecker=spell, pos_tagger=nlp,
            correction_strategy="stage_a",
        )
        self.assertEqual(repeated, processed)
        self.assertEqual(report_again["typo_corrections"], [])
        self.assertEqual(report_again["dash_quote_spacing_changes"], 0)

    def test_file_copy_preserves_source_and_writes_audit_report(self):
        spell = FakeSpellChecker(candidates={"folowed": {"followed"}})
        nlp = FakeNLP({"followed": "VERB"})
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.txt"
            output = Path(directory) / "Working_files" / "Book" / "Chapter_Book.txt"
            source.write_text("I folowed the path—“ahead.”", encoding="utf-8")
            result = prepare_chapter_book_file(
                source, output, spellchecker=spell, pos_tagger=nlp,
                correction_strategy="stage_a",
            )
            self.assertEqual(Path(result), output)
            self.assertEqual(source.read_text(encoding="utf-8"),
                             "I folowed the path—“ahead.”")
            self.assertEqual(output.read_text(encoding="utf-8"),
                             "I followed the path — “ahead.”")
            report = json.loads(
                Path(str(output) + ".preprocessing.json").read_text(encoding="utf-8")
            )
            self.assertEqual(report["typo_corrections"][0]["replacement"], "followed")
            self.assertGreater(report["typo_correction_stats"]["tokens_scanned"], 0)



    def test_production_qwen_strategy_uses_unfiltered_candidate_ranking(self):
        spell = FakeSpellChecker(candidates={"folowed": {"followed"}}, known={"al", "i"})
        class FakeRanker:
            def __call__(self, case):
                self.case = case
                return "followed"

        ranker = FakeRanker()
        corrected, report = preprocess_book_text(
            "I folowed the route; al waited.",
            spellchecker=spell,
            correction_strategy="qwen_unfiltered",
            qwen_ranker=ranker,
        )
        self.assertEqual(corrected, "I followed the route; al waited.")
        self.assertEqual(report["correction_strategy"], "qwen_unfiltered")
        self.assertFalse(report["typo_correction_stats"]["pos_filter_applied"])
        self.assertEqual(report["typo_correction_stats"]["candidate_positions"], 1)
        self.assertGreater(
            report["typo_correction_stats"]["short_tokens_dictionary_known_skipped"], 0
        )
        self.assertEqual(
            report["typo_correction_stats"]["short_word_completion_requests"], 0
        )
        self.assertEqual(report["typo_corrections"][0]["method"], "qwen3_unfiltered_stage_b")
        self.assertEqual(ranker.case["candidates"], ["followed"])

    def test_error_checking_is_disabled_by_default(self):
        from unittest.mock import patch

        with patch.dict("os.environ", {"VOXNOVEL_ERROR_CHECKING": "0"}):
            corrected, report = preprocess_book_text("I folowed him.")
        self.assertEqual(corrected, "I folowed him.")
        self.assertEqual(report["correction_strategy"], "disabled")
        self.assertFalse(report["error_checking_enabled"])
        self.assertIn("VOXNOVEL_ERROR_CHECKING=1", report["typo_correction_stats"]["reason"])

    def test_requested_qwen_missing_warns_and_does_not_fall_back_to_stage_a(self):
        from unittest.mock import patch
        import contextlib
        import io

        spell = FakeSpellChecker(candidates={"folowed": {"followed"}})
        nlp = FakeNLP({"followed": "VERB"})
        stderr = io.StringIO()
        with patch.dict("os.environ", {"VOXNOVEL_ERROR_CHECKING": "1"}), patch(
            "local_qwen_correction.ollama_model_available",
            return_value=(False, "Ollama server is offline"),
        ), contextlib.redirect_stderr(stderr):
            corrected, report = preprocess_book_text(
                "I folowed him.", spellchecker=spell, pos_tagger=nlp,
            )
        self.assertEqual(corrected, "I folowed him.")
        self.assertEqual(report["correction_strategy"], "qwen_unavailable")
        self.assertTrue(report["error_checking_enabled"])
        self.assertIn("ollama pull qwen3:8b", stderr.getvalue())
        self.assertIn("There is no Stage A fallback", stderr.getvalue())

    def test_short_completion_only_runs_for_dictionary_unknown_short_tokens(self):
        from local_qwen_correction import correct_with_local_qwen

        class TrackingShortCompleter:
            def __init__(self):
                self.targets = []
            def __call__(self, target):
                self.targets.append(target["original"])
                return "ox"

        spell = FakeSpellChecker(
            candidates={"folowed": {"followed"}},
            known={"he", "a", "ox"},
        )
        completer = TrackingShortCompleter()
        corrected, predictions, details = correct_with_local_qwen(
            "He saw a x. I folowed him.",
            spellchecker=spell,
            ranker=lambda case: "followed",
            short_word_corrector=completer,
        )
        self.assertEqual(completer.targets, ["x"])
        self.assertEqual(corrected, "He saw a ox. I followed him.")
        self.assertEqual(details["short_tokens_dictionary_known_skipped"], 2)
        self.assertEqual(details["short_word_completion_requests"], 1)
        self.assertEqual(details["short_word_completion_corrections"], 1)
        self.assertEqual(
            [item["method"] for item in predictions],
            ["qwen3_unfiltered_stage_b", "qwen3_short_completion"],
        )

if __name__ == "__main__":
    unittest.main(verbosity=2)
