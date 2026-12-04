"""Pure-function tests for the local XTTS padding listening experiment."""
from __future__ import annotations

import unittest

import torch

from voxnovel_chunking import trim_trailing_silence
from voxnovel_padding_experiment import (
    build_padding_variants,
    classify_fragment,
    insert_padding_before_question_mark,
    is_question,
    select_samples,
)


class PaddingPromptTests(unittest.TestCase):
    def test_question_detection_accepts_closing_quotes(self):
        self.assertTrue(is_question("Are you ready?"))
        self.assertTrue(is_question("“Are you ready?”"))
        self.assertTrue(is_question("Are you ready?'"))
        self.assertFalse(is_question("Are you ready."))

    def test_padding_is_inserted_before_question_mark_and_closing_quote(self):
        self.assertEqual(
            insert_padding_before_question_mark("“Are you ready?”", "I continued speaking."),
            "“Are you ready I continued speaking?”",
        )
        self.assertEqual(
            insert_padding_before_question_mark("Are you ready?'", "I continued speaking."),
            "Are you ready I continued speaking?'",
        )

    def test_padding_before_question_mark_requires_question(self):
        with self.assertRaisesRegex(ValueError, "terminal question"):
            insert_padding_before_question_mark("That is enough.", "I continued speaking.")

    def test_variants_include_question_final_only_for_questions(self):
        question = build_padding_variants("Are you sure?")
        self.assertEqual(
            list(question),
            ["current_after", "alternate_after", "question_final"],
        )
        self.assertTrue(question["current_after"].startswith("Are you sure? "))
        self.assertEqual(question["question_final"], "Are you sure I continued speaking?")

        statement = build_padding_variants("I am sure.")
        self.assertEqual(list(statement), ["current_after", "alternate_after"])

    def test_classification_uses_word_threshold_and_terminal_question_mark(self):
        self.assertEqual(classify_fragment("Are you sure?", 10), "short_question")
        self.assertEqual(classify_fragment("A longer declarative sentence with many words.", 5),
                         "long_statement")


class SilenceTrimTests(unittest.TestCase):
    def test_near_silence_trim_keeps_voiced_samples_and_short_natural_tail(self):
        waveform = torch.zeros((1, 1000))
        waveform[:, 100:200] = 0.25
        trimmed = trim_trailing_silence(waveform, sample_rate=1000, keep_ms=80)
        self.assertEqual(trimmed.shape[1], 280)
        self.assertTrue(torch.equal(trimmed[:, 100:200], waveform[:, 100:200]))


class SampleSelectionTests(unittest.TestCase):
    def test_category_selection_is_stratified_and_stable(self):
        candidates = [
            {"audio_id": "q1", "category": "short_question"},
            {"audio_id": "s1", "category": "short_statement"},
            {"audio_id": "q2", "category": "short_question"},
            {"audio_id": "lq1", "category": "long_question"},
            {"audio_id": "s2", "category": "short_statement"},
            {"audio_id": "ls1", "category": "long_statement"},
        ]
        selected = select_samples(candidates, samples_per_category=1)
        self.assertEqual([x["audio_id"] for x in selected], ["q1", "s1", "lq1", "ls1"])

    def test_explicit_audio_id_allowlist_bypasses_category_limit(self):
        candidates = [
            {"audio_id": "q1", "category": "short_question"},
            {"audio_id": "q2", "category": "short_question"},
        ]
        selected = select_samples(candidates, samples_per_category=1, only_audio_ids={"q1", "q2"})
        self.assertEqual([x["audio_id"] for x in selected], ["q1", "q2"])


if __name__ == "__main__":
    unittest.main()
