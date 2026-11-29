"""Unit tests for Method B XTTS chunk planning."""
from __future__ import annotations

import unittest

import torch

from voxnovel_chunking import (
    greedy_token_chunks,
    padded_text_if_fits,
    punctuation_pause_ms,
    split_oversized_sentence,
    trim_trailing_silence,
)


def word_token_count(text: str) -> int:
    return len(text.split())


class GreedyTokenChunkTests(unittest.TestCase):
    def test_greedily_packs_complete_sentences(self):
        self.assertEqual(
            greedy_token_chunks(["One two.", "Three four.", "Five six."], word_token_count, 4),
            ["One two. Three four.", "Five six."],
        )

    def test_short_sentences_stay_together_in_one_turn(self):
        self.assertEqual(
            greedy_token_chunks(["Yeah.", "Chewers."], word_token_count, 10),
            ["Yeah. Chewers."],
        )

    def test_oversized_sentence_splits_at_word_boundaries_and_preserves_order(self):
        chunks = greedy_token_chunks(
            ["A short one.", "one two three four five six seven"], word_token_count, 4
        )
        self.assertEqual(chunks, ["A short one.", "one two three four", "five six seven"])
        self.assertEqual(" ".join(chunks), "A short one. one two three four five six seven")
        self.assertTrue(all(word_token_count(chunk) <= 4 for chunk in chunks))

    def test_single_word_over_budget_fails_explicitly(self):
        with self.assertRaisesRegex(ValueError, "single word"):
            split_oversized_sentence("oversized", lambda _: 5, 4)

    def test_padding_is_used_only_when_padded_text_fits(self):
        text, padded, count = padded_text_if_fits(
            "Yeah. Chewers.", "I am continuing.", word_token_count, 8
        )
        self.assertTrue(padded)
        self.assertEqual(count, 5)
        self.assertIn("I am continuing", text)

        text, padded, count = padded_text_if_fits(
            "Yeah. Chewers.", "I am continuing clearly for this recording.", word_token_count, 5
        )
        self.assertFalse(padded)
        self.assertEqual(text, "Yeah. Chewers.")
        self.assertEqual(count, 2)

    def test_invalid_budget_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "positive"):
            greedy_token_chunks(["Sentence."], word_token_count, 0)


class PunctuationPauseTests(unittest.TestCase):
    def test_trailing_silence_is_trimmed_but_natural_tail_is_kept(self):
        sample_rate = 1000
        waveform = torch.zeros((1, 1000))
        waveform[:, 100:200] = 0.5
        trimmed = trim_trailing_silence(waveform, sample_rate, keep_ms=50, threshold=0.01)
        self.assertEqual(trimmed.shape[1], 250)
        self.assertTrue(torch.equal(trimmed[:, 0:100], waveform[:, 0:100]))
        self.assertTrue(torch.equal(trimmed[:, 100:200], waveform[:, 100:200]))

    def test_all_silent_audio_is_left_unchanged(self):
        waveform = torch.zeros((1, 300))
        self.assertIs(trim_trailing_silence(waveform, 1000), waveform)

    def test_pause_depends_on_preceding_punctuation(self):
        values = ["Done.", "Really?", "Stop!", "Wait…", "More;", "Maybe,", "cut here"]
        self.assertEqual([punctuation_pause_ms(value) for value in values], [320, 400, 400, 480, 240, 180, 160])

    def test_each_pause_category_can_be_overridden(self):
        overrides = {"ellipsis": 10, "question": 20, "exclamation": 30, "period": 40,
                     "semicolon": 50, "colon": 60, "comma": 70, "fallback": 80}
        values = ["Wait…", "Really?", "Stop!", "Done.", "More;", "Note:", "Maybe,", "cut here"]
        self.assertEqual([punctuation_pause_ms(value, overrides) for value in values],
                         [10, 20, 30, 40, 50, 60, 70, 80])


if __name__ == "__main__":
    unittest.main()
