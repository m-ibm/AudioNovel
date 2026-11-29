"""Regression tests for XTTS's independent character and token budgets."""
import unittest

from voxnovel_chunking import greedy_token_chunks, padded_text_if_fits


def word_token_count(text: str) -> int:
    # Deliberately model a tokenizer where long words cost one BPE token.
    return len(text.split())


class XttsCharacterBudgetTests(unittest.TestCase):
    def test_splits_long_sentence_even_when_token_budget_fits(self):
        sentence = " ".join(["extraordinarilylongword"] * 14)
        chunks = greedy_token_chunks([sentence], word_token_count, max_tokens=350, max_chars=80)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk) <= 80 for chunk in chunks))
        self.assertEqual(" ".join(chunks), sentence)
        self.assertTrue(all(word_token_count(chunk) <= 350 for chunk in chunks))

    def test_keeps_complete_sentences_when_both_budgets_fit(self):
        chunks = greedy_token_chunks(
            ["First sentence.", "Second sentence."],
            word_token_count,
            max_tokens=20,
            max_chars=40,
        )
        self.assertEqual(chunks, ["First sentence. Second sentence."])

    def test_splits_before_character_limit_when_packing_sentences(self):
        chunks = greedy_token_chunks(
            ["A sentence with several words.", "Another sentence with several words."],
            word_token_count,
            max_tokens=100,
            max_chars=40,
        )
        self.assertEqual(len(chunks), 2)
        self.assertTrue(all(len(chunk) <= 40 for chunk in chunks))

    def test_rejects_single_word_that_cannot_fit_character_budget(self):
        with self.assertRaisesRegex(ValueError, "single word exceeds"):
            greedy_token_chunks(["x" * 25], word_token_count, max_tokens=10, max_chars=20)

    def test_padding_is_rejected_when_only_character_limit_is_exceeded(self):
        source = "A short source."
        padding = " ".join(["padding"] * 8)
        result, fits, _ = padded_text_if_fits(
            source, padding, word_token_count, max_tokens=100, max_chars=30
        )
        self.assertFalse(fits)
        self.assertEqual(result, source)

    def test_padding_is_allowed_when_both_limits_fit(self):
        result, fits, count = padded_text_if_fits(
            "Hello.", "Fine.", word_token_count, max_tokens=10, max_chars=20
        )
        self.assertTrue(fits)
        self.assertEqual(result, "Hello. Fine.")
        self.assertEqual(count, 2)


if __name__ == "__main__":
    unittest.main()
