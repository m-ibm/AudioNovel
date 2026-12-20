from __future__ import annotations

import unittest

import epub_to_txt as extractor


class EpubToTxtNormalizationTests(unittest.TestCase):
    def test_spaces_em_dash_before_opening_quote(self) -> None:
        self.assertEqual(
            extractor.space_em_dash_before_opening_quote('And—“Look,”'),
            'And — “Look,”',
        )
        self.assertEqual(
            extractor.space_em_dash_before_opening_quote('And —“Look,”'),
            'And — “Look,”',
        )
        self.assertEqual(
            extractor.space_em_dash_before_opening_quote('He paused—then left.'),
            'He paused—then left.',
        )
        self.assertEqual(
            extractor.space_em_dash_before_opening_quote('“Wait”—she said.'),
            '“Wait”—she said.',
        )

    def test_em_dash_rule_preserves_existing_spaces_and_paragraphs(self) -> None:
        text = 'Before paragraph.\n\u00a0\nAnd—“Look,”'
        self.assertEqual(
            extractor.space_em_dash_before_opening_quote(text),
            'Before paragraph.\n\u00a0\nAnd — “Look,”',
        )


if __name__ == "__main__":
    unittest.main()
