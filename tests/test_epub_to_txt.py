from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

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

    def test_phase1_applies_spacing_to_extracted_chapter_files(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            chapter_dir = Path(temp)
            chapter = chapter_dir / "chapter_0.txt"
            chapter.write_text('And—“Look,”', encoding="utf-8")

            count, banner_removed = extractor.normalize_extracted_chapters(
                chapter_dir, None, None
            )

            self.assertEqual(count, 1)
            self.assertFalse(banner_removed)
            self.assertEqual(chapter.read_text(encoding="utf-8"), 'And — “Look,”')

    def test_em_dash_rule_preserves_existing_spaces_and_paragraphs(self) -> None:
        text = 'Before paragraph.\n\u00a0\nAnd—“Look,”'
        self.assertEqual(
            extractor.space_em_dash_before_opening_quote(text),
            'Before paragraph.\n\u00a0\nAnd — “Look,”',
        )


if __name__ == "__main__":
    unittest.main()
