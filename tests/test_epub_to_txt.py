from __future__ import annotations

import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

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

    def test_toc_flattener_keeps_leaf_chapter_names_not_parent_parts(self) -> None:
        toc = [
            (
                SimpleNamespace(title="Part One", href="part1.xhtml"),
                [
                    SimpleNamespace(title="Chapter One", href="chapter1.xhtml"),
                    SimpleNamespace(title="Chapter Two: The Crossing", href="chapter2.xhtml"),
                ],
            ),
            (
                SimpleNamespace(title="Part Two", href="part2.xhtml"),
                [
                    SimpleNamespace(title="Chapter Three", href="chapter3.xhtml"),
                ],
            ),
        ]
        self.assertEqual(
            extractor.flatten_epub_toc_leaf_titles(toc),
            [
                "Chapter One",
                "Chapter Two: The Crossing",
                "Chapter Three",
            ],
        )

    def test_chapter_title_preserves_complete_epub_label_and_normalizes_numeric(self) -> None:
        self.assertEqual(
            extractor.normalize_epub_chapter_title("Chapter Twenty-Nine", 29),
            ("Chapter Twenty-Nine", "Chapter Twenty-Nine"),
        )
        self.assertEqual(
            extractor.normalize_epub_chapter_title("29", 29),
            ("Chapter 29", ""),
        )
        self.assertEqual(
            extractor.normalize_epub_chapter_title("Chapter 29", 29),
            ("Chapter 29", ""),
        )

    def test_source_epub_toc_is_written_as_chapter_metadata(self) -> None:
        fake_epub = types.ModuleType("ebooklib.epub")
        fake_epub.read_epub = lambda _path: SimpleNamespace(toc=[
            SimpleNamespace(title="Chapter One"),
            SimpleNamespace(title="Chapter Two: The Crossing"),
        ])
        fake_ebooklib = types.ModuleType("ebooklib")
        fake_ebooklib.epub = fake_epub

        with patch.dict(sys.modules, {
            "ebooklib": fake_ebooklib,
            "ebooklib.epub": fake_epub,
        }):
            rows = extractor.read_epub_chapter_metadata(Path("book.epub"), 2)

        self.assertEqual(rows, [
            {
                "chapter": 1,
                "chapter_title": "Chapter One",
                "heading_text": "Chapter One",
            },
            {
                "chapter": 2,
                "chapter_title": "Chapter Two: The Crossing",
                "heading_text": "Chapter Two: The Crossing",
            },
        ])

    def test_toc_count_mismatch_does_not_infer_titles_from_text(self) -> None:
        fake_epub = types.ModuleType("ebooklib.epub")
        fake_epub.read_epub = lambda _path: SimpleNamespace(toc=[
            SimpleNamespace(title="Part One"),
            SimpleNamespace(title="Chapter One"),
        ])
        fake_ebooklib = types.ModuleType("ebooklib")
        fake_ebooklib.epub = fake_epub

        with patch.dict(sys.modules, {
            "ebooklib": fake_ebooklib,
            "ebooklib.epub": fake_epub,
        }):
            rows = extractor.read_epub_chapter_metadata(Path("book.epub"), 1)

        self.assertEqual(rows, [{
            "chapter": 1,
            "chapter_title": "Chapter 1",
            "heading_text": "",
        }])


if __name__ == "__main__":
    unittest.main()
