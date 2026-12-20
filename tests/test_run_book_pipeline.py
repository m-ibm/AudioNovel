from __future__ import annotations

import csv
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import run_book_pipeline


class RunBookPipelineTests(unittest.TestCase):
    def test_dry_run_builds_ordered_commands_and_uses_epub_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name in (
                "epub_to_txt.py", "modernbooknlp_process.py", "modernbooknlp_to_csv.py", "generate_chapters.py",
                "assign_voices.py", "assign_kokoro_voices.py", "voxnovel_incremental.py", "assemble_voxnovel_incremental.py",
            ):
                (root / name).write_text("# placeholder\n", encoding="utf-8")
            epub = root / "source.epub"
            with zipfile.ZipFile(epub, "w") as archive:
                archive.writestr(
                    "META-INF/container.xml",
                    '<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
                    '<rootfiles><rootfile full-path="OEBPS/content.opf"/></rootfiles></container>',
                )
                archive.writestr(
                    "OEBPS/content.opf",
                    '<package xmlns="http://www.idpf.org/2007/opf" '
                    'xmlns:dc="http://purl.org/dc/elements/1.1/">'
                    '<metadata><dc:title>Example Book</dc:title><dc:creator>Example Author</dc:creator>'
                    '</metadata></package>',
                )

            captured: list[list[str]] = []
            def fake_run(command, cwd, check):
                captured.append([str(item) for item in command])

            argv = [
                "run_book_pipeline.py", str(epub),
                "--phase1-python", sys.executable,
                "--modernbooknlp-python", sys.executable,
                "--tts-python", sys.executable,
                "--dry-run",
                "--gender-override", "Narrator=Male",
                "--voice-override", "Narrator=voice_profile_1",
            ]
            with patch.object(run_book_pipeline, "ROOT", root), \
                 patch("sys.argv", argv), \
                 patch("subprocess.run", side_effect=fake_run):
                self.assertEqual(run_book_pipeline.main(), 0)

            self.assertEqual(captured, [])  # A dry run never invokes subprocesses.

            # Re-run without --dry-run but keep subprocesses mocked to inspect order and args.
            argv.remove("--dry-run")
            with patch.object(run_book_pipeline, "ROOT", root), \
                 patch("sys.argv", argv), \
                 patch("subprocess.run", side_effect=fake_run):
                self.assertEqual(run_book_pipeline.main(), 0)

            self.assertEqual(len(captured), 6)
            self.assertEqual(captured[0][1], str(root / "epub_to_txt.py"))
            self.assertEqual(captured[1][1], str(root / "modernbooknlp_process.py"))
            self.assertIn("--epub", captured[1])
            self.assertEqual(captured[1][captured[1].index("--epub") + 1], str(epub))
            self.assertEqual(captured[2][1], str(root / "modernbooknlp_to_csv.py"))
            self.assertIn("--input-text", captured[2])
            self.assertEqual(captured[2][captured[2].index("--input-text") + 1],
                             str(root / "Working_files/Book/Chapter_Book.txt"))
            self.assertIn("--modernbooknlp-dir", captured[2])
            self.assertEqual(captured[3][1], str(root / "assign_voices.py"))
            self.assertEqual(captured[4][1], str(root / "voxnovel_incremental.py"))
            self.assertEqual(captured[5][1], str(root / "assemble_voxnovel_incremental.py"))
            self.assertIn("Example Book", captured[5])
            self.assertIn("Example Author", captured[5])

    def test_skip_modernbooknlp_allows_reusing_artifacts_without_chapter_sidecar(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name in (
                "epub_to_txt.py", "modernbooknlp_process.py", "modernbooknlp_to_csv.py", "generate_chapters.py",
                "assign_voices.py", "assign_kokoro_voices.py", "voxnovel_incremental.py",
                "assemble_voxnovel_incremental.py",
            ):
                (root / name).write_text("# placeholder\n", encoding="utf-8")
            epub = root / "source.epub"
            with zipfile.ZipFile(epub, "w") as archive:
                archive.writestr(
                    "META-INF/container.xml",
                    '<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
                    '<rootfiles><rootfile full-path="OEBPS/content.opf"/></rootfiles></container>',
                )
                archive.writestr(
                    "OEBPS/content.opf",
                    '<package xmlns="http://www.idpf.org/2007/opf" '
                    'xmlns:dc="http://purl.org/dc/elements/1.1/">'
                    '<metadata><dc:title>Example</dc:title></metadata></package>',
                )
            (root / "Working_files/Book").mkdir(parents=True)
            (root / "Working_files/Book/Chapter_Book.txt").write_text("Book", encoding="utf-8")
            modern = root / "Working_files/ModernBookNLP"
            modern.mkdir(parents=True)
            for suffix in ("tokens", "entities", "quotes"):
                (modern / f"Book.{suffix}").write_text("header\n", encoding="utf-8")
            book_csv = root / "Working_files/Book/book.csv"
            with book_csv.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["Text", "Speaker", "audio_id", "language", "voice_actor"])
                writer.writeheader()
                writer.writerow({"Text": "hello", "Speaker": "Narrator", "audio_id": "a1", "language": "en", "voice_actor": "voice"})

            argv = [
                "run_book_pipeline.py", str(epub),
                "--phase1-python", sys.executable,
                "--modernbooknlp-python", sys.executable,
                "--tts-python", sys.executable,
                "--skip-text-extraction", "--skip-modernbooknlp", "--skip-csv-export",
                "--skip-voice-assignment", "--skip-audio-generation", "--skip-assembly", "--allow-missing-manifest",
            ]
            # When CSV export is skipped too, the existing book.csv already
            # contains chapter assignments; the sidecar is not required.
            with patch.object(run_book_pipeline, "ROOT", root), patch("sys.argv", argv):
                self.assertEqual(run_book_pipeline.main(), 0)
            self.assertFalse((modern / "Book.chapters.tsv").exists())


if __name__ == "__main__":
    unittest.main()
