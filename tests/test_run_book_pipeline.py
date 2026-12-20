from __future__ import annotations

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
                "epub_to_txt.py", "modernbooknlp_process.py", "modernbooknlp_to_csv.py",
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
            self.assertEqual(captured[2][1], str(root / "modernbooknlp_to_csv.py"))
            self.assertNotIn("--input-text", captured[2])
            self.assertIn("--modernbooknlp-dir", captured[2])
            self.assertEqual(captured[3][1], str(root / "assign_voices.py"))
            self.assertEqual(captured[4][1], str(root / "voxnovel_incremental.py"))
            self.assertEqual(captured[5][1], str(root / "assemble_voxnovel_incremental.py"))
            self.assertIn("Example Book", captured[5])
            self.assertIn("Example Author", captured[5])


if __name__ == "__main__":
    unittest.main()
