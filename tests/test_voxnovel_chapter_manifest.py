from __future__ import annotations

import hashlib
import tempfile
import unittest
import wave
from pathlib import Path

from voxnovel_incremental import backfill_manifest_chapter_metadata


class ChapterManifestBackfillTests(unittest.TestCase):
    def create_wav(self, path: Path) -> str:
        path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(path), "wb") as audio:
            audio.setnchannels(1)
            audio.setsampwidth(2)
            audio.setframerate(24000)
            audio.writeframes(b"\x00\x00" * 240)
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def test_updates_chapter_metadata_without_changing_fingerprint_or_wav(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            wav_path = root / "audio_0_1.wav"
            digest = self.create_wav(wav_path)
            manifest_rows = {
                "audio_0_1": {
                    "status": "generated",
                    "fingerprint": "old-audio-fingerprint",
                    "wav_sha256": digest,
                }
            }
            book_rows = [{
                "audio_id": "audio_0_1",
                "chapter": 2,
                "chapter_title": "Chapter 2",
            }]

            updated = backfill_manifest_chapter_metadata(book_rows, manifest_rows, root)

            self.assertEqual(updated, 1)
            self.assertEqual(manifest_rows["audio_0_1"]["chapter"], 2)
            self.assertEqual(manifest_rows["audio_0_1"]["chapter_title"], "Chapter 2")
            self.assertEqual(manifest_rows["audio_0_1"]["fingerprint"], "old-audio-fingerprint")
            self.assertEqual(hashlib.sha256(wav_path.read_bytes()).hexdigest(), digest)

    def test_refuses_partial_backfill_if_any_wav_hash_is_invalid(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            digest = self.create_wav(root / "audio_0_1.wav")
            manifest_rows = {
                "audio_0_1": {
                    "status": "generated",
                    "wav_sha256": digest,
                    "chapter": 1,
                    "chapter_title": "Old title",
                },
                "audio_1_1": {
                    "status": "generated",
                    "wav_sha256": "incorrect-hash",
                },
            }
            book_rows = [
                {"audio_id": "audio_0_1", "chapter": 2, "chapter_title": "New title"},
                {"audio_id": "audio_1_1", "chapter": 2, "chapter_title": "New title"},
            ]

            with self.assertRaisesRegex(ValueError, "hash does not match"):
                backfill_manifest_chapter_metadata(book_rows, manifest_rows, root)

            # The function validates all rows before modifying any manifest entry.
            self.assertEqual(manifest_rows["audio_0_1"]["chapter"], 1)
            self.assertEqual(manifest_rows["audio_0_1"]["chapter_title"], "Old title")

    def test_refuses_missing_or_non_generated_rows(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            book_rows = [{"audio_id": "missing", "chapter": 1, "chapter_title": "Chapter 1"}]
            with self.assertRaisesRegex(ValueError, "no generated manifest entry"):
                backfill_manifest_chapter_metadata(book_rows, {}, root)


if __name__ == "__main__":
    unittest.main()
