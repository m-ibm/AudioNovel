from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from experiments import pocket_voice_naturalness as naturalness


class VoiceSelectionTests(unittest.TestCase):
    def test_selects_explicit_voices_and_deduplicates(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            reference = Path(temp) / "voice.wav"
            reference.write_bytes(b"fixture")
            profiles = {
                "voice-a": {
                    "reference": {"local_path": "ignored.wav"},
                    "engines": {"pocket": {"generation_test": "passed", "user_review": "approved"}},
                }
            }
            with mock.patch.object(naturalness, "resolve_path", return_value=reference):
                result = naturalness.select_voice_ids(
                    profiles, ["voice-a", "voice-a", " voice-a "]
                )
            self.assertEqual(result, ["voice-a"])

    def test_accepts_legacy_reference_directory_with_multiple_audio_files(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            reference_dir = Path(temp) / "train_dotrice.M"
            reference_dir.mkdir()
            (reference_dir / "1.wav").write_bytes(b"first reference")
            (reference_dir / "2.wav").write_bytes(b"second reference")
            (reference_dir / "notes.txt").write_text("not an audio reference", encoding="utf-8")
            profiles = {
                "train_dotrice.M": {
                    "reference": {"local_path": "tortoise/voices/train_dotrice.M"},
                    "engines": {"pocket": {"generation_test": "not_run", "user_review": "pending"}},
                }
            }
            with mock.patch.object(naturalness, "resolve_path", return_value=reference_dir):
                result = naturalness.select_voice_ids(profiles, ["train_dotrice.M"])
            self.assertEqual(result, ["train_dotrice.M"])

    def test_rejects_reference_directory_without_audio_files(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            reference_dir = Path(temp) / "empty-reference"
            reference_dir.mkdir()
            (reference_dir / "notes.txt").write_text("not audio", encoding="utf-8")
            profiles = {
                "voice-a": {
                    "reference": {"local_path": "ignored"},
                    "engines": {"pocket": {"generation_test": "passed", "user_review": "approved"}},
                }
            }
            with mock.patch.object(naturalness, "resolve_path", return_value=reference_dir):
                with self.assertRaisesRegex(FileNotFoundError, "no usable local audio file"):
                    naturalness.select_voice_ids(profiles, ["voice-a"])

    def test_rejects_unknown_rejected_and_missing_reference(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            reference = Path(temp) / "voice.wav"
            reference.write_bytes(b"fixture")
            profiles = {
                "rejected": {
                    "reference": {"local_path": "ignored.wav"},
                    "engines": {"pocket": {"generation_test": "passed", "user_review": "rejected"}},
                },
                "missing-reference": {
                    "reference": {},
                    "engines": {"pocket": {"generation_test": "passed", "user_review": "approved"}},
                },
            }
            with mock.patch.object(naturalness, "resolve_path", return_value=reference):
                with self.assertRaisesRegex(ValueError, "not present"):
                    naturalness.select_voice_ids(profiles, ["unknown"])
                with self.assertRaisesRegex(ValueError, "rejected"):
                    naturalness.select_voice_ids(profiles, ["rejected"])
                with self.assertRaisesRegex(ValueError, "local_path"):
                    naturalness.select_voice_ids(profiles, ["missing-reference"])

    def test_all_uses_only_approved_pocket_profiles(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            reference = Path(temp) / "voice.wav"
            reference.write_bytes(b"fixture")
            def profile(approved: bool) -> dict:
                return {
                    "reference": {"local_path": "ignored.wav"},
                    "source": {"assignment_permitted": True},
                    "engines": {"pocket": {
                        "assignment_ready": approved,
                        "generation_test": "passed",
                        "user_review": "approved" if approved else "pending",
                    }},
                }
            profiles = {"yes": profile(True), "pending": profile(False)}
            with mock.patch.object(naturalness, "resolve_path", return_value=reference):
                self.assertEqual(
                    naturalness.select_voice_ids(profiles, all_approved=True), ["yes"]
                )


class TextInputTests(unittest.TestCase):
    def test_voice_id_file_ignores_comments_and_deduplicates(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "voices.txt"
            path.write_text(
                "# first group\nvoice-a, voice-b  # inline comment\nvoice-a\nvoice-c",
                encoding="utf-8",
            )
            self.assertEqual(
                naturalness.load_voice_ids_file(path),
                ["voice-a", "voice-b", "voice-c"],
            )

    def test_default_texts_match_controlled_benchmark(self) -> None:
        samples, source = naturalness.build_samples()
        self.assertEqual(source, "default_fixtures")
        self.assertEqual(samples, naturalness.benchmark.SAMPLES)
        self.assertEqual(len(samples), 8)

    def test_custom_texts_create_stable_ids(self) -> None:
        samples, source = naturalness.build_samples(
            ["First sentence.", "Second sentence?"]
        )
        self.assertEqual(source, "command_line")
        self.assertEqual(len(samples), 2)
        self.assertEqual(samples[0]["text"], "First sentence.")
        again, _ = naturalness.build_samples(["First sentence.", "Second sentence?"])
        self.assertEqual(
            [row["id"] for row in samples], [row["id"] for row in again]
        )

    def test_custom_text_file_splits_blank_line_paragraphs(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "input.txt"
            path.write_text("First paragraph.\n\nSecond paragraph.\n", encoding="utf-8")
            samples, source = naturalness.build_samples(text_file=path)
        self.assertEqual(source, "text_file")
        self.assertEqual([row["text"] for row in samples], [
            "First paragraph.", "Second paragraph."
        ])

    def test_rejects_empty_or_conflicting_text_inputs(self) -> None:
        with self.assertRaisesRegex(ValueError, "no non-empty"):
            naturalness.build_samples([" ", "\n"])
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "input.txt"
            path.write_text("A paragraph.", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "either"):
                naturalness.build_samples(["inline"], path)


class SummaryTests(unittest.TestCase):
    def test_per_voice_medians_and_complete_status(self) -> None:
        rows = [
            {"voice_actor": "voice-a", "utmosv2_mos": 3.0, "nisqa_tts_naturalness": 4.0},
            {"voice_actor": "voice-a", "utmosv2_mos": 4.0, "nisqa_tts_naturalness": 5.0},
            {"voice_actor": "voice-b", "utmosv2_mos": 3.5, "nisqa_tts_naturalness": ""},
        ]
        summaries = {
            row["voice_actor"]: row
            for row in naturalness.summarize_voice_scores(rows, expected_clips=2)
        }
        self.assertEqual(summaries["voice-a"]["status"], "complete")
        self.assertEqual(summaries["voice-a"]["utmosv2_mos_median"], 3.5)
        self.assertEqual(summaries["voice-a"]["nisqa_tts_naturalness_median"], 4.5)
        self.assertEqual(summaries["voice-b"]["status"], "partial")

    def test_nisqa_only_run_is_complete_without_utmos_scores(self) -> None:
        rows = [
            {"voice_actor": "voice-a", "utmosv2_mos": "", "nisqa_tts_naturalness": 4.0},
            {"voice_actor": "voice-a", "utmosv2_mos": "", "nisqa_tts_naturalness": 4.5},
        ]
        summary = naturalness.summarize_voice_scores(
            rows, expected_clips=2, require_utmos=False
        )[0]
        self.assertEqual(summary["status"], "complete")
        self.assertEqual(summary["utmosv2_scored_clips"], 0)
        self.assertEqual(summary["nisqa_tts_naturalness_median"], 4.25)

    def test_hash_of_text_set_is_deterministic(self) -> None:
        samples, _ = naturalness.build_samples(["Text A.", "Text B."])
        self.assertEqual(
            naturalness.sample_set_hash(samples),
            naturalness.sample_set_hash(samples),
        )


class RegistryUpdateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "voice_registry.json"
        self.path.write_text(json.dumps({
            "profiles": {
                "voice-a": {"engines": {"pocket": {"assignment_ready": True}}},
                "voice-b": {"engines": {"pocket": {"assignment_ready": True}}},
                "voice-c": {"engines": {"pocket": {"assignment_ready": True}}},
            }
        }), encoding="utf-8")
        self.assessment = {
            "evaluation_id": "test-evaluation",
            "evaluated_at_utc": "2026-01-01T00:00:00+00:00",
            "utmosv2_requested": True,
            "utmosv2_domain": "somos",
            "utmosv2_package_version": "1.0",
            "nisqa_checkpoint_sha256": "abc123",
        }

    @staticmethod
    def summary(voice: str, status: str = "complete") -> dict:
        return {
            "voice_actor": voice,
            "status": status,
            "utmosv2_scored_clips": 2,
            "utmosv2_mos_median": 3.8,
            "utmosv2_mos_p25": 3.7,
            "utmosv2_mos_p75": 3.9,
            "nisqa_tts_scored_clips": 2,
            "nisqa_tts_naturalness_median": 4.2,
            "nisqa_tts_naturalness_p25": 4.1,
            "nisqa_tts_naturalness_p75": 4.3,
        }

    def test_updates_only_complete_selected_voices(self) -> None:
        updated, skipped = naturalness.update_registry_file(
            self.path,
            ["voice-a", "voice-b"],
            {
                "voice-a": self.summary("voice-a"),
                "voice-b": self.summary("voice-b", "partial"),
            },
            self.assessment,
        )
        registry = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertEqual(updated, ["voice-a"])
        self.assertEqual(skipped, ["voice-b"])
        self.assertIn("naturalness", registry["profiles"]["voice-a"]["engines"]["pocket"])
        self.assertNotIn("naturalness", registry["profiles"]["voice-b"]["engines"]["pocket"])
        self.assertNotIn("naturalness", registry["profiles"]["voice-c"]["engines"]["pocket"])

    def test_nisqa_only_registry_update_marks_utmos_not_requested(self) -> None:
        assessment = dict(self.assessment, utmosv2_requested=False,
                          utmosv2_domain=None, utmosv2_package_version=None,
                          predictors=["nisqa_tts"])
        summary = self.summary("voice-a")
        updated, skipped = naturalness.update_registry_file(
            self.path, ["voice-a"], {"voice-a": summary}, assessment
        )
        registry = json.loads(self.path.read_text(encoding="utf-8"))
        latest = registry["profiles"]["voice-a"]["engines"]["pocket"]["naturalness"]["latest"]
        self.assertEqual(updated, ["voice-a"])
        self.assertEqual(skipped, [])
        self.assertEqual(latest["utmosv2"]["status"], "not_requested")
        self.assertEqual(latest["nisqa_tts"]["naturalness_median"], 4.2)
        self.assertEqual(latest["assessment"]["predictors"], ["nisqa_tts"])

    def test_prior_latest_record_is_archived_once(self) -> None:
        registry = json.loads(self.path.read_text(encoding="utf-8"))
        registry["profiles"]["voice-a"]["engines"]["pocket"]["naturalness"] = {
            "latest": {"evaluation_id": "older", "note": "keep"},
            "history": [],
        }
        self.path.write_text(json.dumps(registry), encoding="utf-8")
        naturalness.update_registry_file(
            self.path,
            ["voice-a"],
            {"voice-a": self.summary("voice-a")},
            self.assessment,
        )
        updated = json.loads(self.path.read_text(encoding="utf-8"))
        history = updated["profiles"]["voice-a"]["engines"]["pocket"]["naturalness"]["history"]
        self.assertEqual(history, [{"evaluation_id": "older", "note": "keep"}])
        self.assertEqual(
            updated["profiles"]["voice-a"]["engines"]["pocket"]["naturalness"]["latest"]["evaluation_id"],
            "test-evaluation",
        )


class ClipScoreCacheTests(unittest.TestCase):
    def test_preserves_other_voices_and_reuses_scores_only_for_same_wav_hash(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "clip_scores.csv"
            old = [
                {
                    "row_key": "voice-a::T001::r1", "voice_actor": "voice-a",
                    "wav_sha256": "old", "utmosv2_mos": "3.1",
                    "nisqa_tts_naturalness": "4.1",
                },
                {
                    "row_key": "voice-b::T001::r1", "voice_actor": "voice-b",
                    "wav_sha256": "other", "utmosv2_mos": "3.2",
                    "nisqa_tts_naturalness": "4.2",
                },
            ]
            naturalness.write_csv(path, old, naturalness.CLIP_FIELDS)
            existing = naturalness.read_existing_clip_scores(path)
            work = [{
                "row_key": "voice-a::T001::r1", "voice_actor": "voice-a",
                "sample_id": "T001", "category": "custom_text", "repeat": "1",
                "word_count": 2, "duration_seconds": 1.0, "wav_path": Path(temp) / "a.wav",
                "wav_sha256": "new",
            }]
            rows = naturalness.merge_and_write_clip_scores(
                path, ["voice-a"], work, {}, {}, existing
            )
            by_voice = {row["voice_actor"]: row for row in rows}
            self.assertEqual(by_voice["voice-b"]["utmosv2_mos"], "3.2")
            self.assertEqual(by_voice["voice-a"]["utmosv2_mos"], "")


if __name__ == "__main__":
    unittest.main()
