"""Tests for the incremental voice audit and engine-aware registry."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from scripts.voice_library import audit_kyutai, registry


class RepoFile:
    def __init__(self, path: str) -> None:
        self.path = path


class FakeHfApi:
    def __init__(self, paths: list[str]) -> None:
        self.paths = paths
        self.calls = []

    def list_repo_tree(self, **kwargs):
        self.calls.append(kwargs)
        return [RepoFile(path) for path in self.paths]


class SourceEnumerationTests(unittest.TestCase):
    def test_unmute_counts_original_recordings_not_enhanced_or_embeddings(self):
        paths = [
            "voice-donations/0a67.wav",
            "voice-donations/0a67_enhanced.wav",
            "voice-donations/1410.wav",
            "voice-donations/1410.wav.1e68beda@240.safetensors",
            "voice-donations/nested/not-a-donor.wav",
        ]
        api = FakeHfApi(paths)
        rows = audit_kyutai.source_candidates(api, "unmute")
        self.assertEqual([row["source_speaker_id"] for row in rows], ["0a67", "1410"])
        self.assertEqual(rows[0]["enhanced_path"], "voice-donations/0a67_enhanced.wav")
        self.assertEqual(rows[1]["enhanced_path"], "")
        self.assertEqual(api.calls[0]["revision"], audit_kyutai.REPO_REVISION)

    def test_vctk_counts_sentence_23_speakers_and_enhanced_alternatives(self):
        paths = [
            "vctk/p225_023.wav",
            "vctk/p225_023_enhanced.wav",
            "vctk/p226_023.wav",
            "vctk/p225_022.wav",
            "vctk/p225_023.wav.1e68beda@240.safetensors",
        ]
        rows = audit_kyutai.source_candidates(FakeHfApi(paths), "vctk")
        self.assertEqual(
            [row["source_speaker_id"] for row in rows],
            ["p225", "p226"],
        )
        self.assertEqual(rows[0]["enhanced_path"], "vctk/p225_023_enhanced.wav")

    def test_ears_counts_one_freeform_clip_per_source_speaker(self):
        paths = [
            "ears/p001/freeform_speech_01.wav",
            "ears/p001/freeform_speech_01_enhanced.wav",
            "ears/p001/emo_happy_freeform.wav",
            "ears/p002/freeform_speech_01.wav",
            "ears/p003/freeform_speech_01.wav.1e68beda@240.safetensors",
        ]
        rows = audit_kyutai.source_candidates(FakeHfApi(paths), "ears")
        self.assertEqual(
            [row["source_speaker_id"] for row in rows],
            ["p001", "p002"],
        )
        self.assertEqual(rows[0]["enhanced_path"], "ears/p001/freeform_speech_01_enhanced.wav")


class AutomaticGateTests(unittest.TestCase):
    def passing_metrics(self):
        return {
            "duration_seconds": 10.0,
            "sample_rate_hz": "24000",
            "channels": 1,
            "mean_volume_dbfs": -22.0,
            "peak_volume_dbfs": -3.0,
            "silence_percent": 5.0,
        }

    def passing_language(self):
        return {
            "language": "en",
            "language_probability": 0.98,
            "transcript_word_count": 22,
            "mean_no_speech_probability": 0.03,
        }

    def test_ordinary_english_recording_passes_automatic_gates(self):
        status, reasons = audit_kyutai.audio_gate(self.passing_metrics())
        self.assertEqual((status, reasons), ("pass", []))
        status, reasons = audit_kyutai.classify_candidate(
            self.passing_language(), status, reasons, self.passing_metrics()
        )
        self.assertEqual((status, reasons), ("pass", []))

    def test_non_english_is_rejected(self):
        language = dict(self.passing_language(), language="fr")
        status, reasons = audit_kyutai.classify_candidate(
            language, "pass", [], self.passing_metrics()
        )
        self.assertEqual(status, "fail")
        self.assertIn("non_english_fr", reasons)

    def test_ambiguous_language_is_review_not_pass(self):
        language = dict(self.passing_language(), language_probability=0.62)
        status, reasons = audit_kyutai.classify_candidate(
            language, "pass", [], self.passing_metrics()
        )
        self.assertEqual(status, "review")
        self.assertIn("english_probability_under_0_70", reasons)

    def test_short_recording_is_review_not_automatic_rejection(self):
        metrics = dict(self.passing_metrics(), duration_seconds=4.0)
        status, reasons = audit_kyutai.audio_gate(metrics)
        self.assertEqual(status, "review")
        self.assertIn("duration_under_5s", reasons)

    def test_extremely_short_recording_fails(self):
        metrics = dict(self.passing_metrics(), duration_seconds=2.5)
        status, reasons = audit_kyutai.audio_gate(metrics)
        self.assertEqual(status, "fail")
        self.assertIn("duration_under_3s", reasons)

    def test_peak_near_full_scale_triggers_review_only(self):
        metrics = dict(self.passing_metrics(), peak_volume_dbfs=-0.05)
        status, reasons = audit_kyutai.audio_gate(metrics)
        self.assertEqual(status, "review")
        self.assertIn("peak_near_full_scale", reasons)

    def test_audio_that_is_mostly_silence_fails(self):
        metrics = dict(self.passing_metrics(), silence_percent=70.0)
        status, reasons = audit_kyutai.audio_gate(metrics)
        self.assertEqual(status, "fail")
        self.assertIn("silence_over_60_percent", reasons)

    def test_too_few_recognized_words_does_not_become_a_voice(self):
        language = dict(self.passing_language(), transcript_word_count=2)
        status, reasons = audit_kyutai.classify_candidate(
            language, "pass", [], self.passing_metrics()
        )
        self.assertEqual(status, "review")
        self.assertIn("fewer_than_4_transcribed_words", reasons)


class RegistryTests(unittest.TestCase):
    def sample_profile(self, profile_id="vctk-p225", sha="a" * 64):
        return {
            "profile_id": profile_id,
            "reference": {"sha256": sha},
            "automatic_status": "pass",
            "engines": {},
        }

    def test_each_automatic_pass_is_added_to_all_cloning_engine_candidates(self):
        value = registry.empty_registry("source-revision")
        registry.add_automatic_pass(value, self.sample_profile())
        for engine in registry.ENGINES:
            self.assertEqual(
                value["engines"][engine]["auto_candidate_profile_ids"],
                ["vctk-p225"],
            )
            self.assertEqual(
                value["engines"][engine]["assignment_ready_profile_ids"],
                [],
            )

    def test_engine_assignment_requires_generation_and_user_approval(self):
        value = registry.empty_registry()
        registry.add_automatic_pass(value, self.sample_profile())
        registry.update_engine_result(
            value, "vctk-p225", "pocket", generation_test="passed"
        )
        self.assertEqual(registry.assignable_profiles(value, "pocket"), [])
        registry.update_engine_result(
            value, "vctk-p225", "pocket", user_review="approved"
        )
        self.assertEqual(
            [row["profile_id"] for row in registry.assignable_profiles(value, "pocket")],
            ["vctk-p225"],
        )
        self.assertEqual(registry.assignable_profiles(value, "openvoice"), [])
        self.assertEqual(registry.assignable_profiles(value, "xtts"), [])

    def test_automatic_rerun_preserves_user_decisions_when_reference_hash_is_unchanged(self):
        value = registry.empty_registry()
        profile = self.sample_profile()
        registry.add_automatic_pass(value, profile)
        registry.update_engine_result(
            value, "vctk-p225", "pocket", generation_test="passed", user_review="approved"
        )
        registry.add_automatic_pass(value, self.sample_profile())
        self.assertEqual(
            value["profiles"]["vctk-p225"]["engines"]["pocket"]["user_review"],
            "approved",
        )
        self.assertEqual(
            value["profiles"]["vctk-p225"]["engines"]["pocket"]["generation_test"],
            "passed",
        )

    def test_reference_change_resets_engine_review_status(self):
        value = registry.empty_registry()
        registry.add_automatic_pass(value, self.sample_profile())
        registry.update_engine_result(
            value, "vctk-p225", "pocket", generation_test="passed", user_review="approved"
        )
        registry.add_automatic_pass(value, self.sample_profile(sha="b" * 64))
        self.assertEqual(
            value["profiles"]["vctk-p225"]["engines"]["pocket"]["user_review"],
            "pending",
        )
        self.assertEqual(
            value["profiles"]["vctk-p225"]["engines"]["pocket"]["generation_test"],
            "not_run",
        )

    def test_registry_save_and_load_are_stable(self):
        value = registry.empty_registry("revision")
        registry.add_automatic_pass(value, self.sample_profile())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "registry.json"
            registry.save_registry(value, path)
            restored = registry.load_registry(path)
        self.assertEqual(restored, value)


if __name__ == "__main__":
    unittest.main()
