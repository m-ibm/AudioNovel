"""Tests for incremental voice registry and audit source selection."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path


from scripts.voice_library import audit_kyutai, registry


class RepoFile:
    def __init__(self, path: str) -> None:
        self.path = path


class FakeHfApi:
    def __init__(self, paths: list[str]) -> None:
        self.paths = paths

    def list_repo_tree(self, **kwargs):
        self.kwargs = kwargs
        return [RepoFile(path) for path in self.paths]


class SourceEnumerationTests(unittest.TestCase):
    def test_unmute_counts_original_recordings_not_alternates_or_embeddings(self):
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
        self.assertEqual(api.kwargs["revision"], audit_kyutai.REPO_REVISION)

    def test_vctk_uses_sentence_23_and_treats_enhancement_as_same_speaker(self):
        api = FakeHfApi([
            "vctk/p225_023.wav",
            "vctk/p225_023_enhanced.wav",
            "vctk/p226_023.wav",
            "vctk/p225_022.wav",
            "vctk/p225_023.wav.1e68beda@240.safetensors",
        ])
        rows = audit_kyutai.source_candidates(api, "vctk")
        self.assertEqual([row["source_speaker_id"] for row in rows], ["p225", "p226"])
        self.assertEqual(rows[0]["enhanced_path"], "vctk/p225_023_enhanced.wav")

    def test_ears_selects_only_the_designated_freeform_clip_for_each_speaker(self):
        api = FakeHfApi([
            "ears/p001/freeform_speech_01.wav",
            "ears/p001/freeform_speech_01_enhanced.wav",
            "ears/p001/emo_happy_freeform.wav",
            "ears/p002/freeform_speech_01.wav",
        ])
        rows = audit_kyutai.source_candidates(api, "ears")
        self.assertEqual([row["source_speaker_id"] for row in rows], ["p001", "p002"])
        self.assertEqual(rows[0]["enhanced_path"], "ears/p001/freeform_speech_01_enhanced.wav")


class AudioGateTests(unittest.TestCase):
    def metrics(self):
        return {
            "duration_seconds": 10.0,
            "sample_rate_hz": "24000",
            "channels": 1,
            "mean_volume_dbfs": -22.0,
            "peak_volume_dbfs": -3.0,
            "silence_percent": 5.0,
        }

    def english(self):
        return {
            "language": "en",
            "language_probability": 0.98,
            "transcript_word_count": 22,
            "mean_no_speech_probability": 0.03,
        }

    def test_clean_english_sample_passes(self):
        audio_status, audio_reasons = audit_kyutai.audio_gate(self.metrics())
        self.assertEqual((audio_status, audio_reasons), ("pass", []))
        status, reasons = audit_kyutai.classify_candidate(
            self.english(), audio_status, audio_reasons, self.metrics()
        )
        self.assertEqual((status, reasons), ("pass", []))

    def test_confident_non_english_sample_fails(self):
        language = dict(self.english(), language="fr")
        status, reasons = audit_kyutai.classify_candidate(
            language, "pass", [], self.metrics()
        )
        self.assertEqual(status, "fail")
        self.assertIn("non_english_fr", reasons)

    def test_uncertain_language_is_review_not_auto_added(self):
        language = dict(self.english(), language_probability=0.62)
        status, reasons = audit_kyutai.classify_candidate(
            language, "pass", [], self.metrics()
        )
        self.assertEqual(status, "review")
        self.assertIn("english_probability_under_0_70", reasons)

    def test_too_few_words_is_review_not_auto_added(self):
        language = dict(self.english(), transcript_word_count=2)
        status, reasons = audit_kyutai.classify_candidate(
            language, "pass", [], self.metrics()
        )
        self.assertEqual(status, "review")
        self.assertIn("fewer_than_4_transcribed_words", reasons)

    def test_short_clip_is_review(self):
        metrics = dict(self.metrics(), duration_seconds=4.0)
        status, reasons = audit_kyutai.audio_gate(metrics)
        self.assertEqual(status, "review")
        self.assertIn("duration_under_5s", reasons)

    def test_clip_under_three_seconds_fails(self):
        metrics = dict(self.metrics(), duration_seconds=2.5)
        status, reasons = audit_kyutai.audio_gate(metrics)
        self.assertEqual(status, "fail")
        self.assertIn("duration_under_3s", reasons)

    def test_near_full_scale_peak_is_review_not_automatic_rejection(self):
        metrics = dict(self.metrics(), peak_volume_dbfs=-0.05)
        status, reasons = audit_kyutai.audio_gate(metrics)
        self.assertEqual(status, "review")
        self.assertIn("peak_near_full_scale", reasons)

    def test_more_than_sixty_percent_silence_fails(self):
        metrics = dict(self.metrics(), silence_percent=70.0)
        status, reasons = audit_kyutai.audio_gate(metrics)
        self.assertEqual(status, "fail")
        self.assertIn("silence_over_60_percent", reasons)


class EngineRegistryTests(unittest.TestCase):
    def sample_profile(self, profile_id="vctk-p225", sha="a" * 64):
        return {
            "profile_id": profile_id,
            "reference": {"sha256": sha},
            "automatic_status": "pass",
            "engines": {},
        }

    def test_auto_pass_adds_one_profile_to_each_cloning_engine_candidate_index(self):
        value = registry.empty_registry("source-revision")
        registry.add_automatic_pass(value, self.sample_profile())
        for engine in registry.ENGINES:
            self.assertEqual(
                value["engines"][engine]["auto_candidate_profile_ids"],
                ["vctk-p225"],
            )
            self.assertEqual(value["engines"][engine]["assignment_ready_profile_ids"], [])

    def test_assignment_needs_engine_render_success_and_manual_approval(self):
        value = registry.empty_registry()
        registry.add_automatic_pass(value, self.sample_profile())
        registry.update_engine_result(value, "vctk-p225", "pocket", generation_test="passed")
        self.assertEqual(registry.assignable_profiles(value, "pocket"), [])
        registry.update_engine_result(value, "vctk-p225", "pocket", user_review="approved")
        self.assertEqual(
            [p["profile_id"] for p in registry.assignable_profiles(value, "pocket")],
            ["vctk-p225"],
        )
        self.assertEqual(registry.assignable_profiles(value, "openvoice"), [])
        self.assertEqual(registry.assignable_profiles(value, "xtts"), [])

    def test_same_reference_rerun_preserves_existing_review_decisions(self):
        value = registry.empty_registry()
        registry.add_automatic_pass(value, self.sample_profile())
        registry.update_engine_result(
            value, "vctk-p225", "pocket",
            generation_test="passed", user_review="approved",
        )
        registry.add_automatic_pass(value, self.sample_profile())
        state = value["profiles"]["vctk-p225"]["engines"]["pocket"]
        self.assertEqual(state["user_review"], "approved")
        self.assertEqual(state["generation_test"], "passed")

    def test_changed_reference_resets_previous_engine_review_decision(self):
        value = registry.empty_registry()
        registry.add_automatic_pass(value, self.sample_profile())
        registry.update_engine_result(
            value, "vctk-p225", "pocket",
            generation_test="passed", user_review="approved",
        )
        registry.add_automatic_pass(value, self.sample_profile(sha="b" * 64))
        state = value["profiles"]["vctk-p225"]["engines"]["pocket"]
        self.assertEqual(state["user_review"], "pending")
        self.assertEqual(state["generation_test"], "not_run")

    def test_registry_persists_incremental_profile_additions(self):
        value = registry.empty_registry("pinned-source")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "voice_registry.json"
            registry.add_automatic_pass(value, self.sample_profile("unmute-0a67"))
            registry.save_registry(value, path)
            loaded = registry.load_registry(path)
        self.assertIn("unmute-0a67", loaded["profiles"])
        self.assertEqual(loaded["source_revision"], "pinned-source")


if __name__ == "__main__":
    unittest.main()
