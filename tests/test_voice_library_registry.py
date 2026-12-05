"""Focused tests for engine-specific voice assignment eligibility."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from scripts.voice_library import registry


class VoiceRegistryTests(unittest.TestCase):
    def profile(self, profile_id="voice-1", digest="a" * 64):
        return {
            "profile_id": profile_id,
            "reference": {"sha256": digest},
            "automatic_status": "pass",
        }

    def test_auto_pass_is_listed_as_candidate_for_all_reference_cloning_engines(self):
        data = registry.empty_registry("pinned-revision")
        registry.add_automatic_pass(data, self.profile())
        self.assertEqual(data["engines"]["pocket"]["auto_candidate_profile_ids"], ["voice-1"])
        self.assertEqual(data["engines"]["openvoice"]["auto_candidate_profile_ids"], ["voice-1"])
        self.assertEqual(data["engines"]["xtts"]["auto_candidate_profile_ids"], ["voice-1"])
        for engine in registry.ENGINES:
            self.assertEqual(
                data["profiles"]["voice-1"]["engines"][engine]["reference_compatibility"],
                "not_tested",
            )
        self.assertEqual(registry.assignable_profiles(data, "pocket"), [])

    def test_scanner_profile_automatic_audit_status_is_indexed(self):
        data = registry.empty_registry()
        profile = {
            "profile_id": "unmute-0a67",
            "reference": {"sha256": "c" * 64},
            "automatic_audit": {"status": "pass"},
        }
        registry.add_automatic_pass(data, profile)
        for engine in registry.ENGINES:
            self.assertEqual(
                data["engines"][engine]["auto_candidate_profile_ids"],
                ["unmute-0a67"],
            )

    def test_pass_and_approval_are_engine_specific(self):
        data = registry.empty_registry()
        registry.add_automatic_pass(data, self.profile())
        registry.update_engine_result(data, "voice-1", "pocket", generation_test="passed")
        self.assertEqual(
            data["profiles"]["voice-1"]["engines"]["pocket"]["reference_compatibility"],
            "confirmed",
        )
        self.assertEqual(registry.assignable_profiles(data, "pocket"), [])
        registry.update_engine_result(data, "voice-1", "pocket", user_review="approved")
        self.assertEqual([p["profile_id"] for p in registry.assignable_profiles(data, "pocket")], ["voice-1"])
        self.assertEqual(registry.assignable_profiles(data, "openvoice"), [])
        self.assertEqual(registry.assignable_profiles(data, "xtts"), [])

    def test_approval_is_rejected_when_engine_generation_has_not_passed(self):
        data = registry.empty_registry()
        registry.add_automatic_pass(data, self.profile())
        with self.assertRaisesRegex(ValueError, "Invalid generation"):
            registry.update_engine_result(data, "voice-1", "pocket", generation_test="unknown")

    def test_same_sha_rerun_preserves_review_decisions(self):
        data = registry.empty_registry()
        registry.add_automatic_pass(data, self.profile())
        registry.update_engine_result(
            data, "voice-1", "xtts", generation_test="passed", user_review="approved"
        )
        registry.add_automatic_pass(data, self.profile())
        state = data["profiles"]["voice-1"]["engines"]["xtts"]
        self.assertEqual(state["generation_test"], "passed")
        self.assertEqual(state["user_review"], "approved")

    def test_changed_sha_resets_review_decisions(self):
        data = registry.empty_registry()
        registry.add_automatic_pass(data, self.profile())
        registry.update_engine_result(
            data, "voice-1", "xtts", generation_test="passed", user_review="approved"
        )
        registry.add_automatic_pass(data, self.profile(digest="b" * 64))
        state = data["profiles"]["voice-1"]["engines"]["xtts"]
        self.assertEqual(state["generation_test"], "not_run")
        self.assertEqual(state["user_review"], "pending")

    def test_legacy_profile_is_catalogued_but_not_an_automatic_candidate(self):
        data = registry.empty_registry()
        legacy = {
            "profile_id": "original.M",
            "profile_type": "legacy",
            "automatic_audit": {"status": "not_assessed"},
            "source": {"assignment_priority": 0, "assignment_permitted": False},
            "engines": {
                engine: {
                    "reference_compatibility": "not_tested",
                    "generation_test": "not_run",
                    "user_review": "pending",
                    "assignment_ready": False,
                }
                for engine in registry.ENGINES
            },
        }
        data["profiles"]["original.M"] = legacy
        registry.refresh_engine_indexes(data)
        for engine in registry.ENGINES:
            self.assertEqual(data["engines"][engine]["auto_candidate_profile_ids"], [])
            self.assertEqual(registry.assignable_profiles(data, engine), [])

    def test_original_profiles_rank_before_external_after_compatibility_and_permission(self):
        data = registry.empty_registry()
        data["profiles"] = {
            "ears-p001": {
                "profile_id": "ears-p001",
                "source": {"assignment_priority": 1, "assignment_permitted": True},
                "engines": {"pocket": {"generation_test": "passed", "user_review": "approved"}},
            },
            "original.M": {
                "profile_id": "original.M",
                "profile_type": "legacy",
                "source": {"assignment_priority": 0, "assignment_permitted": True},
                "engines": {"pocket": {"generation_test": "passed", "user_review": "approved"}},
            },
        }
        registry.refresh_engine_indexes(data)
        self.assertEqual(
            [p["profile_id"] for p in registry.assignable_profiles(data, "pocket")],
            ["original.M", "ears-p001"],
        )

    def test_registry_is_written_atomically_and_reloaded(self):
        data = registry.empty_registry("revision")
        registry.add_automatic_pass(data, self.profile())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "voice_registry.json"
            registry.save_registry(data, path)
            self.assertTrue(path.is_file())
            self.assertFalse(list(path.parent.glob("*.tmp")))
            loaded = registry.load_registry(path)
        self.assertEqual(loaded, data)


if __name__ == "__main__":
    unittest.main()
