from __future__ import annotations

import unittest

from scripts.voice_library.audition import select_profiles


def make_registry():
    ids = ["unmute-0001", "unmute-0002", "unmute-0003", "vctk-p225", "ears-p001"]
    profiles = {
        profile_id: {
            "profile_id": profile_id,
            "profile_type": "external",
            "engines": {
                engine: {"generation_test": "not_run", "user_review": "pending"}
                for engine in ("pocket", "openvoice", "xtts")
            },
        }
        for profile_id in ids
    }
    profiles["train_atkins.F"] = {
        "profile_id": "train_atkins.F",
        "profile_type": "legacy",
        "engines": {
            engine: {"generation_test": "not_run", "user_review": "pending"}
            for engine in ("pocket", "openvoice", "xtts")
        },
    }
    profiles["william.M"] = {
        "profile_id": "william.M",
        "profile_type": "legacy",
        "engines": {
            engine: {"generation_test": "not_run", "user_review": "rejected"}
            for engine in ("pocket", "openvoice", "xtts")
        },
    }
    return {
        "profiles": profiles,
        "engines": {
            engine: {"auto_candidate_profile_ids": ids.copy()}
            for engine in ("pocket", "openvoice", "xtts")
        },
    }


class VoiceAuditionSelectionTests(unittest.TestCase):
    def test_glob_expands_profile_ids_and_applies_limit(self):
        registry = make_registry()
        selected = select_profiles(
            registry, ["pocket"], ["unmute*"], limit=2, all_profiles=False
        )
        self.assertEqual(
            [profile["profile_id"] for profile in selected],
            ["unmute-0001", "unmute-0002"],
        )

    def test_multiple_globs_are_supported_in_pattern_order(self):
        registry = make_registry()
        selected = select_profiles(
            registry, ["pocket"], ["vctk-*", "ears-*", "unmute*"],
            limit=10, all_profiles=False
        )
        self.assertEqual(
            [profile["profile_id"] for profile in selected],
            ["vctk-p225", "ears-p001", "unmute-0001", "unmute-0002", "unmute-0003"],
        )

    def test_rejected_legacy_profiles_are_excluded_from_wildcard_sampling(self):
        registry = make_registry()
        selected = select_profiles(
            registry, ["pocket"], ["*"], limit=20, all_profiles=False
        )
        ids = [profile["profile_id"] for profile in selected]
        self.assertIn("train_atkins.F", ids)
        self.assertNotIn("william.M", ids)

    def test_explicit_legacy_id_must_not_be_rejected(self):
        registry = make_registry()
        with self.assertRaisesRegex(ValueError, "not eligible"):
            select_profiles(
                registry, ["pocket"], ["william.M"], limit=5, all_profiles=False
            )

    def test_explicit_exact_ids_keep_their_existing_unlimited_behavior(self):
        registry = make_registry()
        selected = select_profiles(
            registry, ["pocket"],
            ["unmute-0001", "unmute-0002", "unmute-0003"],
            limit=1, all_profiles=False
        )
        self.assertEqual(len(selected), 3)

    def test_rejected_external_profile_is_excluded_from_glob(self):
        registry = make_registry()
        registry["profiles"]["unmute-0002"]["engines"]["pocket"]["user_review"] = "rejected"
        selected = select_profiles(
            registry, ["pocket"], ["unmute*"], limit=10, all_profiles=False
        )
        ids = [profile["profile_id"] for profile in selected]
        self.assertEqual(ids, ["unmute-0001", "unmute-0003"])

    def test_glob_with_no_eligible_matches_reports_the_pattern(self):
        registry = make_registry()
        with self.assertRaisesRegex(ValueError, "No eligible profiles match"):
            select_profiles(
                registry, ["pocket"], ["vctk-no-match*"], limit=10, all_profiles=False
            )


if __name__ == "__main__":
    unittest.main()
