from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from assign_voices import format_cast_table, read_audition_cast

from scripts.voice_library.assignment import (
    AssignmentError,
    build_candidate_tiers,
    canonicalize_speaker_rows,
    plan_assignments,
    resolve_fixed_assignments,
    resolve_speaker_aliases,
    speaker_importance,
)


def external_profile(profile_id, pool, rating, gender, *, review="approved", generation="passed"):
    return {
        "profile_id": profile_id,
        "profile_type": "external",
        "source": {"pool": pool, "assignment_permitted": True},
        "reference": {
            "local_path": f"voice_library/references/{profile_id}.wav",
            "sha256": "a" * 64,
            "url": "https://example.invalid/ref.wav",
        },
        "user_assessments": {"pocket": {"rating": rating, "perceived_gender": gender}},
        "engines": {"pocket": {"generation_test": generation, "user_review": review}},
    }


def legacy_profile(profile_id):
    return {
        "profile_id": profile_id,
        "profile_type": "legacy",
        "source": {"pool": "legacy", "assignment_permitted": False},
        "reference": {"local_path": f"tortoise/voices/{profile_id}"},
        "engines": {"pocket": {"generation_test": "not_run", "user_review": "pending"}},
    }


class VoiceAssignmentTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "voice_library/references").mkdir(parents=True)
        (self.root / "tortoise/voices").mkdir(parents=True)

    def tearDown(self):
        self.temp.cleanup()

    def add_external(self, profile):
        path = self.root / profile["reference"]["local_path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"audio")
        return profile

    def add_legacy(self, profile):
        path = self.root / profile["reference"]["local_path"]
        path.mkdir(parents=True, exist_ok=True)
        (path / "1.wav").write_bytes(b"audio")
        return profile

    def test_candidate_tiers_follow_requested_priority(self):
        profiles = {
            "vctk-p225": self.add_external(external_profile("vctk-p225", "vctk", 9, "male")),
            "train_mouse.M": self.add_legacy(legacy_profile("train_mouse.M")),
            "vctk-p229": self.add_external(external_profile("vctk-p229", "vctk", 8, "male")),
            "vctk-p232": self.add_external(external_profile("vctk-p232", "vctk", 7, "male")),
            "unmute-29da": self.add_external(external_profile("unmute-29da", "unmute", 9, "male")),
        }
        tiers = build_candidate_tiers(profiles, "pocket", self.root)
        self.assertEqual(tiers["vctk_rating_9"], ["vctk-p225"])
        self.assertEqual(tiers["train_original"], ["train_mouse.M"])
        self.assertEqual(tiers["vctk_rating_8"], ["vctk-p229"])
        self.assertEqual(tiers["vctk_rating_7"], ["vctk-p232"])
        self.assertEqual(tiers["other_approved"], ["unmute-29da"])

    def test_machine_quality_priority_replaces_user_rating_tiers(self):
        profiles = {
            "vctk-p225": self.add_external(external_profile("vctk-p225", "vctk", 9, "male")),
            "train_mouse.M": self.add_legacy(legacy_profile("train_mouse.M")),
            "vctk-p229": self.add_external(external_profile("vctk-p229", "vctk", 8, "male")),
            "vctk-p232": self.add_external(external_profile("vctk-p232", "vctk", 7, "male")),
            "unmute-29da": self.add_external(external_profile("unmute-29da", "unmute", 9, "male")),
        }
        ranks = {
            "train_mouse.M": 1,
            "vctk-p229": 2,
            "vctk-p225": 3,
            "vctk-p232": 4,
            "unmute-29da": 5,
        }
        tiers = build_candidate_tiers(
            profiles, "pocket", self.root,
            pocket_priority="machine_quality", machine_quality_ranks=ranks,
        )
        self.assertEqual(
            tiers["pocket_machine_quality"],
            ["train_mouse.M", "vctk-p229", "vctk-p225", "vctk-p232", "unmute-29da"],
        )
        rows = [
            {"Speaker": f"Character {index}.M", "voice_actor": ""}
            for index in range(1, 6)
        ]
        assignments, warnings = plan_assignments(
            rows, profiles, "pocket", self.root, force=True,
            pocket_priority="machine_quality", machine_quality_ranks=ranks,
        )
        self.assertEqual(
            [assignments[f"Character {index}.M"][0] for index in range(1, 6)],
            ["train_mouse.M", "vctk-p229", "vctk-p225", "vctk-p232", "unmute-29da"],
        )
        self.assertEqual(warnings, [])
        self.assertTrue(all(tier == "pocket_machine_quality" for _, tier in assignments.values()))

    def test_machine_quality_priority_requires_rank_data_and_only_supports_pocket(self):
        profiles = {
            "vctk-p225": self.add_external(external_profile("vctk-p225", "vctk", 9, "male")),
        }
        with self.assertRaisesRegex(AssignmentError, "requires a non-empty"):
            build_candidate_tiers(
                profiles, "pocket", self.root, pocket_priority="machine_quality"
            )
        with self.assertRaisesRegex(AssignmentError, "only valid for Pocket"):
            build_candidate_tiers(
                profiles, "xtts", self.root, pocket_priority="machine_quality",
                machine_quality_ranks={"vctk-p225": 1},
            )

    def test_assigns_in_priority_order_and_uses_other_voices_only_after_vctk_7(self):
        profiles = {
            "vctk-p225": self.add_external(external_profile("vctk-p225", "vctk", 9, "male")),
            "train_mouse.M": self.add_legacy(legacy_profile("train_mouse.M")),
            "vctk-p229": self.add_external(external_profile("vctk-p229", "vctk", 8, "male")),
            "vctk-p232": self.add_external(external_profile("vctk-p232", "vctk", 7, "male")),
            "unmute-29da": self.add_external(external_profile("unmute-29da", "unmute", 9, "male")),
        }
        rows = [{"Speaker": f"Character {index}.M", "voice_actor": ""} for index in range(1, 6)]
        assignments, warnings = plan_assignments(rows, profiles, "pocket", self.root, force=True)
        self.assertEqual(
            [assignments[f"Character {index}.M"][0] for index in range(1, 6)],
            ["vctk-p225", "train_mouse.M", "vctk-p229", "vctk-p232", "unmute-29da"],
        )
        self.assertEqual(warnings, [])

    def test_speaker_importance_sums_all_rows_and_ignores_csv_order(self):
        rows = [
            {"Speaker": "Minor.M", "assigned_gender": "Male", "Text": "one two"},
            {"Speaker": "Major.M", "assigned_gender": "Male", "Text": "one two three four five"},
            {"Speaker": "Mid.M", "assigned_gender": "Male", "Text": "one two"},
            {"Speaker": "Major.M", "assigned_gender": "Male", "Text": "six seven eight nine ten"},
            {"Speaker": "Mid.M", "assigned_gender": "Male", "Text": "three four five"},
        ]
        ordered, ranks, counts = speaker_importance(rows)
        self.assertEqual(ordered, ["Major.M", "Mid.M", "Minor.M"])
        self.assertEqual(ranks, {"Major.M": 1, "Mid.M": 2, "Minor.M": 3})
        self.assertEqual(counts, {"Minor.M": 2, "Major.M": 10, "Mid.M": 5})

        reversed_rows, reversed_ranks, reversed_counts = speaker_importance(list(reversed(rows)))
        self.assertEqual(reversed_rows, ordered)
        self.assertEqual(reversed_ranks, ranks)
        self.assertEqual(reversed_counts, counts)

    def test_equal_importance_ties_break_by_speaker_id_not_csv_order(self):
        rows = [
            {"Speaker": "char-b.M", "assigned_gender": "Male", "Text": "same spoken words"},
            {"Speaker": "char-a.M", "assigned_gender": "Male", "Text": "same spoken words"},
        ]
        forward = speaker_importance(rows)
        reverse = speaker_importance(list(reversed(rows)))
        self.assertEqual(forward[0], ["char-a.M", "char-b.M"])
        self.assertEqual(reverse, forward)

    def test_most_important_character_gets_highest_priority_voice_not_first_csv_speaker(self):
        profiles = {
            "vctk-p225": self.add_external(external_profile("vctk-p225", "vctk", 9, "male")),
            "train_mouse.M": self.add_legacy(legacy_profile("train_mouse.M")),
            "vctk-p229": self.add_external(external_profile("vctk-p229", "vctk", 8, "male")),
        }
        # The minor character appears first. The lead's total must be summed
        # across the whole book before the tier list is allocated.
        rows = [
            {"Speaker": "Minor.M", "assigned_gender": "Male", "Text": "brief line", "voice_actor": ""},
            {"Speaker": "Lead.M", "assigned_gender": "Male", "Text": "one two three four five six", "voice_actor": ""},
            {"Speaker": "Secondary.M", "assigned_gender": "Male", "Text": "one two three", "voice_actor": ""},
            {"Speaker": "Lead.M", "assigned_gender": "Male", "Text": "seven eight nine ten eleven", "voice_actor": ""},
        ]
        assignments, _ = plan_assignments(rows, profiles, "pocket", self.root, force=True)
        self.assertEqual(assignments["Lead.M"], ("vctk-p225", "vctk_rating_9"))
        self.assertEqual(assignments["Secondary.M"], ("train_mouse.M", "train_original"))
        self.assertEqual(assignments["Minor.M"], ("vctk-p229", "vctk_rating_8"))
        self.assertEqual(list(assignments), ["Lead.M", "Secondary.M", "Minor.M"])

    def test_importance_rank_is_calculated_separately_for_each_gender(self):
        rows = [
            {"Speaker": "Minor.F", "assigned_gender": "Female", "Text": "one"},
            {"Speaker": "Lead.M", "assigned_gender": "Male", "Text": "one two three four"},
            {"Speaker": "Lead.F", "assigned_gender": "Female", "Text": "one two three"},
        ]
        ordered, ranks, counts = speaker_importance(rows)
        self.assertEqual(ranks, {"Lead.F": 1, "Minor.F": 2, "Lead.M": 1})
        self.assertEqual(counts["Lead.F"], 3)
        self.assertEqual(counts["Lead.M"], 4)
        self.assertEqual(ordered, ["Lead.M", "Lead.F", "Minor.F"])


    def test_aliases_aggregate_words_and_share_one_voice_assignment(self):
        profiles = {
            "vctk-p225": self.add_external(external_profile("vctk-p225", "vctk", 9, "female")),
            "vctk-p228": self.add_external(external_profile("vctk-p228", "vctk", 9, "female")),
        }
        rows = [
            {"Speaker": "Narrator", "assigned_gender": "Female", "Text": "one two three", "voice_actor": ""},
            {"Speaker": "Inspector Borlú", "assigned_gender": "Female", "Text": "four five six seven", "voice_actor": ""},
            {"Speaker": "Other.F", "assigned_gender": "Female", "Text": "brief line", "voice_actor": ""},
        ]
        aliases = resolve_speaker_aliases(rows, ["Inspector Borlú=Narrator"])
        canonical_rows = canonicalize_speaker_rows(rows, aliases)
        ordered, ranks, counts = speaker_importance(canonical_rows)
        self.assertEqual(ordered, ["Narrator", "Other.F"])
        self.assertEqual(counts["Narrator"], 7)
        self.assertEqual(ranks["Narrator"], 1)

        assignments, warnings = plan_assignments(
            rows, profiles, "pocket", self.root, force=True,
            aliases=["Inspector Borlú=Narrator"],
        )
        self.assertEqual(assignments["Narrator"], assignments["Inspector Borlú"])
        self.assertNotEqual(assignments["Narrator"][0], assignments["Other.F"][0])
        self.assertEqual(warnings, [])

    def test_aliases_reject_unknown_names_and_cycles(self):
        rows = [
            {"Speaker": "Narrator", "Text": "hello"},
            {"Speaker": "Inspector Borlú", "Text": "there"},
        ]
        with self.assertRaisesRegex(AssignmentError, "not present"):
            resolve_speaker_aliases(rows, ["Unknown=Narrator"])
        with self.assertRaisesRegex(AssignmentError, "cycle"):
            resolve_speaker_aliases(rows, ["Narrator=Inspector Borlú", "Inspector Borlú=Narrator"])

    def test_aliases_reject_conflicting_gender_metadata(self):
        profiles = {
            "vctk-p225": self.add_external(external_profile("vctk-p225", "vctk", 9, "male")),
        }
        rows = [
            {"Speaker": "Narrator", "assigned_gender": "Female", "Text": "hello"},
            {"Speaker": "Inspector Borlú", "assigned_gender": "Male", "Text": "there"},
        ]
        with self.assertRaisesRegex(AssignmentError, "conflicting assigned_gender"):
            plan_assignments(
                rows, profiles, "pocket", self.root, force=True,
                aliases=["Inspector Borlú=Narrator"],
            )

    def test_aliases_reject_conflicting_overrides(self):
        profiles = {
            "vctk-p225": self.add_external(external_profile("vctk-p225", "vctk", 9, "female")),
            "vctk-p228": self.add_external(external_profile("vctk-p228", "vctk", 9, "female")),
        }
        rows = [
            {"Speaker": "Narrator", "assigned_gender": "Female", "Text": "hello"},
            {"Speaker": "Inspector Borlú", "assigned_gender": "Female", "Text": "there"},
        ]
        with self.assertRaisesRegex(AssignmentError, "conflicting --override"):
            plan_assignments(
                rows, profiles, "pocket", self.root, force=True,
                aliases=["Inspector Borlú=Narrator"],
                overrides=["Narrator=vctk-p225", "Inspector Borlú=vctk-p228"],
            )


    def test_reuse_warning_includes_character_number_word_count_and_gender(self):
        profiles = {
            "vctk-p225": self.add_external(external_profile("vctk-p225", "vctk", 9, "male")),
        }
        rows = [
            {"Speaker": "Lead.M", "assigned_gender": "Male", "Text": "one two three four", "voice_actor": ""},
            {"Speaker": "Minor.M", "assigned_gender": "Male", "Text": "single", "voice_actor": ""},
        ]
        _, warnings = plan_assignments(rows, profiles, "pocket", self.root, force=True)
        self.assertEqual(len(warnings), 1)
        self.assertIn("character #2", warnings[0])
        self.assertIn("1 word", warnings[0])
        self.assertIn("male", warnings[0])

    def test_cast_table_aligns_fields_and_shows_aliases_and_reuse(self):
        rendered = format_cast_table(
            ["Narrator", "Other.F"],
            {"Narrator": ["Narrator", "Inspector Borlú"], "Other.F": ["Other.F"]},
            {"Narrator": 56495 + 16190, "Other.F": 1},
            {"Narrator": "female", "Other.F": "female"},
            {"Narrator": ("vctk-p226", "vctk_rating_9"),
             "Other.F": ("vctk-p226", "reused_vctk_rating_9")},
        )
        self.assertIn("Inspector Borlú", rendered)
        self.assertIn("72,685", rendered)
        self.assertIn("REUSED — VCTK rating 9", rendered)
        self.assertIn("Assigned voice", rendered)


    def test_only_lower_half_of_gender_pool_can_be_reused_and_reuse_is_balanced(self):
        profiles = {
            f"vctk-p{profile_number}": self.add_external(
                external_profile(f"vctk-p{profile_number}", "vctk", 9, "male")
            )
            for profile_number in (225, 226, 227, 228)
        }
        rows = [
            {"Speaker": f"Character {index}.M", "assigned_gender": "Male",
             "Text": "spoken words " * (10 - index), "voice_actor": ""}
            for index in range(1, 7)
        ]
        assignments, warnings = plan_assignments(
            rows, profiles, "pocket", self.root, force=True
        )
        actors = [assignments[f"Character {index}.M"][0] for index in range(1, 7)]
        # The two highest-priority IDs are allocated once and never reused.
        self.assertEqual(actors[:4], ["vctk-p225", "vctk-p226", "vctk-p227", "vctk-p228"])
        self.assertNotIn(actors[4], {"vctk-p225", "vctk-p226"})
        self.assertNotIn(actors[5], {"vctk-p225", "vctk-p226"})
        self.assertEqual(actors[4:], ["vctk-p227", "vctk-p228"])
        self.assertEqual(len(warnings), 2)
        self.assertTrue(all("lower-half voice" in warning for warning in warnings))


    def test_odd_voice_pool_rounds_protected_half_up(self):
        profiles = {
            f"vctk-p{profile_number}": self.add_external(
                external_profile(f"vctk-p{profile_number}", "vctk", 9, "male")
            )
            for profile_number in (225, 226, 227)
        }
        rows = [
            {"Speaker": f"Character {index}.M", "assigned_gender": "Male",
             "Text": "spoken words " * (5 - index), "voice_actor": ""}
            for index in range(1, 5)
        ]
        assignments, warnings = plan_assignments(
            rows, profiles, "pocket", self.root, force=True
        )
        actors = [assignments[f"Character {index}.M"][0] for index in range(1, 5)]
        self.assertEqual(actors[:3], ["vctk-p225", "vctk-p226", "vctk-p227"])
        self.assertEqual(actors[3], "vctk-p227")
        self.assertEqual(len(warnings), 1)
        self.assertIn("character #4", warnings[0])

    def test_single_candidate_is_protected_and_cannot_be_reused(self):
        profiles = {
            "vctk-p225": self.add_external(external_profile("vctk-p225", "vctk", 9, "male")),
        }
        rows = [
            {"Speaker": "Lead.M", "assigned_gender": "Male", "Text": "many spoken words"},
            {"Speaker": "Minor.M", "assigned_gender": "Male", "Text": "one"},
        ]
        with self.assertRaisesRegex(AssignmentError, "protected top 50%.*never reused"):
            plan_assignments(rows, profiles, "pocket", self.root, force=True)

    def test_top_half_is_calculated_separately_for_each_gender(self):
        profiles = {
            "vctk-m225": self.add_external(external_profile("vctk-m225", "vctk", 9, "male")),
            "vctk-m226": self.add_external(external_profile("vctk-m226", "vctk", 9, "male")),
            "vctk-m227": self.add_external(external_profile("vctk-m227", "vctk", 9, "male")),
            "vctk-m228": self.add_external(external_profile("vctk-m228", "vctk", 9, "male")),
            "vctk-f225": self.add_external(external_profile("vctk-f225", "vctk", 9, "female")),
            "vctk-f226": self.add_external(external_profile("vctk-f226", "vctk", 9, "female")),
        }
        rows = [
            {"Speaker": f"Male {index}.M", "assigned_gender": "Male", "Text": "words" * 4}
            for index in range(1, 6)
        ] + [
            {"Speaker": f"Female {index}.F", "assigned_gender": "Female", "Text": "words" * 4}
            for index in range(1, 4)
        ]
        assignments, _ = plan_assignments(rows, profiles, "pocket", self.root, force=True)
        male_reused = assignments["Male 5.M"][0]
        female_reused = assignments["Female 3.F"][0]
        self.assertNotIn(male_reused, {"vctk-m225", "vctk-m226"})
        self.assertNotIn(female_reused, {"vctk-f225"})

    def test_rejected_and_unapproved_external_profiles_are_not_auto_selected(self):
        profiles = {
            "vctk-p225": self.add_external(external_profile("vctk-p225", "vctk", 9, "male", review="rejected")),
            "vctk-p226": self.add_external(external_profile("vctk-p226", "vctk", 9, "male", generation="not_run")),
        }
        tiers = build_candidate_tiers(profiles, "pocket", self.root)
        self.assertEqual(sum(map(len, tiers.values())), 0)

    def test_existing_valid_assignment_is_preserved_unless_forced(self):
        profiles = {
            "vctk-p225": self.add_external(external_profile("vctk-p225", "vctk", 9, "male")),
            "unmute-29da": self.add_external(external_profile("unmute-29da", "unmute", 9, "male")),
        }
        rows = [{"Speaker": "Character.M", "voice_actor": "unmute-29da", "voice_assignment_engine": "pocket"}]
        kept, _ = plan_assignments(rows, profiles, "pocket", self.root)
        forced, _ = plan_assignments(rows, profiles, "pocket", self.root, force=True)
        self.assertEqual(kept["Character.M"][0], "unmute-29da")
        self.assertEqual(forced["Character.M"][0], "vctk-p225")

    def test_force_rebuild_ignores_inconsistent_existing_rows(self):
        profiles = {
            "vctk-p225": self.add_external(external_profile("vctk-p225", "vctk", 9, "male")),
        }
        rows = [
            {"Speaker": "Character.M", "voice_actor": "old-a"},
            {"Speaker": "Character.M", "voice_actor": "old-b"},
        ]
        assigned, _ = plan_assignments(rows, profiles, "pocket", self.root, force=True)
        self.assertEqual(assigned["Character.M"][0], "vctk-p225")

    def test_failed_profiles_and_engine_unapproved_profiles_are_excluded(self):
        failed = self.add_external(
            external_profile("vctk-p225", "vctk", 9, "male", generation="failed")
        )
        not_approved_for_engine = self.add_external(
            external_profile("vctk-p226", "vctk", 9, "male")
        )
        not_approved_for_engine["engines"]["xtts"] = {
            "generation_test": "not_run", "user_review": "pending"
        }
        profiles = {
            "vctk-p225": failed,
            "vctk-p226": not_approved_for_engine,
        }
        pocket_candidates = build_candidate_tiers(profiles, "pocket", self.root)
        xtts_candidates = build_candidate_tiers(profiles, "xtts", self.root)
        self.assertEqual(sum(map(len, pocket_candidates.values())), 1)
        self.assertEqual(pocket_candidates["vctk_rating_9"], ["vctk-p226"])
        self.assertEqual(sum(map(len, xtts_candidates.values())), 0)

    def test_assigned_gender_column_is_used_for_narrator(self):
        profiles = {
            "vctk-p225": self.add_external(external_profile("vctk-p225", "vctk", 9, "male")),
            "vctk-p228": self.add_external(external_profile("vctk-p228", "vctk", 9, "female")),
        }
        rows = [{"Speaker": "Narrator", "assigned_gender": "Female", "voice_actor": ""}]
        assigned, _ = plan_assignments(rows, profiles, "pocket", self.root, force=True)
        self.assertEqual(assigned["Narrator"], ("vctk-p228", "vctk_rating_9"))

    def test_assigned_gender_column_overrides_speaker_suffix(self):
        profiles = {
            "vctk-p225": self.add_external(external_profile("vctk-p225", "vctk", 9, "male")),
            "vctk-p228": self.add_external(external_profile("vctk-p228", "vctk", 9, "female")),
        }
        rows = [{"Speaker": "Character.M", "assigned_gender": "F", "voice_actor": ""}]
        assigned, _ = plan_assignments(rows, profiles, "pocket", self.root, force=True)
        self.assertEqual(assigned["Character.M"][0], "vctk-p228")

    def test_assigned_gender_conflicts_for_same_speaker_are_rejected(self):
        profiles = {
            "vctk-p225": self.add_external(external_profile("vctk-p225", "vctk", 9, "male")),
        }
        rows = [
            {"Speaker": "Narrator", "assigned_gender": "Male", "voice_actor": ""},
            {"Speaker": "Narrator", "assigned_gender": "Female", "voice_actor": ""},
        ]
        with self.assertRaisesRegex(AssignmentError, "conflicting assigned_gender"):
            plan_assignments(rows, profiles, "pocket", self.root, force=True)

    def test_unknown_assigned_gender_does_not_fall_back_to_speaker_suffix(self):
        profiles = {
            "vctk-p225": self.add_external(external_profile("vctk-p225", "vctk", 9, "male")),
        }
        rows = [{"Speaker": "Character.M", "assigned_gender": "Unknown", "voice_actor": ""}]
        with self.assertRaisesRegex(AssignmentError, "assigned_gender is blank or Unknown"):
            plan_assignments(rows, profiles, "pocket", self.root, force=True)

    def test_old_csv_without_assigned_gender_uses_legacy_suffix_fallback(self):
        profiles = {
            "vctk-p225": self.add_external(external_profile("vctk-p225", "vctk", 9, "male")),
        }
        rows = [{"Speaker": "Character.M", "voice_actor": ""}]
        assigned, _ = plan_assignments(rows, profiles, "pocket", self.root, force=True)
        self.assertEqual(assigned["Character.M"][0], "vctk-p225")

    def test_genderless_old_csv_still_requires_explicit_override(self):
        profiles = {
            "vctk-p225": self.add_external(external_profile("vctk-p225", "vctk", 9, "male")),
        }
        rows = [{"Speaker": "Narrator", "voice_actor": ""}]
        with self.assertRaisesRegex(AssignmentError, "no assigned_gender column"):
            plan_assignments(rows, profiles, "pocket", self.root, force=True)
        assigned, _ = plan_assignments(
            rows, profiles, "pocket", self.root, force=True,
            overrides=["Narrator=vctk-p225"],
        )
        self.assertEqual(assigned["Narrator"], ("vctk-p225", "manual_override"))

    def test_engine_change_reassigns_prior_engine_mapping(self):
        profiles = {
            "vctk-p225": self.add_external(external_profile("vctk-p225", "vctk", 9, "male")),
            "unmute-29da": self.add_external(external_profile("unmute-29da", "unmute", 9, "male")),
        }
        rows = [{"Speaker": "Character.M", "voice_actor": "unmute-29da", "voice_assignment_engine": "xtts"}]
        assigned, warnings = plan_assignments(rows, profiles, "pocket", self.root)
        self.assertEqual(assigned["Character.M"][0], "vctk-p225")
        self.assertTrue(any("rebuilding them for pocket" in item for item in warnings))

    def test_resolve_fixed_assignments_reserves_existing_and_override_voices(self):
        profiles = {
            "vctk-p225": self.add_external(external_profile("vctk-p225", "vctk", 9, "male")),
            "vctk-p232": self.add_external(external_profile("vctk-p232", "vctk", 7, "female")),
        }
        rows = [
            {"Speaker": "Existing.M", "Text": "One.", "voice_actor": "vctk-p225",
             "voice_assignment_engine": "pocket"},
            {"Speaker": "Forced.F", "Text": "Two.", "voice_actor": "",
             "voice_assignment_engine": "pocket"},
            {"Speaker": "Automatic.M", "Text": "Three.", "voice_actor": "",
             "voice_assignment_engine": "pocket"},
        ]
        fixed, warnings = resolve_fixed_assignments(
            rows, profiles, "pocket", self.root,
            overrides=["Forced.F=vctk-p232"],
        )
        self.assertEqual(fixed, {"Existing.M": "vctk-p225", "Forced.F": "vctk-p232"})
        self.assertEqual(warnings, [])

    def test_resolve_fixed_assignments_force_drops_existing_assignment(self):
        profiles = {
            "vctk-p225": self.add_external(external_profile("vctk-p225", "vctk", 9, "male")),
        }
        rows = [
            {"Speaker": "Existing.M", "Text": "One.", "voice_actor": "vctk-p225",
             "voice_assignment_engine": "pocket"},
        ]
        fixed, warnings = resolve_fixed_assignments(
            rows, profiles, "pocket", self.root, force=True,
        )
        self.assertEqual(fixed, {})
        self.assertEqual(warnings, [])

    def test_read_audition_cast_preserves_fixed_override_and_validates_auto_voice(self):
        profiles = {
            "vctk-p225": self.add_external(external_profile("vctk-p225", "vctk", 9, "male")),
            "vctk-p232": self.add_external(external_profile("vctk-p232", "vctk", 7, "female")),
        }
        cast_path = self.root / "cast_suggestions_pace.csv"
        cast_path.write_text(
            "cast_priority,speaker,voice_actor,assignment_kind\n"
            "pace,Existing.M,vctk-p225,fixed_assignment\n"
            "pace,Automatic.F,vctk-p232,unique_audition_score\n",
            encoding="utf-8",
        )
        assignments = read_audition_cast(
            cast_path, "pace", ["Existing.M", "Automatic.F"], profiles, "pocket",
            self.root, {"Existing.M": "male", "Automatic.F": "female"},
            {"Existing.M": "vctk-p225"},
        )
        self.assertEqual(assignments["Existing.M"], ("vctk-p225", "fixed_assignment"))
        self.assertEqual(assignments["Automatic.F"], ("vctk-p232", "auditions_pace"))

    def test_read_audition_cast_rejects_gender_mismatch(self):
        profiles = {
            "vctk-p232": self.add_external(external_profile("vctk-p232", "vctk", 7, "female")),
        }
        cast_path = self.root / "cast_suggestions_pace.csv"
        cast_path.write_text(
            "cast_priority,speaker,voice_actor\npace,Character.M,vctk-p232\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(AssignmentError, "gender-mismatched"):
            read_audition_cast(
                cast_path, "pace", ["Character.M"], profiles, "pocket",
                self.root, {"Character.M": "male"}, {},
            )

    def test_candidate_gender_must_match_speaker(self):
        profiles = {
            "vctk-p225": self.add_external(external_profile("vctk-p225", "vctk", 9, "female")),
        }
        rows = [{"Speaker": "Character.M", "voice_actor": ""}]
        with self.assertRaisesRegex(AssignmentError, "No eligible male voice"):
            plan_assignments(rows, profiles, "pocket", self.root, force=True)


if __name__ == "__main__":
    unittest.main()
