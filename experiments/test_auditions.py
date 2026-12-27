from __future__ import annotations

import csv
import json
import tempfile
import unittest
import wave
from array import array
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from experiments.auditions import (
    AuditionClipCache,
    build_naturalness_shortlists,
    add_candidate_speed_wpm,
    audition_clip_cache_key,
    existing_audition_wav,
    analyze_speakers,
    audition_profiles,
    chapter_distance,
    classify_delivery,
    expected_pause_seconds,
    index_legacy_audition_clips,
    index_previous_audition_analysis,
    load_pause_aligner,
    order_candidates,
    pause_alignment_metrics,
    reference_speed_options,
    refresh_speed_wpm_reports,
    read_csv,
    representative_lines,
    reusable_actor_is_safe,
    score_audition_result,
    score_for_cast,
    select_role_audition_lines,
    select_speaker_rows,
    text_word_boundaries,
    wav_metrics,
    write_csv,
    write_json,
    write_outputs,
)
import voxnovel_tts_engine

from scripts.voice_library.assignment import (
    canonicalize_speaker_rows,
    resolve_speaker_aliases,
    speaker_genders,
)


class CharacterVoiceFitTests(unittest.TestCase):
    def test_classifies_delivery_types(self) -> None:
        self.assertEqual(classify_delivery("Wait here. Keep the door closed."), "B03")
        self.assertEqual(classify_delivery("Who called? When did they arrive?"), "B04")
        self.assertEqual(
            classify_delivery(
                "If he arrived before noon, and the meeting was cancelled, why did nobody from the office call the inspector?"
            ),
            "B05",
        )
        self.assertEqual(classify_delivery("I thought I knew—well, perhaps not..."), "B06")
        self.assertEqual(classify_delivery("Stop! We have no time!"), "B07")
        self.assertEqual(
            classify_delivery("The door stood open, its hinges moved, and the rain came in."),
            "B02",
        )
        self.assertEqual(
            classify_delivery(
                "I suppose I knew it was coming. There had been signs for weeks, small things I had chosen not to notice. It is easier to explain them away when you still believe tomorrow will be different."
            ),
            "B08",
        )

    def test_audition_profiles_reads_latest_nisqa_naturalness_median(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            registry_path = root / "voice_registry.json"
            registry_path.write_text(json.dumps({
                "engines": {
                    "pocket": {"assignment_ready_profile_ids": ["vctk-p255", "vctk-p256"]}
                },
                "profiles": {
                    "vctk-p255": {
                        "profile_id": "vctk-p255",
                        "profile_type": "external",
                        "reference": {"local_path": "voice_library/references/vctk-p255.wav"},
                        "source": {"assignment_permitted": True},
                        "engines": {"pocket": {
                            "generation_test": "passed",
                            "user_review": "approved",
                            "naturalness": {"latest": {
                                "nisqa_tts": {"naturalness_median": 4.61234}
                            }},
                        }},
                    },
                    "vctk-p256": {
                        "profile_id": "vctk-p256",
                        "profile_type": "external",
                        "reference": {"local_path": "voice_library/references/vctk-p256.wav"},
                        "source": {"assignment_permitted": True},
                        "engines": {"pocket": {
                            "generation_test": "passed",
                            "user_review": "approved",
                            "naturalness": None,
                        }},
                    },
                },
            }), encoding="utf-8")

            with (
                patch("experiments.auditions.is_engine_eligible", return_value=True),
                patch("experiments.auditions.has_usable_reference", return_value=True),
                patch("experiments.auditions.profile_gender", return_value="female"),
            ):
                candidates = audition_profiles(registry_path, root)

        self.assertEqual(candidates["vctk-p255"]["nisqa_tts_naturalness"], 4.61234)
        self.assertIsNone(candidates["vctk-p256"]["nisqa_tts_naturalness"])

    def test_analysis_ignores_existing_voice_actor_and_has_no_target_wpm(self) -> None:
        rows = [
            {"Speaker": "A", "Text": "Wait here.", "assigned_gender": "male", "voice_actor": "wrong-voice"},
            {"Speaker": "A", "Text": "Why did you leave?", "assigned_gender": "male", "voice_actor": "another-wrong-voice"},
            {"Speaker": "B", "Text": "I am ready, although I am not certain.", "assigned_gender": "female", "voice_actor": "anything"},
        ]
        summary, profiles = analyze_speakers(rows)
        self.assertEqual(set(profiles), {"A", "B"})
        self.assertEqual(profiles["A"]["word_count"], 6)
        self.assertEqual(profiles["A"]["gender"], "male")
        self.assertEqual(profiles["B"]["gender"], "female")
        self.assertIn("B03", profiles["A"]["delivery_types"])
        self.assertIn("B04", profiles["A"]["delivery_types"])
        self.assertEqual(len(summary), 2)
        self.assertNotIn("target_gross_wpm", profiles["A"])
        self.assertNotIn("target_gross_wpm", summary[0])
        self.assertGreaterEqual(profiles["A"]["expected_internal_pause_seconds"], 0)

    def test_aliases_merge_rows_before_role_analysis(self) -> None:
        rows = [
            {"Speaker": "Narrator", "Text": "The first line.", "assigned_gender": "Male", "voice_actor": "ignored"},
            {"Speaker": "Inspector Borlú", "Text": "The second line?", "assigned_gender": "Male", "voice_actor": "ignored-too"},
            {"Speaker": "Other", "Text": "One short line.", "assigned_gender": "Female"},
        ]
        alias_map = resolve_speaker_aliases(rows, ["Inspector Borlú=Narrator"])
        canonical = canonicalize_speaker_rows(rows, alias_map)
        genders = speaker_genders(canonical)
        _summary, profiles = analyze_speakers(canonical)
        self.assertEqual(alias_map["Inspector Borlú"], "Narrator")
        self.assertEqual(profiles["Narrator"]["line_count"], 2)
        self.assertEqual(profiles["Narrator"]["word_count"], 6)
        self.assertEqual(genders["Narrator"], "male")
        self.assertNotIn("Inspector Borlú", profiles)

    def test_alias_resolution_rejects_unknown_and_conflicting_gender(self) -> None:
        rows = [
            {"Speaker": "Narrator", "Text": "Hello.", "assigned_gender": "Female"},
            {"Speaker": "Inspector Borlú", "Text": "There.", "assigned_gender": "Male"},
        ]
        with self.assertRaises(ValueError):
            resolve_speaker_aliases(rows, ["Unknown=Narrator"])
        aliases = resolve_speaker_aliases(rows, ["Inspector Borlú=Narrator"])
        with self.assertRaisesRegex(ValueError, "conflicting assigned_gender"):
            speaker_genders(canonicalize_speaker_rows(rows, aliases))

    def test_character_smoke_limit_uses_line_count_before_word_count(self) -> None:
        rows = [
            {"speaker": "A", "line_count": 100, "word_count": 100},
            {"speaker": "B", "line_count": 120, "word_count": 50},
            {"speaker": "C", "line_count": 90, "word_count": 1000},
        ]
        selected = select_speaker_rows(rows, 2)
        self.assertEqual([row["speaker"] for row in selected], ["A", "B"])
        self.assertEqual(len(select_speaker_rows(rows, 0)), 3)

    def test_representative_lines_cover_delivery_and_diverse_punctuation(self) -> None:
        lines = representative_lines([
            "Wait here.",
            "The door is open, and the lights are still on.",
            "Where did you go?",
            "I thought I recognised the voice—well, almost recognised it.",
            "If this was planned before midnight, why did nobody tell me what was happening?",
            "Stop; the building is empty!",
        ])
        kinds = {kind for line in lines for kind in line["line_types"]}
        self.assertIn("short_statement", kinds)
        self.assertIn("long_sentence", kinds)
        self.assertIn("question", kinds)
        punctuation_kinds = {kind for kind in kinds if kind.startswith("punctuation:")}
        self.assertTrue(punctuation_kinds)
        self.assertLessEqual(len(lines), 5)
        self.assertEqual(len({line["text"] for line in lines}), len(lines))
        self.assertTrue(all(line["expected_pause_seconds"] >= 0 for line in lines))

    def test_fixed_speed_grid_always_starts_with_original_reference(self) -> None:
        self.assertEqual(
            reference_speed_options(attempts=5),
            [1.00, 0.95, 0.90, 0.85, 0.80],
        )
        self.assertEqual(
            reference_speed_options(attempts=3),
            [1.00, 0.95, 0.90],
        )
        self.assertEqual(reference_speed_options(attempts=1), [1.00])
        self.assertEqual(reference_speed_options(attempts=3, refine=False), [1.00])
        with self.assertRaises(ValueError):
            reference_speed_options(attempts=6)

    def test_naturalness_shortlist_is_two_per_unfilled_leading_role_and_gender(self) -> None:
        roles = ["M1", "M2", "F1", "M-fixed"]
        speaker_profiles = {
            "M1": {"important_role": True, "gender": "male"},
            "M2": {"important_role": True, "gender": "male"},
            "F1": {"important_role": True, "gender": "female"},
            "M-fixed": {"important_role": True, "gender": "male"},
        }
        candidates = {}
        for index, score in enumerate((4.1, 4.9, 4.8, 4.7, 4.6), start=1):
            actor = f"male-{index}"
            candidates[actor] = {
                "voice_actor": actor, "gender": "male",
                "nisqa_tts_naturalness": score,
            }
        for index, score in enumerate((4.2, 4.8, 4.6), start=1):
            actor = f"female-{index}"
            candidates[actor] = {
                "voice_actor": actor, "gender": "female",
                "nisqa_tts_naturalness": score,
            }
        candidates["male-no-score"] = {
            "voice_actor": "male-no-score", "gender": "male",
            "nisqa_tts_naturalness": None,
        }
        shortlist, details = build_naturalness_shortlists(
            roles, speaker_profiles, candidates, {"M-fixed": "male-4"}
        )
        # One unfilled female lead and two unfilled male leads: at most 2 and 4.
        self.assertEqual(shortlist["male"], {"male-2", "male-3", "male-5", "male-1"})
        self.assertEqual(shortlist["female"], {"female-2", "female-3"})
        self.assertNotIn("male-4", shortlist["male"])
        self.assertEqual(details["male"]["maximum_voice_count"], 4)
        self.assertEqual(details["female"]["maximum_voice_count"], 2)

    def test_naturalness_shortlist_excludes_unscored_voices_and_ignores_minor_roles(self) -> None:
        roles = ["lead", "minor"]
        speaker_profiles = {
            "lead": {"important_role": True, "gender": "male"},
            "minor": {"speaker": "minor", "important_role": False, "gender": "female"},
        }
        candidates = {
            "scored-m": {"voice_actor": "scored-m", "gender": "male", "nisqa_tts_naturalness": 4.4},
            "unscored-m": {"voice_actor": "unscored-m", "gender": "male", "nisqa_tts_naturalness": None},
            "scored-f": {"voice_actor": "scored-f", "gender": "female", "nisqa_tts_naturalness": 4.8},
        }
        shortlist, details = build_naturalness_shortlists(
            roles, speaker_profiles, candidates, {}
        )
        self.assertEqual(shortlist, {"male": {"scored-m"}})
        self.assertEqual(details["male"]["maximum_voice_count"], 2)
        # The caller applies the shortlist only to important roles; minor-role pools stay broad.
        self.assertEqual(
            [item["voice_actor"] for item in order_candidates(speaker_profiles["minor"], candidates)],
            ["scored-f"],
        )

    def test_order_candidates_includes_every_gender_match_without_static_priority(self) -> None:
        profile = {"speaker": "role", "gender": "male"}
        candidates = {
            "vctk-9": {"voice_actor": "vctk-9", "gender": "male", "user_rating": 9},
            "train-original": {"voice_actor": "train-original", "gender": "male", "user_rating": 0},
            "vctk-8": {"voice_actor": "vctk-8", "gender": "male", "user_rating": 8},
            "female": {"voice_actor": "female", "gender": "female"},
            "unknown": {"voice_actor": "unknown", "gender": "unknown"},
        }
        ordered = order_candidates(profile, candidates)
        self.assertEqual(
            [item["voice_actor"] for item in ordered],
            ["train-original", "vctk-8", "vctk-9"],
        )
        self.assertEqual([item["candidate_order"] for item in ordered], [1, 2, 3])
        quality = {
            "vctk-8": {"machine_quality_rank": 999},
            "vctk-9": {"machine_quality_rank": 1},
        }
        self.assertEqual(
            [item["voice_actor"] for item in order_candidates(profile, candidates, quality, "machine_quality")],
            ["train-original", "vctk-8", "vctk-9"],
        )

    def test_score_uses_full_duration_and_acceptable_wpm_band(self) -> None:
        def score_at(wpm, max_wpm=165.0):
            duration = 4 * 60.0 / wpm
            return score_audition_result({
                "line_metrics": [{"text": "One two three four.", "duration_seconds": duration}]
            }, max_target_wpm=max_wpm)

        for in_band_wpm in (155.0, 160.0, 165.0):
            result = score_at(in_band_wpm)
            self.assertAlmostEqual(result["gross_wpm"], in_band_wpm, places=2)
            self.assertEqual(result["pace_score"], 100.0)
            self.assertEqual(result["pace_band_status"], "within_range")

        slower = score_at(140.0)
        self.assertAlmostEqual(slower["gross_wpm"], 140.0, places=2)
        self.assertAlmostEqual(slower["pace_score"], 100.0 * (1.0 - 15.0 / 155.0), places=2)
        self.assertEqual(slower["pace_band_status"], "below_range")

        faster = score_at(170.0)
        self.assertAlmostEqual(faster["pace_score"], 100.0 * (1.0 - 5.0 / 165.0), places=2)
        self.assertEqual(faster["pace_band_status"], "above_range")

        no_upper_limit = score_at(190.0, max_wpm=None)
        self.assertEqual(no_upper_limit["pace_score"], 100.0)
        self.assertIsNone(no_upper_limit["target_wpm_max"])

    def test_acting_cast_uses_equal_pace_and_punctuation_weights(self) -> None:
        result = score_audition_result({
            "line_metrics": [{
                "text": "Wait, stop; now.",
                "duration_seconds": 3 * 60.0 / 155.0,
                "pause_alignment": {
                    "expected_punctuation_boundaries": 2,
                    "aligned_punctuation_boundaries": 2,
                    "boundaries": [
                        {"expected_pause_ms": 180, "actual_pause_ms": 180, "pause_detected": True},
                        {"expected_pause_ms": 240, "actual_pause_ms": 0, "pause_detected": False},
                    ],
                },
            }]
        })
        self.assertEqual(result["pace_score"], 100.0)
        self.assertEqual(result["acting_score"], 50.0)
        self.assertEqual(result["acting_composite_score"], 75.0)
        self.assertEqual(score_for_cast(result, "pace")["audition_score"], 100.0)
        self.assertEqual(score_for_cast(result, "acting")["audition_score"], 50.0)
        self.assertEqual(score_for_cast(result, "blend")["audition_score"], 75.0)

        acting_weighted = score_audition_result({
            "line_metrics": [{
                "text": "Wait, stop; now.",
                "duration_seconds": 3 * 60.0 / 155.0,
                "pause_alignment": {
                    "expected_punctuation_boundaries": 2,
                    "aligned_punctuation_boundaries": 2,
                    "boundaries": [
                        {"expected_pause_ms": 180, "actual_pause_ms": 180, "pause_detected": True},
                        {"expected_pause_ms": 240, "actual_pause_ms": 0, "pause_detected": False},
                    ],
                },
            }]
        }, acting_weight_percent=70.0)
        self.assertEqual(acting_weighted["acting_weight_percent"], 70.0)
        self.assertEqual(acting_weighted["pace_weight_percent"], 30.0)
        self.assertEqual(acting_weighted["acting_composite_score"], 65.0)
        self.assertEqual(score_for_cast(acting_weighted, "acting")["audition_score"], 50.0)
        self.assertEqual(score_for_cast(acting_weighted, "blend")["audition_score"], 65.0)

    def test_acting_detection_strength_is_continuous_below_pause_threshold(self) -> None:
        result = score_audition_result({
            "line_metrics": [{
                "text": "Wait, stop.",
                "duration_seconds": 2 * 60.0 / 155.0,
                "pause_alignment": {
                    "expected_punctuation_boundaries": 1,
                    "aligned_punctuation_boundaries": 1,
                    "boundaries": [{
                        "expected_pause_ms": 180,
                        "actual_pause_ms": 45,
                        "pause_detected": False,
                    }],
                },
            }]
        })
        self.assertAlmostEqual(result["pace_score"], 100.0, places=2)
        self.assertAlmostEqual(result["acting_score"], 44.75, places=2)
        self.assertAlmostEqual(result["acting_composite_score"], 72.38, places=2)

    def test_acting_score_penalizes_unaligned_expected_pause_boundaries(self) -> None:
        result = score_audition_result({
            "line_metrics": [{
                "text": "Wait, stop.",
                "duration_seconds": 2.0,
                "pause_alignment": {
                    "expected_punctuation_boundaries": 1,
                    "aligned_punctuation_boundaries": 0,
                    "boundaries": [],
                },
            }]
        })
        self.assertEqual(result["acting_score"], 0.0)
        self.assertEqual(result["acting_coverage"], 0.0)

    def test_unrun_alignment_is_not_mistaken_for_no_punctuation(self) -> None:
        result = score_audition_result({
            "line_metrics": [{
                "text": "Wait, stop.",
                "duration_seconds": 1.0,
            }]
        })
        self.assertIsNone(result["acting_score"])
        self.assertIsNone(result["acting_composite_score"])
        self.assertEqual(result["acting_status"], "alignment_not_run")
        self.assertIsNone(score_for_cast(result, "acting")["audition_score"])

    def test_acting_score_is_neutral_when_sample_has_no_internal_punctuation(self) -> None:
        result = score_audition_result({
            "line_metrics": [{"text": "Wait here.", "duration_seconds": 2.0}]
        })
        self.assertEqual(result["acting_score"], 50.0)
        self.assertEqual(result["acting_status"], "no_expected_punctuation_neutral")
        self.assertAlmostEqual(
            result["acting_composite_score"],
            25.0 + result["pace_score"] / 2.0,
            places=1,
        )

    def test_minor_role_audition_uses_at_most_two_representative_lines(self) -> None:
        texts = [
            "Wait here.",
            "The door stood open, its hinges moved, and the rain came in.",
            "Where did you go?",
            "I thought I recognised the voice—well, almost recognised it.",
        ]
        minor = select_role_audition_lines(texts, important=False)
        minor_two = select_role_audition_lines(texts, important=False, minor_sample_lines=2)
        major = select_role_audition_lines(texts, important=True)
        self.assertEqual(len(minor), 1)
        self.assertLessEqual(len(minor_two), 2)
        self.assertGreaterEqual(len(major), len(minor_two))
        self.assertTrue(
            any(minor[0]["punctuation"].get(mark, 0) for mark in ("comma", "semicolon", "colon", "dash", "ellipsis"))
        )
        self.assertTrue(any("question" in line["line_types"] for line in minor_two))

    def test_approved_roster_includes_approved_pocket_and_local_train_controls(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "legacy" / "train_atkins.F").mkdir(parents=True)
            (root / "legacy" / "train_atkins.F" / "ref.wav").write_bytes(b"RIFF")
            registry = {
                "engines": {"pocket": {"assignment_ready_profile_ids": ["approved-male"]}},
                "profiles": {
                    "approved-male": {
                        "profile_type": "external",
                        "engines": {"pocket": {
                            "assignment_ready": True,
                            "generation_test": "passed",
                            "user_review": "approved",
                        }},
                        "source": {"pool": "vctk", "assignment_permitted": True},
                        "user_assessments": {"pocket": {"perceived_gender": "male", "rating": 9}},
                        "reference": {
                            "url": "https://example.invalid/ref.wav",
                            "sha256": "abc",
                            "local_path": "cache/approved-male/ref.wav",
                        },
                    },
                    "train_atkins.F": {
                        "profile_type": "legacy",
                        "engines": {"pocket": {
                            "assignment_ready": False,
                            "generation_test": "not_run",
                            "user_review": "pending",
                        }},
                        "source": {
                            "pool": "legacy",
                            "assignment_permitted": False,
                            "usage_status": "hold_pending_provenance_review",
                        },
                        "reference": {"local_path": "legacy/train_atkins.F"},
                    },
                    "rejected": {
                        "profile_type": "external",
                        "engines": {"pocket": {
                            "assignment_ready": False,
                            "generation_test": "failed",
                            "user_review": "rejected",
                        }},
                        "source": {"assignment_permitted": True},
                    },
                },
            }
            path = root / "voice_registry.json"
            path.write_text(json.dumps(registry), encoding="utf-8")
            candidates = audition_profiles(path, root)
            self.assertEqual(set(candidates), {"approved-male", "train_atkins.F"})
            self.assertEqual(candidates["train_atkins.F"]["gender"], "female")
            self.assertFalse(candidates["train_atkins.F"]["assignment_permitted"])
            self.assertEqual(
                candidates["train_atkins.F"]["usage_status"],
                "hold_pending_provenance_review",
            )

    def test_reuse_requires_distinct_chapters_and_reports_closest_gap(self) -> None:
        chapter_order = {str(i): i - 1 for i in range(1, 10)}
        assigned = {"voice-1": ["Lead"]}
        positions = {
            "Lead": {"1", "5"},
            "Same": {"5"},
            "Adjacent": {"6"},
            "Far": {"9"},
        }
        self.assertEqual(chapter_distance(positions["Lead"], positions["Same"], chapter_order), 0)
        self.assertEqual(chapter_distance(positions["Lead"], positions["Adjacent"], chapter_order), 1)
        self.assertEqual(chapter_distance(positions["Lead"], positions["Far"], chapter_order), 4)

        safe, gap, roles = reusable_actor_is_safe(
            "voice-1", "Same", assigned, positions, chapter_order, 1
        )
        self.assertFalse(safe)
        self.assertEqual(gap, 0)
        self.assertEqual(roles, ["Lead"])

        safe, gap, _ = reusable_actor_is_safe(
            "voice-1", "Adjacent", assigned, positions, chapter_order, 1
        )
        self.assertTrue(safe)
        self.assertEqual(gap, 1)

        safe, gap, _ = reusable_actor_is_safe(
            "voice-1", "Far", assigned, positions, chapter_order, 1
        )
        self.assertTrue(safe)
        self.assertEqual(gap, 4)

        safe, gap, roles = reusable_actor_is_safe(
            "voice-1", "Far", assigned, positions, chapter_order, 1,
            protected_actors={"voice-1"},
        )
        self.assertFalse(safe)
        self.assertIsNone(gap)
        self.assertEqual(roles, ["Lead"])

        safe, gap, _ = reusable_actor_is_safe(
            "voice-1", "No-chapter", assigned,
            {**positions, "No-chapter": set()}, chapter_order, 1
        )
        self.assertFalse(safe)
        self.assertIsNone(gap)

    def test_word_boundaries_attach_pause_budget_to_internal_punctuation(self) -> None:
        boundaries = text_word_boundaries("Wait, stop; now!")
        self.assertEqual(
            [(b["left_word"], b["right_word"], b["expected_pause_ms"]) for b in boundaries],
            [("Wait", "stop", 180), ("stop", "now", 240)],
        )
        self.assertAlmostEqual(expected_pause_seconds("Wait, stop."), 0.18)
        self.assertAlmostEqual(expected_pause_seconds("Wait..."), 0.0)

    def test_pause_aligner_prefers_mps_when_ct2_reports_a_device(self) -> None:
        calls = []
        faster_whisper = ModuleType("faster_whisper")
        faster_whisper.WhisperModel = lambda *args, **kwargs: calls.append((args, kwargs)) or "mps-model"
        ctranslate2 = ModuleType("ctranslate2")
        ctranslate2.get_mps_device_count = lambda: 1

        with patch.dict("sys.modules", {
            "faster_whisper": faster_whisper,
            "ctranslate2": ctranslate2,
        }):
            model = load_pause_aligner("base.en")

        self.assertEqual(model, "mps-model")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0], ("base.en",))
        self.assertEqual(calls[0][1]["device"], "mps")
        self.assertEqual(calls[0][1]["compute_type"], "auto")

    def test_pause_aligner_uses_cpu_when_mps_is_unavailable(self) -> None:
        calls = []
        faster_whisper = ModuleType("faster_whisper")
        faster_whisper.WhisperModel = lambda *args, **kwargs: calls.append((args, kwargs)) or "cpu-model"
        ctranslate2 = ModuleType("ctranslate2")
        ctranslate2.get_mps_device_count = lambda: 0

        with patch.dict("sys.modules", {
            "faster_whisper": faster_whisper,
            "ctranslate2": ctranslate2,
        }):
            model = load_pause_aligner("base.en")

        self.assertEqual(model, "cpu-model")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][1]["device"], "cpu")
        self.assertEqual(calls[0][1]["compute_type"], "int8")

    def test_pause_aligner_falls_back_to_cpu_if_mps_initialization_fails(self) -> None:
        calls = []
        faster_whisper = ModuleType("faster_whisper")

        def build_model(*args, **kwargs):
            calls.append((args, kwargs))
            if kwargs.get("device") == "mps":
                raise RuntimeError("MPS initialization failed")
            return "cpu-model"

        faster_whisper.WhisperModel = build_model
        ctranslate2 = ModuleType("ctranslate2")
        ctranslate2.get_mps_device_count = lambda: 1

        with patch.dict("sys.modules", {
            "faster_whisper": faster_whisper,
            "ctranslate2": ctranslate2,
        }):
            model = load_pause_aligner("base.en")

        self.assertEqual(model, "cpu-model")
        self.assertEqual([call[1]["device"] for call in calls], ["mps", "cpu"])
        self.assertEqual(calls[1][1]["compute_type"], "int8")

    def test_word_timestamp_pause_alignment_checks_punctuation_locations(self) -> None:
        class FakeModel:
            def transcribe(self, _wav, **kwargs):
                self.assert_word_timestamps = kwargs.get("word_timestamps")
                timed = [
                    SimpleNamespace(word="Wait", start=0.0, end=0.50),
                    SimpleNamespace(word="stop", start=0.72, end=1.00),
                    SimpleNamespace(word="now", start=1.05, end=1.30),
                ]
                return ([SimpleNamespace(words=timed)], SimpleNamespace())

        model = FakeModel()
        with tempfile.TemporaryDirectory() as temp:
            wav = Path(temp) / "test.wav"
            wav.write_bytes(b"fake wav path is not read by fake ASR")
            result = pause_alignment_metrics(model, wav, "Wait, stop now.")
        self.assertTrue(model.assert_word_timestamps)
        self.assertEqual(result["expected_punctuation_boundaries"], 1)
        self.assertEqual(result["aligned_punctuation_boundaries"], 1)
        self.assertEqual(result["pause_detected_at_expected_boundaries"], 1)
        self.assertEqual(result["unexpected_pause_count"], 0)
        self.assertEqual(result["boundaries"][0]["actual_pause_ms"], 220.0)

    def test_wav_metrics_detects_a_bounded_internal_pause(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "pause.wav"
            sample_rate = 24000
            samples = array("h")
            samples.extend([1200] * (sample_rate // 2))
            samples.extend([0] * (sample_rate // 4))
            samples.extend([1200] * (sample_rate // 2))
            with wave.open(str(path), "wb") as handle:
                handle.setnchannels(1)
                handle.setsampwidth(2)
                handle.setframerate(sample_rate)
                handle.writeframes(samples.tobytes())
            measured = wav_metrics(path, "One two three four.")
            self.assertGreaterEqual(measured["estimated_internal_pause_seconds"], 0.20)
            self.assertLessEqual(measured["estimated_internal_pause_seconds"], 0.30)
            self.assertGreater(measured["gross_wpm"], 0)

    def test_clip_cache_reuses_only_matching_intact_wav(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            wav = output / "auditions" / "A" / "voice" / "tempo_1.00" / "L001.wav"
            wav.parent.mkdir(parents=True)
            wav.write_bytes(b"original waveform bytes")
            cache = AuditionClipCache(output)
            key = "same-input-fingerprint"
            cache.store(key, wav)
            self.assertEqual(cache.lookup(key), wav.resolve())

            wav.write_bytes(b"changed or corrupted waveform")
            self.assertIsNone(cache.lookup(key))
            self.assertNotIn(key, cache.data["clips"])

    def test_existing_requested_wav_is_always_reused_without_a_manifest_entry(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            wav = output / "auditions" / "Narrator" / "train_mouse.M" / "tempo_1.00" / "L001.wav"
            wav.parent.mkdir(parents=True)
            wav.write_bytes(b"already-rendered WAV")

            # An existing exact output path always wins over fingerprints and metadata.
            self.assertEqual(existing_audition_wav(wav), wav)
            self.assertIsNone(existing_audition_wav(wav.with_name("L002.wav")))

    def test_clip_cache_stat_fast_path_avoids_rehashing_unchanged_wav(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            wav = output / "auditions" / "A" / "voice" / "tempo_1.00" / "L001.wav"
            wav.parent.mkdir(parents=True)
            wav.write_bytes(b"cached waveform")
            cache = AuditionClipCache(output)
            cache.store("same-inputs", wav)

            with patch(
                "experiments.auditions.sha256_file",
                side_effect=AssertionError("unchanged cache hit should use stat metadata"),
            ):
                self.assertEqual(cache.lookup("same-inputs"), wav.resolve())

    def test_clip_fingerprint_changes_when_audio_inputs_change(self) -> None:
        common = {
            "speaker": "Narrator", "voice_actor": "train_mouse.M",
            "reference_speed": 0.95, "text": "Wait here.",
            "prompt_sha256": "prompt-a", "speed_prompt_generator_sha256": "prep-a",
            "worker_versions": {"pocket-tts": "1.0"},
            "worker_script_sha256": "worker-a", "engine_wrapper_sha256": "engine-a",
        }
        baseline = audition_clip_cache_key(**common)
        self.assertEqual(audition_clip_cache_key(**common), baseline)
        self.assertNotEqual(audition_clip_cache_key(**{**common, "text": "Wait there."}), baseline)
        self.assertNotEqual(audition_clip_cache_key(**{**common, "reference_speed": 1.0}), baseline)
        self.assertNotEqual(audition_clip_cache_key(**{**common, "prompt_sha256": "prompt-b"}), baseline)
        self.assertNotEqual(
            audition_clip_cache_key(**{**common, "worker_versions": {"pocket-tts": "2.0"}}),
            baseline,
        )

    def test_legacy_auditions_csv_index_requires_existing_successful_clip(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            wav = output / "auditions" / "A" / "voice" / "tempo_1.00" / "L001.wav"
            wav.parent.mkdir(parents=True)
            wav.write_bytes(b"legacy clip")
            rows = [{
                "status": "generated", "speaker": "Narrator",
                "voice_actor": "train_mouse.M", "reference_speed": "1.0",
                "text": "Wait here.", "output_file": str(wav.relative_to(output)),
            }, {
                "status": "failed", "speaker": "Narrator",
                "voice_actor": "other", "reference_speed": "1.0",
                "text": "Wait here.", "output_file": str(wav.relative_to(output)),
            }]
            indexed = index_legacy_audition_clips(rows, output)
            self.assertEqual(indexed[("Narrator", "train_mouse.M", 1.0, "Wait here.")], wav.resolve())
            self.assertEqual(len(indexed), 1)

    def test_previous_audition_analysis_reuses_measurements_and_alignment(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            wav = output / "auditions" / "Narrator" / "train_mouse.M" / "tempo_1.00" / "A01.wav"
            wav.parent.mkdir(parents=True)
            wav.write_bytes(b"cached wav")

            alignment = {
                "status": "ok",
                "expected_punctuation_boundaries": 1,
                "aligned_punctuation_boundaries": 1,
                "boundaries": [{
                    "expected_pause_ms": 180,
                    "actual_pause_ms": 210,
                }],
            }
            base_row = {
                "status": "generated",
                "speaker": "Narrator",
                "voice_actor": "train_mouse.M",
                "reference_speed": "1.0",
                "text": "Wait, stop here.",
                "output_file": str(wav.relative_to(output)),
                "duration_seconds": "2.4",
                "estimated_internal_pause_seconds": "0.2",
                "expected_internal_pause_seconds": "0.18",
                "gross_wpm": "100.0",
                "articulation_wpm": "109.1",
                "pause_alignment_status": "ok",
                "pause_alignment_json": json.dumps(alignment),
            }
            pace_only_row = {
                **base_row,
                "pause_alignment_status": "not_requested_for_initial_screen",
                "pause_alignment_json": "",
            }
            indexed = index_previous_audition_analysis(
                [pace_only_row, base_row], output
            )
            key = (
                "Narrator", "train_mouse.M", 1.0, "Wait, stop here.",
                wav.resolve().as_posix(),
            )
            item = indexed[key]
            self.assertEqual(item["metrics"]["duration_seconds"], 2.4)
            self.assertEqual(item["pause_alignment"], alignment)
            self.assertEqual(item["pause_alignment_status"], "ok")
            self.assertTrue(item["alignment_available"])

            pace_only = index_previous_audition_analysis([pace_only_row], output)
            self.assertFalse(pace_only[key]["alignment_available"])

    def test_reference_assets_are_reused_without_reencoding(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "reference.wav"
            source.write_bytes(b"source audio bytes")
            output_root = root / "voice_assets"
            cache: dict[str, object] = {}

            def fake_ffmpeg(command, check):
                target = Path(command[-1])
                target.parent.mkdir(parents=True, exist_ok=True)
                samples = array("h", [1200] * 2400)
                with wave.open(str(target), "wb") as handle:
                    handle.setnchannels(1)
                    handle.setsampwidth(2)
                    handle.setframerate(24000)
                    handle.writeframes(samples.tobytes())
                return SimpleNamespace(returncode=0)

            with (
                patch.object(voxnovel_tts_engine, "actor_reference_files", return_value=[source]),
                patch.object(voxnovel_tts_engine, "_ffmpeg_path", return_value="ffmpeg"),
                patch.object(voxnovel_tts_engine.subprocess, "run", side_effect=fake_ffmpeg) as run,
            ):
                first_stats: dict[str, int] = {}
                first = voxnovel_tts_engine.prepare_reference_assets(
                    root, ["voice_a"], output_root, "pocket",
                    cache=cache, cache_stats=first_stats,
                )
                self.assertEqual(run.call_count, 1)
                self.assertEqual(first_stats["normalized_refs_created"], 1)
                self.assertEqual(first_stats["prompts_created"], 1)

            with (
                patch.object(voxnovel_tts_engine, "actor_reference_files", return_value=[source]),
                patch.object(voxnovel_tts_engine, "_ffmpeg_path", return_value="ffmpeg"),
                patch.object(
                    voxnovel_tts_engine.subprocess, "run",
                    side_effect=AssertionError("unchanged reference must not be re-encoded"),
                ),
            ):
                second_stats: dict[str, int] = {}
                second = voxnovel_tts_engine.prepare_reference_assets(
                    root, ["voice_a"], output_root, "pocket",
                    cache=cache, cache_stats=second_stats,
                )

            self.assertEqual(
                first["voice_a"]["pocket_prompt"],
                second["voice_a"]["pocket_prompt"],
            )
            self.assertEqual(second_stats["normalized_refs_reused"], 1)
            self.assertEqual(second_stats["prompts_reused"], 1)

    def test_package_version_preflight_skips_ml_imports_for_cache_hits(self) -> None:
        versions = {"python": "/fake/python", "pocket-tts": "1.2.3", "torch": "2.4.0"}

        def fake_run(command, **kwargs):
            code = command[-1]
            self.assertIn("importlib.metadata", code)
            self.assertNotIn("from pocket_tts", code)
            self.assertNotIn("import torch", code)
            return SimpleNamespace(stdout=json.dumps(versions))

        with (
            patch.object(
                voxnovel_tts_engine, "resolve_worker_python",
                return_value=Path("/fake/python"),
            ),
            patch.object(voxnovel_tts_engine.subprocess, "run", side_effect=fake_run) as run,
        ):
            actual = voxnovel_tts_engine.inspect_worker_environment(
                Path("/project"), "pocket", verify_imports=False
            )

        self.assertEqual(actual, versions)
        self.assertEqual(run.call_count, 1)

    def test_candidate_speed_wpm_aggregates_existing_audition_rows(self) -> None:
        entries = [
            {"cast_priority": "pace", "speaker": "Narrator", "voice_actor": "vctk-p292"},
            {"cast_priority": "acting", "speaker": "Narrator", "voice_actor": "vctk-p292"},
        ]
        auditions = [
            {
                "cast_priorities": "pace;acting", "speaker": "Narrator",
                "voice_actor": "vctk-p292", "reference_speed": 1.0,
                "text": "One two three four.", "duration_seconds": 2.0,
                "status": "generated",
            },
            {
                "cast_priorities": "pace;acting", "speaker": "Narrator",
                "voice_actor": "vctk-p292", "reference_speed": 0.95,
                "text": "One two.", "duration_seconds": 1.0,
                "status": "generated",
            },
        ]
        add_candidate_speed_wpm(entries, auditions)
        for entry in entries:
            self.assertEqual(entry["gross_wpm_1_00"], 120.0)
            self.assertEqual(entry["gross_wpm_0_95"], 120.0)
            self.assertEqual(entry["gross_wpm_0_90"], "")

    def test_refresh_speed_wpm_reports_uses_existing_auditions_without_rendering(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            auditions = [{
                "cast_priorities": "pace;acting", "speaker": "Narrator",
                "voice_actor": "vctk-p292", "reference_speed": "1.0",
                "text": "One two three four.", "duration_seconds": "2.0",
                "status": "generated",
            }]
            candidates = [{
                "cast_priority": "pace", "speaker": "Narrator", "voice_actor": "vctk-p292",
            }]
            casts = [{
                "cast_priority": "acting", "speaker": "Narrator", "voice_actor": "vctk-p292",
            }]
            write_csv(output / "auditions.csv", auditions, list(auditions[0].keys()))
            write_csv(output / "candidate_test_order.csv", candidates, list(candidates[0].keys()))
            write_csv(output / "cast_suggestions.csv", casts, list(casts[0].keys()))
            write_json(output / "results.json", {"candidate_test_order": [], "cast_suggestions": []})

            self.assertEqual(refresh_speed_wpm_reports(output), (1, 1))
            candidate_rows = read_csv(output / "candidate_test_order.csv")
            cast_rows = read_csv(output / "cast_suggestions.csv")
            self.assertEqual(candidate_rows[0]["gross_wpm_1_00"], "120.0")
            self.assertEqual(cast_rows[0]["gross_wpm_1_00"], "120.0")
            self.assertEqual(cast_rows[0]["gross_wpm_0_95"], "")
            results = json.loads((output / "results.json").read_text(encoding="utf-8"))
            self.assertFalse(results["speed_wpm_refresh"]["rendering_performed"])

    def test_outputs_keep_three_score_based_cast_suggestions(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            speaker_rows = [{
                "speaker": "Narrator", "line_count": 2, "word_count": 7,
                "gender": "male", "expected_internal_pause_seconds": 0.18,
            }]
            profiles = {"Narrator": {"speaker": "Narrator", "line_count": 2, "word_count": 7}}
            test_order = [{
                "cast_priority": "pace", "speaker": "Narrator",
                "role_order": 1, "role_importance_percent": 1.5,
                "important_role": True, "sample_line_count": 4,
                "line_count": 2, "word_count": 7, "gender": "male",
                "test_order": 1, "voice_actor": "vctk-p292",
                "candidate_order": 1, "baseline_status": "complete",
                "baseline_gross_wpm": 154.0, "baseline_score": 99.35,
                "baseline_pace_score": 99.35, "baseline_acting_score": 50.0,
                "best_gross_wpm": 155.0, "best_score": 100.0,
                "best_pace_score": 100.0, "best_acting_score": 99.0, "best_speed": 1.0,
            }, {
                "cast_priority": "acting", "speaker": "Narrator",
                "role_order": 1, "role_importance_percent": 1.5,
                "important_role": True, "sample_line_count": 4,
                "line_count": 2, "word_count": 7, "gender": "male",
                "test_order": 1, "voice_actor": "vctk-p232",
                "candidate_order": 2, "baseline_status": "complete",
                "baseline_gross_wpm": 150.0, "baseline_score": 97.0,
                "baseline_pace_score": 96.77, "baseline_acting_score": 97.23,
                "best_gross_wpm": 155.0, "best_score": 100.0,
                "best_pace_score": 100.0, "best_acting_score": 100.0, "best_speed": 1.0,
            }]
            auditions = [{
                "speaker": "Narrator", "cast_priorities": "pace;acting",
                "candidate_test_order": 1, "voice_actor": "vctk-p292",
                "phase": "baseline", "reference_speed": 1.0,
                "line_id": "A01", "line_types": "short_statement",
                "text": "Wait here.", "output_file": "auditions/Narrator/vctk-p292/tempo_1.00/A01.wav",
                "status": "generated", "generation_seconds": 0.8,
                "gross_wpm": 150.0, "target_wpm": 155.0,
                "audition_score": 96.77, "pace_score": 96.77,
                "acting_score": 50.0, "acting_coverage": "",
                "acting_composite_score": 73.39, "scoring_mode": "pace_and_acting_components",
                "pause_alignment_status": "no_internal_punctuation",
                "pause_alignment_json": "",
            }]
            casts = [{
                "cast_priority": "pace", "role_order": 1,
                "speaker": "Narrator", "voice_actor": "vctk-p292",
                "role_importance_percent": 1.5, "important_role": True,
                "assignment_kind": "unique_audition_score",
                "assignment_permitted": True, "usage_status": "",
                "audition_score": 100.0, "pace_score": 100.0,
                "acting_score": 90.0, "acting_composite_score": 95.0,
                "scoring_mode": "pace_gross_wpm", "gross_wpm": 155.0,
                "target_wpm_min": 155.0, "selected_reference_speed": 1.0,
            }, {
                "cast_priority": "acting", "role_order": 1,
                "speaker": "Narrator", "voice_actor": "vctk-p232",
                "role_importance_percent": 1.5, "important_role": True,
                "assignment_kind": "unique_audition_score",
                "assignment_permitted": True, "usage_status": "",
                "audition_score": 100.0, "pace_score": 100.0,
                "acting_score": 100.0, "acting_composite_score": 100.0,
                "scoring_mode": "acting_punctuation_only",
                "gross_wpm": 155.0, "target_wpm_min": 155.0, "selected_reference_speed": 1.0,
            }, {
                "cast_priority": "blend", "role_order": 1,
                "speaker": "Narrator", "voice_actor": "vctk-p260",
                "role_importance_percent": 1.5, "important_role": True,
                "assignment_kind": "unique_audition_score",
                "assignment_permitted": True, "usage_status": "",
                "audition_score": 100.0, "pace_score": 100.0,
                "acting_score": 100.0, "acting_composite_score": 100.0,
                "scoring_mode": "blend_50_acting_50_pace",
                "gross_wpm": 155.0, "target_wpm_min": 155.0, "selected_reference_speed": 1.0,
            }]
            stale = output / "candidate_rankings.csv"
            stale.write_text("stale", encoding="utf-8")
            results = {"script_version": 11}
            write_outputs(output, speaker_rows, profiles, test_order, auditions, casts, results)

            self.assertTrue((output / "candidate_test_order.csv").exists())
            self.assertTrue((output / "auditions.csv").exists())
            self.assertTrue((output / "cast_suggestions.csv").exists())
            for priority in ("pace", "acting", "blend"):
                self.assertTrue((output / f"cast_suggestions_{priority}.csv").exists())
            self.assertFalse(stale.exists())
            saved = json.loads((output / "results.json").read_text(encoding="utf-8"))
            self.assertEqual(len(saved["cast_suggestions"]), 3)
            self.assertEqual(set(saved["cast_suggestions_by_priority"]), {"pace", "acting", "blend"})
            self.assertEqual(saved["auditions"][0]["reference_speed"], 1.0)
            with (output / "cast_suggestions.csv").open(encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual({row["cast_priority"] for row in rows}, {"pace", "acting", "blend"})
            self.assertIn("gross_wpm_1_00", rows[0])
            self.assertIn("gross_wpm_0_95", rows[0])


    def test_legacy_acting_cast_is_migrated_to_blend_not_raw_acting(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            write_csv(output / "cast_suggestions.csv", [
                {"cast_priority": "pace", "speaker": "Narrator", "voice_actor": "vctk-p225"},
                {"cast_priority": "acting", "speaker": "Narrator", "voice_actor": "vctk-p232"},
            ], ["cast_priority", "speaker", "voice_actor"])
            write_csv(output / "candidate_test_order.csv", [
                {"cast_priority": "acting", "speaker": "Narrator", "voice_actor": "vctk-p232"},
            ], ["cast_priority", "speaker", "voice_actor"])
            write_csv(output / "auditions.csv", [{
                "speaker": "Narrator", "voice_actor": "vctk-p232", "reference_speed": 1.0,
                "line_id": "B01", "text": "Wait here.", "cast_priorities": "pace;acting",
                "status": "generated", "duration_seconds": 1.0,
            }], [
                "speaker", "voice_actor", "reference_speed", "line_id", "text",
                "cast_priorities", "status", "duration_seconds",
            ])
            write_outputs(
                output, [], {"Narrator": {}}, [], [], [{
                    "cast_priority": "pace", "speaker": "Narrator",
                    "voice_actor": "vctk-p225", "assignment_kind": "unique_audition_score",
                }], {"script_version": 11},
            )
            with (output / "cast_suggestions_blend.csv").open(encoding="utf-8-sig", newline="") as handle:
                blend = list(csv.DictReader(handle))
            with (output / "auditions.csv").open(encoding="utf-8-sig", newline="") as handle:
                evidence = list(csv.DictReader(handle))
            with (output / "candidate_test_order.csv").open(encoding="utf-8-sig", newline="") as handle:
                candidates = list(csv.DictReader(handle))
            self.assertEqual(blend[0]["voice_actor"], "vctk-p232")
            self.assertEqual(blend[0]["cast_priority"], "blend")
            self.assertEqual(evidence[0]["cast_priorities"], "pace;blend")
            self.assertEqual(candidates[0]["cast_priority"], "blend")

    def test_incremental_priority_runs_preserve_other_cast_files_and_merge_audition_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            profiles = {"Narrator": {"speaker": "Narrator"}}
            speaker_rows = [{"speaker": "Narrator", "line_count": 1, "word_count": 2}]
            audition_row = {
                "speaker": "Narrator", "voice_actor": "vctk-p225",
                "reference_speed": 1.0, "line_id": "B01", "text": "One two.",
                "cast_priorities": "pace", "status": "generated",
                "duration_seconds": 1.0, "gross_wpm": 120.0,
                "pause_alignment_status": "not_requested_for_initial_screen",
                "pause_alignment_json": "",
            }
            pace_cast = [{
                "cast_priority": "pace", "speaker": "Narrator",
                "voice_actor": "vctk-p225", "assignment_kind": "unique_audition_score",
            }]
            write_outputs(output, speaker_rows, profiles, [], [audition_row], pace_cast, {"script_version": 11})

            acting_audition = dict(
                audition_row,
                cast_priorities="acting",
                pause_alignment_status="ok",
                pause_alignment_json='{"status":"ok"}',
            )
            acting_cast = [{
                "cast_priority": "acting", "speaker": "Narrator",
                "voice_actor": "vctk-p232", "assignment_kind": "unique_audition_score",
            }]
            write_outputs(output, speaker_rows, profiles, [], [acting_audition], acting_cast, {"script_version": 11})

            with (output / "auditions.csv").open(encoding="utf-8-sig", newline="") as handle:
                evidence = list(csv.DictReader(handle))
            self.assertEqual(len(evidence), 1)
            self.assertEqual(evidence[0]["cast_priorities"], "pace;acting")
            self.assertEqual(evidence[0]["pause_alignment_status"], "ok")
            self.assertTrue((output / "cast_suggestions_pace.csv").is_file())
            self.assertTrue((output / "cast_suggestions_acting.csv").is_file())
            with (output / "cast_suggestions.csv").open(encoding="utf-8-sig", newline="") as handle:
                all_casts = list(csv.DictReader(handle))
            self.assertEqual({row["cast_priority"] for row in all_casts}, {"pace", "acting"})

if __name__ == "__main__":
    unittest.main()
