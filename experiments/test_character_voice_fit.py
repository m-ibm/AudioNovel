from __future__ import annotations

import csv
import json
import tempfile
import unittest
import wave
from array import array
from pathlib import Path
from types import SimpleNamespace

from experiments.character_voice_fit import (
    analyze_speakers,
    audition_profiles,
    classify_delivery,
    expected_pause_seconds,
    minimum_row_gap,
    order_candidates,
    pause_alignment_metrics,
    reference_speed_options,
    representative_lines,
    reusable_actor_is_safe,
    select_speaker_rows,
    text_word_boundaries,
    wav_metrics,
    write_outputs,
)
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
        self.assertEqual(profiles["Narrator"]["word_count"], 7)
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

    def test_static_user_rating_cast_order_uses_assign_voices_tiers(self) -> None:
        profile = {"speaker": "role", "gender": "male"}
        candidates = {
            "vctk-9": {
                "voice_actor": "vctk-9", "gender": "male",
                "priority_tier": "vctk_rating_9", "user_rating": 9,
            },
            "train-original": {
                "voice_actor": "train-original", "gender": "male",
                "priority_tier": "train_original", "user_rating": 0,
            },
            "vctk-8": {
                "voice_actor": "vctk-8", "gender": "male",
                "priority_tier": "vctk_rating_8", "user_rating": 8,
            },
            "female": {
                "voice_actor": "female", "gender": "female",
                "priority_tier": "vctk_rating_9", "user_rating": 9,
            },
            "unknown": {
                "voice_actor": "unknown", "gender": "unknown",
                "priority_tier": "vctk_rating_9", "user_rating": 9,
            },
        }
        ordered = order_candidates(profile, candidates, {}, "user_rating")
        self.assertEqual(
            [item["voice_actor"] for item in ordered],
            ["vctk-9", "train-original", "vctk-8"],
        )
        self.assertEqual([item["static_rank"] for item in ordered], [1, 2, 3])

    def test_machine_quality_cast_order_uses_rank_and_unranked_fallback(self) -> None:
        profile = {"speaker": "role", "gender": "female"}
        candidates = {
            "measured-2": {
                "voice_actor": "measured-2", "gender": "female",
                "priority_tier": "other_approved", "user_rating": 9,
            },
            "measured-1": {
                "voice_actor": "measured-1", "gender": "female",
                "priority_tier": "other_approved", "user_rating": 7,
            },
            "unranked": {
                "voice_actor": "unranked", "gender": "female",
                "priority_tier": "other_approved", "user_rating": 9,
            },
        }
        quality = {
            "measured-2": {"machine_quality_rank": 2},
            "measured-1": {"machine_quality_rank": 1},
        }
        ordered = order_candidates(profile, candidates, quality, "machine_quality")
        self.assertEqual(
            [item["voice_actor"] for item in ordered],
            ["measured-1", "measured-2", "unranked"],
        )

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

    def test_minimum_row_gap_controls_minor_role_reuse(self) -> None:
        self.assertEqual(minimum_row_gap([1, 20], [4, 25]), 3)
        assigned = {"vctk-p240": ["Lead"]}
        positions = {"Lead": [1, 20], "Minor-close": [4, 25], "Minor-far": [60]}
        safe, gap, roles = reusable_actor_is_safe(
            "vctk-p240", "Minor-close", assigned, positions, 5
        )
        self.assertFalse(safe)
        self.assertEqual(gap, 3)
        self.assertEqual(roles, ["Lead"])
        safe, gap, _ = reusable_actor_is_safe(
            "vctk-p240", "Minor-far", assigned, positions, 5
        )
        self.assertTrue(safe)
        self.assertEqual(gap, 40)

    def test_word_boundaries_attach_pause_budget_to_internal_punctuation(self) -> None:
        boundaries = text_word_boundaries("Wait, stop; now!")
        self.assertEqual(
            [(b["left_word"], b["right_word"], b["expected_pause_ms"]) for b in boundaries],
            [("Wait", "stop", 180), ("stop", "now", 240)],
        )
        self.assertAlmostEqual(expected_pause_seconds("Wait, stop."), 0.18)
        self.assertAlmostEqual(expected_pause_seconds("Wait..."), 0.0)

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

    def test_outputs_keep_test_order_auditions_and_two_cast_suggestions(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            speaker_rows = [{
                "speaker": "Narrator", "line_count": 2, "word_count": 7,
                "gender": "male", "expected_internal_pause_seconds": 0.18,
            }]
            profiles = {"Narrator": {"speaker": "Narrator", "line_count": 2, "word_count": 7}}
            test_order = [{
                "cast_priority": "user_rating", "speaker": "Narrator",
                "role_order": 1, "line_count": 2, "word_count": 7,
                "gender": "male", "test_order": 1, "voice_actor": "vctk-p292",
                "static_rank": 1, "priority_tier": "vctk_rating_9",
                "user_rating": 9, "baseline_status": "complete",
            }]
            auditions = [{
                "speaker": "Narrator", "cast_priorities": "user_rating",
                "candidate_test_order": 1, "voice_actor": "vctk-p292",
                "phase": "baseline", "reference_speed": 1.0,
                "line_id": "A01", "line_types": "short_statement",
                "text": "Wait here.", "output_file": "auditions/Narrator/vctk-p292/tempo_1.00/A01.wav",
                "status": "generated", "generation_seconds": 0.8,
                "gross_wpm": 150.0, "pause_alignment_status": "ok",
                "pause_alignment_json": "{\"pause_detected_at_expected_boundaries\": 1}",
            }]
            casts = [
                {
                    "cast_priority": "user_rating", "role_order": 1,
                    "speaker": "Narrator", "voice_actor": "vctk-p292",
                    "assignment_kind": "unique", "assignment_permitted": True,
                    "usage_status": "",
                },
                {
                    "cast_priority": "machine_quality", "role_order": 1,
                    "speaker": "Narrator", "voice_actor": "vctk-p232",
                    "assignment_kind": "unique", "assignment_permitted": True,
                    "usage_status": "",
                },
            ]
            stale = output / "candidate_rankings.csv"
            stale.write_text("stale", encoding="utf-8")
            results = {"script_version": 3}
            write_outputs(output, speaker_rows, profiles, test_order, auditions, casts, results)

            self.assertTrue((output / "candidate_test_order.csv").exists())
            self.assertTrue((output / "auditions.csv").exists())
            self.assertTrue((output / "cast_suggestions.csv").exists())
            self.assertFalse(stale.exists())
            saved = json.loads((output / "results.json").read_text(encoding="utf-8"))
            self.assertEqual(len(saved["cast_suggestions"]), 2)
            self.assertEqual(saved["auditions"][0]["reference_speed"], 1.0)
            with (output / "cast_suggestions.csv").open(encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual({row["cast_priority"] for row in rows}, {"user_rating", "machine_quality"})


if __name__ == "__main__":
    unittest.main()
