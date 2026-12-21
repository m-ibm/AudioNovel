from __future__ import annotations

import tempfile
import unittest
import wave
from array import array
from pathlib import Path

from experiments.character_voice_fit import (
    _rank_percentiles,
    analyze_speakers,
    reference_speed_options,
    classify_delivery,
    expected_pause_seconds,
    representative_lines,
    select_speaker_rows,
    reference_speed,
    order_candidates,
    choose_best_trial,
    speed_rows_from_cadence,
    wav_metrics,
    write_outputs,
)


class CharacterVoiceFitTests(unittest.TestCase):
    def test_classifies_delivery_types(self) -> None:
        self.assertEqual(classify_delivery("Wait here. Keep the door closed."), "B03")
        self.assertEqual(classify_delivery("Who called? When did they arrive?"), "B04")
        self.assertEqual(classify_delivery("If he arrived before noon, and the meeting was cancelled, why did nobody from the office call the inspector?"), "B05")
        self.assertEqual(classify_delivery("I thought I knew—well, perhaps not..."), "B06")
        self.assertEqual(classify_delivery("Stop! We have no time!"), "B07")
        self.assertEqual(classify_delivery("The door stood open, its hinges moved, and the rain came in."), "B02")
        self.assertEqual(classify_delivery("I suppose I knew it was coming. There had been signs for weeks, small things I had chosen not to notice. It is easier to explain them away when you still believe tomorrow will be different."), "B08")

    def test_analysis_ignores_existing_voice_actor_column(self) -> None:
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

    def test_max_speakers_selects_highest_word_counts(self) -> None:
        rows = [
            {"speaker": "A", "word_count": 10},
            {"speaker": "B", "word_count": 100},
            {"speaker": "C", "word_count": 50},
        ]
        selected = select_speaker_rows(rows, 2)
        self.assertEqual([row["speaker"] for row in selected], ["B", "C"])
        self.assertEqual(len(select_speaker_rows(rows, 0)), 3)

    def test_expected_pause_excludes_final_punctuation(self) -> None:
        self.assertAlmostEqual(expected_pause_seconds("Wait, stop."), 0.18)
        self.assertAlmostEqual(expected_pause_seconds("Wait, stop?"), 0.18)
        self.assertAlmostEqual(expected_pause_seconds("Wait..."), 0.0)

    def test_representative_lines_cover_required_types(self) -> None:
        lines = representative_lines([
            "Wait here. The door is open, and the lights are still on.",
            "Where did you go?",
            "I thought I recognised the voice—well, almost recognised it.",
            "If this was planned before midnight, why did nobody tell me what was happening?",
        ])
        kinds = {kind for line in lines for kind in line["line_types"]}
        self.assertIn("short_statement", kinds)
        self.assertIn("long_sentence", kinds)
        self.assertIn("question", kinds)
        self.assertTrue(any(kind.startswith("punctuation:") for kind in kinds))
        self.assertTrue(all(line["expected_pause_seconds"] >= 0 for line in lines))

    def test_percentile_ranking_is_normalized_and_fastest_is_one(self) -> None:
        result = _rank_percentiles({"slow": 100.0, "middle": 150.0, "fast": 200.0})
        self.assertEqual(result["slow"], 0.0)
        self.assertEqual(result["middle"], 0.5)
        self.assertEqual(result["fast"], 1.0)

    def test_cadence_rows_build_per_delivery_percentiles(self) -> None:
        rows = [
            {"voice_actor": "a", "sample_id": "B03", "gross_wpm": "100"},
            {"voice_actor": "a", "sample_id": "B03", "gross_wpm": "110"},
            {"voice_actor": "b", "sample_id": "B03", "gross_wpm": "180"},
            {"voice_actor": "a", "sample_id": "B04", "gross_wpm": "140"},
            {"voice_actor": "b", "sample_id": "B04", "gross_wpm": "120"},
        ]
        result = speed_rows_from_cadence(rows)
        self.assertAlmostEqual(result["a"]["B03_gross_wpm"], 105.0)
        self.assertEqual(result["a"]["B03_speed_percentile"], 0.0)
        self.assertEqual(result["b"]["B03_speed_percentile"], 1.0)
        self.assertEqual(result["a"]["B04_speed_percentile"], 1.0)
        self.assertEqual(result["b"]["B04_speed_percentile"], 0.0)

    def test_candidate_test_order_uses_character_delivery_weights(self) -> None:
        profile = {
            "speaker": "questioner",
            "gender": "female",
            "target_gross_wpm": 150.0,
            "delivery_types": {
                sample: {"target_gross_wpm": 150.0 if sample == "B04" else None}
                for sample in ("B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08")
            },
            "delivery_word_weights": {sample: (100 if sample == "B04" else 0) for sample in
                                      ("B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08")},
        }
        candidates = {
            "question-fit": {"voice_actor": "question-fit", "gender": "female", "user_rating": 8},
            "wrong-fit": {"voice_actor": "wrong-fit", "gender": "female", "user_rating": 8},
            "male": {"voice_actor": "male", "gender": "male", "user_rating": 10},
            "unbenchmarked": {"voice_actor": "unbenchmarked", "gender": "female", "user_rating": 10},
        }
        speed = {
            "question-fit": {"B04_speed_percentile": 0.5, "B04_gross_wpm": 150},
            "wrong-fit": {"B04_speed_percentile": 1.0, "B04_gross_wpm": 190},
            "male": {"B04_speed_percentile": 0.5, "B04_gross_wpm": 150},
        }
        quality = {"question-fit": {"machine_quality_percentile": 0.8},
                   "wrong-fit": {"machine_quality_percentile": 0.8},
                   "male": {"machine_quality_percentile": 1.0}}
        ordered = order_candidates(profile, candidates, speed, quality)
        self.assertEqual(ordered[0]["voice_actor"], "question-fit")
        self.assertNotIn("male", [row["voice_actor"] for row in ordered])
        self.assertEqual(ordered[-1]["voice_actor"], "unbenchmarked")
        self.assertFalse(ordered[-1]["benchmark_order_data_available"])
        self.assertEqual(ordered[-1]["estimated_reference_speed"], 1.0)
        self.assertIsNone(ordered[-1]["benchmark_weighted_gross_wpm"])
        self.assertIn("test_order", ordered[0])
        self.assertNotIn("rank", ordered[0])
        self.assertIn("benchmark_order_score", ordered[0])
        self.assertNotIn("book_trial_score", ordered[0])

    def test_reference_speed_stays_in_80_to_100_percent_band(self) -> None:
        self.assertEqual(reference_speed(120, 100), 1.0)
        self.assertEqual(reference_speed(100, 200), 0.8)
        self.assertEqual(reference_speed(190, 200), 0.95)
        self.assertEqual(reference_speed_options(0.90, attempts=3), [1.00, 0.90, 0.85])
        self.assertEqual(reference_speed_options(0.80, attempts=5), [1.00, 0.80, 0.85, 0.90, 0.95])
        self.assertEqual(reference_speed_options(0.91, attempts=3, refine=False), [1.00])
        self.assertTrue(all(0.80 <= value <= 1.00 for value in reference_speed_options(0.99, 5)))
        self.assertEqual(reference_speed_options(0.83, attempts=1), [1.00])
        with self.assertRaises(ValueError):
            reference_speed_options(0.90, attempts=6)

    def test_original_reference_wins_unless_variant_is_materially_better(self) -> None:
        trials = [
            {"reference_speed": 1.00, "trial_score": 0.200},
            {"reference_speed": 0.90, "trial_score": 0.196},
            {"reference_speed": 0.85, "trial_score": 0.180},
        ]
        self.assertEqual(choose_best_trial(trials, 0.05)["reference_speed"], 1.00)
        self.assertEqual(choose_best_trial(trials, 0.04)["reference_speed"], 0.85)
        self.assertIsNone(choose_best_trial([
            {"reference_speed": 0.90, "trial_score": 0.10},
        ]))

    def test_outputs_persist_profile_rankings_and_auditions(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            output_dir = Path(temp)
            speaker_rows = [{
                "speaker": "A",
                "line_count": 1,
                "word_count": 4,
                "gender": "female",
                "target_gross_wpm": 150.0,
            }]
            profiles = {"A": {"speaker": "A", "word_count": 4}}
            test_order = {"A": [{
                "speaker": "A",
                "test_order": 1,
                "voice_actor": "vctk-p232",
                "benchmark_order_score": 0.9,
                "estimated_reference_speed": 0.8,
            }]}
            auditions = [{
                "speaker": "A",
                "candidate_test_order": 1,
                "voice_actor": "vctk-p232",
                "phase": "baseline",
                "reference_speed": 1.00,
                "try_number": 1,
                "line_id": "A01",
                "line_types": "short_statement",
                "text": "Wait here.",
                "output_file": "auditions/A/vctk-p232/tempo_1.00/A01.wav",
                "status": "generated",
                "duration_seconds": 1.5,
                "estimated_internal_pause_seconds": 0.0,
                "expected_internal_pause_seconds": 0.0,
                "gross_wpm": 80.0,
                "articulation_wpm": 80.0,
                "trial_score": 0.1,
                "error": "",
            }]
            results = {"script_version": 2}
            write_outputs(output_dir, speaker_rows, profiles, test_order, None, auditions, results)
            self.assertFalse((output_dir / "candidate_rankings.csv").exists())
            with (output_dir / "results.json").open(encoding="utf-8") as handle:
                saved = __import__("json").load(handle)
            self.assertNotIn("candidate_rankings", saved)
            self.assertEqual(saved["candidate_test_order"]["A"][0]["voice_actor"], "vctk-p232")
            self.assertEqual(saved["auditions"][0]["text"], "Wait here.")
            with (output_dir / "candidate_test_order.csv").open(encoding="utf-8-sig", newline="") as handle:
                order_rows = list(__import__("csv").DictReader(handle))
            self.assertEqual(order_rows[0]["voice_actor"], "vctk-p232")
            measured_rankings = {"A": [{
                "speaker": "A",
                "rank": 1,
                "voice_actor": "vctk-p232",
                "book_trial_score": 0.1,
                "best_reference_speed": 1.00,
                "render_status": "measured",
            }]}
            write_outputs(output_dir, speaker_rows, profiles, test_order, measured_rankings, auditions, results)
            with (output_dir / "candidate_rankings.csv").open(encoding="utf-8-sig", newline="") as handle:
                ranking_rows = list(__import__("csv").DictReader(handle))
            self.assertEqual(ranking_rows[0]["voice_actor"], "vctk-p232")
            with (output_dir / "auditions.csv").open(encoding="utf-8-sig", newline="") as handle:
                audition_rows = list(__import__("csv").DictReader(handle))
            self.assertEqual(audition_rows[0]["status"], "generated")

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


if __name__ == "__main__":
    unittest.main()
