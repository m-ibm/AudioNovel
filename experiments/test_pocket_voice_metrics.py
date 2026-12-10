#!/usr/bin/env python3
"""Regression tests for Pocket voice metrics aggregation and HNR filtering."""
from __future__ import annotations

import importlib.util
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

MODULE_PATH = Path(__file__).with_name("analyze_pocket_voice_metrics.py")
SPEC = importlib.util.spec_from_file_location("pocket_voice_metrics", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
metrics = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(metrics)


class HnrTests(unittest.TestCase):
    def test_praat_unvoiced_sentinel_is_excluded(self) -> None:
        result = metrics.summarize_hnr_frames(np.array([-200.0, -200.0, -30.0, -40.0, np.nan]))
        self.assertAlmostEqual(result["hnr_mean_db"], -35.0)
        self.assertEqual(result["hnr_valid_frames"], 2)
        self.assertEqual(result["hnr_unvoiced_frames"], 2)

    def test_all_unvoiced_frames_produce_no_hnr_mean(self) -> None:
        result = metrics.summarize_hnr_frames(np.array([-200.0, -200.0, np.nan]))
        self.assertEqual(result["hnr_mean_db"], "")
        self.assertEqual(result["hnr_valid_frames"], 0)
        self.assertEqual(result["hnr_unvoiced_frames"], 2)


class AsrSpellingNormalizationTests(unittest.TestCase):
    def test_only_fixture_spelling_variants_are_changed(self) -> None:
        reference = (
            "I thought I recognised the voice—well, almost recognised it. "
            "Then the line went quiet, and I realised I had been listening "
            "to the wrong call."
        )
        raw = (
            "I thought I recognized the voice—well, almost recognized it. "
            "Then the line went quiet, and I realized I had been listening "
            "to the wrong call."
        )
        expected = raw.replace("recognized", "recognised").replace("realized", "realised")
        normalized = metrics.normalize_asr_hypothesis(reference, raw)
        self.assertEqual(normalized, expected)
        self.assertEqual(metrics.word_error_rate(reference, raw), 0.0)

    def test_unrelated_words_and_non_matching_reference_spellings_are_untouched(self) -> None:
        reference = "The color of the center was unusual."
        hypothesis = "The colour of the centre was unusual."
        self.assertEqual(metrics.normalize_asr_hypothesis(reference, hypothesis), hypothesis)
        self.assertEqual(
            metrics.normalize_asr_hypothesis("A recognised voice.", "A familiar voice."),
            "A familiar voice.",
        )


class PercentileGradeTests(unittest.TestCase):
    def test_speed_grades_are_final_cohort_quintiles(self) -> None:
        source_rows = []
        for voice_index in range(10):
            voice = f"voice-{voice_index:02d}"
            for sample_index, sample_id in enumerate(metrics.SAMPLE_IDS):
                for repeat in (1, 2):
                    source_rows.append({
                        "voice_actor": voice,
                        "sample_id": sample_id,
                        "repeat": str(repeat),
                        "gross_wpm": str(100 + voice_index * 10 + sample_index + repeat / 10),
                        "selection_reason": "test",
                    })
        rows = metrics.build_speed_grades(source_rows, set())
        counts = Counter(row["speed_grade"] for row in rows)
        self.assertEqual(counts, Counter({"A": 2, "B": 2, "C": 2, "D": 2, "E": 2}))
        self.assertEqual(rows[0]["voice_actor"], "voice-09")
        self.assertEqual(rows[0]["speed_percentile"], 1.0)
        self.assertEqual(rows[-1]["voice_actor"], "voice-00")
        self.assertEqual(rows[-1]["speed_percentile"], 0.0)

    def test_naturalness_grades_are_final_cohort_quintiles(self) -> None:
        rows = []
        for voice_index in range(10):
            for repeat in (1, 2):
                rows.append({
                    "voice_actor": f"voice-{voice_index:02d}",
                    "audio_status": "ok",
                    "utmosv2_mos": str(3.0 + voice_index / 10),
                    "nisqa_tts_naturalness": "",
                    "asr_wer": "",
                    "hnr_mean_db": "",
                    "cpps_mean_db": "",
                    "spectral_tilt_db_per_octave": "",
                    "f0_median_hz": "",
                    "f0_p10_hz": "",
                    "f0_p90_hz": "",
                })
        summary, _ = metrics.aggregate_quality(rows, {}, set())
        counts = Counter(row["naturalness_grade"] for row in summary)
        self.assertEqual(counts, Counter({"A": 2, "B": 2, "C": 2, "D": 2, "E": 2}))
        self.assertEqual(summary[0]["voice_actor"], "voice-09")
        self.assertEqual(summary[0]["naturalness_score_percentile"], 1.0)
        self.assertEqual(summary[-1]["voice_actor"], "voice-00")
        self.assertEqual(summary[-1]["naturalness_score_percentile"], 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
