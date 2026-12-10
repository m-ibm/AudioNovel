#!/usr/bin/env python3
"""Tests for the cumulative Pocket machine-quality ranking."""
from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from experiments.rank_pocket_voice_quality import update_ranking


def write_summary(path: Path, rows: list[dict[str, str]]) -> None:
    fields = [
        "voice_actor", "utmosv2_mos_median", "nisqa_tts_naturalness_median",
        "asr_wer_median", "user_rating", "book_voice_status", "renders_with_wav",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


class PocketMachineQualityRankingTests(unittest.TestCase):
    def test_new_voices_are_appended_and_every_voice_is_reranked(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            first = root / "first.csv"
            second = root / "second.csv"
            output = root / "pocket_machine_quality.csv"
            write_summary(first, [
                {"voice_actor": "voice-a", "utmosv2_mos_median": "4.0",
                 "nisqa_tts_naturalness_median": "4.0", "book_voice_status": "current_book"},
                {"voice_actor": "voice-b", "utmosv2_mos_median": "3.0",
                 "nisqa_tts_naturalness_median": "3.0", "book_voice_status": "benchmark_only"},
            ])
            rows = update_ranking([first], output)
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["voice_actor"], "voice-a")
            self.assertEqual(rows[0]["machine_quality_rank"], "1")

            write_summary(second, [
                {"voice_actor": "voice-c", "utmosv2_mos_median": "5.0",
                 "nisqa_tts_naturalness_median": "5.0", "book_voice_status": "benchmark_only"},
            ])
            rows = update_ranking([second], output)
            self.assertEqual({row["voice_actor"] for row in rows}, {"voice-a", "voice-b", "voice-c"})
            ranks = {row["voice_actor"]: row["machine_quality_rank"] for row in rows}
            self.assertEqual(ranks, {"voice-c": "1", "voice-a": "2", "voice-b": "3"})

    def test_incomplete_voice_is_retained_but_not_ranked(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            summary = root / "summary.csv"
            output = root / "pocket_machine_quality.csv"
            write_summary(summary, [
                {"voice_actor": "complete", "utmosv2_mos_median": "4.0",
                 "nisqa_tts_naturalness_median": "4.0"},
                {"voice_actor": "utmos-only", "utmosv2_mos_median": "4.5",
                 "nisqa_tts_naturalness_median": ""},
            ])
            rows = update_ranking([summary], output)
            by_voice = {row["voice_actor"]: row for row in rows}
            self.assertEqual(by_voice["complete"]["machine_quality_rank"], "1")
            self.assertEqual(by_voice["utmos-only"]["machine_quality_rank"], "")
            self.assertEqual(by_voice["utmos-only"]["quality_status"], "incomplete")


if __name__ == "__main__":
    unittest.main(verbosity=2)
