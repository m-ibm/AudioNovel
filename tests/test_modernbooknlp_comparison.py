import unittest
from experiments.compare_modernbooknlp_runs import (\n    align_overlaps, analyze, cluster_metrics, dialogue_overlap_metrics,\n    interval_intersection_length, majority_alignment, merge_intervals, scores,\n    weighted_b_cubed,\n)


class ModernBookNLPComparisonTests(unittest.TestCase):

    def test_majority_alignment_is_optimistic_and_counts_abstentions(self):
        result = majority_alignment([
            ("a", "Alice"), ("a", "Alice"), ("a", "Bob"),
            ("b", "Bob"), ("0", "Alice")
        ])
        self.assertEqual(result["correct_after_same_sample_majority_mapping"], 3)
        self.assertEqual(result["matched_quotes"], 5)
        self.assertEqual(result["assigned_quotes"], 4)
        self.assertAlmostEqual(result["accuracy_including_abstentions"], 0.6)
        self.assertAlmostEqual(result["accuracy_on_assigned_quotes"], 0.75)

    def test_detection_metrics(self):
        result = scores(8, 10, 12)
        self.assertAlmostEqual(result["precision"], 0.8)
        self.assertAlmostEqual(result["recall"], 8/12)

    def test_unknown_ids_are_singleton_abstentions(self):
        result = cluster_metrics([("0", "Alice"), ("0", "Alice"), ("0", "Bob")])
        primary = result["including_unknown_as_singleton"]
        # Each char_id=0 row is an independent singleton abstention.
        self.assertEqual(primary["predicted_clusters"], 3)
        self.assertEqual(primary["reference_clusters"], 2)
        self.assertAlmostEqual(primary["precision"], 1.0)
        self.assertAlmostEqual(primary["recall"], 2/3)
        self.assertAlmostEqual(primary["f1"], 0.8)
        self.assertEqual(result["coverage"], 0.0)


    def test_analyze_handles_null_or_missing_gender_metadata(self):
        run = {
            "preds": [],
            "by_id": {},
            "path": "fixture.zip",
            "hashes": {},
            "tokens": [],
            "quotes": [],
            "entities": [],
            "book": {"characters": [
                {"id": 1, "count": 0, "mentions": {"proper": []}, "g": None},
                {"id": 2, "count": 0, "mentions": {"proper": []}},
                {"id": 3, "count": 0, "mentions": {"proper": []},
                 "g": {"argmax": "female"}},
            ]},
        }
        result = analyze(run, [])
        self.assertEqual(
            [c["gender_guess"] for c in result["clusters"]],
            ["", "", "female"],
        )


    def test_split_predictions_cover_one_reference_span(self):
        predictions = [
            {"start": 0, "end": 5, "char_id": "a"},
            {"start": 5, "end": 10, "char_id": "a"},
        ]
        references = [
            {"_start": 0, "_end": 10, "_row": 2, "_identity": "Alice"},
        ]
        details, alignment = align_overlaps(predictions, references, 0.80)
        metrics = dialogue_overlap_metrics(predictions, references, alignment)
        self.assertEqual(merge_intervals([(0, 5), (5, 10)]), [(0, 10)])
        self.assertEqual(interval_intersection_length([(0, 10)], [(5, 15)]), 5)
        self.assertEqual(metrics["overlapping_dialogue_bytes"], 10)
        self.assertAlmostEqual(metrics["precision"], 1.0)
        self.assertAlmostEqual(metrics["recall"], 1.0)
        self.assertEqual(metrics["predictions_with_any_dialogue_overlap"], 2)
        self.assertEqual(alignment["reference_dialogue_spans_hit"], 1)
        self.assertEqual([d["overlap_alignment_status"] for d in details],
                         ["aligned", "aligned"])

    def test_overlap_alignment_excludes_ties_and_non_overlaps(self):
        predictions = [
            {"start": 0, "end": 100, "char_id": "a"},
            {"start": 200, "end": 300, "char_id": "b"},
        ]
        references = [
            {"_start": 0, "_end": 50, "_row": 2, "_identity": "Alice"},
            {"_start": 50, "_end": 100, "_row": 3, "_identity": "Bob"},
        ]
        details, summary = align_overlaps(predictions, references, 0.80)
        self.assertEqual(details[0]["overlap_alignment_status"], "ambiguous_identity_tie")
        self.assertEqual(details[1]["overlap_alignment_status"], "no_dialogue_overlap")
        self.assertEqual(summary["predictions_with_ambiguous_identity_tie"], 1)
        self.assertEqual(summary["predictions_without_dialogue_overlap"], 1)
        self.assertEqual(summary["predictions_aligned"], 0)

    def test_weighted_b3_uses_dialogue_bytes_and_keeps_unknown_singletons(self):
        result = weighted_b_cubed(
            [("a", "Alice"), ("b", "Alice"), ("0", "Bob")],
            [90.0, 10.0, 5.0],
        )
        primary = result["including_unknown_as_singleton"]
        self.assertEqual(primary["items"], 3)
        self.assertEqual(primary["total_weight"], 105.0)
        self.assertEqual(primary["predicted_clusters"], 3)
        self.assertAlmostEqual(result["weighted_coverage"], 100 / 105)
        self.assertEqual(result["unknown_abstentions"], 1)

    def test_merging_distinct_speakers_reduces_b3(self):
        good = cluster_metrics([("a", "Alice"), ("a", "Alice"), ("b", "Bob")])
        merged = cluster_metrics([("a", "Alice"), ("a", "Alice"), ("a", "Bob")])
        self.assertGreater(good["including_unknown_as_singleton"]["f1"],
                           merged["including_unknown_as_singleton"]["f1"])

    def test_splitting_one_speaker_reduces_b3(self):
        good = cluster_metrics([("a", "Alice"), ("a", "Alice"), ("b", "Bob")])
        split = cluster_metrics([("a", "Alice"), ("b", "Alice"), ("c", "Bob")])
        self.assertGreater(good["including_unknown_as_singleton"]["f1"],
                           split["including_unknown_as_singleton"]["f1"])


if __name__ == "__main__":
    unittest.main()
