import unittest
from experiments.compare_modernbooknlp_runs import analyze, cluster_metrics, majority_alignment, scores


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
