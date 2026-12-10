import unittest
from experiments.compare_modernbooknlp_runs import cluster_metrics, scores


class ModernBookNLPComparisonTests(unittest.TestCase):
    def test_detection_metrics(self):
        result = scores(8, 10, 12)
        self.assertAlmostEqual(result["precision"], 0.8)
        self.assertAlmostEqual(result["recall"], 8/12)

    def test_unknown_ids_are_singleton_abstentions(self):
        result = cluster_metrics([("0", "Alice"), ("0", "Alice"), ("0", "Bob")])
        primary = result["including_unknown_as_singleton"]
        self.assertEqual(primary["predicted_clusters"], 2)
        self.assertLess(primary["f1"], 1.0)
        self.assertEqual(result["coverage"], 0.0)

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
