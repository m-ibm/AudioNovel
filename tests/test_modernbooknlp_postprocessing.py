import unittest

from experiments.analyze_modernbooknlp_candidate_audit import analyze as analyze_candidate_audit
from experiments.link_modernbooknlp_characters import (
    apply_mapping, build_suggestions, normalize_name, resolve_mapping,
)


class ModernBookNLPPostprocessingTests(unittest.TestCase):

    def test_candidate_audit_joins_entity_index_to_final_coref(self):
        audit = [{
            "quote_index": 0,
            "context_graph_index": 3,
            "batch_index": 0,
            "graph_in_batch_index": 3,
            "quote_start_token": 10,
            "quote_end_token": 14,
            "quote_text": "Hello there.",
            "top1_probability": 0.7,
            "candidate_count": 2,
            "selected_context_by_existing_rule": True,
            "final_selected_entity_index": 1,
            "candidates": [
                {"rank": 1, "entity_index": 1, "probability": 0.7, "logit": 2.0},
                {"rank": 2, "entity_index": 0, "probability": 0.3, "logit": 1.0},
            ],
        }]
        entities = [
            {"COREF": "20", "start_token": "2", "end_token": "2",
             "prop": "PROP", "cat": "PER", "text": "Alice"},
            {"COREF": "10", "start_token": "8", "end_token": "9",
             "prop": "PROP", "cat": "PER", "text": "Bob"},
        ]
        quotes = [{
            "quote_start": "10", "quote_end": "14", "mention_start": "8",
            "mention_end": "9", "mention_phrase": "Bob", "char_id": "10",
            "quote": "Hello there.",
        }]
        rows, summary = analyze_candidate_audit(audit, entities, quotes)
        self.assertEqual(rows[0]["candidate_coref_id"], "10")
        self.assertTrue(rows[0]["candidate_is_final_selected_mention"])
        self.assertTrue(rows[0]["candidate_coref_matches_quote_output"])
        self.assertEqual(summary["unique_quotes_in_audit"], 1)
        self.assertEqual(summary["candidate_rows"], 2)

    def test_name_normalization_is_unicode_and_punctuation_aware(self):
        self.assertEqual(normalize_name("  LIZBYET   CORWI "), "lizbyet corwi")
        self.assertEqual(normalize_name("Borlú’s"), "borlú's")

    def test_exact_name_collisions_are_suggestions_not_automatic_merges(self):
        entities = [
            {"COREF": "10", "prop": "PROP", "cat": "PER", "text": "Alice Smith"},
            {"COREF": "10", "prop": "PROP", "cat": "PER", "text": "Alice Smith"},
            {"COREF": "20", "prop": "PROP", "cat": "PER", "text": "ALICE SMITH"},
            {"COREF": "0", "prop": "PROP", "cat": "PER", "text": "Alice Smith"},
            {"COREF": "30", "prop": "PROP", "cat": "LOC", "text": "Alice Smith"},
        ]
        quotes = [{"char_id": "10"}, {"char_id": "20"}]
        suggestions = build_suggestions(entities, quotes)
        self.assertEqual(len(suggestions), 1)
        self.assertEqual(suggestions[0]["left_coref_id"], "10")
        self.assertEqual(suggestions[0]["right_coref_id"], "20")
        self.assertFalse(suggestions[0]["automatic_merge"])

    def test_mapping_requires_reviewed_exact_name_evidence_and_preserves_zero(self):
        entities = [
            {"COREF": "10", "prop": "PROP", "cat": "PER", "text": "Alice Smith"},
            {"COREF": "20", "prop": "PROP", "cat": "PER", "text": "Alice Smith"},
        ]
        quotes = [{"char_id": "20"}]
        suggestions = build_suggestions(entities, quotes)
        mapping = resolve_mapping({"20": "10"}, {"0", "10", "20"}, suggestions)
        linked_entities, linked_quotes, _ = apply_mapping(entities, quotes, None, mapping)
        self.assertEqual([row["COREF"] for row in linked_entities], ["10", "10"])
        self.assertEqual(linked_quotes[0]["char_id"], "10")
        with self.assertRaises(ValueError):
            resolve_mapping({"0": "10"}, {"0", "10"}, suggestions)
        with self.assertRaises(ValueError):
            resolve_mapping({"20": "99"}, {"0", "10", "20"}, suggestions)

    def test_book_character_records_merge_counts_aliases_gender_and_agents(self):
        entities = [
            {"COREF": "10", "prop": "PROP", "cat": "PER", "text": "Alice Smith"},
            {"COREF": "20", "prop": "PROP", "cat": "PER", "text": "Alice Smith"},
        ]
        quotes = [{"char_id": "10"}]
        suggestions = build_suggestions(entities, quotes)
        mapping = resolve_mapping({"20": "10"}, {"10", "20"}, suggestions)
        book = {"characters": [
            {"id": 10, "count": 2, "g": {"inference": {"she/her": 1.0},
             "argmax": "she/her", "max": 1.0, "total": 2.0},
             "mentions": {"proper": [{"n": "Alice", "c": 1}]},
             "agent": [{"w": "said", "i": 5}], "patient": [], "mod": [], "poss": []},
            {"id": 20, "count": 3, "g": {"inference": {"she/her": 1.0},
             "argmax": "she/her", "max": 1.0, "total": 3.0},
             "mentions": {"proper": [{"n": "Alice", "c": 2}]},
             "agent": [{"w": "asked", "i": 9}], "patient": [], "mod": [], "poss": []},
        ]}
        _, _, linked = apply_mapping(entities, quotes, book, mapping)
        self.assertEqual(len(linked["characters"]), 1)
        character = linked["characters"][0]
        self.assertEqual(character["id"], 10)
        self.assertEqual(character["count"], 5)
        self.assertEqual(character["mentions"]["proper"], [{"n": "Alice", "c": 3}])
        self.assertEqual([item["i"] for item in character["agent"]], [5, 9])
        self.assertEqual(character["g"]["argmax"], "she/her")


if __name__ == "__main__":
    unittest.main()
