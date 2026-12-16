import sys, unittest, subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments" / "typo_correction"
sys.path.insert(0, str(EXPERIMENTS))

from benchmark import KEEP, evaluate, load_cases
from distilroberta_ranker import resolve_target_start as distil_target_start
from qwen_ollama_ranker import parse_choice, resolve_target_start as qwen_target_start, build_allowed_choices
from evaluate_naive_book import _aligned_sentence_predictions, _apply_predictions, _parse_corrected_text, QwenSentenceCorrector
from book_eval_common import build_candidate_targets, make_book_summary, get_dictionary_paths
from position_sensitivity_experiment import build_positioned_choices
from evaluate_stage_b_book import _try_rank
from pos_candidate_filter import filter_candidate_words, wordnet_pos_options, infer_context_pos
from evaluate_stage_b_short_book import (
    validate_replacement, build_short_targets, build_contraction_targets,
    check_contraction_fragment_pos, REPO_ROOT as SHORT_WORD_REPO_ROOT,
)


class ExperimentTests(unittest.TestCase):
    def test_dataset_has_labels_and_unique_ids(self):
        cases = load_cases(EXPERIMENTS / "synthetic_cases.jsonl")
        self.assertEqual(len(cases), 20)
        self.assertEqual(len({c["id"] for c in cases}), 20)

    def test_keep_preserves_original_and_clean_control(self):
        cases = [
            {"id": "e", "sentence": "I tel him.", "observed": "tel",
             "candidates": ["tell"], "gold": "tell"},
            {"id": "c", "sentence": "I can go.", "observed": "can",
             "candidates": ["call"], "gold": "can"},
        ]
        metrics = evaluate(cases, lambda case: KEEP, "keep")["metrics"]
        self.assertIsNone(metrics["correction_precision"])
        self.assertEqual(metrics["correction_recall"], 0)
        self.assertEqual(metrics["clean_control_preservation_rate"], 1)
        self.assertEqual(metrics["exact_case_accuracy"], .5)

    def test_metrics_separate_false_and_short_corrections(self):
        cases = [
            {"id": "s", "sentence": "I tel him.", "observed": "tel",
             "candidates": ["tell"], "gold": "tell"},
            {"id": "f", "sentence": "I saw the rom.", "observed": "rom",
             "candidates": ["room", "ram"], "gold": "room"},
        ]
        predictions = {"s": "tell", "f": "ram"}
        metrics = evaluate(cases, lambda case: predictions[case["id"]], "x")["metrics"]
        self.assertEqual(metrics["correct_corrections"], 1)
        self.assertEqual(metrics["false_corrections"], 1)
        self.assertEqual(metrics["correction_precision"], .5)
        self.assertEqual(metrics["short_word_correction_coverage"], .5)

    def test_qwen_output_is_allowlisted(self):
        allowed = [KEEP, "tell", "ten"]
        self.assertEqual(parse_choice('{"choice":"tell"}', allowed), "tell")
        self.assertEqual(parse_choice('<think>hmm</think>{"choice":"freeform"}', allowed), KEEP)
        self.assertEqual(parse_choice("no json", allowed), KEEP)
        self.assertEqual(parse_choice('{"wrong":"tell"}', allowed), KEEP)

    def test_explicit_target_offsets_disambiguate_repeated_words(self):
        sentence = "tel says that tel is wrong."
        second = sentence.rfind("tel")
        self.assertEqual(distil_target_start(sentence, "tel", second), second)
        self.assertEqual(qwen_target_start(sentence, "tel", second), second)

    def test_duplicate_target_without_offset_is_rejected(self):
        sentence = "tel says that tel is wrong."
        with self.assertRaises(ValueError):
            distil_target_start(sentence, "tel")
        with self.assertRaises(ValueError):
            qwen_target_start(sentence, "tel")

    def test_explicit_target_offset_must_point_at_exact_word(self):
        sentence = "the tel was here"
        with self.assertRaises(ValueError):
            distil_target_start(sentence, "tel", 0)
        with self.assertRaises(ValueError):
            qwen_target_start(sentence, "tel", 0)

    def test_naive_alignment_applies_only_word_substitutions(self):
        original = "This is teh, indeed!"
        corrected = "This is the, indeed!"
        predictions, structural, formatting = _aligned_sentence_predictions(
            original, corrected, 100, [(0, 1000)]
        )
        self.assertFalse(structural)
        self.assertFalse(formatting)
        self.assertEqual(len(predictions), 1)
        self.assertEqual(predictions[0]["offset"], 108)
        full_source = "prefix " + original + " suffix"
        adjusted = [{**predictions[0], "offset": predictions[0]["offset"] - 100 + 7}]
        self.assertEqual(_apply_predictions(full_source, adjusted),
                         "prefix This is the, indeed! suffix")

    def test_naive_alignment_rejects_word_splits_and_insertions(self):
        predictions, structural, _ = _aligned_sentence_predictions(
            "itcame yesterday", "it came yesterday", 50, [(0, 1000)]
        )
        self.assertEqual(predictions, [])
        self.assertTrue(structural)

    def test_naive_output_keeps_original_punctuation(self):
        predictions, structural, formatting = _aligned_sentence_predictions(
            "This is teh!", "This is the.", 0, [(0, 100)]
        )
        self.assertFalse(structural)
        self.assertTrue(formatting)
        self.assertEqual(_apply_predictions("This is teh!", predictions), "This is the!")


    def test_book_candidate_enumerator_keeps_repeated_targets_and_omits_pos_filter(self):
        class FakeSpellChecker:
            def known(self, words):
                return set(words) & {"known"}

            def candidates(self, word):
                return {"tel": {"tell"}}.get(word, set())

        source = "tel saw tel. known stays."
        targets = build_candidate_targets(
            source, [(0, len(source))], FakeSpellChecker(), set()
        )
        self.assertEqual([item["original"] for item in targets], ["tel", "tel"])
        self.assertEqual([item["offset"] for item in targets], [0, 8])
        self.assertEqual([item["candidates"] for item in targets], [["tell"], ["tell"]])
        self.assertEqual(targets[0]["target_start"], 0)
        self.assertEqual(targets[1]["target_start"], 8)



    def test_qwen_option_order_puts_keep_last_unless_explicitly_testing_keep_first(self):
        self.assertEqual(
            build_allowed_choices(["tell", "ten", "tell"]),
            ["tell", "ten", KEEP]
        )
        self.assertEqual(
            build_allowed_choices(["tell", "ten"], candidate_order="reverse"),
            ["ten", "tell", KEEP]
        )
        self.assertEqual(
            build_allowed_choices(["tell", "ten"], keep_first=True),
            [KEEP, "tell", "ten"]
        )

    def test_ranker_exception_is_warned_and_does_not_prevent_next_case(self):
        import contextlib
        import io

        class FailOnce:
            def __init__(self):
                self.calls = 0

            def __call__(self, case):
                self.calls += 1
                if case["id"] == "bad":
                    raise TimeoutError("local model timed out")
                return "tell"

        ranker = FailOnce()
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            first_choice, first_error = _try_rank(ranker, {"id": "bad"})
            second_choice, second_error = _try_rank(ranker, {"id": "good"})
        self.assertIsNone(first_choice)
        self.assertIn("TimeoutError", first_error)
        self.assertEqual(second_choice, "tell")
        self.assertIsNone(second_error)
        self.assertEqual(ranker.calls, 2)
        self.assertIn("WARNING:", stderr.getvalue())
        self.assertIn("continuing with the next token", stderr.getvalue())

    def test_candidate_enumeration_exclusions_are_reported_separately(self):
        eligible = [{
            "offset": 100, "source": "bric", "target": "brick",
            "length": 4, "eligibility": "eligible",
        }]
        summary, details = make_book_summary(
            Path("source.txt"), Path("book.csv"), "source",
            [eligible[0]], [], [], [], [], set(), {},
            enumeration_exclusions=[{
                **eligible[0],
                "exclusion_reason": "not_present_in_candidate_enumerator",
                "context": "bric-a-brac",
            }],
        )
        self.assertEqual(summary["eligible_gold_corrections"], 1)
        self.assertEqual(summary["eligible_gold_passed_to_ranker"], 0)
        self.assertEqual(summary["eligible_gold_excluded_by_candidate_enumeration"], 1)
        self.assertEqual(summary["eligible_gold_not_yet_evaluated"], 0)
        self.assertEqual(summary["metrics"]["gold"], 0)
        self.assertEqual(details["false_negatives"], [])

    def test_position_sensitivity_orders_correct_candidate_and_keep_independently(self):
        candidates = ["alpha", "bravo", "charlie", "delta", "echo"]
        for correct_pos in ("first", "middle", "last"):
            for keep_pos in ("first", "middle", "last"):
                ordered, allowed = build_positioned_choices(
                    candidates, "charlie", correct_pos, keep_pos
                )
                expected_correct_index = {
                    "first": 0, "middle": 2, "last": 4
                }[correct_pos]
                expected_keep_index = {
                    "first": 0, "middle": 2, "last": 5
                }[keep_pos]
                self.assertEqual(ordered[expected_correct_index], "charlie")
                self.assertEqual(allowed.index(KEEP), expected_keep_index)
                self.assertEqual(set(allowed), set(candidates) | {KEEP})
                self.assertEqual(len(allowed), len(candidates) + 1)

    def test_book_candidate_enumerator_skips_hyphenated_fragments(self):
        class TrackingSpellChecker:
            def __init__(self):
                self.lookups = []

            def known(self, words):
                self.lookups.extend(words)
                return set()

            def candidates(self, word):
                self.lookups.append(word)
                return {
                    "bric": {"brick"}, "describ": {"describe"},
                    "handers": {"handlers"}, "folowed": {"followed"},
                }.get(word, set())

        spell = TrackingSpellChecker()
        source = "I found bric-a-brac, describ-able glad-handers; I folowed him."
        targets = build_candidate_targets(
            source, [(0, len(source))], spell, set()
        )
        self.assertEqual([item["original"] for item in targets], ["folowed"])
        self.assertNotIn("bric", spell.lookups)
        self.assertNotIn("describ", spell.lookups)
        self.assertNotIn("handers", spell.lookups)

    def test_book_candidate_enumerator_skips_contraction_fragments(self):
        class FakeSpellChecker:
            def __init__(self):
                self.lookups = []

            def known(self, words):
                self.lookups.extend(words)
                return set()

            def candidates(self, word):
                self.lookups.append(word)
                return {"couldn": {"could", "couldn't"}, "tel": {"tell"}}.get(word, set())

        spell = FakeSpellChecker()
        source = "I couldn't go. I tel him."
        targets = build_candidate_targets(source, [(0, len(source))], spell, set())
        self.assertEqual([item["original"] for item in targets], ["tel"])
        self.assertNotIn("couldn", spell.lookups)

    def test_candidate_enumerator_supplies_other_occurrence_context(self):
        class FakeSpellChecker:
            def known(self, words):
                return set()

            def candidates(self, word):
                return {"tel": {"tell"}}.get(word, set())

        source = "I tel him. Later I tel her."
        targets = build_candidate_targets(
            source, [(0, len(source))], FakeSpellChecker(), set()
        )
        self.assertEqual(len(targets), 2)
        self.assertEqual(targets[0]["source_occurrence_count"], 2)
        self.assertIn("tel", targets[0]["other_occurrences"][0])
        self.assertIn("tel", targets[1]["other_occurrences"][0])

    def test_naive_qwen_parser_accepts_structured_json(self):
        self.assertEqual(
            _parse_corrected_text('{"corrected_text":"The corrected sentence."}'),
            "The corrected sentence."
        )
        self.assertEqual(
            _parse_corrected_text('prefix {"corrected_text":"kept"} suffix'),
            "kept"
        )

    def test_naive_qwen_parser_rejects_empty_or_wrong_schema(self):
        self.assertIsNone(_parse_corrected_text(""))
        self.assertIsNone(_parse_corrected_text("not json"))
        self.assertIsNone(_parse_corrected_text('{"text":"wrong key"}'))

    def test_naive_qwen_structured_output_schema_is_strict(self):
        schema = QwenSentenceCorrector.OUTPUT_SCHEMA
        self.assertEqual(schema["required"], ["corrected_text"])
        self.assertFalse(schema["additionalProperties"])
        self.assertEqual(schema["properties"]["corrected_text"]["type"], "string")




    def test_pos_filter_uses_lexical_options_not_candidate_sentence_retagging(self):
        lexical = {
            "literally": {"ADV"},
            "literal": {"ADJ"},
            "tell": {"VERB", "NOUN"},
            "spoiled": {"VERB", "ADJ"},
            "tally": {"VERB", "NOUN"},
            "italy": {"PROPN"},
            "oddcoinage": set(),
        }
        retained, options = filter_candidate_words(
            ["literally", "literal", "tell", "spoiled", "italy", "oddcoinage"],
            {"ADV", "VERB"},
            lambda word: lexical[word],
        )
        self.assertEqual(retained, ["literally", "tell", "spoiled", "oddcoinage"])
        self.assertEqual(options["tell"], ["NOUN", "VERB"])
        self.assertEqual(options["italy"], ["PROPN"])
        proper_filtered, _ = filter_candidate_words(
            ["tally", "italy"], {"VERB"},
            lambda word: {"tally": {"NOUN", "VERB"},
                          "italy": {"NOUN", "PROPN"}}[word],
        )
        self.assertEqual(proper_filtered, ["tally"])
        # Words without lexical evidence are retained, not falsely rejected.
        self.assertEqual(options["oddcoinage"], [])

    def test_wordnet_inventory_maps_locations_to_proper_nouns(self):
        class Lemma:
            def __init__(self, name):
                self._name = name
            def name(self):
                return self._name

        class Synset:
            def __init__(self, pos, lexname, lemmas):
                self._pos, self._lexname = pos, lexname
                self._lemmas = [Lemma(name) for name in lemmas]
            def pos(self):
                return self._pos
            def lexname(self):
                return self._lexname
            def lemmas(self):
                return self._lemmas

        class FakeWordNet:
            values = {
                "tell": [Synset("v", "verb.communication", ["tell"]), Synset("n", "noun.communication", ["tell"])],
                "spoiled": [Synset("v", "verb.change", ["spoil"]), Synset("a", "adj.all", ["spoiled"])],
                "italy": [Synset("n", "noun.location", ["Italy"])],
            }
            def synsets(self, word):
                return self.values.get(word, [])

        self.assertEqual(wordnet_pos_options("tell", FakeWordNet()), {"VERB", "NOUN"})
        self.assertEqual(wordnet_pos_options("spoiled", FakeWordNet()), {"VERB", "ADJ"})
        self.assertEqual(wordnet_pos_options("italy", FakeWordNet()), {"PROPN"})

    def test_short_word_validator_checks_one_word_dictionary_and_edit_distance(self):
        class FakeSpellChecker:
            def known(self, words):
                return set(words) & {"all", "the", "bad"}

        spell = FakeSpellChecker()
        self.assertEqual(validate_replacement("al", "all", spell), ("all", None, 1))
        self.assertEqual(validate_replacement("Al", "all", spell), ("All", None, 1))
        self.assertEqual(validate_replacement("b", "bad", spell), ("bad", None, 2))
        self.assertEqual(validate_replacement("al", "all of", spell)[1], "not_exactly_one_word")
        self.assertEqual(validate_replacement("al", "ally", spell)[1], "replacement_not_in_scowl_dictionary_union")

    def test_short_scope_includes_clean_occurrences_of_reference_short_forms(self):
        source = "Al said he was al. I’l go."
        edits = [
            {"source": "al", "target": "all", "offset": source.index("Al"), "length": 2},
            {"source": "he", "target": "the", "offset": source.index("he"), "length": 2},
        ]
        targets, forms = build_short_targets(source, [(0, len(source))], edits)
        self.assertEqual(forms, {"al", "he"})
        self.assertEqual([item["original"] for item in targets], ["Al", "he", "al"])

    def test_predefined_contraction_fragment_is_checked_as_will_auxiliary(self):
        source = "I’l go."
        targets = build_contraction_targets(source, [(0, len(source))])
        self.assertEqual(len(targets), 1)
        target = targets[0]
        self.assertEqual(target["contraction_stem"], "i")

        class Token:
            def __init__(self, text, idx, lemma, pos, dep, i):
                self.text, self.idx = text, idx
                self.lemma_, self.pos_, self.dep_, self.i = lemma, pos, dep, i

        class FakeNLP:
            def __call__(self, text):
                self.text = text
                return [
                    Token("I", 0, "I", "PRON", "nsubj", 0),
                    Token("’ll", 1, "will", "AUX", "aux", 1),
                    Token("go", 5, "go", "VERB", "ROOT", 2),
                    Token(".", 7, ".", "PUNCT", "punct", 3),
                ]

        result = check_contraction_fragment_pos(target, FakeNLP())
        self.assertTrue(result["accepted"])
        self.assertEqual(result["suffix_lemma"], "will")
        self.assertEqual(result["subject_token"], "I")


    def test_short_word_evaluator_can_be_invoked_as_a_script(self):
        script = EXPERIMENTS / "evaluate_stage_b_short_book.py"
        result = subprocess.run(
            [sys.executable, str(script), "--help"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, msg=result.stderr)
        self.assertIn("--method", result.stdout)


    def test_context_pos_inference_uses_original_token_and_dependency_evidence(self):
        class Morph:
            def __init__(self, values=None):
                self.values = values or {}
            def get(self, name):
                return self.values.get(name, [])

        class Token:
            def __init__(self, text, pos, tag, dep, lemma=None, morph=None):
                self.text, self.pos_, self.tag_, self.dep_ = text, pos, tag, dep
                self.lemma_ = lemma or text.lower()
                self.morph = Morph(morph)
                self.children = []
                self.head = self

        # Adverbial dependency is enough to retain ADV even when the misspelt
        # source token is tagged incorrectly as a verb.
        initially = Token("initialy", "VERB", "VB", "advmod")
        expected, evidence = infer_context_pos([initially], 0)
        self.assertIn("ADV", expected)
        self.assertIn("VERB", expected)  # contradictory tag is preserved, not hidden
        self.assertIn("dependency advmod", evidence)
        filtered, _ = filter_candidate_words(
            ["initial", "initially"], expected,
            lambda word: {"initial": {"ADJ"}, "initially": {"ADV"}}[word],
        )
        self.assertEqual(filtered, ["initially"])

        # The token's own adjective tag plus predicative dependency captures
        # "She was excellent", unlike the previous preceding-word heuristic.
        excellent = Token("excelent", "ADJ", "JJ", "acomp")
        expected, evidence = infer_context_pos([excellent], 0)
        self.assertIn("ADJ", expected)
        self.assertIn("dependency acomp permits adjective/participial complement", evidence)
        filtered, _ = filter_candidate_words(
            ["excellence", "excellent"], expected,
            lambda word: {"excellence": {"NOUN"}, "excellent": {"ADJ"}}[word],
        )
        self.assertEqual(filtered, ["excellent"])

        # A root with a subject dependent is a verbal predicate: "Their stories tally."
        tally = Token("taly", "NOUN", "NN", "ROOT")
        subject = Token("stories", "NOUN", "NNS", "nsubj")
        tally.children = [subject]
        expected, evidence = infer_context_pos([tally], 0)
        self.assertIn("VERB", expected)
        self.assertIn("predicate with an explicit subject dependent", evidence)
        filtered, _ = filter_candidate_words(
            ["tally", "italy"], expected,
            lambda word: {"tally": {"NOUN", "VERB"}, "italy": {"PROPN"}}[word],
        )
        self.assertEqual(filtered, ["tally"])

        # Infinitival "to" is represented as a dependent of the infinitive.
        follow = Token("folow", "VERB", "VB", "ROOT")
        to = Token("to", "PART", "TO", "aux")
        follow.children = [to]
        expected, evidence = infer_context_pos([follow], 0)
        self.assertIn("VERB", expected)
        self.assertIn("infinitival-to dependent", evidence)

    def test_context_pos_inference_falls_back_to_no_filter_when_uncertain(self):
        class Morph:
            def get(self, name):
                return []
        class Token:
            text = "oddword"
            pos_ = "X"
            tag_ = ""
            dep_ = "dep"
            morph = Morph()
            children = []
            head = None
        expected, evidence = infer_context_pos([Token()], 0)
        self.assertEqual(expected, set())
        self.assertEqual(evidence, [])

    def test_short_word_dictionary_paths_resolve_from_repository_root(self):
        root = ROOT.resolve()
        self.assertEqual(SHORT_WORD_REPO_ROOT.resolve(), root)
        us, gb = get_dictionary_paths(SHORT_WORD_REPO_ROOT)
        self.assertEqual(us, root / "dictionaries" / "en_US.txt")
        self.assertEqual(gb, root / "dictionaries" / "en_GB-large.txt")
        self.assertTrue(us.is_file())
        self.assertTrue(gb.is_file())

    def test_dictionary_path_helper_rejects_missing_files_at_expected_root(self):
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "dictionaries").mkdir()
            (root / "dictionaries" / "en_US.txt").write_text("hello\\n", encoding="utf-8")
            with self.assertRaisesRegex(FileNotFoundError, "en_GB-large.txt"):
                get_dictionary_paths(root)

if __name__ == "__main__":
    unittest.main(verbosity=2)
