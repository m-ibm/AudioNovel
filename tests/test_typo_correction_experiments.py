import sys, unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
EXPERIMENTS=ROOT/"experiments"/"typo_correction"
sys.path.insert(0,str(EXPERIMENTS))
from benchmark import KEEP,evaluate,load_cases
from qwen_ollama_ranker import parse_choice

class ExperimentTests(unittest.TestCase):
    def test_dataset_has_labels_and_unique_ids(self):
        cases=load_cases(EXPERIMENTS/"synthetic_cases.jsonl")
        self.assertEqual(len(cases),20)
        self.assertEqual(len({c["id"] for c in cases}),20)
    def test_keep_preserves_original_and_clean_control(self):
        cases=[{"id":"e","sentence":"I tel him.","observed":"tel","candidates":["tell"],"gold":"tell"},
               {"id":"c","sentence":"I can go.","observed":"can","candidates":["call"],"gold":"can"}]
        m=evaluate(cases,lambda c:KEEP,"keep")["metrics"]
        self.assertIsNone(m["correction_precision"]); self.assertEqual(m["correction_recall"],0)
        self.assertEqual(m["clean_control_preservation_rate"],1)
        self.assertEqual(m["exact_case_accuracy"],.5)
    def test_metrics_separate_false_and_short_corrections(self):
        cases=[{"id":"s","sentence":"I tel him.","observed":"tel","candidates":["tell"],"gold":"tell"},
               {"id":"f","sentence":"I saw the rom.","observed":"rom","candidates":["room","ram"],"gold":"room"}]
        pred={"s":"tell","f":"ram"}; m=evaluate(cases,lambda c:pred[c["id"]],"x")["metrics"]
        self.assertEqual(m["correct_corrections"],1); self.assertEqual(m["false_corrections"],1)
        self.assertEqual(m["correction_precision"],.5); self.assertEqual(m["short_word_correction_coverage"],.5)
    def test_qwen_output_is_allowlisted(self):
        allowed=[KEEP,"tell","ten"]
        self.assertEqual(parse_choice('{"choice":"tell"}',allowed),"tell")
        self.assertEqual(parse_choice('<think>hmm</think>{"choice":"freeform"}',allowed),KEEP)
        self.assertEqual(parse_choice("no json",allowed),KEEP)
        self.assertEqual(parse_choice('{"wrong":"tell"}',allowed),KEEP)

if __name__=="__main__": unittest.main(verbosity=2)
