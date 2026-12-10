import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "experiments" / "evaluate_book_annotations.py"


class EvaluationCliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.ref = self.root / "reference.csv"
        with self.ref.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["audio_id", "Text", "Speaker", "Is Quote", "Chapter", "Start Location", "End Location"])
            w.writeheader()
            w.writerow({"audio_id":"a1","Text":"Hello there.","Speaker":"Alice","Is Quote":"True","Chapter":"1","Start Location":"0","End Location":"12"})
            w.writerow({"audio_id":"a2","Text":"Goodbye.","Speaker":"Bob","Is Quote":"True","Chapter":"1","Start Location":"13","End Location":"21"})

    def tearDown(self):
        self.tmp.cleanup()

    def run_cli(self, mode, pred=None):
        out = self.root / mode
        cmd = [sys.executable, str(SCRIPT), "--mode", mode, "--reference", str(self.ref), "--output-dir", str(out)]
        if pred:
            cmd += ["--predictions", str(pred)]
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        return json.loads((out / "summary.json").read_text())

    def test_audit_counts(self):
        s = self.run_cli("audit")
        self.assertEqual(s["rows"], 2)
        self.assertEqual(s["dialogue_rows"], 2)
        self.assertFalse(s["required_columns_missing"])

    def test_detection_exact_offsets(self):
        pred = self.root / "pred.csv"
        with pred.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["Text","Start Location","End Location"])
            w.writeheader()
            w.writerow({"Text":"Hello there.","Start Location":"0","End Location":"12"})
            w.writerow({"Text":"Goodbye.","Start Location":"13","End Location":"21"})
        s = self.run_cli("detection", pred)
        self.assertEqual(s["f1"], 1.0)

    def test_attribution_and_aliases(self):
        pred = self.root / "pred.csv"
        with pred.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["audio_id","Speaker"])
            w.writeheader()
            w.writerow({"audio_id":"a1","Speaker":"Alice"})
            w.writerow({"audio_id":"a2","Speaker":"Robert"})
        aliases = self.root / "aliases.json"
        aliases.write_text(json.dumps({"Robert":"Bob"}))
        out = self.root / "attrib"
        subprocess.run([sys.executable, str(SCRIPT), "--mode","attribution","--reference",str(self.ref),
                        "--predictions",str(pred),"--aliases",str(aliases),"--output-dir",str(out)],
                       check=True, capture_output=True, text=True)
        s=json.loads((out/"summary.json").read_text())
        self.assertEqual(s["accuracy_on_matched"],1.0)


if __name__ == "__main__":
    unittest.main()
