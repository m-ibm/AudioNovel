"""Evaluate production Stage A with the real pyspellchecker dictionary and spaCy."""
import argparse, sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(HERE))
from spellchecker import SpellChecker
import spacy
from book_text_preprocessing import correct_obvious_typos
from benchmark import KEEP, load_cases, evaluate, write_report

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--input",default=str(HERE/"synthetic_cases.jsonl"))
    ap.add_argument("--output",default=str(HERE/"results/stage_a_real.json"))
    ap.add_argument("--spacy-model",default="en_core_web_sm")
    a=ap.parse_args()
    cases=load_cases(a.input); spell=SpellChecker(language="en",distance=1)
    nlp=spacy.load(a.spacy_model,disable=["ner"])
    candidate_recall={}
    for c in cases:
        candidates=set() if c.get("known") else {
          str(w) for w in (spell.candidates(c["observed"]) or set())
          if str(w).islower() and str(w).isalpha()
        }
        candidate_recall[c["id"]]=(c["gold"]==c["observed"] or c["gold"] in candidates)
    def predict(c):
        _,changes=correct_obvious_typos(c["sentence"],spellchecker=spell,pos_tagger=nlp)
        return changes[0]["replacement"] if changes else KEEP
    report=evaluate(cases,predict,"stage-a-pyspellchecker-"+a.spacy_model)
    errors=[c for c in cases if c["gold"]!=c["observed"]]
    generated=sum(candidate_recall[c["id"]] for c in errors)
    report["candidate_generation"]={"gold_candidates_generated":generated,"error_cases":len(errors),
      "gold_candidate_recall":generated/len(errors) if errors else None}
    report["scope_note"]="Synthetic hand-labelled cases; actual dictionary and spaCy model. Not a gold-labelled sample from the novel."
    write_report(report,a.output); print(report["metrics"]); print(report["candidate_generation"])

if __name__=="__main__": main()
