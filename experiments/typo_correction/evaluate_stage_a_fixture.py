"""Deterministic evaluation of Stage A control flow using labelled test doubles."""
import argparse, re, sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(HERE))
from book_text_preprocessing import correct_obvious_typos
from benchmark import KEEP, load_cases, evaluate, write_report

class Spell:
    def __init__(self,case): self.case=case
    def known(self,words): return set(words) if self.case.get("known") else set()
    def candidates(self,word): return set(self.case["candidates"]) if word==self.case["observed"] else set()

class Token:
    def __init__(self,text,idx,pos,tag="",dep=""):
        self.text,self.idx,self.pos_,self.tag_,self.dep_=text,idx,pos,tag,dep

class FixtureNLP:
    def __init__(self,case): self.case=case
    def __call__(self,text):
        out=[]
        for m in re.finditer(r"[A-Za-z]+|[^\w\s]",text):
            w=m.group(); lo=w.casefold()
            pos=self.case.get("candidate_pos",{}).get(lo)
            if not pos:
                if lo in {"i","you","we","they","he","she","it"}: pos="PRON"
                elif lo in {"the","a","an","this","that"}: pos="DET"
                elif lo in {"to","in","on","at","of","with","from"}: pos="ADP"
                elif w.isalpha(): pos="NOUN"
                else: pos="PUNCT"
            tag="TO" if lo=="to" and self.case.get("to_tag")=="TO" else ""
            dep="nsubj" if lo in {"i","you","we","they","he","she","it"} else ""
            out.append(Token(w,m.start(),pos,tag,dep))
        return out
    def pipe(self,texts,batch_size=64): return [self(t) for t in texts]

def predict(case):
    _,changes=correct_obvious_typos(case["sentence"],spellchecker=Spell(case),
                                    pos_tagger=FixtureNLP(case))
    return changes[0]["replacement"] if changes else KEEP

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--input",default=str(HERE/"synthetic_cases.jsonl"))
    ap.add_argument("--output",default=str(HERE/"results/stage_a_fixture.json"))
    a=ap.parse_args()
    report=evaluate(load_cases(a.input),predict,"stage-a-fixture-pos")
    report["method"]="Production Stage A decision logic with deterministic spell/POS doubles."
    report["scope_note"]="Synthetic hand-labelled cases only; not a measured estimate for the real dictionary or spaCy model."
    write_report(report,a.output); print(report["metrics"])

if __name__=="__main__": main()
