"""Experiment 1: DistilRoBERTa masked-LM candidate ranking (not production code)."""
import argparse, sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from benchmark import KEEP, load_cases, evaluate, write_report

class DistilRobertaRanker:
    def __init__(self, model="distilroberta-base", device="cpu", margin=.35):
        try:
            import torch
            from transformers import AutoModelForMaskedLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("Install torch and transformers in an existing environment.") from exc
        self.torch=torch; self.device=device; self.margin=margin
        self.tokenizer=AutoTokenizer.from_pretrained(model,use_fast=True)
        if not self.tokenizer.is_fast or self.tokenizer.mask_token_id is None:
            raise RuntimeError("A fast tokenizer and mask token are required.")
        self.model=AutoModelForMaskedLM.from_pretrained(model).to(device).eval()

    def score(self,sentence,observed,replacement,start=None):
        torch=self.torch
        start=sentence.find(observed) if start is None else start
        if start<0 or sentence.find(observed,start+len(observed))>=0:
            raise ValueError("Each test sentence must contain one target occurrence.")
        variant=sentence[:start]+replacement+sentence[start+len(observed):]
        end=start+len(replacement)
        enc=self.tokenizer(variant,return_tensors="pt",return_offsets_mapping=True,
                           truncation=True,max_length=256)
        offsets=enc.pop("offset_mapping")[0].tolist()
        ids=enc["input_ids"].to(self.device)
        mask=enc.get("attention_mask")
        if mask is not None: mask=mask.to(self.device)
        positions=[i for i,(a,b) in enumerate(offsets) if a< b and a>=start and b<=end]
        if not positions: return float("-inf")
        scores=[]
        with torch.inference_mode():
            for pos in positions:
                masked=ids.clone(); token_id=int(ids[0,pos].item())
                masked[0,pos]=self.tokenizer.mask_token_id
                out=self.model(input_ids=masked,attention_mask=mask)
                scores.append(float(torch.log_softmax(out.logits[0,pos],dim=-1)[token_id].item()))
        return sum(scores)/len(scores)

    def __call__(self,case):
        observed=case["observed"]; start=case.get("target_start")
        keep=self.score(case["sentence"],observed,observed,start)
        ranked=[(self.score(case["sentence"],observed,c,start),c) for c in case["candidates"]]
        if not ranked: return KEEP
        score,candidate=sorted(ranked,key=lambda x:(-x[0],x[1]))[0]
        return candidate if score-keep>=self.margin else KEEP

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--input",default=str(HERE/"synthetic_cases.jsonl"))
    ap.add_argument("--output",default=str(HERE/"results/distilroberta.json"))
    ap.add_argument("--model",default="distilroberta-base")
    ap.add_argument("--device",default="cpu")
    ap.add_argument("--min-margin",type=float,default=.35)
    a=ap.parse_args(); cases=load_cases(a.input)
    runner=DistilRobertaRanker(a.model,a.device,a.min_margin)
    report=evaluate(cases,runner,"masked-lm:"+a.model)
    report["method"]="Mean subword pseudo-log-likelihood; candidate must beat KEEP by min-margin."
    report["scope_note"]="Synthetic hand-labelled cases; model/version/configuration-specific."
    write_report(report,a.output); print(report["metrics"])

if __name__=="__main__": main()
