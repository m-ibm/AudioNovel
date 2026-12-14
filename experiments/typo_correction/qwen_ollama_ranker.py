"""Experiment 2: Qwen3 constrained word selector through local Ollama."""
import argparse, json, re, urllib.error, urllib.request, sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from benchmark import KEEP, load_cases, evaluate, write_report

def parse_choice(content,allowed):
    match=re.search(r"\{.*?\}",content or "",re.S)
    if not match: return KEEP
    try: choice=json.loads(match.group(0)).get("choice")
    except (json.JSONDecodeError,AttributeError): return KEEP
    return choice if choice in allowed else KEEP

class QwenOllamaRanker:
    def __init__(self,model="qwen3:1.7b",host="http://127.0.0.1:11434",timeout=90):
        self.model=model; self.url=host.rstrip("/")+"/api/chat"; self.timeout=timeout
    def __call__(self,case):
        allowed=[KEEP]+list(case["candidates"])
        payload={"model":self.model,"stream":False,"format":"json","think":False,
          "messages":[
            {"role":"system","content":"Choose exactly one supplied candidate or KEEP for the marked OCR word. Consider sentence grammar and meaning. Never rewrite the sentence. Return JSON only: {\"choice\":\"...\"}."},
            {"role":"user","content":json.dumps({"sentence":case["sentence"],"observed_word":case["observed"],"allowed_choices":allowed},ensure_ascii=False)}],
          "options":{"temperature":0,"num_predict":80}}
        req=urllib.request.Request(self.url,data=json.dumps(payload).encode(),
             headers={"Content-Type":"application/json"},method="POST")
        try:
            with urllib.request.urlopen(req,timeout=self.timeout) as response: data=json.loads(response.read())
        except (urllib.error.URLError,TimeoutError,json.JSONDecodeError) as exc:
            raise RuntimeError(f"Ollama request failed for {case['id']}: {exc}") from exc
        return parse_choice(data.get("message",{}).get("content",""),allowed)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--input",default=str(HERE/"synthetic_cases.jsonl"))
    ap.add_argument("--output",default=str(HERE/"results/qwen3_1.7b.json"))
    ap.add_argument("--model",default="qwen3:1.7b")
    ap.add_argument("--host",default="http://127.0.0.1:11434")
    ap.add_argument("--timeout",type=int,default=90)
    a=ap.parse_args(); cases=load_cases(a.input)
    report=evaluate(cases,QwenOllamaRanker(a.model,a.host,a.timeout),"ollama:"+a.model)
    report["method"]="Constrained local-model choice from supplied candidates plus KEEP; no sentence rewriting."
    report["scope_note"]="Synthetic hand-labelled cases; model/version/configuration-specific."
    write_report(report,a.output); print(report["metrics"])

if __name__=="__main__": main()
