"""Shared metrics for OCR typo candidate-selection experiments."""
import json, time
from pathlib import Path

KEEP = "KEEP"

def load_cases(path):
    cases=[]
    for n,line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(),1):
        if not line.strip() or line.lstrip().startswith("#"): continue
        case=json.loads(line)
        required={"id","sentence","observed","candidates","gold"}
        if required-set(case): raise ValueError(f"Line {n}: missing {sorted(required-set(case))}")
        if case["observed"] not in case["sentence"]: raise ValueError(f"Line {n}: target absent")
        if case["gold"] != case["observed"] and case["gold"] not in case["candidates"]:
            raise ValueError(f"Line {n}: gold answer not in candidates")
        cases.append(case)
    return cases

def evaluate(cases, predictor, model):
    start=time.perf_counter(); rows=[]
    for c in cases:
        p=predictor(c)
        if p not in set(c["candidates"])|{c["observed"],KEEP}: p=KEEP
        rows.append({"id":c["id"],"observed":c["observed"],"gold":c["gold"],"prediction":p})
    elapsed=time.perf_counter()-start
    errors=[r for r in rows if r["gold"]!=r["observed"]]
    short=[r for r in errors if len(r["observed"])<=4]
    clean=[r for r in rows if r["gold"]==r["observed"]]
    changes=[r for r in rows if r["prediction"] not in {KEEP,r["observed"]}]
    tp=[r for r in changes if r["prediction"]==r["gold"]]
    clean_ok=[r for r in clean if r["prediction"] in {KEEP,r["observed"]}]
    short_tp=[r for r in short if r["prediction"]==r["gold"]]
    ratio=lambda a,b: a/b if b else None
    metrics={"model":model,"cases":len(rows),"known_errors":len(errors),
      "automatic_corrections":len(changes),"correct_corrections":len(tp),
      "false_corrections":len(changes)-len(tp),"correction_precision":ratio(len(tp),len(changes)),
      "correction_recall":ratio(len(tp),len(errors)),"short_word_errors":len(short),
      "correct_short_word_corrections":len(short_tp),
      "short_word_correction_coverage":ratio(len(short_tp),len(short)),
      "clean_controls":len(clean),"clean_controls_preserved":len(clean_ok),
      "clean_control_preservation_rate":ratio(len(clean_ok),len(clean)),
      "exact_case_accuracy":ratio(sum((r["observed"] if r["prediction"]==KEEP else r["prediction"])==r["gold"] for r in rows),len(rows)),
      "runtime_seconds":elapsed,"milliseconds_per_case":elapsed*1000/len(rows) if rows else None}
    return {"metrics":metrics,"predictions":rows}

def write_report(report,path):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
