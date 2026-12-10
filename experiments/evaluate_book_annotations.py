#!/usr/bin/env python3
"""Reference-driven, read-only evaluation for AudioNovel book annotations.

The reference CSV is treated as a frozen agreement target, not independently
verified truth. No input file is modified.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def truthy(value: Any) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "y", "quote", "quoted"}


def norm(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def f1(p: float, r: float) -> float:
    return 2 * p * r / (p + r) if p + r else 0.0


def metrics(tp: int, fp: int, fn: int) -> dict[str, float | int]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r, "f1": f1(p, r)}


def ref_quotes(rows: list[dict[str, str]], quote_col: str) -> list[dict[str, Any]]:
    return [dict(row, _row=i) for i, row in enumerate(rows, 2)
            if truthy(row.get(quote_col, ""))]


def offset_key(row: dict[str, Any], start_col: str, end_col: str) -> tuple[int, int] | None:
    try:
        return int(row[start_col]), int(row[end_col])
    except (KeyError, TypeError, ValueError):
        return None


def audit(args: argparse.Namespace) -> dict[str, Any]:
    rows = read_csv(args.reference)
    required = {args.text_col, args.speaker_col, args.quote_col}
    missing = sorted(required - (set(rows[0]) if rows else set()))
    ids = [r.get(args.id_col, "").strip() for r in rows] if args.id_col else []
    chapters = Counter(r.get(args.chapter_col, "") for r in rows) if args.chapter_col else Counter()
    result = {
        "mode": "audit",
        "reference": str(args.reference.resolve()),
        "reference_sha256": sha256(args.reference),
        "source": str(args.source.resolve()) if args.source else None,
        "source_sha256": sha256(args.source) if args.source else None,
        "rows": len(rows),
        "dialogue_rows": sum(truthy(r.get(args.quote_col)) for r in rows),
        "required_columns_missing": missing,
        "blank_text_rows": sum(not norm(r.get(args.text_col)) for r in rows),
        "blank_speaker_rows": sum(not norm(r.get(args.speaker_col)) for r in rows),
        "duplicate_ids": len(ids) - len(set(x for x in ids if x)),
        "blank_ids": sum(not x for x in ids) if args.id_col else None,
        "chapter_distribution": dict(chapters),
        "offsets_available": bool(rows) and all(offset_key(r, args.start_col, args.end_col) for r in rows),
        "identity_mentions": "not evaluated: book.csv speaker labels do not annotate every narrative character mention",
        "reference_status": "pseudo-gold: measures agreement with the supplied CSV, not independently verified factual correctness",
    }
    return result


def load_aliases(path: Path | None) -> dict[str, str]:
    if not path:
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in data.items()):
        raise ValueError("Alias file must be a JSON object mapping alias strings to canonical speaker strings")
    return data


def canonical(value: Any, aliases: dict[str, str]) -> str:
    value = norm(value)
    seen = set()
    while value in aliases and value not in seen:
        seen.add(value)
        value = aliases[value]
    return value


def attribution(args: argparse.Namespace) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    refs = ref_quotes(read_csv(args.reference), args.quote_col)
    preds = read_csv(args.predictions)
    aliases = load_aliases(args.aliases)
    ref_by_id = {norm(r.get(args.id_col)): r for r in refs if args.id_col and norm(r.get(args.id_col))}
    ref_by_span = {offset_key(r, args.start_col, args.end_col): r for r in refs if offset_key(r, args.start_col, args.end_col)}
    outcomes, details = [], []
    for i, pred in enumerate(preds, 2):
        ref = None
        match_method = ""
        pid = norm(pred.get(args.pred_id_col))
        if pid and pid in ref_by_id:
            ref, match_method = ref_by_id[pid], "id"
        if ref is None:
            span = offset_key(pred, args.pred_start_col, args.pred_end_col)
            if span in ref_by_span:
                ref, match_method = ref_by_span[span], "offsets"
        if ref is None and args.text_col in pred:
            candidates = [r for r in refs if norm(r.get(args.text_col)) == norm(pred.get(args.text_col))]
            if len(candidates) == 1:
                ref, match_method = candidates[0], "unique_exact_text"
        if ref is None:
            details.append({"prediction_row": i, "error_category": "unmatched_prediction", "prediction_text": pred.get(args.text_col, "")})
            continue
        expected = canonical(ref.get(args.speaker_col), aliases)
        actual = canonical(pred.get(args.pred_speaker_col), aliases)
        ok = expected == actual
        outcomes.append(ok)
        details.append({
            "prediction_row": i, "reference_row": ref["_row"], "match_method": match_method,
            "reference_text": ref.get(args.text_col, ""), "reference_speaker": expected,
            "predicted_speaker": actual, "correct": ok,
            "error_category": "" if ok else "wrong_speaker",
        })
    matched = len(outcomes)
    correct = sum(outcomes)
    supports = Counter(d["reference_speaker"] for d in details if "reference_speaker" in d)
    per_character = {}
    for speaker, support in supports.items():
        ds = [d for d in details if d.get("reference_speaker") == speaker]
        tp = sum(d.get("correct", False) for d in ds)
        pred_count = sum(d.get("predicted_speaker") == speaker for d in details if "reference_speaker" in d)
        per_character[speaker] = {"support": support, "correct": tp, "recall": tp / support if support else 0,
                                   "precision": tp / pred_count if pred_count else 0}
    summary = {
        "mode": "attribution", "reference_quotes": len(refs), "prediction_rows": len(preds),
        "matched_predictions": matched, "unmatched_predictions": sum(d.get("error_category") == "unmatched_prediction" for d in details),
        "unmatched_reference_quotes": max(0, len(refs) - matched), "correct": correct,
        "accuracy_on_matched": correct / matched if matched else None,
        "abstentions": sum(not norm(d.get("predicted_speaker")) for d in details if "predicted_speaker" in d),
        "per_character": per_character,
        "note": "Accuracy is conditional on successful alignment; unmatched quotes are reported separately. Reference is pseudo-gold.",
    }
    return summary, details


def detection(args: argparse.Namespace) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    refs = ref_quotes(read_csv(args.reference), args.quote_col)
    preds = read_csv(args.predictions)
    used: set[int] = set()
    details = []
    tp = 0
    for i, pred in enumerate(preds, 2):
        pspan = offset_key(pred, args.pred_start_col, args.pred_end_col)
        match = None
        method = ""
        if pspan:
            for j, ref in enumerate(refs):
                if j not in used and offset_key(ref, args.start_col, args.end_col) == pspan:
                    match, method = j, "exact_offsets"
                    break
        if match is None and args.text_col in pred:
            candidates = [j for j, ref in enumerate(refs) if j not in used and norm(ref.get(args.text_col)) == norm(pred.get(args.text_col))]
            if len(candidates) == 1:
                match, method = candidates[0], "exact_normalized_text"
        if match is not None:
            used.add(match); tp += 1
            details.append({"prediction_row": i, "reference_row": refs[match]["_row"], "match_method": method, "error_category": ""})
        else:
            details.append({"prediction_row": i, "prediction_text": pred.get(args.text_col, ""), "error_category": "extra_or_unmatched_prediction"})
    fn = len(refs) - len(used)
    for j, ref in enumerate(refs):
        if j not in used:
            details.append({"reference_row": ref["_row"], "reference_text": ref.get(args.text_col, ""), "error_category": "missed_reference_quote"})
    summary = {"mode": "detection", "reference_quotes": len(refs), "predictions": len(preds),
               **metrics(tp, len(preds)-tp, fn),
               "matching_policy": "one-to-one exact offsets first, then unique whitespace-normalized exact text; no fuzzy match"}
    return summary, details


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["audit", "detection", "attribution"], required=True)
    p.add_argument("--reference", required=True, type=Path, help="Frozen reference book.csv")
    p.add_argument("--source", type=Path, help="Optional extracted source text for hashing")
    p.add_argument("--predictions", type=Path, help="Prediction CSV for detection/attribution")
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--text-col", default="Text")
    p.add_argument("--speaker-col", default="Speaker")
    p.add_argument("--quote-col", default="Is Quote")
    p.add_argument("--id-col", default="audio_id")
    p.add_argument("--chapter-col", default="Chapter")
    p.add_argument("--start-col", default="Start Location")
    p.add_argument("--end-col", default="End Location")
    p.add_argument("--pred-id-col", default="audio_id")
    p.add_argument("--pred-speaker-col", default="Speaker")
    p.add_argument("--pred-start-col", default="Start Location")
    p.add_argument("--pred-end-col", default="End Location")
    p.add_argument("--aliases", type=Path, help="Optional explicit JSON alias-to-canonical mapping")
    a = p.parse_args()
    if a.mode != "audit" and not a.predictions:
        p.error("--predictions is required for detection and attribution modes")
    if not a.reference.is_file():
        p.error(f"Reference file does not exist: {a.reference}")
    a.output_dir.mkdir(parents=True, exist_ok=True)
    if a.mode == "audit":
        summary, details = audit(a), []
    elif a.mode == "detection":
        summary, details = detection(a)
    else:
        summary, details = attribution(a)
    summary["inputs"] = {"reference": str(a.reference.resolve()), "reference_sha256": sha256(a.reference),
                         "predictions": str(a.predictions.resolve()) if a.predictions else None,
                         "predictions_sha256": sha256(a.predictions) if a.predictions else None}
    (a.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_csv(a.output_dir / "details.csv", details)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
