#!/usr/bin/env python3
"""Compare two ModernBookNLP output ZIPs against AudioNovel's frozen reference CSV."""
from __future__ import annotations
import argparse, bisect, csv, hashlib, io, json, zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

MEMBERS = ("Book.tokens", "Book.quotes", "Book.entities", "Book.book")

def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

def tsv(data: bytes) -> list[dict[str, str]]:
    # Book.tokens contains literal double-quotes in token text.
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig")),
                               delimiter="\t", quoting=csv.QUOTE_NONE))

def reference(path: Path, chapter_col: str):
    with path.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    required = {"Text", "Start Location", "End Location", "Is Quote", "Speaker"}
    missing = required - (set(rows[0]) if rows else set())
    if missing:
        raise ValueError(f"Reference CSV missing columns: {sorted(missing)}")
    dialogue = []
    for row_no, row in enumerate(rows, 2):
        if str(row.get("Is Quote", "")).strip().lower() not in {"true", "1", "yes", "y"}:
            continue
        start, end = int(row["Start Location"]), int(row["End Location"])
        if end <= start:
            raise ValueError(f"Invalid reference span in row {row_no}: {start}:{end}")
        dialogue.append({**row, "_row": row_no, "_start": start, "_end": end,
                         "_identity": (row.get("identity_key") or row.get("Speaker") or "").strip(),
                         "_chapter": (row.get(chapter_col) or "").strip()})
    return rows, dialogue

def scores(tp: int, predicted: int, reference_count: int) -> dict[str, Any]:
    p = tp / predicted if predicted else 0.0
    r = tp / reference_count if reference_count else 0.0
    return {"intersection": tp, "predicted_total": predicted, "reference_total": reference_count,
            "precision": p, "recall": r, "f1": 2*p*r/(p+r) if p+r else 0.0}

def majority_alignment(pairs: list[tuple[str, str]]) -> dict[str, Any]:
    """Optimistic same-sample mapping of each predicted cluster to its majority reference identity."""
    groups = defaultdict(Counter)
    for pred_id, reference_id in pairs:
        if pred_id != "0":
            groups[pred_id][reference_id] += 1
    assigned = sum(sum(counts.values()) for counts in groups.values())
    correct = sum(max(counts.values()) for counts in groups.values())
    total = len(pairs)
    return {
        "correct_after_same_sample_majority_mapping": correct,
        "matched_quotes": total,
        "assigned_quotes": assigned,
        "coverage": assigned / total if total else 0.0,
        "accuracy_including_abstentions": correct / total if total else 0.0,
        "accuracy_on_assigned_quotes": correct / assigned if assigned else 0.0,
        "interpretation": "Optimistic diagnostic only: each predicted ID is mapped to its most common reference identity using this same evaluation sample. Not deployable and not independent test accuracy.",
    }


def cluster_metrics(pairs: list[tuple[str, str]]) -> dict[str, Any]:
    """B-cubed; char_id=0 is an abstention, not a single shared speaker."""
    def calc(items):
        if not items:
            return {"items": 0, "precision": 0.0, "recall": 0.0, "f1": 0.0,
                    "predicted_clusters": 0, "reference_clusters": 0}
        pc, rc, cell = Counter(), Counter(), Counter()
        for p, r in items:
            pc[p] += 1; rc[r] += 1; cell[p, r] += 1
        n = len(items)
        p = sum(cell[a, b] / pc[a] for a, b in items) / n
        r = sum(cell[a, b] / rc[b] for a, b in items) / n
        return {"items": n, "precision": p, "recall": r,
                "f1": 2*p*r/(p+r) if p+r else 0.0,
                "predicted_clusters": len(pc), "reference_clusters": len(rc)}
    assigned = [(p, r) for p, r in pairs if p != "0"]
    unknown_singletons = [(f"UNKNOWN_{i}" if p == "0" else p, r)
                          for i, (p, r) in enumerate(pairs)]
    return {"coverage": len(assigned)/len(pairs) if pairs else 0.0,
            "unknown_abstentions": len(pairs)-len(assigned),
            "including_unknown_as_singleton": calc(unknown_singletons),
            "assigned_only": calc(assigned),
            "note": "B-cubed on exact-span-matched quotes; unknown char_id=0 is a singleton per row, not a shared cluster."}

def load_run(path: Path):
    with zipfile.ZipFile(path) as z:
        names = set(z.namelist())
        missing = [x for x in MEMBERS if x not in names]
        if missing: raise ValueError(f"{path.name} missing {missing}")
        data = {x: z.read(x) for x in MEMBERS}
    tokens, quotes, entities = (tsv(data[x]) for x in MEMBERS[:3])
    book = json.loads(data["Book.book"].decode("utf-8"))
    by_id = {}
    for t in tokens:
        tid = int(t["token_ID_within_document"])
        if tid in by_id: raise ValueError(f"Duplicate token ID {tid} in {path.name}")
        by_id[tid] = t
    preds = []
    for ix, q in enumerate(quotes, 1):
        a, b = int(q["quote_start"]), int(q["quote_end"])
        if a not in by_id or b not in by_id: raise ValueError(f"Bad quote token IDs {a}:{b}")
        start, end = int(by_id[a]["byte_onset"]), int(by_id[b]["byte_offset"])
        if end <= start: raise ValueError(f"Invalid predicted span {start}:{end}")
        preds.append({"index": ix, "start": start, "end": end, "first": a, "last": b,
                      "char_id": str(q.get("char_id", "0")), "quote": q.get("quote", ""),
                      "mention_phrase": q.get("mention_phrase", "")})
    return {"path": str(path.resolve()), "hashes": {k: sha(v) for k, v in data.items()},
            "tokens": tokens, "quotes": quotes, "entities": entities, "book": book,
            "by_id": by_id, "preds": preds}

def analyze(run, dialogue):
    by_span = defaultdict(list)
    for r in dialogue: by_span[r["_start"], r["_end"]].append(r)
    ref_starts = [r["_start"] for r in dialogue]
    seen, exact_tp, pairs, details = set(), 0, [], []
    pred_tokens = set()
    for p in run["preds"]:
        pred_tokens.update(range(p["first"], p["last"] + 1))
        ref = (by_span.get((p["start"], p["end"])) or [None])[0]
        duplicate = bool(ref and (p["start"], p["end"]) in seen)
        if ref and not duplicate:
            exact_tp += 1; seen.add((p["start"], p["end"]))
            pairs.append((p["char_id"], ref["_identity"]))
        details.append({
            "prediction_index": p["index"], "start": p["start"], "end": p["end"],
            "first_token": p["first"], "last_token": p["last"], "char_id": p["char_id"],
            "quote": p["quote"], "mention_phrase": p["mention_phrase"],
            "reference_row": ref["_row"] if ref else "",
            "reference_audio_id": ref.get("audio_id", "") if ref else "",
            "reference_speaker": ref.get("Speaker", "") if ref else "",
            "reference_identity": ref.get("_identity", "") if ref else "",
            "chapter": ref.get("_chapter", "") if ref else "",
            "status": "duplicate_exact_span" if duplicate else ("exact" if ref else "unmatched")})
    ref_token_ids = set()
    for tid, tok in run["by_id"].items():
        a, b = int(tok["byte_onset"]), int(tok["byte_offset"])
        pos = bisect.bisect_right(ref_starts, a)-1
        if pos >= 0 and a >= dialogue[pos]["_start"] and b <= dialogue[pos]["_end"]:
            ref_token_ids.add(tid)
    quote_counts = Counter(p["char_id"] for p in run["preds"])
    entity_counts = Counter(str(e.get("COREF", "0")) for e in run["entities"])
    clusters = []
    for c in run["book"].get("characters", []):
        cid = str(c.get("id", ""))
        names = c.get("mentions", {}).get("proper", [])
        clusters.append({"char_id": cid, "entity_mention_count": c.get("count", ""),
                         "quote_assignments": quote_counts.get(cid, 0),
                         "proper_mentions": "; ".join(f"{m.get('n')} ({m.get('c')})" for m in names[:20]),
                         "gender_guess": (c.get("g") or {}).get("argmax", "")})
    clusters.sort(key=lambda x: int(x["quote_assignments"]), reverse=True)
    chapters = {}
    for chapter in sorted({r["_chapter"] for r in dialogue if r["_chapter"]}):
        refs = [r for r in dialogue if r["_chapter"] == chapter]
        lookup = {(r["_start"], r["_end"]): r for r in refs}
        lo, hi = min(r["_start"] for r in refs), max(r["_end"] for r in refs)
        cp = [p for p in run["preds"] if lo <= p["start"] < hi]
        exact = [(p, lookup[p["start"], p["end"]]) for p in cp if (p["start"], p["end"]) in lookup]
        pr = len(exact)/len(cp) if cp else 0.0
        re = len(exact)/len(refs) if refs else 0.0
        chapters[chapter] = {"chapter_title": refs[0].get("chapter_title", ""),
            "reference_dialogue_rows": len(refs), "predicted_quotes_starting_in_chapter": len(cp),
            "exact_span_matches": len(exact), "exact_span_precision": pr, "exact_span_recall": re,
            "exact_span_f1": 2*pr*re/(pr+re) if pr+re else 0.0,
            "speaker_cluster_quality": cluster_metrics([(p["char_id"], r["_identity"]) for p, r in exact]),
            "oracle_majority_alignment": majority_alignment([(p["char_id"], r["_identity"]) for p, r in exact])}
    return {"path": run["path"], "hashes": run["hashes"], "token_count": len(run["tokens"]),
        "quote_count": len(run["quotes"]), "entity_mention_count": len(run["entities"]),
        "book_character_count": len(run["book"].get("characters", [])),
        "entity_coref_ids_excluding_zero": len(set(entity_counts)-{"0"}),
        "entities_with_coref_zero": entity_counts.get("0", 0),
        "quote_char_id_zero": quote_counts.get("0", 0),
        "quote_distinct_char_ids_including_zero": len(quote_counts),
        "exact_quote_span_detection": scores(exact_tp, len(run["preds"]), len(dialogue)),
        "token_level_detection": scores(len(pred_tokens & ref_token_ids), len(pred_tokens), len(ref_token_ids)),
        "exact_span_matched_reference_rows": len(seen),
        "unmatched_reference_dialogue_rows": len(dialogue)-len(seen),
        "unmatched_prediction_quotes": len(run["preds"])-exact_tp,
        "exact_span_speaker_cluster_quality": cluster_metrics(pairs),
        "oracle_majority_alignment": majority_alignment(pairs),
        "chapters": chapters, "details": details, "clusters": clusters,
        "_quote_structure": [(q.get("quote_start"), q.get("quote_end"), q.get("mention_start"),
            q.get("mention_end"), q.get("mention_phrase"), q.get("quote")) for q in run["quotes"]],
        "_entity_structure": [(e.get("start_token"), e.get("end_token"), e.get("prop"),
            e.get("cat"), e.get("text")) for e in run["entities"]],
        "_quote_ids": [q.get("char_id") for q in run["quotes"]],
        "_entity_ids": [e.get("COREF") for e in run["entities"]]}

def write_csv(path: Path, rows: list[dict[str, Any]]):
    if not rows: path.write_text("", encoding="utf-8"); return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", required=True, type=Path)
    p.add_argument("--v2", required=True, type=Path)
    p.add_argument("--v3", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--chapter-col", default="chapter")
    a = p.parse_args()
    rows, dialogue = reference(a.reference, a.chapter_col)
    r2, r3 = load_run(a.v2), load_run(a.v3)
    v2, v3 = analyze(r2, dialogue), analyze(r3, dialogue)
    comp = {"token_outputs_identical": r2["hashes"]["Book.tokens"] == r3["hashes"]["Book.tokens"],
        "quote_structure_identical_excluding_char_id": v2["_quote_structure"] == v3["_quote_structure"],
        "quote_char_id_changed_rows": sum(x != y for x, y in zip(v2["_quote_ids"], v3["_quote_ids"])),
        "quote_char_id_total": min(len(v2["_quote_ids"]), len(v3["_quote_ids"])),
        "entity_mention_sequence_identical_excluding_coref_id": v2["_entity_structure"] == v3["_entity_structure"],
        "entity_coref_id_changed_rows": sum(x != y for x, y in zip(v2["_entity_ids"], v3["_entity_ids"])),
        "entity_coref_id_total": min(len(v2["_entity_ids"]), len(v3["_entity_ids"]))}
    def public(r):
        return {k: v for k, v in r.items() if not k.startswith("_") and k not in {"details", "clusters"}}
    summary = {"reference": {"sha256": sha(a.reference.read_bytes()), "rows": len(rows),
        "dialogue_rows": len(dialogue), "identity_count": len({r["_identity"] for r in dialogue}),
        "chapter_column": a.chapter_col, "status": "pseudo-gold; agreement target, not independently verified truth"},
        "run_comparison": comp, "runs": {"v2": public(v2), "v3": public(v3)},
        "settings_note": "The ZIPs do not preserve model_params, package commit, checkpoint hash or CLI invocation; exact historical setting changes cannot be recovered from output alone."}
    a.output_dir.mkdir(parents=True, exist_ok=True)
    (a.output_dir/"summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    for name, run in (("v2", v2), ("v3", v3)):
        write_csv(a.output_dir/f"quote_details_{name}.csv", run["details"])
        write_csv(a.output_dir/f"coref_clusters_{name}.csv", run["clusters"])
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
