#!/usr/bin/env python3
"""Compare two ModernBookNLP output ZIPs against AudioNovel's frozen reference CSV."""
from __future__ import annotations
import argparse, bisect, csv, hashlib, io, json, zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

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


def merge_intervals(intervals: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    """Return the sorted union of non-empty half-open intervals."""
    ordered = sorted((int(a), int(b)) for a, b in intervals if int(b) > int(a))
    if not ordered:
        return []
    merged = [list(ordered[0])]
    for start, end in ordered[1:]:
        if start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(a, b) for a, b in merged]


def interval_length(intervals: Iterable[tuple[int, int]]) -> int:
    return sum(end - start for start, end in merge_intervals(intervals))


def interval_intersection_length(first: Iterable[tuple[int, int]],
                                 second: Iterable[tuple[int, int]]) -> int:
    """Count byte positions covered by both interval unions."""
    a, b = merge_intervals(first), merge_intervals(second)
    i = j = total = 0
    while i < len(a) and j < len(b):
        start, end = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if end > start:
            total += end - start
        if a[i][1] <= b[j][1]:
            i += 1
        else:
            j += 1
    return total


def dialogue_overlap_metrics(preds: list[dict[str, Any]],
                             refs: list[dict[str, Any]],
                             alignment_summary: dict[str, Any]) -> dict[str, Any]:
    """Segmentation-insensitive dialogue coverage measured on unique source bytes."""
    pred_union = merge_intervals((p["start"], p["end"]) for p in preds)
    ref_union = merge_intervals((r["_start"], r["_end"]) for r in refs)
    pred_bytes = sum(end - start for start, end in pred_union)
    ref_bytes = sum(end - start for start, end in ref_union)
    intersection = interval_intersection_length(pred_union, ref_union)
    precision = intersection / pred_bytes if pred_bytes else 0.0
    recall = intersection / ref_bytes if ref_bytes else 0.0
    return {
        "unit": "unique UTF-8 source bytes (interval unions; duplicate/overlapping spans counted once)",
        "predicted_quote_union_bytes": pred_bytes,
        "reference_dialogue_union_bytes": ref_bytes,
        "overlapping_dialogue_bytes": intersection,
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "predictions_with_any_dialogue_overlap": alignment_summary["predictions_with_any_dialogue_overlap"],
        "prediction_count": len(preds),
        "prediction_hit_rate": (
            alignment_summary["predictions_with_any_dialogue_overlap"] / len(preds) if preds else 0.0
        ),
        "reference_dialogue_spans_hit": alignment_summary["reference_dialogue_spans_hit"],
        "reference_dialogue_span_count": len(refs),
        "reference_span_hit_rate": (
            alignment_summary["reference_dialogue_spans_hit"] / len(refs) if refs else 0.0
        ),
    }


def align_overlaps(preds: list[dict[str, Any]], refs: list[dict[str, Any]],
                   min_dominant_identity_overlap: float = 0.80):
    """Align each predicted quote to the reference identity covering most of its span.

    Speaker scoring retains a quote only when one reference identity covers at
    least the configured fraction of the entire predicted span. Ties and low-
    coverage spans are excluded. Multiple overlapping reference rows for the
    same identity are unioned before measuring their coverage.
    """
    if not 0.0 <= min_dominant_identity_overlap <= 1.0:
        raise ValueError("min_dominant_identity_overlap must be between 0 and 1")

    details, hit_ref_rows, statuses = [], set(), Counter()
    for pred_index, pred in enumerate(preds):
        p_start, p_end = int(pred["start"]), int(pred["end"])
        p_len = p_end - p_start
        by_identity = defaultdict(list)
        all_intersections, overlapping_rows = [], []

        for ref_index, ref in enumerate(refs):
            start, end = max(p_start, int(ref["_start"])), min(p_end, int(ref["_end"]))
            if end <= start:
                continue
            all_intersections.append((start, end))
            identity = str(ref.get("_identity", "")).strip()
            if identity:
                by_identity[identity].append((start, end))
            overlapping_rows.append(ref)
            hit_ref_rows.add(ref.get("_row", ref_index))

        dialogue_bytes = interval_length(all_intersections)
        identity_bytes = {
            identity: interval_length(spans) for identity, spans in by_identity.items()
        }
        ranked = sorted(identity_bytes.items(), key=lambda item: (-item[1], item[0]))
        winner, winner_bytes = ranked[0] if ranked else ("", 0)
        runner_up_bytes = ranked[1][1] if len(ranked) > 1 else 0
        tie = bool(winner_bytes and runner_up_bytes == winner_bytes)
        dialogue_ratio = dialogue_bytes / p_len if p_len else 0.0
        winner_ratio = winner_bytes / p_len if p_len else 0.0
        identity_total = sum(identity_bytes.values())
        identity_share = winner_bytes / identity_total if identity_total else 0.0

        if not dialogue_bytes:
            status = "no_dialogue_overlap"
        elif not winner:
            status = "reference_identity_missing"
        elif tie:
            status = "ambiguous_identity_tie"
        elif winner_ratio + 1e-12 < min_dominant_identity_overlap:
            status = "below_dominant_identity_threshold"
        else:
            status = "aligned"

        details.append({
            "prediction_index": pred.get("index", pred_index + 1),
            "prediction_dialogue_overlap_bytes": dialogue_bytes,
            "prediction_dialogue_overlap_ratio": dialogue_ratio,
            "dominant_reference_identity": winner,
            "dominant_identity_overlap_bytes": winner_bytes,
            "dominant_identity_overlap_ratio": winner_ratio,
            "dominant_identity_share_of_identity_overlap": identity_share,
            "overlap_reference_rows": ";".join(str(ref.get("_row", "")) for ref in overlapping_rows),
            "overlap_reference_identities": ";".join(sorted(identity_bytes)),
            "overlap_alignment_status": status,
            "_aligned_identity": winner if status == "aligned" else "",
            "_alignment_weight": float(winner_bytes) if status == "aligned" else 0.0,
        })
        statuses[status] += 1

    any_overlap = sum(n for status, n in statuses.items() if status != "no_dialogue_overlap")
    summary = {
        "minimum_dominant_identity_overlap_of_predicted_span": min_dominant_identity_overlap,
        "predictions": len(preds),
        "predictions_with_any_dialogue_overlap": any_overlap,
        "predictions_aligned": statuses.get("aligned", 0),
        "predictions_without_dialogue_overlap": statuses.get("no_dialogue_overlap", 0),
        "predictions_below_threshold": statuses.get("below_dominant_identity_threshold", 0),
        "predictions_with_ambiguous_identity_tie": statuses.get("ambiguous_identity_tie", 0),
        "predictions_with_missing_reference_identity": statuses.get("reference_identity_missing", 0),
        "alignment_coverage_all_predictions": statuses.get("aligned", 0) / len(preds) if preds else 0.0,
        "alignment_coverage_overlapping_predictions": (
            statuses.get("aligned", 0) / any_overlap if any_overlap else 0.0
        ),
        "reference_dialogue_spans_hit": len(hit_ref_rows),
        "reference_dialogue_span_count": len(refs),
        "status_counts": dict(statuses),
    }
    return details, summary


def weighted_b_cubed(pairs: list[tuple[str, str]], weights: list[float]) -> dict[str, Any]:
    """Weighted B-cubed, with each char_id=0 quote a singleton abstention."""
    if len(pairs) != len(weights):
        raise ValueError("weights must have the same length as pairs")
    if any(weight < 0 for weight in weights):
        raise ValueError("weights must be non-negative")

    def calc(items):
        if not items:
            return {"items": 0, "total_weight": 0.0, "precision": 0.0, "recall": 0.0,
                    "f1": 0.0, "predicted_clusters": 0, "reference_clusters": 0}
        pc, rc, cells = Counter(), Counter(), Counter()
        for (pred_id, ref_id), weight in items:
            pc[pred_id] += weight
            rc[ref_id] += weight
            cells[pred_id, ref_id] += weight
        total = sum(weight for _, weight in items)
        if total <= 0:
            return {"items": len(items), "total_weight": 0.0, "precision": 0.0, "recall": 0.0,
                    "f1": 0.0, "predicted_clusters": len(pc), "reference_clusters": len(rc)}
        precision = sum(weight * cells[p, r] / pc[p] for (p, r), weight in items) / total
        recall = sum(weight * cells[p, r] / rc[r] for (p, r), weight in items) / total
        return {
            "items": len(items), "total_weight": total, "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            "predicted_clusters": len(pc), "reference_clusters": len(rc),
        }

    unknown = [((f"UNKNOWN_{i}" if pred_id == "0" else pred_id, ref_id), weight)
               for i, ((pred_id, ref_id), weight) in enumerate(zip(pairs, weights))]
    assigned = [((pred_id, ref_id), weight)
                for (pred_id, ref_id), weight in zip(pairs, weights) if pred_id != "0"]
    total_weight = sum(weights)
    assigned_weight = sum(weight for (pred_id, _), weight in zip(pairs, weights) if pred_id != "0")
    return {
        "coverage": sum(1 for pred_id, _ in pairs if pred_id != "0") / len(pairs) if pairs else 0.0,
        "weighted_coverage": assigned_weight / total_weight if total_weight else 0.0,
        "unknown_abstentions": sum(1 for pred_id, _ in pairs if pred_id == "0"),
        "including_unknown_as_singleton": calc(unknown),
        "assigned_only": calc(assigned),
        "note": "Weighted B-cubed on aligned quotes; char_id=0 is a singleton per row.",
    }


def overlap_aligned_speaker_metrics(preds: list[dict[str, Any]], alignment_details,
                                    alignment_summary):
    aligned = [
        (pred, detail) for pred, detail in zip(preds, alignment_details)
        if detail["overlap_alignment_status"] == "aligned"
    ]
    pairs = [(str(pred.get("char_id", "0")), detail["_aligned_identity"])
             for pred, detail in aligned]
    weights = [detail["_alignment_weight"] for _, detail in aligned]
    return {
        **alignment_summary,
        "speaker_cluster_quality_unweighted": cluster_metrics(pairs),
        "speaker_cluster_quality_weighted_by_aligned_dialogue_bytes": weighted_b_cubed(pairs, weights),
        "optimistic_majority_alignment": majority_alignment(pairs),
        "interpretation": (
            "Reference-assisted diagnostic: only predictions for which one reference identity covers "
            "at least the configured fraction of the entire predicted span are retained. Reports both "
            "per-prediction B-cubed and B-cubed weighted by aligned dialogue bytes. Not a deployable "
            "speaker mapping or independent test accuracy."
        ),
    }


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


def analyze(run, dialogue, min_dominant_identity_overlap: float = 0.80):
    by_span = defaultdict(list)
    for ref in dialogue:
        by_span[ref["_start"], ref["_end"]].append(ref)
    ref_starts = [ref["_start"] for ref in dialogue]
    overlap_details, overlap_summary = align_overlaps(
        run["preds"], dialogue, min_dominant_identity_overlap
    )

    seen, exact_tp, exact_pairs, details = set(), 0, [], []
    pred_tokens = set()
    for pred, overlap_detail in zip(run["preds"], overlap_details):
        pred_tokens.update(range(pred["first"], pred["last"] + 1))
        ref = (by_span.get((pred["start"], pred["end"])) or [None])[0]
        duplicate = bool(ref and (pred["start"], pred["end"]) in seen)
        if ref and not duplicate:
            exact_tp += 1
            seen.add((pred["start"], pred["end"]))
            exact_pairs.append((pred["char_id"], ref["_identity"]))
        details.append({
            "prediction_index": pred["index"], "start": pred["start"], "end": pred["end"],
            "first_token": pred["first"], "last_token": pred["last"], "char_id": pred["char_id"],
            "quote": pred["quote"], "mention_phrase": pred["mention_phrase"],
            "reference_row": ref["_row"] if ref else "",
            "reference_audio_id": ref.get("audio_id", "") if ref else "",
            "reference_speaker": ref.get("Speaker", "") if ref else "",
            "reference_identity": ref.get("_identity", "") if ref else "",
            "chapter": ref.get("_chapter", "") if ref else "",
            "status": "duplicate_exact_span" if duplicate else ("exact" if ref else "unmatched"),
            **{key: value for key, value in overlap_detail.items() if not key.startswith("_")},
        })

    ref_token_ids = set()
    for token_id, token in run["by_id"].items():
        start, end = int(token["byte_onset"]), int(token["byte_offset"])
        pos = bisect.bisect_right(ref_starts, start) - 1
        if pos >= 0 and start >= dialogue[pos]["_start"] and end <= dialogue[pos]["_end"]:
            ref_token_ids.add(token_id)

    quote_counts = Counter(pred["char_id"] for pred in run["preds"])
    entity_counts = Counter(str(entity.get("COREF", "0")) for entity in run["entities"])
    clusters = []
    for character in run["book"].get("characters", []):
        char_id = str(character.get("id", ""))
        names = (character.get("mentions") or {}).get("proper", [])
        clusters.append({
            "char_id": char_id,
            "entity_mention_count": character.get("count", ""),
            "quote_assignments": quote_counts.get(char_id, 0),
            "proper_mentions": "; ".join(
                f"{mention.get('n')} ({mention.get('c')})" for mention in names[:20]
            ),
            "gender_guess": (character.get("g") or {}).get("argmax", ""),
        })
    clusters.sort(key=lambda item: int(item["quote_assignments"]), reverse=True)

    chapters = {}
    for chapter in sorted({ref["_chapter"] for ref in dialogue if ref["_chapter"]}):
        chapter_refs = [ref for ref in dialogue if ref["_chapter"] == chapter]
        lookup = {(ref["_start"], ref["_end"]): ref for ref in chapter_refs}
        lo = min(ref["_start"] for ref in chapter_refs)
        hi = max(ref["_end"] for ref in chapter_refs)
        chapter_preds = [pred for pred in run["preds"] if lo <= pred["start"] < hi]
        exact = [
            (pred, lookup[pred["start"], pred["end"]])
            for pred in chapter_preds
            if (pred["start"], pred["end"]) in lookup
        ]
        exact_precision = len(exact) / len(chapter_preds) if chapter_preds else 0.0
        exact_recall = len(exact) / len(chapter_refs) if chapter_refs else 0.0
        chapter_overlap_details, chapter_overlap_summary = align_overlaps(
            chapter_preds, chapter_refs, min_dominant_identity_overlap
        )
        chapters[chapter] = {
            "chapter_title": chapter_refs[0].get("chapter_title", ""),
            "reference_dialogue_rows": len(chapter_refs),
            "predicted_quotes_starting_in_chapter": len(chapter_preds),
            "exact_span_matches": len(exact),
            "exact_span_precision": exact_precision,
            "exact_span_recall": exact_recall,
            "exact_span_f1": (
                2 * exact_precision * exact_recall / (exact_precision + exact_recall)
                if exact_precision + exact_recall else 0.0
            ),
            "overlap_dialogue_detection": dialogue_overlap_metrics(
                chapter_preds, chapter_refs, chapter_overlap_summary
            ),
            "overlap_aligned_speaker_clustering": overlap_aligned_speaker_metrics(
                chapter_preds, chapter_overlap_details, chapter_overlap_summary
            ),
            "exact_span_speaker_cluster_quality": cluster_metrics([
                (pred["char_id"], ref["_identity"]) for pred, ref in exact
            ]),
            "exact_span_oracle_majority_alignment": majority_alignment([
                (pred["char_id"], ref["_identity"]) for pred, ref in exact
            ]),
        }

    return {
        "path": run["path"], "hashes": run["hashes"],
        "token_count": len(run["tokens"]), "quote_count": len(run["quotes"]),
        "entity_mention_count": len(run["entities"]),
        "book_character_count": len(run["book"].get("characters", [])),
        "entity_coref_ids_excluding_zero": len(set(entity_counts) - {"0"}),
        "entities_with_coref_zero": entity_counts.get("0", 0),
        "quote_char_id_zero": quote_counts.get("0", 0),
        "quote_distinct_char_ids_including_zero": len(quote_counts),
        "exact_quote_span_detection": scores(exact_tp, len(run["preds"]), len(dialogue)),
        "overlap_dialogue_detection": dialogue_overlap_metrics(
            run["preds"], dialogue, overlap_summary
        ),
        "token_level_detection": scores(
            len(pred_tokens & ref_token_ids), len(pred_tokens), len(ref_token_ids)
        ),
        "exact_span_matched_reference_rows": len(seen),
        "unmatched_reference_dialogue_rows": len(dialogue) - len(seen),
        "unmatched_prediction_quotes": len(run["preds"]) - exact_tp,
        "exact_span_speaker_cluster_quality": cluster_metrics(exact_pairs),
        "exact_span_oracle_majority_alignment": majority_alignment(exact_pairs),
        "overlap_aligned_speaker_clustering": overlap_aligned_speaker_metrics(
            run["preds"], overlap_details, overlap_summary
        ),
        "chapters": chapters,
        "details": details,
        "clusters": clusters,
        "_quote_structure": [
            (quote.get("quote_start"), quote.get("quote_end"), quote.get("mention_start"),
             quote.get("mention_end"), quote.get("mention_phrase"), quote.get("quote"))
            for quote in run["quotes"]
        ],
        "_entity_structure": [
            (entity.get("start_token"), entity.get("end_token"), entity.get("prop"),
             entity.get("cat"), entity.get("text"))
            for entity in run["entities"]
        ],
        "_quote_ids": [quote.get("char_id") for quote in run["quotes"]],
        "_entity_ids": [entity.get("COREF") for entity in run["entities"]],
    }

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
    p.add_argument("--min-dominant-identity-overlap", type=float, default=0.80,
                   help="Minimum fraction of a predicted quote span covered by one reference identity")
    a = p.parse_args()
    if not 0.0 <= a.min_dominant_identity_overlap <= 1.0:
        p.error("--min-dominant-identity-overlap must be between 0 and 1")
    rows, dialogue = reference(a.reference, a.chapter_col)
    r2, r3 = load_run(a.v2), load_run(a.v3)
    v2 = analyze(r2, dialogue, a.min_dominant_identity_overlap)
    v3 = analyze(r3, dialogue, a.min_dominant_identity_overlap)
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
        "evaluation_parameters": {
            "overlap_speaker_alignment_min_dominant_identity_overlap": a.min_dominant_identity_overlap,
            "overlap_dialogue_detection": "unique-source-byte interval union precision/recall/F1",
            "speaker_alignment": "dominant overlapping reference identity; ties and low-coverage spans excluded",
        },
        "run_comparison": comp, "runs": {"v2": public(v2), "v3": public(v3)},
        "settings_note": "The user confirmed that the V2/V3 experiment compared pronominalCorefOnly=True versus False. The ZIPs themselves do not preserve the per-run parameter values, package commit, checkpoint hash or CLI invocation; new runs should retain a provenance manifest."}
    a.output_dir.mkdir(parents=True, exist_ok=True)
    (a.output_dir/"summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    for name, run in (("v2", v2), ("v3", v3)):
        write_csv(a.output_dir/f"quote_details_{name}.csv", run["details"])
        write_csv(a.output_dir/f"coref_clusters_{name}.csv", run["clusters"])
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
