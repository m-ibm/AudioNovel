#!/usr/bin/env python3
"""Join opt-in ModernBookNLP top-k attribution candidates to final character IDs."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t", quoting=csv.QUOTE_NONE))

def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at line {line_number}: {exc}") from exc
    return rows

def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

def analyze(audit_rows: list[dict[str, Any]],
            entities: list[dict[str, str]],
            quotes: list[dict[str, str]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    candidates_out: list[dict[str, Any]] = []
    contexts_by_quote: dict[int, list[dict[str, Any]]] = defaultdict(list)
    candidate_rank_histogram = Counter()
    final_selected_seen = 0
    final_quote_speaker_seen = 0
    invalid_entity_indices = 0

    for context_record in audit_rows:
        try:
            quote_index = int(context_record["quote_index"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Audit record has invalid quote_index: {context_record}") from exc
        if quote_index < 0 or quote_index >= len(quotes):
            raise ValueError(
                f"Audit quote_index {quote_index} is outside .quotes rows (0..{len(quotes)-1})"
            )
        quote_row = quotes[quote_index]
        quote_char_id = str(quote_row.get("char_id", "0"))
        context_id = context_record.get("context_graph_index", "")
        contexts_by_quote[quote_index].append(context_record)

        for candidate in context_record.get("candidates", []):
            entity_index = candidate.get("entity_index")
            entity_row = None
            if isinstance(entity_index, int) and 0 <= entity_index < len(entities):
                entity_row = entities[entity_index]
            else:
                invalid_entity_indices += 1

            candidate_char_id = (
                str(entity_row.get("COREF", "0")) if entity_row is not None else ""
            )
            is_final_mention = (
                entity_index is not None
                and entity_index == context_record.get("final_selected_entity_index")
            )
            is_final_quote_speaker = (
                bool(candidate_char_id)
                and candidate_char_id == quote_char_id
            )
            if is_final_mention:
                final_selected_seen += 1
            if is_final_quote_speaker:
                final_quote_speaker_seen += 1
            rank = int(candidate.get("rank", 0))
            candidate_rank_histogram[rank] += 1

            candidates_out.append({
                "quote_index": quote_index,
                "quote_start_token": context_record.get("quote_start_token", ""),
                "quote_end_token": context_record.get("quote_end_token", ""),
                "quote_text": context_record.get("quote_text", ""),
                "context_graph_index": context_id,
                "batch_index": context_record.get("batch_index", ""),
                "graph_in_batch_index": context_record.get("graph_in_batch_index", ""),
                "selected_context_by_existing_rule": context_record.get(
                    "selected_context_by_existing_rule", False
                ),
                "top1_probability": context_record.get("top1_probability", ""),
                "candidate_count": context_record.get("candidate_count", ""),
                "scored_entity_indices_json": json.dumps(
                    context_record.get("scored_entity_indices", []), ensure_ascii=False
                ),
                "candidate_rank": rank,
                "candidate_probability": candidate.get("probability", ""),
                "candidate_logit": candidate.get("logit", ""),
                "entity_index": entity_index if entity_index is not None else "",
                "entity_start_token": (
                    entity_row.get("start_token", "") if entity_row is not None
                    else candidate.get("entity_start_token", "")
                ),
                "entity_end_token": (
                    entity_row.get("end_token", "") if entity_row is not None
                    else candidate.get("entity_end_token", "")
                ),
                "entity_prop": entity_row.get("prop", "") if entity_row is not None else "",
                "entity_cat": entity_row.get("cat", "") if entity_row is not None
                    else candidate.get("entity_category", ""),
                "entity_text": entity_row.get("text", "") if entity_row is not None
                    else candidate.get("entity_text", ""),
                "candidate_coref_id": candidate_char_id,
                "final_selected_entity_index": context_record.get(
                    "final_selected_entity_index", ""
                ),
                "candidate_is_final_selected_mention": is_final_mention,
                "quote_output_char_id": quote_char_id,
                "candidate_coref_matches_quote_output": is_final_quote_speaker,
                "output_quote_mention_phrase": quote_row.get("mention_phrase", ""),
                "output_quote_mention_start": quote_row.get("mention_start", ""),
                "output_quote_mention_end": quote_row.get("mention_end", ""),
                "output_quote_text": quote_row.get("quote", ""),
            })

    unique_quotes = set(contexts_by_quote)
    selected_contexts = sum(
        1 for records in contexts_by_quote.values()
        if any(record.get("selected_context_by_existing_rule") for record in records)
    )
    summary = {
        "audit_context_records": len(audit_rows),
        "unique_quotes_in_audit": len(unique_quotes),
        "quotes_with_multiple_context_windows": sum(
            1 for records in contexts_by_quote.values() if len(records) > 1
        ),
        "quotes_with_existing_rule_selected_context": selected_contexts,
        "quotes_in_output": len(quotes),
        "entities_in_output": len(entities),
        "top_k": max(
            (len(record.get("candidates", [])) for record in audit_rows),
            default=0,
        ),
        "candidate_rows": len(candidates_out),
        "invalid_candidate_entity_indices": invalid_entity_indices,
        "candidate_rank_histogram": dict(sorted(candidate_rank_histogram.items())),
        "note": (
            "Candidate entity_index refers to the original in-memory entities list; the final "
            ".entities file preserves that row order. candidate_coref_matches_quote_output checks "
            "the final post-coreference entity ID against the .quotes char_id. This is a diagnostic "
            "join, not ground-truth speaker accuracy."
        ),
    }
    return candidates_out, summary

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True,
                        help="JSONL emitted by MODERNBOOKNLP_QA_AUDIT")
    parser.add_argument("--entities", type=Path, required=True,
                        help="Final Book.entities from the same run")
    parser.add_argument("--quotes", type=Path, required=True,
                        help="Final Book.quotes from the same run")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    audit_rows = read_jsonl(args.audit)
    entities = read_tsv(args.entities)
    quotes = read_tsv(args.quotes)
    candidate_rows, summary = analyze(audit_rows, entities, quotes)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "candidate_rankings.csv", candidate_rows)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
