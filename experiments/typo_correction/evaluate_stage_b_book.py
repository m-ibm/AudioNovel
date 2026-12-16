#!/usr/bin/env python3
"""Evaluate candidate-ranking Stage B against the corrected book CSV.

Every lowercase, dictionary-unknown 3+ character token with one-edit candidates
inside CSV-covered source intervals is evaluated. Unlike Stage A, this deliberately
does not apply contextual POS filtering, allowing the ranker to decide cases Stage A
left ambiguous or context-free.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from book_eval_common import (
    load_book_reference, build_candidate_targets, make_book_summary,
    write_metric_artifacts, get_dictionary_paths,
)
from pos_candidate_filter import filter_candidate_targets_by_pos
from benchmark import KEEP
from distilroberta_ranker import DistilRobertaRanker
from qwen_ollama_ranker import QwenOllamaRanker


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._") or "model"


def _save_checkpoint(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(state, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _load_checkpoint(path: Path, expected: dict[str, Any]) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"No checkpoint to resume: {path}")
    state = json.loads(path.read_text(encoding="utf-8"))
    if state.get("metadata") != expected:
        raise ValueError(
            "Checkpoint metadata differs from this run (source/reference/model/settings). "
            "Choose a different --checkpoint or start without --resume."
        )
    return state


def _try_rank(ranker, case: dict[str, Any]):
    """Run one token through the model; warn and return an error instead of aborting."""
    try:
        return ranker(case), None
    except Exception as exc:
        message = (
            f"ranker failed at offset {case.get('id', '<unknown>')}: "
            f"{type(exc).__name__}: {exc}"
        )
        print(f"WARNING: {message}; continuing with the next token.", file=sys.stderr)
        return None, message


def evaluate(args) -> dict[str, Any]:
    source_path = args.source.resolve()
    reference_path = args.reference.resolve()
    output_dir = args.output_dir.resolve()

    (source_text, spellchecker, protected, all_edits, complex_edits,
     spans, gold) = load_book_reference(source_path, reference_path)
    targets = build_candidate_targets(source_text, spans, spellchecker, protected)
    pos_filter_report = None
    if args.pos_filter:
        targets, pos_filter_report = filter_candidate_targets_by_pos(
            targets, spacy_model=args.spacy_model
        )
    candidate_offsets = {int(item["offset"]) for item in targets}
    missing_gold_offsets = {
        int(item["offset"]) for item in gold
        if int(item["offset"]) not in candidate_offsets
    }
    candidate_enumeration_exclusions = []
    for item in gold:
        offset = int(item["offset"])
        if offset not in missing_gold_offsets:
            continue
        left, right = __import__("book_text_preprocessing")._bounds(
            source_text, offset, offset + len(item["source"])
        )
        exclusion = {
            **item,
            "exclusion_reason": "not_present_in_candidate_enumerator",
            "context": source_text[left:right].strip(),
        }
        candidate_enumeration_exclusions.append(exclusion)
        print(
            f"WARNING: eligible reference correction {item['source']!r} -> "
            f"{item['target']!r} at offset {offset} was not generated as a "
            "candidate position; excluding it from this run's score and continuing.",
            file=sys.stderr,
        )
    scorable_gold = [
        item for item in gold if int(item["offset"]) not in missing_gold_offsets
    ]

    dictionary_paths = get_dictionary_paths(HERE.parents[1])
    metadata = {
        "ranker": args.ranker,
        "model": args.model,
        "device": args.device if args.ranker == "distil" else None,
        "min_margin": args.min_margin if args.ranker == "distil" else None,
        "ollama_host": args.host if args.ranker == "qwen" else None,
        "source_sha256": _sha256(source_path),
        "reference_sha256": _sha256(reference_path),
        "dictionary_sha256": {path.name: _sha256(path) for path in dictionary_paths},
        "candidate_policy": (
            "SCOWL en_US union en_GB-large; apostrophe and hyphen fragments excluded; "
            + ("WordNet lexical POS intersected with contextual POS" if args.pos_filter
               else "no POS filtering")
        ),
        "pos_filter": args.pos_filter,
        "spacy_model": args.spacy_model if args.pos_filter else None,
        "candidate_order": args.candidate_order if args.ranker == "qwen" else None,
        "keep_first": args.keep_first if args.ranker == "qwen" else None,
        "runner_version": (
            "stage-b-book-v5-parser-context-pos" if args.pos_filter
            else "stage-b-book-v4-baseline"
        ),
        "timeout": args.timeout if args.ranker == "qwen" else None,
    }
    checkpoint_prefix = "stage_b_pos_parser" if args.pos_filter else "stage_b"
    checkpoint = args.checkpoint or (
        output_dir / f"{checkpoint_prefix}_{args.ranker}_{_safe_name(args.model)}.checkpoint.json"
    )
    checkpoint = checkpoint.resolve()
    if args.resume:
        state = _load_checkpoint(checkpoint, metadata)
        completed = {int(x) for x in state.get("completed_offsets", [])}
        predictions = list(state.get("predictions", []))
        decisions = list(state.get("decisions", []))
        ranker_errors = {
            int(item["offset"]): item
            for item in state.get("ranker_errors", [])
        }
    else:
        completed = set()
        predictions = []
        decisions = []
        ranker_errors = {}

    if args.ranker == "qwen":
        ranker = QwenOllamaRanker(
            args.model, args.host, args.timeout,
            candidate_order=args.candidate_order, keep_first=args.keep_first,
        )
    else:
        ranker = DistilRobertaRanker(args.model, args.device, args.min_margin)

    gold_by_offset = {int(item["offset"]): item for item in gold}
    pending = targets[max(0, args.start_index):]
    run_count = 0
    attempt_count = 0
    ranker_call_count = 0
    failed_this_invocation = 0
    try:
        for target in pending:
            offset = int(target["offset"])
            if offset in completed:
                continue
            case = {
                "id": target["id"],
                "sentence": target["sentence"],
                "observed": target["original"],
                "target_start": target["target_start"],
                "candidates": target["candidates"],
                "source_occurrence_count": target.get("source_occurrence_count", 1),
                "other_occurrences": target.get("other_occurrences", []),
            }
            attempt_count += 1
            if target["candidates"]:
                ranker_call_count += 1
                choice, rank_error = _try_rank(ranker, case)
            else:
                # All lexical candidates were rejected by the POS filter. This
                # position is still scored and logged as an implicit KEEP.
                choice, rank_error = KEEP, None
            if rank_error is not None:
                failed_this_invocation += 1
                ranker_errors[offset] = {
                    "offset": offset,
                    "original": target["original"],
                    "context": target["sentence"],
                    "error": rank_error,
                }
                # Persist the error immediately, but do not mark the offset complete:
                # --resume will retry it. Continue to the next token in this run.
                _save_checkpoint(checkpoint, {
                    "metadata": metadata,
                    "completed_offsets": sorted(completed),
                    "predictions": predictions,
                    "decisions": decisions,
                    "ranker_errors": list(ranker_errors.values()),
                })
                if args.max_items is not None and attempt_count >= args.max_items:
                    break
                continue
            ranker_errors.pop(offset, None)
            prompt_candidates = sorted(
                set(target["candidates"]),
                reverse=(args.ranker == "qwen" and args.candidate_order == "reverse"),
            )
            if args.ranker == "qwen" and args.keep_first:
                allowed_choices = [KEEP] + prompt_candidates
            else:
                allowed_choices = prompt_candidates + [KEEP]
            expected = gold_by_offset.get(offset, {})
            expected_target = expected.get("target", "")
            target_position = (
                prompt_candidates.index(expected_target) + 1
                if expected_target in prompt_candidates else None
            )
            decisions.append({
                "offset": offset,
                "original": target["original"],
                "expected": expected_target,
                "choice": choice,
                "is_correction": choice != KEEP and choice != target["original"],
                "correct_target_candidate_position": target_position,
                "selected_allowed_choice_position": allowed_choices.index(choice) + 1
                    if choice in allowed_choices else None,
                "keep_position": allowed_choices.index(KEEP) + 1,
                "candidate_count": len(prompt_candidates),
                "candidates_in_prompt_order": prompt_candidates,
                "candidates_before_pos_filter": target.get("candidates_before_pos_filter", target["candidates"]),
                "expected_pos": target.get("expected_pos", []),
                "context_pos_evidence": target.get("context_pos_evidence", []),
                "candidate_pos_options": target.get("candidate_pos_options", {}),
                "pos_filtered_candidates": target.get("pos_filtered_candidates", []),
                "context": target["sentence"],
                "source_occurrence_count": target.get("source_occurrence_count", 1),
                "other_occurrences": target.get("other_occurrences", []),
            })
            if choice != KEEP and choice != target["original"]:
                predictions.append({
                    "offset": offset,
                    "original": target["original"],
                    "replacement": choice,
                    "context": target["sentence"],
                    "candidates": prompt_candidates,
                    "target_start": target["target_start"],
                })
            completed.add(offset)
            run_count += 1
            if attempt_count % args.checkpoint_every == 0:
                _save_checkpoint(checkpoint, {
                    "metadata": metadata,
                    "completed_offsets": sorted(completed),
                    "predictions": predictions,
                    "decisions": decisions,
                    "ranker_errors": list(ranker_errors.values()),
                })
            if args.max_items is not None and attempt_count >= args.max_items:
                break
    finally:
        _save_checkpoint(checkpoint, {
            "metadata": metadata,
            "completed_offsets": sorted(completed),
            "predictions": predictions,
            "decisions": decisions,
            "ranker_errors": list(ranker_errors.values()),
        })

    summary, details = make_book_summary(
        source_path, reference_path, source_text, all_edits, complex_edits, scorable_gold,
        targets, predictions, completed,
        {
            "ranker": args.ranker,
            "model": args.model,
            "device": args.device if args.ranker == "distil" else None,
            "min_margin": args.min_margin if args.ranker == "distil" else None,
            "ollama_host": args.host if args.ranker == "qwen" else None,
            "requested_start_index": args.start_index,
            "processed_this_invocation": run_count,
            "evaluation_positions_attempted_this_invocation": attempt_count,
            "ranker_requests_this_invocation": ranker_call_count,
            "ranker_errors_this_invocation": failed_this_invocation,
            "resumable": True,
            "checkpoint": str(checkpoint),
        },
        enumeration_exclusions=candidate_enumeration_exclusions,
    )
    summary["candidate_enumeration_exclusions"] = len(candidate_enumeration_exclusions)
    summary["pos_filter"] = pos_filter_report
    if args.pos_filter:
        summary["notes"][0] = (
            "The POS-filtered variant intersects WordNet lexical POS with a permissive set inferred from the original token's own POS/tag/morphology, dependency role and syntactic dependents; conflicting evidence is retained rather than resolved by a narrow preceding-word rule."
        )
        no_candidate_offsets = {
            int(item["offset"]) for item in targets if not item["candidates"]
        }
        gold_skipped_by_pos = sum(
            1 for item in gold if int(item["offset"]) in no_candidate_offsets
        )
        summary["eligible_gold_skipped_by_pos_filter"] = gold_skipped_by_pos
        summary["eligible_gold_passed_to_ranker"] = (
            summary["eligible_gold_passed_to_ranker"] - gold_skipped_by_pos
        )
        summary["candidate_positions_with_no_candidates_after_pos_filter"] = len(
            no_candidate_offsets
        )
        summary["notes"].append(
            "When lexical POS filtering removes every candidate at a position, the evaluator records an implicit KEEP without making a ranker request; gold positions at those offsets are counted separately from ranker-submitted gold."
        )
    summary["ranker_error_offsets"] = len(ranker_errors)
    summary["ranker_errors"] = list(ranker_errors.values())
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{'stage_b_pos_parser' if args.pos_filter else 'stage_b'}_{args.ranker}_{_safe_name(args.model)}"
    report = {
        "summary": summary,
        **details,
        "predictions": predictions,
        "decisions": decisions,
        "completed_offsets": sorted(completed),
        "candidate_enumeration_exclusions": candidate_enumeration_exclusions,
        "pos_filter_report": pos_filter_report,
        "ranker_errors": list(ranker_errors.values()),
    }
    (output_dir / f"{prefix}_metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_metric_artifacts(output_dir, prefix, summary, details, predictions, decisions)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--ranker", choices=("qwen", "distil"), required=True)
    parser.add_argument("--pos-filter", action="store_true",
                        help="Run the separate WordNet lexical-POS-filtered Stage B comparison.")
    parser.add_argument("--spacy-model", default="en_core_web_sm",
                        help="spaCy model used to infer POS context for --pos-filter.")
    parser.add_argument("--model", default=None)
    parser.add_argument("--host", default="http://127.0.0.1:11434")
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--min-margin", type=float, default=0.35)
    parser.add_argument("--output-dir", type=Path,
                        default=Path("experiments/typo_correction/results/book_reference"))
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--resume", action="store_true",
                        help="Continue from a compatible checkpoint.")
    parser.add_argument("--checkpoint-every", type=int, default=25)
    parser.add_argument("--start-index", type=int, default=0,
                        help="Skip this many candidate-bearing source tokens.")
    parser.add_argument("--max-items", type=int, default=None,
                        help="Maximum new tokens to evaluate in this invocation.")
    parser.add_argument("--candidate-order", choices=("alphabetical", "reverse"),
                        default="alphabetical",
                        help="Order of candidate options shown to Qwen; supports order-sensitivity experiments.")
    parser.add_argument("--keep-first", action="store_true",
                        help="Put KEEP first (default is last) for order-sensitivity experiments.")
    args = parser.parse_args()
    if args.checkpoint_every < 1:
        parser.error("--checkpoint-every must be >= 1")
    if args.start_index < 0 or (args.max_items is not None and args.max_items < 1):
        parser.error("--start-index must be >= 0 and --max-items must be >= 1")
    if args.model is None:
        args.model = "qwen3:8b" if args.ranker == "qwen" else "distilroberta-base"
    try:
        summary = evaluate(args)
    except KeyboardInterrupt:
        print("\nInterrupted. The most recent checkpoint is resumable with --resume.", file=sys.stderr)
        return 130
    except Exception as exc:
        parser.exit(2, f"Evaluation failed: {exc}\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
