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
    write_metric_artifacts,
)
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


def evaluate(args) -> dict[str, Any]:
    source_path = args.source.resolve()
    reference_path = args.reference.resolve()
    output_dir = args.output_dir.resolve()

    (source_text, spellchecker, protected, all_edits, complex_edits,
     spans, gold) = load_book_reference(source_path, reference_path)
    targets = build_candidate_targets(source_text, spans, spellchecker, protected)
    candidate_offsets = {int(item["offset"]) for item in targets}
    missing_gold = sorted(
        int(item["offset"]) for item in gold
        if int(item["offset"]) not in candidate_offsets
    )
    if missing_gold:
        raise ValueError(
            f"Candidate enumeration missed {len(missing_gold)} eligible gold offsets; "
            f"first offsets: {missing_gold[:10]}"
        )

    metadata = {
        "ranker": args.ranker,
        "model": args.model,
        "device": args.device if args.ranker == "distil" else None,
        "min_margin": args.min_margin if args.ranker == "distil" else None,
        "ollama_host": args.host if args.ranker == "qwen" else None,
        "source_sha256": _sha256(source_path),
        "reference_sha256": _sha256(reference_path),
        "candidate_policy": "Stage A dictionary candidates, without POS filtering",
        "runner_version": "stage-b-book-v1",
        "timeout": args.timeout if args.ranker == "qwen" else None,
    }
    checkpoint = args.checkpoint or (
        output_dir / f"stage_b_{args.ranker}_{_safe_name(args.model)}.checkpoint.json"
    )
    checkpoint = checkpoint.resolve()
    if args.resume:
        state = _load_checkpoint(checkpoint, metadata)
        completed = {int(x) for x in state.get("completed_offsets", [])}
        predictions = list(state.get("predictions", []))
    else:
        completed = set()
        predictions = []

    if args.ranker == "qwen":
        ranker = QwenOllamaRanker(args.model, args.host, args.timeout)
    else:
        ranker = DistilRobertaRanker(args.model, args.device, args.min_margin)

    pending = targets[max(0, args.start_index):]
    run_count = 0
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
            }
            choice = ranker(case)
            if choice != KEEP and choice != target["original"]:
                predictions.append({
                    "offset": offset,
                    "original": target["original"],
                    "replacement": choice,
                    "context": target["sentence"],
                    "candidates": target["candidates"],
                    "target_start": target["target_start"],
                })
            completed.add(offset)
            run_count += 1
            if run_count % args.checkpoint_every == 0:
                _save_checkpoint(checkpoint, {
                    "metadata": metadata,
                    "completed_offsets": sorted(completed),
                    "predictions": predictions,
                })
            if args.max_items is not None and run_count >= args.max_items:
                break
    finally:
        _save_checkpoint(checkpoint, {
            "metadata": metadata,
            "completed_offsets": sorted(completed),
            "predictions": predictions,
        })

    summary, details = make_book_summary(
        source_path, reference_path, source_text, all_edits, complex_edits, gold,
        targets, predictions, completed,
        {
            "ranker": args.ranker,
            "model": args.model,
            "device": args.device if args.ranker == "distil" else None,
            "min_margin": args.min_margin if args.ranker == "distil" else None,
            "ollama_host": args.host if args.ranker == "qwen" else None,
            "requested_start_index": args.start_index,
            "processed_this_invocation": run_count,
            "resumable": True,
            "checkpoint": str(checkpoint),
        },
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"stage_b_{args.ranker}_{_safe_name(args.model)}"
    report = {
        "summary": summary,
        **details,
        "predictions": predictions,
        "completed_offsets": sorted(completed),
    }
    (output_dir / f"{prefix}_metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_metric_artifacts(output_dir, prefix, summary, details, predictions)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--ranker", choices=("qwen", "distil"), required=True)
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
