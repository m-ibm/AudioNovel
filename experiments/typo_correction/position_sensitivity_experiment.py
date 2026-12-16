#!/usr/bin/env python3
"""Measure Qwen's sensitivity to the position of the correct candidate and KEEP.

For each of the 14 Stage B v2 false-positive positions that have a reference
replacement, this makes nine otherwise identical requests. The correct
replacement is placed first, middle or last among correction candidates, while
KEEP is independently placed first, middle or last among all allowed choices.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from benchmark import KEEP
from qwen_ollama_ranker import QwenOllamaRanker


POSITIONS = ("first", "middle", "last")


def _position_index(position: str, count: int) -> int:
    if count < 1:
        raise ValueError("count must be positive")
    if position not in POSITIONS:
        raise ValueError(f"Unknown position: {position}")
    if position == "first":
        return 0
    if position == "last":
        return count - 1
    return (count - 1) // 2


def build_positioned_choices(candidates: list[str], correct: str,
                             correct_position: str, keep_position: str):
    """Return candidate order and allowed choices with independent target/KEEP ranks."""
    words = sorted(set(candidates) - {KEEP})
    if correct not in words:
        raise ValueError(f"Correct replacement {correct!r} is not in candidates")
    words.remove(correct)
    target_index = _position_index(correct_position, len(words) + 1)
    words.insert(target_index, correct)
    keep_index = _position_index(keep_position, len(words) + 1)
    allowed = words[:keep_index] + [KEEP] + words[keep_index:]
    return words, allowed


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")
    temp.replace(path)


def _write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("\n", encoding="utf-8")
        return
    fields = list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _load_cases(report: dict[str, Any]) -> list[dict[str, Any]]:
    decisions = {int(item["offset"]): item for item in report.get("decisions", [])}
    false_positives = [
        item for item in report.get("false_positives", [])
        if item.get("expected") and item.get("prediction")
    ]
    cases = []
    for item in false_positives:
        expected = item["expected"]
        prediction = item["prediction"]
        offset = int(prediction["offset"])
        decision = decisions.get(offset, {})
        candidates = sorted(set(prediction.get("candidates") or []))
        target = expected["target"]
        if target not in candidates:
            raise ValueError(
                f"Expected target {target!r} is not in candidates at source offset {offset}"
            )
        cases.append({
            "id": str(offset),
            "offset": offset,
            "observed": expected["source"],
            "expected": target,
            "sentence": prediction["context"],
            "target_start": int(prediction["target_start"]),
            "candidates": candidates,
            "source_occurrence_count": decision.get("source_occurrence_count", 1),
            "other_occurrences": decision.get("other_occurrences", []),
        })
    cases.sort(key=lambda case: case["offset"])
    if not cases:
        raise ValueError("No false-positive records with reference targets were found.")
    return cases


def _position_summary(rows: list[dict[str, Any]], field: str) -> dict[str, Any]:
    summary = {}
    for position in POSITIONS:
        subset = [row for row in rows if row[field] == position]
        if not subset:
            continue
        correct = sum(bool(row["is_correct"]) for row in subset)
        keep = sum(bool(row["selected_keep"]) for row in subset)
        wrong = len(subset) - correct - keep
        summary[position] = {
            "requests": len(subset),
            "correct_replacements_selected": correct,
            "keep_selected": keep,
            "other_candidates_selected": wrong,
            "correct_rate": correct / len(subset),
            "keep_rate": keep / len(subset),
            "other_rate": wrong / len(subset),
        }
    return summary


def evaluate(args) -> dict[str, Any]:
    metrics_path = args.metrics.resolve()
    output_dir = args.output_dir.resolve()
    report = json.loads(metrics_path.read_text(encoding="utf-8"))
    cases = _load_cases(report)
    if args.expected_cases is not None and len(cases) != args.expected_cases:
        raise ValueError(
            f"Expected {args.expected_cases} reference-backed false positives; found {len(cases)}"
        )

    metadata = {
        "metrics_sha256": _sha256(metrics_path),
        "model": args.model,
        "host": args.host,
        "timeout": args.timeout,
        "experiment": "correct-candidate-first-middle-last_x_keep-first-middle-last_v1",
        "case_offsets": [case["offset"] for case in cases],
    }
    checkpoint = args.checkpoint.resolve() if args.checkpoint else (
        output_dir / "position_sensitivity.checkpoint.json"
    )
    if args.resume:
        if not checkpoint.is_file():
            raise FileNotFoundError(f"No position experiment checkpoint: {checkpoint}")
        state = json.loads(checkpoint.read_text(encoding="utf-8"))
        if state.get("metadata") != metadata:
            raise ValueError("Checkpoint metadata differs; use a new output directory or start fresh.")
        results = list(state.get("results", []))
    else:
        results = []

    completed = {
        (int(row["offset"]), row["correct_candidate_position"], row["keep_position"])
        for row in results
    }
    ranker = QwenOllamaRanker(args.model, args.host, args.timeout)
    processed = 0
    try:
        for case in cases:
            for correct_position in POSITIONS:
                for keep_position in POSITIONS:
                    key = (case["offset"], correct_position, keep_position)
                    if key in completed:
                        continue
                    candidate_order, allowed = build_positioned_choices(
                        case["candidates"], case["expected"],
                        correct_position, keep_position,
                    )
                    prompt_case = {
                        "id": f'{case["id"]}:{correct_position}:{keep_position}',
                        "sentence": case["sentence"],
                        "observed": case["observed"],
                        "target_start": case["target_start"],
                        "candidates": candidate_order,
                        "allowed_choices": allowed,
                        "source_occurrence_count": case["source_occurrence_count"],
                        "other_occurrences": case["other_occurrences"],
                    }
                    choice = ranker(prompt_case)
                    results.append({
                        "offset": case["offset"],
                        "source": case["observed"],
                        "expected": case["expected"],
                        "choice": choice,
                        "is_correct": choice == case["expected"],
                        "selected_keep": choice == KEEP,
                        "correct_candidate_position": correct_position,
                        "keep_position": keep_position,
                        "correct_candidate_rank": candidate_order.index(case["expected"]) + 1,
                        "keep_rank": allowed.index(KEEP) + 1,
                        "correct_option_rank": allowed.index(case["expected"]) + 1,
                        "selected_option_rank": allowed.index(choice) + 1,
                        "candidate_count": len(candidate_order),
                        "candidates_in_order": json.dumps(candidate_order, ensure_ascii=False),
                        "allowed_choices": json.dumps(allowed, ensure_ascii=False),
                        "context": case["sentence"],
                    })
                    completed.add(key)
                    processed += 1
                    _atomic_json(checkpoint, {"metadata": metadata, "results": results})
                    if args.max_requests is not None and processed >= args.max_requests:
                        break
                if args.max_requests is not None and processed >= args.max_requests:
                    break
            if args.max_requests is not None and processed >= args.max_requests:
                break
    finally:
        _atomic_json(checkpoint, {"metadata": metadata, "results": results})

    results.sort(key=lambda row: (
        int(row["offset"]), POSITIONS.index(row["correct_candidate_position"]),
        POSITIONS.index(row["keep_position"]),
    ))
    total = len(cases) * len(POSITIONS) * len(POSITIONS)
    summary = {
        "metrics_file": str(metrics_path),
        "model": args.model,
        "cases": len(cases),
        "requests_expected": total,
        "requests_completed": len(results),
        "complete": len(results) == total,
        "correct_candidate_position": _position_summary(results, "correct_candidate_position"),
        "keep_position": _position_summary(results, "keep_position"),
        "position_matrix": {
            f"{correct}/{keep}": {
                "requests": sum(
                    row["correct_candidate_position"] == correct
                    and row["keep_position"] == keep for row in results
                ),
                "correct": sum(
                    row["correct_candidate_position"] == correct
                    and row["keep_position"] == keep and row["is_correct"]
                    for row in results
                ),
                "keep": sum(
                    row["correct_candidate_position"] == correct
                    and row["keep_position"] == keep and row["selected_keep"]
                    for row in results
                ),
            }
            for correct in POSITIONS for keep in POSITIONS
        },
        "checkpoint": str(checkpoint),
        "note": (
            "The 9 requests per source offset keep context and candidate membership fixed. "
            "Only the rank of the expected replacement and KEEP is changed."
        ),
    }
    _write_rows(output_dir / "position_sensitivity_decisions.csv", results)
    (output_dir / "position_sensitivity_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--metrics",
        type=Path,
        default=Path("experiments/typo_correction/results/book_reference/"
                    "stage_b_qwen_qwen3_8b_metrics.json"),
    )
    parser.add_argument("--output-dir", type=Path,
                        default=Path("experiments/typo_correction/results/position_sensitivity"))
    parser.add_argument("--model", default="qwen3:8b")
    parser.add_argument("--host", default="http://127.0.0.1:11434")
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--expected-cases", type=int, default=14)
    parser.add_argument("--max-requests", type=int, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.max_requests is not None and args.max_requests < 1:
        parser.error("--max-requests must be >= 1")
    try:
        result = evaluate(args)
    except Exception as exc:
        parser.exit(2, f"Position-sensitivity experiment failed: {exc}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
