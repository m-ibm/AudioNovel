"""Shared helpers for book-level typo-correction experiments."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from evaluate_stage_a_book import build_reference_edits, score, _write_csv


def load_book_reference(source_path: Path, reference_csv: Path):
    """Load source, aligned edits, candidate-eligible gold, and CSV coverage."""
    import sys

    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from book_text_preprocessing import _load_vocabulary, _spellchecker, DEFAULT_VOCABULARY_PATH

    source_text = source_path.read_text(encoding="utf-8")
    spellchecker = _spellchecker()
    protected = _load_vocabulary(vocabulary_path=DEFAULT_VOCABULARY_PATH)
    all_edits, complex_edits, spans = build_reference_edits(
        source_text, reference_csv, spellchecker, protected
    )
    gold = [item for item in all_edits if item["eligibility"] == "eligible"]
    return source_text, spellchecker, protected, all_edits, complex_edits, spans, gold


def inside_spans(offset: int, spans: list[tuple[int, int]]) -> bool:
    lo, hi = 0, len(spans)
    while lo < hi:
        mid = (lo + hi) // 2
        start, end = spans[mid]
        if offset < start:
            hi = mid
        elif offset >= end:
            lo = mid + 1
        else:
            return True
    return False


def metrics_for_scope(gold: list[dict[str, Any]],
                      predictions: list[dict[str, Any]],
                      evaluated_offsets: set[int]):
    """Score only positions actually covered by this invocation/checkpoint."""
    scoped_gold = [item for item in gold if int(item["offset"]) in evaluated_offsets]
    overall = score(scoped_gold, predictions)
    by_length = {}
    for label, length_filter in (
        ("short_3_to_4_chars", lambda n: 3 <= n <= 4),
        ("long_5_plus_chars", lambda n: n >= 5),
    ):
        metric = score(
            [item for item in scoped_gold if length_filter(int(item["length"]))],
            [item for item in predictions if length_filter(len(item["original"]))],
        )
        by_length[label] = {key: value for key, value in metric.items()
                            if not key.endswith("_items")}
    summary = {
        "gold": len(scoped_gold),
        "evaluated_source_positions": len(evaluated_offsets),
        "predictions": len(predictions),
        "metrics": {key: value for key, value in overall.items()
                    if not key.endswith("_items")},
        "by_source_word_length": by_length,
    }
    details = {
        "true_positives": overall["true_positive_items"],
        "false_positives": overall["false_positive_items"],
        "false_negatives": overall["false_negative_items"],
    }
    return summary, details


def write_metric_artifacts(output_dir: Path, prefix: str,
                           summary: dict[str, Any],
                           details: dict[str, Any],
                           predictions: list[dict[str, Any]]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / f"{prefix}_predictions.csv", predictions)
    _write_csv(output_dir / f"{prefix}_true_positives.csv", details["true_positives"])
    _write_csv(output_dir / f"{prefix}_false_positives.csv", details["false_positives"])
    _write_csv(output_dir / f"{prefix}_false_negatives.csv", details["false_negatives"])
