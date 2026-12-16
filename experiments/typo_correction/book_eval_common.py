"""Shared helpers for book-level typo-correction experiments."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any
import re

from evaluate_stage_a_book import build_reference_edits, score, _write_csv, WORD


def get_dictionary_paths(repo_root: Path | None = None) -> tuple[Path, Path]:
    """Resolve the shared SCOWL dictionaries relative to the repository root."""
    root = Path(repo_root).resolve() if repo_root is not None else Path(__file__).resolve().parents[2]
    dictionary_dir = root / "dictionaries"
    paths = (dictionary_dir / "en_US.txt", dictionary_dir / "en_GB-large.txt")
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "The shared SCOWL dictionaries are missing from the repository's "
            f"dictionaries/ directory: {', '.join(missing)}"
        )
    return paths


def load_book_reference(source_path: Path, reference_csv: Path):
    """Load source, aligned edits, candidate-eligible gold, and CSV coverage."""
    import sys

    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from book_text_preprocessing import _load_vocabulary, _spellchecker

    source_text = source_path.read_text(encoding="utf-8")
    spellchecker = _spellchecker()
    protected = _load_vocabulary()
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
                           predictions: list[dict[str, Any]],
                           decisions: list[dict[str, Any]] | None = None) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / f"{prefix}_predictions.csv", predictions)
    _write_csv(output_dir / f"{prefix}_true_positives.csv", details["true_positives"])
    _write_csv(output_dir / f"{prefix}_false_positives.csv", details["false_positives"])
    _write_csv(output_dir / f"{prefix}_false_negatives.csv", details["false_negatives"])
    if decisions is not None:
        _write_csv(output_dir / f"{prefix}_decisions.csv", decisions)



def build_candidate_targets(source_text: str, spans: list[tuple[int, int]],
                            spellchecker, protected: set[str]) -> list[dict[str, Any]]:
    """Enumerate all covered candidate-bearing tokens and gather repeated-use context.

    This deliberately omits Stage A's contextual POS filter. Fragments on either
    side of an internal straight/curly apostrophe are excluded before dictionary
    lookup, so pieces of contractions such as "isn't" are never sent to a ranker.
    """
    from book_text_preprocessing import _bounds, _candidates, _is_apostrophe_fragment, _is_hyphen_fragment

    targets = []
    occurrence_contexts: dict[str, list[str]] = {}
    for match in WORD.finditer(source_text):
        offset = match.start()
        word = match.group()
        if not inside_spans(offset, spans):
            continue
        if _is_apostrophe_fragment(source_text, match.start(), match.end()):
            continue
        if _is_hyphen_fragment(source_text, match.start(), match.end()):
            continue
        if word != word.lower() or word.casefold() in protected:
            continue
        sentence_start, sentence_end = _bounds(source_text, match.start(), match.end())
        sentence = source_text[sentence_start:sentence_end]
        occurrence_contexts.setdefault(word, []).append(sentence)
        candidates = _candidates(word, spellchecker)
        if not candidates:
            continue
        targets.append({
            "id": str(offset),
            "offset": offset,
            "original": word,
            "sentence": sentence,
            "target_start": offset - sentence_start,
            "candidates": candidates,
            "length": len(word),
        })

    for target in targets:
        all_contexts = occurrence_contexts.get(target["original"], [])
        other_contexts = list(dict.fromkeys(
            context for context in all_contexts if context != target["sentence"]
        ))
        target["source_occurrence_count"] = len(all_contexts)
        target["other_occurrences"] = other_contexts[:3]
    return targets

def make_book_summary(source_path: Path, reference_csv: Path,
                      source_text: str, all_edits: list[dict[str, Any]],
                      complex_edits: list[dict[str, Any]], gold: list[dict[str, Any]],
                      targets: list[dict[str, Any]], predictions: list[dict[str, Any]],
                      completed_offsets: set[int], run_metadata: dict[str, Any],
                      include_unscored_counts: bool = True,
                      enumeration_exclusions: list[dict[str, Any]] | None = None):
    enumeration_exclusions = enumeration_exclusions or []
    scoped_gold = [item for item in gold if int(item["offset"]) in completed_offsets]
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
    exclusions = {}
    for item in all_edits:
        if item["eligibility"] != "eligible":
            exclusions[item["eligibility"]] = exclusions.get(item["eligibility"], 0) + 1
    summary = {
        "source_file": str(source_path),
        "reference_csv": str(reference_csv),
        "source_characters": len(source_text),
        "raw_one_word_reference_substitutions": len(all_edits),
        "eligible_gold_corrections": len(gold) + len(enumeration_exclusions),
        "eligible_gold_passed_to_ranker": len(gold),
        "eligible_gold_excluded_by_candidate_enumeration": len(enumeration_exclusions),
        "excluded_reference_edits": exclusions,
        "complex_alignment_regions_excluded": len(complex_edits),
        "candidate_bearing_source_tokens": len(targets),
        "completed_candidate_positions": len(completed_offsets),
        "metrics": {key: value for key, value in overall.items()
                    if not key.endswith("_items")},
        "by_source_word_length": by_length,
        "run": run_metadata,
        "notes": [
            "Every covered lowercase unknown word with one-edit dictionary candidates is sent to the ranker; Stage A contextual POS filtering is not applied.",
            "Gold is restricted to one-word lowercase 3+ character substitutions where the actual PySpellChecker dictionary offers the reference target and the candidate enumerator emits a position.",
            "Eligible reference positions omitted by candidate enumeration are reported separately and excluded from ranker scoring; they do not abort the run.",
            "Partial runs score only completed source offsets; resume with --resume to continue the same run.",
            "Predictions are corrections only; KEEP decisions are represented by absence of a prediction.",
        ],
    }
    if include_unscored_counts:
        summary["eligible_gold_not_yet_evaluated"] = len(gold) - len(scoped_gold)
    details = {
        "true_positives": overall["true_positive_items"],
        "false_positives": overall["false_positive_items"],
        "false_negatives": overall["false_negative_items"],
    }
    return summary, details
