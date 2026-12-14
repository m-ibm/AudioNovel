#!/usr/bin/env python3
"""Score production Stage A against corrected Text rows aligned by source offsets.

The reference CSV must have Text, Start Location and End Location columns. The
location fields are zero-based character offsets into the original source text.
Punctuation and whitespace are ignored when aligning each CSV row. Tokenization
matches the production Stage A alphabetic-token regex.

Only one-word, one-edit, lowercase corrections of 3+ characters that the
installed SpellChecker can actually generate are included in the recall gold
set. Dictionary-known words, protected vocabulary and unavailable candidates
are reported separately rather than counted as Stage A misses.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

WORD = re.compile(r"(?<![^\W\d_])[^\W\d_]+(?![^\W\d_])", re.UNICODE)


def one_edit_apart(a: str, b: str) -> bool:
    if a == b or abs(len(a) - len(b)) > 1:
        return False
    if len(a) > len(b):
        a, b = b, a
    i = j = edits = 0
    while i < len(a) and j < len(b):
        if a[i] == b[j]:
            i += 1
            j += 1
            continue
        edits += 1
        if edits > 1:
            return False
        if len(a) == len(b):
            i += 1
        j += 1
    if i < len(a) or j < len(b):
        edits += 1
    return edits == 1


def _classify(source: str, target: str, spellchecker: Any | None,
              protected: set[str]) -> str:
    if not one_edit_apart(source.casefold(), target.casefold()):
        return "not_one_edit_apart"
    if len(source) < 3:
        return "shorter_than_3_characters"
    if source != source.lower() or target != target.lower():
        return "capitalized_or_mixed_case"
    if source.casefold() in protected:
        return "protected_vocabulary"
    if spellchecker is None:
        return "dictionary_filter_not_applied"
    if spellchecker.known([source]):
        return "source_is_dictionary_known"
    candidates = {str(x).casefold() for x in (spellchecker.candidates(source) or set())}
    if target.casefold() not in candidates:
        return "reference_target_not_in_candidate_set"
    return "eligible"


def build_reference_edits(source_text: str, reference_csv: str | Path,
                          spellchecker: Any | None = None,
                          protected_words: set[str] | None = None):
    """Return gold edits, complex token alignments, and source coverage intervals."""
    protected = {x.casefold() for x in (protected_words or set())}
    edits: list[dict[str, Any]] = []
    complex_edits: list[dict[str, Any]] = []
    spans: list[tuple[int, int]] = []
    with Path(reference_csv).open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"Text", "Start Location", "End Location"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Reference CSV is missing columns: {sorted(missing)}")
        for row_number, row in enumerate(reader, 2):
            try:
                start, end = int(row["Start Location"]), int(row["End Location"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"CSV row {row_number} has invalid source offsets") from exc
            if start < 0 or end < start or end > len(source_text):
                raise ValueError(f"CSV row {row_number} offset {start}:{end} is outside source")
            spans.append((start, end))
            source_segment = source_text[start:end]
            target_segment = row.get("Text") or ""
            left, right = list(WORD.finditer(source_segment)), list(WORD.finditer(target_segment))
            a = [m.group().casefold() for m in left]
            b = [m.group().casefold() for m in right]
            chapter = row.get("chapter") or None
            try:
                chapter = int(chapter) if chapter else None
            except ValueError:
                chapter = None
            for tag, i1, i2, j1, j2 in SequenceMatcher(
                a=a, b=b, autojunk=False
            ).get_opcodes():
                if tag == "equal":
                    continue
                source_block, target_block = left[i1:i2], right[j1:j2]
                if tag != "replace" or len(source_block) != len(target_block):
                    complex_edits.append({
                        "csv_row": row_number, "chapter": chapter, "operation": tag,
                        "source_words": [m.group() for m in source_block],
                        "reference_words": [m.group() for m in target_block],
                        "source_offset": start + source_block[0].start() if source_block else None,
                    })
                    continue
                for old, new in zip(source_block, target_block):
                    if old.group().casefold() == new.group().casefold():
                        continue
                    edits.append({
                        "csv_row": row_number, "chapter": chapter,
                        "offset": start + old.start(), "source": old.group(),
                        "target": new.group(), "length": len(old.group()),
                        "eligibility": _classify(old.group(), new.group(), spellchecker, protected),
                    })
    spans.sort()
    for previous, current in zip(spans, spans[1:]):
        if current[0] < previous[1]:
            raise ValueError(f"Overlapping reference intervals: {previous} and {current}")
    seen: dict[int, tuple[str, str]] = {}
    for edit in edits:
        key = int(edit["offset"])
        pair = (edit["source"], edit["target"])
        if key in seen and seen[key] != pair:
            raise ValueError(f"Conflicting reference edits at source offset {key}")
        if key in seen:
            raise ValueError(f"Duplicate reference edit at source offset {key}")
        seen[key] = pair
    return edits, complex_edits, spans


def _inside_spans(offset: int, spans: list[tuple[int, int]]) -> bool:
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


def score(gold: list[dict[str, Any]], predictions: list[dict[str, Any]]) -> dict[str, Any]:
    expected = {int(x["offset"]): x for x in gold}
    predicted: dict[int, dict[str, Any]] = {}
    for item in predictions:
        offset = int(item["offset"])
        if offset in predicted:
            raise ValueError(f"Duplicate Stage A prediction at offset {offset}")
        predicted[offset] = item
    tp_items, fp_items, fn_items = [], [], []
    for offset, prediction in predicted.items():
        reference = expected.get(offset)
        if reference and prediction["replacement"].casefold() == reference["target"].casefold():
            tp_items.append({"expected": reference, "prediction": prediction})
        else:
            fp_items.append({"expected": reference, "prediction": prediction})
    for offset, reference in expected.items():
        prediction = predicted.get(offset)
        if prediction is None or prediction["replacement"].casefold() != reference["target"].casefold():
            fn_items.append({"expected": reference, "prediction": prediction})
    tp, fp, fn = len(tp_items), len(fp_items), len(fn_items)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "gold": len(gold), "predicted": len(predictions),
        "true_positives": tp, "false_positives": fp, "false_negatives": fn,
        "precision": precision, "recall": recall, "f1": f1,
        "true_positive_items": tp_items, "false_positive_items": fp_items,
        "false_negative_items": fn_items,
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("\n", encoding="utf-8")
        return
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else value
                for key, value in row.items()
            })


def evaluate(source_path: Path, reference_csv: Path, output_dir: Path,
             spacy_model: str = "en_core_web_sm") -> dict[str, Any]:
    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from book_text_preprocessing import (
        DEFAULT_VOCABULARY_PATH, _load_vocabulary, _spellchecker, correct_obvious_typos,
    )

    source_text = source_path.read_text(encoding="utf-8")
    spellchecker = _spellchecker()
    protected = _load_vocabulary(vocabulary_path=DEFAULT_VOCABULARY_PATH)
    all_edits, complex_edits, spans = build_reference_edits(
        source_text, reference_csv, spellchecker, protected
    )
    gold = [x for x in all_edits if x["eligibility"] == "eligible"]

    _, predictions = correct_obvious_typos(
        source_text, vocabulary=protected, vocabulary_path=None,
        spellchecker=spellchecker, pos_tagger=None, spacy_model=spacy_model,
    )
    inside = [x for x in predictions if _inside_spans(int(x["offset"]), spans)]
    outside = [x for x in predictions if not _inside_spans(int(x["offset"]), spans)]
    overall = score(gold, inside)
    by_length = {}
    for label, select_gold, select_pred in (
        ("short_3_to_4_chars",
         lambda x: 3 <= int(x["length"]) <= 4,
         lambda x: 3 <= len(x["original"]) <= 4),
        ("long_5_plus_chars",
         lambda x: int(x["length"]) >= 5,
         lambda x: len(x["original"]) >= 5),
    ):
        metric = score([x for x in gold if select_gold(x)],
                       [x for x in inside if select_pred(x)])
        by_length[label] = {k: v for k, v in metric.items() if not k.endswith("_items")}

    with reference_csv.open("r", encoding="utf-8-sig", newline="") as stream:
        row_count = sum(1 for _ in csv.DictReader(stream))
    excluded = Counter(x["eligibility"] for x in all_edits if x["eligibility"] != "eligible")
    summary = {
        "source_file": str(source_path), "reference_csv": str(reference_csv),
        "source_characters": len(source_text), "reference_rows": row_count,
        "covered_intervals": len(spans),
        "covered_characters": sum(end - start for start, end in spans),
        "raw_one_word_substitutions": len(all_edits),
        "eligible_gold_after_dictionary_and_vocabulary_filters": len(gold),
        "excluded_reference_edits": dict(excluded),
        "complex_alignment_regions_excluded": len(complex_edits),
        "predictions_inside_reference_intervals": len(inside),
        "predictions_outside_reference_intervals_not_scored": len(outside),
        "metrics": {k: v for k, v in overall.items() if not k.endswith("_items")},
        "by_source_word_length": by_length,
        "alignment": "CSV row Start Location / End Location character offsets; punctuation and whitespace ignored",
        "notes": [
            "Only one-word to one-word substitutions are scored; insertions, deletions and token-count changes are reported separately.",
            "Only lowercase one-edit corrections of 3+ characters are eligible.",
            "Dictionary-known source words, protected vocabulary and reference targets absent from SpellChecker.candidates(source) are excluded from recall.",
            "Predictions outside CSV-covered spans are reported but not scored.",
            "This evaluates the repository's production Stage A function, not a fixture or substitute correction model.",
        ],
    }
    report = {
        "summary": summary, "true_positives": overall["true_positive_items"],
        "false_positives": overall["false_positive_items"],
        "false_negatives": overall["false_negative_items"],
        "outside_reference_predictions": outside,
        "all_reference_edits": all_edits, "complex_alignments": complex_edits,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "stage_a_book_reference_metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    _write_csv(output_dir / "stage_a_book_reference_edits.csv", all_edits)
    _write_csv(output_dir / "stage_a_book_reference_predictions.csv", inside)
    _write_csv(output_dir / "stage_a_book_reference_false_positives.csv", overall["false_positive_items"])
    _write_csv(output_dir / "stage_a_book_reference_false_negatives.csv", overall["false_negative_items"])
    _write_csv(output_dir / "stage_a_book_reference_complex_alignments.csv", complex_edits)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="Original Chapter_Book.txt")
    parser.add_argument("--reference", required=True, type=Path, help="Corrected book.csv")
    parser.add_argument("--output-dir", type=Path,
                        default=Path("experiments/typo_correction/results/book_reference"))
    parser.add_argument("--spacy-model", default="en_core_web_sm")
    args = parser.parse_args()
    try:
        result = evaluate(args.source, args.reference, args.output_dir, args.spacy_model)
    except Exception as exc:
        parser.exit(2, f"Evaluation failed: {exc}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
