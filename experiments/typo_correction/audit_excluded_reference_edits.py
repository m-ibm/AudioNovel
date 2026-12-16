#!/usr/bin/env python3
"""Write a complete, contextual audit of reference edits excluded from Stage B gold."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
import sys
sys.path.insert(0, str(HERE))
from book_eval_common import load_book_reference
from evaluate_stage_a_book import _write_csv
from book_text_preprocessing import _bounds


def evaluate(source_path: Path, reference_path: Path, output_dir: Path):
    (source_text, _spellchecker, _protected, all_edits,
     complex_edits, _spans, gold) = load_book_reference(source_path, reference_path)

    excluded = [item.copy() for item in all_edits
                if item["eligibility"] != "eligible"]
    for item in excluded:
        start = int(item["offset"])
        left, right = _bounds(source_text, start, start + len(item["source"]))
        item["context"] = source_text[left:right].strip()

    for item in complex_edits:
        offset = item.get("source_offset")
        if offset is not None:
            left, right = _bounds(source_text, int(offset), int(offset) + 1)
            item["context"] = source_text[left:right].strip()

    counts = Counter(item["eligibility"] for item in excluded)
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / "stage_b_excluded_reference_edits.csv", excluded)
    _write_csv(output_dir / "stage_b_complex_reference_alignments.csv", complex_edits)

    summary = {
        "source": str(source_path),
        "reference": str(reference_path),
        "raw_one_word_substitutions": len(all_edits),
        "eligible_gold": len(gold),
        "excluded_edits": len(excluded),
        "exclusion_counts": dict(sorted(counts.items())),
        "complex_alignment_regions": len(complex_edits),
        "excluded_edit_rows": str(output_dir / "stage_b_excluded_reference_edits.csv"),
        "complex_alignment_rows": str(output_dir / "stage_b_complex_reference_alignments.csv"),
        "notes": [
            "These are reference edits excluded from the Stage B gold set, not necessarily model errors.",
            "Short, dictionary-known, capitalized, multi-edit and unavailable-candidate groups should be evaluated as separate scopes.",
            "Complex alignments such as one source token becoming two reference tokens need phrase-level evaluation, not independent word substitutions.",
        ],
    }
    (output_dir / "stage_b_exclusion_audit_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path,
                        default=Path("experiments/typo_correction/results/exclusion_audit"))
    args = parser.parse_args()
    try:
        result = evaluate(args.source, args.reference, args.output_dir)
    except Exception as exc:
        parser.exit(2, f"Exclusion audit failed: {exc}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
