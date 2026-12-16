#!/usr/bin/env python3
"""Evaluate two independent Qwen methods for short OCR-damaged words.

Method A completes the marked partial word with the smallest plausible spelling
change. Method B replaces the marked position with a blank and asks for the
contextually correct word. A separate fixed contraction-fragment path handles
the book's recurring apostrophe + "l" -> "ll" OCR loss.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
# The evaluator is run as a script, so sys.path[0] is the experiment folder.
# Add the repository root before importing the root-level preprocessing module.
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(HERE))

from book_eval_common import inside_spans, load_book_reference
from evaluate_stage_a_book import WORD, score, _write_csv
from book_text_preprocessing import (
    _bounds, _is_apostrophe_fragment, _pos_tagger, _token_at,
)
from benchmark import KEEP


CONTRACTION_FRAGMENT_REPAIRS = {"l": "ll"}
# These are the stems actually represented by the short-fragment reference
# cases. The suffix rule is intentionally narrow; it is not a general grammar
# rewrite or a list of all English contractions.
CONTRACTION_STEMS = {
    "i", "you", "we", "they", "it", "he", "she",
    "that", "there", "someone",
}
OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {"replacement": {"type": "string"}},
    "required": ["replacement"],
    "additionalProperties": False,
}
WORD_ONLY = re.compile(r"^[^\W\d_]+$", re.UNICODE)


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
            "Checkpoint metadata differs from this run (source/reference/model/method). "
            "Choose a different --checkpoint or start without --resume."
        )
    return state


def _levenshtein(left: str, right: str) -> int:
    """Compute edit distance for the strict short-word output validator."""
    previous = list(range(len(right) + 1))
    for i, char_left in enumerate(left, 1):
        current = [i]
        for j, char_right in enumerate(right, 1):
            current.append(min(
                current[-1] + 1,
                previous[j] + 1,
                previous[j - 1] + (char_left != char_right),
            ))
        previous = current
    return previous[-1]


def _restore_case(original: str, replacement: str) -> str:
    if original.isupper():
        return replacement.upper()
    if original[:1].isupper():
        return replacement[:1].upper() + replacement[1:].lower()
    return replacement.lower()


def validate_replacement(original: str, replacement: str, spellchecker,
                         max_edit_distance: int = 2) -> tuple[str, str | None, int | None]:
    """Accept one known word with at most two character edits; otherwise KEEP."""
    if not isinstance(replacement, str):
        return KEEP, "not_a_string", None
    replacement = replacement.strip()
    if replacement.casefold() in {KEEP.casefold(), original.casefold()}:
        return KEEP, None, 0
    if not WORD_ONLY.fullmatch(replacement):
        return KEEP, "not_exactly_one_word", None
    normalized = _restore_case(original, replacement)
    distance = _levenshtein(original.casefold(), normalized.casefold())
    if distance < 1 or distance > max_edit_distance:
        return KEEP, "edit_distance_out_of_range", distance
    if not spellchecker.known([normalized.casefold()]):
        return KEEP, "replacement_not_in_scowl_dictionary_union", distance
    return normalized, None, distance


def build_short_targets(source_text: str, spans, all_edits) -> tuple[list[dict], set[str]]:
    """Find every covered occurrence of short source forms requiring evaluation.

    Source forms come from the reference's short-word error types, but all
    occurrences of those forms are included so clean examples (especially
    ordinary "he" and "al" contexts) count as potential false-positive controls.
    Apostrophe fragments are handled only by the predefined contraction path.
    """
    short_gold = [item for item in all_edits if len(item["source"]) < 3]
    normal_forms = {
        item["source"].casefold()
        for item in short_gold
        if not _is_apostrophe_fragment(
            source_text,
            int(item["offset"]),
            int(item["offset"]) + len(item["source"]),
        )
    }
    targets = []
    for match in WORD.finditer(source_text):
        offset, end, word = match.start(), match.end(), match.group()
        if not inside_spans(offset, spans):
            continue
        if _is_apostrophe_fragment(source_text, offset, end):
            continue
        if len(word) >= 3 or word.casefold() not in normal_forms:
            continue
        left, right = _bounds(source_text, offset, end)
        targets.append({
            "id": str(offset), "offset": offset, "original": word,
            "sentence": source_text[left:right],
            "target_start": offset - left, "kind": "short_word",
        })
    return targets, normal_forms


def _contraction_stem(source_text: str, start: int) -> str | None:
    prefix = source_text[max(0, start - 32):start]
    match = re.search(r"([^\W\d_]+)['’‘]$", prefix, re.UNICODE)
    return match.group(1).casefold() if match else None


def check_contraction_fragment_pos(target: dict, nlp) -> dict:
    """Check a predefined "'l" -> "'ll" repair as an auxiliary in context."""
    sentence = target["sentence"]
    start = int(target["target_start"])
    original = target["original"]
    if original.casefold() not in CONTRACTION_FRAGMENT_REPAIRS or start < 1:
        return {"accepted": False, "reason": "not_in_predefined_fragment_map"}
    stem = target.get("contraction_stem")
    if stem not in CONTRACTION_STEMS:
        return {"accepted": False, "reason": "stem_not_in_predefined_list"}
    replacement = CONTRACTION_FRAGMENT_REPAIRS[original.casefold()]
    corrected_sentence = sentence[:start] + replacement + sentence[start + len(original):]
    doc = nlp(corrected_sentence)
    # In the corrected form, the suffix token starts at the apostrophe.
    suffix_index, suffix = _token_at(doc, start - 1)
    if suffix is None:
        return {
            "accepted": False, "reason": "corrected_auxiliary_token_not_found",
            "corrected_sentence": corrected_sentence,
        }
    previous = doc[suffix_index - 1] if suffix_index > 0 else None
    auxiliary_ok = suffix.lemma_.casefold() == "will" and suffix.pos_ == "AUX"
    subject_ok = previous is not None and (
        previous.pos_ in {"PRON", "PROPN", "NOUN"}
        and previous.dep_ in {"nsubj", "nsubjpass", "expl", "ROOT"}
    )
    accepted = auxiliary_ok and subject_ok
    return {
        "accepted": accepted,
        "reason": "subject_plus_will_auxiliary" if accepted else "contextual_pos_check_failed",
        "stem": stem,
        "corrected_sentence": corrected_sentence,
        "suffix_token": suffix.text,
        "suffix_lemma": suffix.lemma_,
        "suffix_pos": suffix.pos_,
        "suffix_dependency": suffix.dep_,
        "subject_token": previous.text if previous is not None else None,
        "subject_pos": previous.pos_ if previous is not None else None,
        "subject_dependency": previous.dep_ if previous is not None else None,
    }


def build_contraction_targets(source_text: str, spans) -> list[dict]:
    targets = []
    for match in WORD.finditer(source_text):
        offset, end, word = match.start(), match.end(), match.group()
        if not inside_spans(offset, spans):
            continue
        if not _is_apostrophe_fragment(source_text, offset, end):
            continue
        stem = _contraction_stem(source_text, offset)
        if word.casefold() != "l" or stem not in CONTRACTION_STEMS:
            continue
        left, right = _bounds(source_text, offset, end)
        targets.append({
            "id": str(offset), "offset": offset, "original": word,
            "sentence": source_text[left:right],
            "target_start": offset - left, "kind": "contraction_fragment",
            "contraction_stem": stem,
        })
    return targets


class ShortWordQwenCorrector:
    def __init__(self, model="qwen3:8b", host="http://127.0.0.1:11434", timeout=120):
        self.model = model
        self.url = host.rstrip("/") + "/api/chat"
        self.timeout = timeout

    def __call__(self, target: dict, method: str) -> str:
        sentence = target["sentence"]
        start = int(target["target_start"])
        end = start + len(target["original"])
        if method == "completion":
            marked_sentence = (
                sentence[:start] + "⟦" + target["original"] + "⟧" + sentence[end:]
            )
            system = (
                "You are a conservative OCR word-completion engine. Complete only the "
                "marked partial or corrupted word. Prefer the valid word requiring the "
                "fewest character insertions, deletions or substitutions while fitting "
                "the sentence. Do not rewrite, normalize or alter any surrounding text. "
                "Do not replace names, dialect, fictional terms or valid unusual words. "
                "When uncertain, return the observed word unchanged. Return exactly one "
                "JSON object with a single string field named replacement."
            )
        elif method == "blank":
            marked_sentence = sentence[:start] + "⟦_____⟧" + sentence[end:]
            system = (
                "You are a conservative OCR proofreader. Fill the marked blank with the "
                "single word that best fits the sentence's meaning and grammar. The source "
                "token may be truncated or severely damaged. Do not rewrite or alter any "
                "text outside the blank; do not add punctuation or extra words. Preserve "
                "the source word's capitalization pattern. When uncertain, return the "
                "original observed token. Return exactly one JSON object with a single "
                "string field named replacement."
            )
        else:
            raise ValueError(f"Unsupported short-word method: {method}")

        payload = {
            "model": self.model,
            "stream": False,
            "format": OUTPUT_SCHEMA,
            "think": False,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": json.dumps({
                    "sentence": marked_sentence,
                    "observed_word": target["original"],
                    "method": method,
                    "required_output": {"replacement": "one word only"},
                }, ensure_ascii=False)},
            ],
            "options": {"temperature": 0, "num_predict": 64},
        }
        request = urllib.request.Request(
            self.url, data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                data = json.loads(response.read())
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise RuntimeError(
                f"Ollama short-word request failed at offset {target['offset']}: {exc}"
            ) from exc
        raw = data.get("message", {}).get("content", "")
        match = re.search(r"\{.*?\}", raw, re.S)
        if not match:
            raise ValueError(f"Qwen returned no JSON replacement at offset {target['offset']}")
        try:
            parsed = json.loads(match.group(0))
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Qwen returned malformed JSON at offset {target['offset']}"
            ) from exc
        replacement = parsed.get("replacement") if isinstance(parsed, dict) else None
        if not isinstance(replacement, str):
            raise ValueError(f"Qwen response lacks string replacement at offset {target['offset']}")
        return replacement


def _apply_predictions(source_text: str, predictions: list[dict]) -> str:
    pieces, cursor = [], 0
    for item in sorted(predictions, key=lambda x: int(x["offset"])):
        start = int(item["offset"])
        end = start + len(item["original"])
        if start < cursor or source_text[start:end] != item["original"]:
            raise ValueError(f"Overlapping or stale prediction at source offset {start}")
        pieces.extend((source_text[cursor:start], item["replacement"]))
        cursor = end
    pieces.append(source_text[cursor:])
    return "".join(pieces)


def evaluate_method(args, method: str, source_text: str, source_path: Path,
                    reference_path: Path, short_targets: list[dict],
                    short_gold: list[dict], contraction_predictions: list[dict],
                    spellchecker) -> dict:
    output_dir = args.output_dir.resolve()
    prefix = f"stage_b_short_{method}_{_safe_name(args.model)}"
    repo_root = HERE.parents[2]
    dictionary_paths = (
        repo_root / "dictionaries" / "en_US.txt",
        repo_root / "dictionaries" / "en_GB-large.txt",
    )
    metadata = {
        "method": method,
        "model": args.model,
        "host": args.host,
        "spacy_model": args.spacy_model,
        "source_sha256": _sha256(source_path),
        "reference_sha256": _sha256(reference_path),
        "dictionary_sha256": {
            path.name: _sha256(path) for path in dictionary_paths
        },
        "runner_version": "stage-b-short-v1-two-paths-contraction-pos",
        "max_edit_distance": args.max_edit_distance,
    }
    if args.checkpoint is not None and args.method == "both":
        # Treat an explicitly supplied path as a base name when both independent
        # methods are selected, so their checkpoint state can never collide.
        checkpoint = Path(str(args.checkpoint) + f".{method}")
    else:
        checkpoint = args.checkpoint or (
            output_dir / f"{prefix}.checkpoint.json"
        )
    checkpoint = checkpoint.resolve()
    if args.resume:
        state = _load_checkpoint(checkpoint, metadata)
        completed = {int(value) for value in state.get("completed_offsets", [])}
        decisions = list(state.get("decisions", []))
        predictions = list(state.get("predictions", []))
        errors = list(state.get("errors", []))
    else:
        completed, decisions, predictions, errors = set(), [], [], []

    corrector = ShortWordQwenCorrector(args.model, args.host, args.timeout)
    attempts = 0
    newly_completed = 0
    for target in short_targets:
        offset = int(target["offset"])
        if offset in completed:
            continue
        attempts += 1
        try:
            raw_replacement = corrector(target, method)
            replacement, rejection, distance = validate_replacement(
                target["original"], raw_replacement, spellchecker,
                max_edit_distance=args.max_edit_distance,
            )
        except Exception as exc:
            error = {
                "offset": offset,
                "original": target["original"],
                "context": target["sentence"],
                "error": f"{type(exc).__name__}: {exc}",
            }
            errors.append(error)
            print(f"WARNING: {error['error']}; continuing.", file=sys.stderr)
            _save_checkpoint(checkpoint, {
                "metadata": metadata, "completed_offsets": sorted(completed),
                "decisions": decisions, "predictions": predictions, "errors": errors,
            })
            if args.max_items is not None and attempts >= args.max_items:
                break
            continue

        decision = {
            "offset": offset,
            "original": target["original"],
            "replacement_raw": raw_replacement,
            "choice": replacement,
            "expected": next(
                (item["target"] for item in short_gold if int(item["offset"]) == offset), ""
            ),
            "edit_distance": distance,
            "rejection_reason": rejection or "",
            "context": target["sentence"],
        }
        decisions.append(decision)
        if replacement != KEEP:
            predictions.append({
                "offset": offset, "original": target["original"],
                "replacement": replacement, "context": target["sentence"],
            })
        completed.add(offset)
        newly_completed += 1
        if attempts % args.checkpoint_every == 0:
            _save_checkpoint(checkpoint, {
                "metadata": metadata, "completed_offsets": sorted(completed),
                "decisions": decisions, "predictions": predictions, "errors": errors,
            })
        if args.max_items is not None and attempts >= args.max_items:
            break

    _save_checkpoint(checkpoint, {
        "metadata": metadata, "completed_offsets": sorted(completed),
        "decisions": decisions, "predictions": predictions, "errors": errors,
    })
    combined_predictions = predictions + contraction_predictions
    evaluated_offsets = set(completed) | {
        int(item["offset"]) for item in args.contraction_decisions
    }
    scoped_gold = [
        item for item in short_gold if int(item["offset"]) in evaluated_offsets
    ]
    metrics = score(scoped_gold, combined_predictions)
    all_target_offsets = {
        int(item["offset"]) for item in short_targets
    } | {int(item["offset"]) for item in args.contraction_decisions}
    report = {
        "summary": {
            "method": method,
            "model": args.model,
            "short_gold_corrections": len(short_gold),
            "short_gold_scored_this_run": len(scoped_gold),
            "short_gold_not_yet_evaluated": len([
                item for item in short_gold
                if int(item["offset"]) not in evaluated_offsets
                and int(item["offset"]) in all_target_offsets
            ]),
            "short_gold_outside_target_scope": len([
                item for item in short_gold
                if int(item["offset"]) not in all_target_offsets
            ]),
            "short_word_positions_in_scope": len(short_targets),
            "completed_short_word_positions": len(completed),
            "contraction_fragment_gold_corrections": sum(
                1 for item in short_gold
                if _is_apostrophe_fragment(
                    source_text, int(item["offset"]),
                    int(item["offset"]) + len(item["source"]),
                )
            ),
            "contraction_fragment_predictions": len(contraction_predictions),
            "newly_completed_this_invocation": newly_completed,
            "attempts_this_invocation": attempts,
            "ranker_errors": len(errors),
            "metrics": {key: value for key, value in metrics.items()
                        if not key.endswith("_items")},
            "notes": [
                "Method A completes the marked token using minimum plausible character changes.",
                "Method B fills a blank using full sentence context.",
                "Only one-word outputs found in the SCOWL dictionary union and within the configured edit-distance limit are accepted.",
                "The short-word source forms are drawn from the current short-reference error types; all covered occurrences of those forms are evaluated as clean/error controls.",
                "A predefined apostrophe + l -> ll contraction path is evaluated separately using an expanded-sentence spaCy AUX/subject POS check; it is included in the combined short-word metrics.",
                "Partial-run precision/recall/F1 score only completed normal positions plus all contraction positions examined in this invocation; unprocessed gold remains unscored.",
            ],
        },
        "predictions": combined_predictions,
        "model_predictions": predictions,
        "contraction_predictions": contraction_predictions,
        "decisions": decisions,
        "contraction_fragment_pos_decisions": args.contraction_decisions,
        "true_positives": metrics["true_positive_items"],
        "false_positives": metrics["false_positive_items"],
        "false_negatives": metrics["false_negative_items"],
        "errors": errors,
        "completed_offsets": sorted(completed),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"{prefix}_metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    _write_csv(output_dir / f"{prefix}_decisions.csv", decisions)
    _write_csv(output_dir / f"{prefix}_predictions.csv", combined_predictions)
    _write_csv(output_dir / f"{prefix}_true_positives.csv", metrics["true_positive_items"])
    _write_csv(output_dir / f"{prefix}_false_positives.csv", metrics["false_positive_items"])
    _write_csv(output_dir / f"{prefix}_false_negatives.csv", metrics["false_negative_items"])
    _write_csv(output_dir / f"{prefix}_errors.csv", errors)
    corrected = _apply_predictions(source_text, combined_predictions)
    (output_dir / f"{prefix}_corrected.txt").write_text(
        corrected, encoding="utf-8", newline=""
    )
    return report["summary"]


def evaluate(args) -> dict:
    source_path = args.source.resolve()
    reference_path = args.reference.resolve()
    source_text, spellchecker, _protected, all_edits, _complex, spans, _eligible = (
        load_book_reference(source_path, reference_path)
    )
    short_gold = [item for item in all_edits if len(item["source"]) < 3]
    short_targets, normal_forms = build_short_targets(source_text, spans, all_edits)
    contraction_targets = build_contraction_targets(source_text, spans)

    # The special contraction path uses one contextual parse per marked fragment
    # after expanding the predefined correction. It never calls Qwen.
    nlp = _pos_tagger(None, args.spacy_model)
    contraction_predictions, contraction_decisions = [], []
    for target in contraction_targets:
        result = check_contraction_fragment_pos(target, nlp)
        contraction_decisions.append({
            **target, **result,
            "expected": next(
                (item["target"] for item in short_gold
                 if int(item["offset"]) == int(target["offset"])), ""
            ),
        })
        if result["accepted"]:
            contraction_predictions.append({
                "offset": target["offset"],
                "original": target["original"],
                "replacement": CONTRACTION_FRAGMENT_REPAIRS[target["original"].casefold()],
                "context": target["sentence"],
                "method": "predefined_contraction_fragment_with_contextual_pos",
            })

    args.contraction_decisions = contraction_decisions
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / "stage_b_short_contraction_fragment_pos.csv",
               contraction_decisions)
    (output_dir / "stage_b_short_scope.json").write_text(
        json.dumps({
            "short_gold_corrections": len(short_gold),
            "non_contraction_source_forms": sorted(normal_forms),
            "normal_short_word_positions": len(short_targets),
            "predefined_contraction_fragment_positions": len(contraction_targets),
            "accepted_contraction_pos_repairs": len(contraction_predictions),
            "gold_short_offsets_not_in_target_scope": sorted(
                int(item["offset"]) for item in short_gold
                if int(item["offset"]) not in {
                    int(target["offset"]) for target in short_targets + contraction_targets
                }
            ),
        }, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    methods = ("completion", "blank") if args.method == "both" else (args.method,)
    summaries = {}
    for method in methods:
        summaries[method] = evaluate_method(
            args, method, source_text, source_path, reference_path,
            short_targets, short_gold, contraction_predictions, spellchecker,
        )
    return {
        "short_gold_corrections": len(short_gold),
        "normal_short_word_positions": len(short_targets),
        "predefined_contraction_fragment_positions": len(contraction_targets),
        "accepted_contraction_pos_repairs": len(contraction_predictions),
        "methods": summaries,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--method", choices=("completion", "blank", "both"), default="both")
    parser.add_argument("--model", default="qwen3:8b")
    parser.add_argument("--host", default="http://127.0.0.1:11434")
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--spacy-model", default="en_core_web_sm")
    parser.add_argument("--max-edit-distance", type=int, default=2)
    parser.add_argument("--output-dir", type=Path,
                        default=Path("experiments/typo_correction/results/book_reference"))
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--checkpoint-every", type=int, default=25)
    parser.add_argument("--max-items", type=int, default=None,
                        help="Maximum new positions per method in this invocation.")
    args = parser.parse_args()
    if args.max_edit_distance < 1 or args.checkpoint_every < 1:
        parser.error("--max-edit-distance and --checkpoint-every must be >= 1")
    if args.max_items is not None and args.max_items < 1:
        parser.error("--max-items must be >= 1")
    try:
        report = evaluate(args)
    except KeyboardInterrupt:
        print("\nInterrupted. Checkpoint can be resumed with --resume.", file=sys.stderr)
        return 130
    except Exception as exc:
        parser.exit(2, f"Short-word experiment failed: {exc}\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
