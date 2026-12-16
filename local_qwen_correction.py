"""Local Ollama correction backend selected by the book-text experiments.

Production policy:
- rank the ordinary 3+ character, one-edit dictionary candidates with Qwen3 8B;
- do not apply a contextual POS hard filter;
- do not blanket-scan all 1-2 character words (the reference experiment only
  measured a small set of known short-error forms, not the 26k+ short tokens in
  a typical book).
"""
from __future__ import annotations

import json
import re
import sys
import urllib.error
import urllib.request
from typing import Any

KEEP = "KEEP"
DEFAULT_MODEL = "qwen3:8b"
DEFAULT_HOST = "http://127.0.0.1:11434"
DEFAULT_TIMEOUT = 120


def ollama_model_available(
    model: str = DEFAULT_MODEL,
    host: str = DEFAULT_HOST,
    timeout: float = 2.0,
) -> tuple[bool, str | None]:
    """Return whether the exact requested Ollama model is present locally."""
    url = host.rstrip("/") + "/api/tags"
    request = urllib.request.Request(url, headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read())
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
        return False, f"could not reach Ollama at {url}: {type(exc).__name__}: {exc}"

    models = payload.get("models", []) if isinstance(payload, dict) else []
    names = {
        item.get("name") or item.get("model")
        for item in models if isinstance(item, dict)
    }
    if model in names:
        return True, None
    return False, f"model {model!r} is not installed in Ollama"


def _target_start(sentence: str, observed: str, start: int) -> int:
    if start < 0 or sentence[start:start + len(observed)] != observed:
        raise ValueError("target_start does not identify the supplied observed word")
    return start


class QwenOllamaRanker:
    """The unfiltered Stage B Qwen3 ranker used in the best-performing run."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        host: str = DEFAULT_HOST,
        timeout: int = DEFAULT_TIMEOUT,
    ) -> None:
        self.model = model
        self.url = host.rstrip("/") + "/api/chat"
        self.timeout = timeout

    def __call__(self, case: dict[str, Any]) -> str:
        observed = case["observed"]
        sentence = case["sentence"]
        start = _target_start(sentence, observed, int(case["target_start"]))
        end = start + len(observed)
        marked = sentence[:start] + "⟦" + observed + "⟧" + sentence[end:]
        candidates = sorted(set(case["candidates"]))
        allowed = candidates + [KEEP]

        payload = {
            "model": self.model,
            "stream": False,
            "format": "json",
            "think": False,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a careful, context-sensitive OCR proofreader. A word being "
                        "absent from a dictionary is not proof that it is a typo: books can contain "
                        "deliberate coinages, local vocabulary, names, dialect, and unusual but valid "
                        "constructions. Examine the marked token in its sentence and compare it with "
                        "the complete candidate list. The additional examples show other uses of the "
                        "same source spelling; use them to judge consistency and intended meaning. "
                        "Choose a replacement only when it clearly makes the sentence more correct "
                        "in spelling, grammar, and meaning. Choose KEEP only when none of the "
                        "candidates is a better contextual fit. The order of allowed_choices conveys "
                        "no preference or confidence. Do not rewrite any text or invent a replacement. "
                        "Return one JSON object with a single key named choice whose value is exactly "
                        "one allowed choice."
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps({
                        "sentence_with_exact_target_marked": marked,
                        "observed_word": observed,
                        "target_start_character": start,
                        "other_occurrences_of_same_source_word": case.get("other_occurrences", []),
                        "source_occurrence_count": case.get("source_occurrence_count"),
                        "allowed_choices": allowed,
                    }, ensure_ascii=False),
                },
            ],
            "options": {"temperature": 0, "num_predict": 80},
        }
        request = urllib.request.Request(
            self.url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                data = json.loads(response.read())
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            raise RuntimeError(
                f"Ollama request failed for source offset {case['offset']}: "
                f"{type(exc).__name__}: {exc}"
            ) from exc

        raw = data.get("message", {}).get("content", "") if isinstance(data, dict) else ""
        match = re.search(r"\{.*?\}", raw, re.S)
        if not match:
            return KEEP
        try:
            choice = json.loads(match.group(0)).get("choice")
        except (json.JSONDecodeError, AttributeError):
            return KEEP
        return choice if choice in allowed else KEEP


def correct_with_local_qwen(
    text: str,
    spellchecker,
    protected: set[str] | None = None,
    model: str = DEFAULT_MODEL,
    host: str = DEFAULT_HOST,
    timeout: int = DEFAULT_TIMEOUT,
    ranker=None,
) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    """Apply unfiltered Stage B to lowercase 3+ character candidate positions.

    The function mirrors the evaluated Stage B policy: no POS filtering,
    spell-checker one-edit candidates, alphabetical options, KEEP last, and up
    to three other occurrence contexts per source spelling. Apostrophe and
    hyphen fragments, capitalized words, protected vocabulary, and short tokens
    are deliberately excluded.
    """
    from book_text_preprocessing import (
        _WORD, _bounds, _candidates, _is_apostrophe_fragment,
        _is_hyphen_fragment,
    )

    protected_words = {word.casefold() for word in (protected or set())}
    occurrence_contexts: dict[str, list[str]] = {}
    targets: list[dict[str, Any]] = []
    short_tokens_skipped = 0
    tokens_scanned = 0

    for match in _WORD.finditer(text):
        tokens_scanned += 1
        word = match.group()
        start, end = match.start(), match.end()
        if len(word) < 3:
            short_tokens_skipped += 1
            continue
        if _is_apostrophe_fragment(text, start, end):
            continue
        if _is_hyphen_fragment(text, start, end):
            continue
        if word != word.lower() or word.casefold() in protected_words:
            continue

        sentence_start, sentence_end = _bounds(text, start, end)
        sentence = text[sentence_start:sentence_end]
        occurrence_contexts.setdefault(word, []).append(sentence)
        candidates = _candidates(word, spellchecker)
        if not candidates:
            continue
        targets.append({
            "offset": start,
            "original": word,
            "sentence": sentence,
            "target_start": start - sentence_start,
            "candidates": candidates,
        })

    for target in targets:
        occurrences = occurrence_contexts.get(target["original"], [])
        other = list(dict.fromkeys(
            context for context in occurrences if context != target["sentence"]
        ))
        target["source_occurrence_count"] = len(occurrences)
        target["other_occurrences"] = other[:3]

    selector = ranker or QwenOllamaRanker(model, host, timeout)
    predictions: list[dict[str, Any]] = []
    decisions: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    for target in targets:
        case = {
            "id": str(target["offset"]),
            "offset": target["offset"],
            "sentence": target["sentence"],
            "observed": target["original"],
            "target_start": target["target_start"],
            "candidates": target["candidates"],
            "source_occurrence_count": target["source_occurrence_count"],
            "other_occurrences": target["other_occurrences"],
        }
        try:
            choice = selector(case)
        except Exception as exc:
            error = {
                "offset": target["offset"],
                "original": target["original"],
                "context": target["sentence"],
                "error": f"{type(exc).__name__}: {exc}",
            }
            errors.append(error)
            print(
                f"WARNING: Qwen correction failed at offset {target['offset']}: "
                f"{error['error']}; leaving this word unchanged.",
                file=sys.stderr,
            )
            decisions.append({**case, "choice": KEEP, "error": error["error"]})
            continue

        allowed = set(target["candidates"]) | {KEEP}
        if choice not in allowed:
            choice = KEEP
        decision = {
            **case,
            "choice": choice,
            "candidate_count": len(target["candidates"]),
            "candidates_in_prompt_order": sorted(set(target["candidates"])),
        }
        decisions.append(decision)
        if choice != KEEP:
            predictions.append({
                "offset": target["offset"],
                "original": target["original"],
                "replacement": choice,
                "context": target["sentence"],
                "candidates": sorted(set(target["candidates"])),
                "method": "qwen3_unfiltered_stage_b",
            })

    pieces: list[str] = []
    cursor = 0
    for item in sorted(predictions, key=lambda row: int(row["offset"])):
        start = int(item["offset"])
        end = start + len(item["original"])
        if start < cursor or text[start:end] != item["original"]:
            raise ValueError(f"Overlapping or stale Qwen correction at offset {start}")
        pieces.extend((text[cursor:start], item["replacement"]))
        cursor = end
    pieces.append(text[cursor:])
    corrected = "".join(pieces)

    stats = {
        "strategy": "qwen3_unfiltered_stage_b",
        "model": model,
        "candidate_positions": len(targets),
        "ranker_requests": len(targets),
        "ranker_successful_requests": len(targets) - len(errors),
        "ranker_errors": len(errors),
        "corrections": len(predictions),
        "tokens_scanned": tokens_scanned,
        "short_tokens_skipped": short_tokens_skipped,
        "candidate_words_generated": sum(len(item["candidates"]) for item in targets),
        "pos_filter_applied": False,
        "short_word_method_a_applied": False,
        "short_word_policy": (
            "Disabled in automatic production: the short-word experiment only "
            "measured five reference-derived forms (1,515 positions), whereas "
            "the book contains many thousands of other 1-2 character tokens. "
            "A validated general short-token selector is still needed."
        ),
    }
    return corrected, predictions, {
        **stats,
        "decisions": decisions,
        "errors": errors,
    }
