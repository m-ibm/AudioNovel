"""Local Ollama correction backend selected by the book-text experiments.

Production policy:
- rank ordinary 3+ character, one-edit dictionary candidates with Qwen3 8B;
- do not apply a contextual POS hard filter;
- use Method A completion for standalone 1-2 character tokens only when they
  are unknown to both the US and British dictionaries;
- leave dictionary-known short words and contraction/hyphen fragments alone.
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
SHORT_WORD_MAX_EDIT_DISTANCE = 2
SHORT_WORD_SCHEMA = {
    "type": "object",
    "properties": {"replacement": {"type": "string"}},
    "required": ["replacement"],
    "additionalProperties": False,
}
SHORT_WORD_ONLY = re.compile(r"^[^\W\d_]+$", re.UNICODE)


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



def _short_edit_distance(left: str, right: str) -> int:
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


def _restore_short_word_case(original: str, replacement: str) -> str:
    if original.isupper():
        return replacement.upper()
    if original[:1].isupper():
        return replacement[:1].upper() + replacement[1:].lower()
    return replacement.lower()


def validate_short_word_completion(
    original: str, replacement: str, spellchecker,
    max_edit_distance: int = SHORT_WORD_MAX_EDIT_DISTANCE,
) -> tuple[str, str | None, int | None]:
    """Validate Method A output against word shape, SCOWL and edit distance."""
    if not isinstance(replacement, str):
        return original, "response_not_string", None
    replacement = replacement.strip()
    if not SHORT_WORD_ONLY.fullmatch(replacement):
        return original, "not_exactly_one_word", None
    normalized = _restore_short_word_case(original, replacement)
    if normalized.casefold() == original.casefold():
        return original, None, 0
    distance = _short_edit_distance(original.casefold(), normalized.casefold())
    if distance < 1 or distance > max_edit_distance:
        return original, "edit_distance_out_of_range", distance
    if not spellchecker.known([normalized.casefold()]):
        return original, "replacement_not_in_scowl_dictionary_union", distance
    return normalized, None, distance


class QwenShortWordCompleter:
    """Qwen Method A: complete one marked short token with minimum edits."""

    def __init__(
        self, model: str = DEFAULT_MODEL, host: str = DEFAULT_HOST,
        timeout: int = DEFAULT_TIMEOUT,
    ) -> None:
        self.model = model
        self.url = host.rstrip("/") + "/api/chat"
        self.timeout = timeout

    def __call__(self, target: dict[str, Any]) -> str:
        observed = target["original"]
        sentence = target["sentence"]
        start = _target_start(sentence, observed, int(target["target_start"]))
        end = start + len(observed)
        marked = sentence[:start] + "⟦" + observed + "⟧" + sentence[end:]
        payload = {
            "model": self.model,
            "stream": False,
            "format": SHORT_WORD_SCHEMA,
            "think": False,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a conservative OCR word-completion engine. Complete only "
                        "the marked short or corrupted word. Prefer the valid word requiring "
                        "the fewest character insertions, deletions or substitutions while "
                        "fitting the sentence. Do not rewrite, normalize or alter any "
                        "surrounding text. Do not replace names, dialect, fictional terms or "
                        "valid unusual words. When uncertain, return the observed word "
                        "unchanged. Return exactly one JSON object with a single string field "
                        "named replacement."
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps({
                        "sentence": marked,
                        "observed_word": observed,
                        "method": "completion",
                        "required_output": {"replacement": "one word only"},
                    }, ensure_ascii=False),
                },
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
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            raise RuntimeError(
                f"Ollama short-word request failed at offset {target['offset']}: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        raw = data.get("message", {}).get("content", "") if isinstance(data, dict) else ""
        match = re.search(r"\{.*?\}", raw, re.S)
        if not match:
            raise ValueError(
                f"Qwen returned no JSON replacement at offset {target['offset']}"
            )
        try:
            parsed = json.loads(match.group(0))
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Qwen returned malformed JSON at offset {target['offset']}"
            ) from exc
        replacement = parsed.get("replacement") if isinstance(parsed, dict) else None
        if not isinstance(replacement, str):
            raise ValueError(
                f"Qwen response lacks string replacement at offset {target['offset']}"
            )
        return replacement


def correct_with_local_qwen(
    text: str,
    spellchecker,
    protected: set[str] | None = None,
    model: str = DEFAULT_MODEL,
    host: str = DEFAULT_HOST,
    timeout: int = DEFAULT_TIMEOUT,
    ranker=None,
    short_word_corrector=None,
) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    """Apply unfiltered Stage B plus dictionary-gated short-word Method A.

    Ordinary 3+ character words use the evaluated candidate-ranking policy.
    Standalone 1-2 character tokens are sent to Method A only if the combined
    US/British dictionary does not recognize the token. Apostrophe and hyphen
    fragments are excluded from both lexical paths.
    """
    from book_text_preprocessing import (
        _WORD, _bounds, _candidates, _is_apostrophe_fragment,
        _is_hyphen_fragment,
    )

    protected_words = {word.casefold() for word in (protected or set())}
    occurrence_contexts: dict[str, list[str]] = {}
    targets: list[dict[str, Any]] = []
    short_targets: list[dict[str, Any]] = []
    short_tokens_dictionary_known = 0
    short_tokens_unknown = 0
    short_fragments_skipped = 0
    tokens_scanned = 0

    for match in _WORD.finditer(text):
        tokens_scanned += 1
        word = match.group()
        start, end = match.start(), match.end()
        is_apostrophe_fragment = _is_apostrophe_fragment(text, start, end)
        is_hyphen_fragment = _is_hyphen_fragment(text, start, end)

        if len(word) < 3:
            if is_apostrophe_fragment or is_hyphen_fragment:
                short_fragments_skipped += 1
                continue
            if word.casefold() in protected_words:
                short_tokens_dictionary_known += 1
                continue
            if spellchecker.known([word.casefold()]):
                short_tokens_dictionary_known += 1
                continue
            sentence_start, sentence_end = _bounds(text, start, end)
            short_targets.append({
                "offset": start,
                "original": word,
                "sentence": text[sentence_start:sentence_end],
                "target_start": start - sentence_start,
            })
            short_tokens_unknown += 1
            continue

        if is_apostrophe_fragment or is_hyphen_fragment:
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
    short_selector = short_word_corrector or QwenShortWordCompleter(
        model, host, timeout
    )
    predictions: list[dict[str, Any]] = []
    decisions: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    short_errors: list[dict[str, Any]] = []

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
                "kind": "ordinary_word_ranker",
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

    for target in short_targets:
        try:
            raw_replacement = short_selector(target)
            replacement, rejection, distance = validate_short_word_completion(
                target["original"], raw_replacement, spellchecker
            )
            decision = {
                **target,
                "method": "qwen3_short_completion",
                "raw_replacement": raw_replacement,
                "replacement": replacement,
                "edit_distance": distance,
                "rejection_reason": rejection,
            }
        except Exception as exc:
            error = {
                "kind": "short_word_completion",
                "offset": target["offset"],
                "original": target["original"],
                "context": target["sentence"],
                "error": f"{type(exc).__name__}: {exc}",
            }
            short_errors.append(error)
            print(
                f"WARNING: Qwen short-word completion failed at offset "
                f"{target['offset']}: {error['error']}; leaving this word unchanged.",
                file=sys.stderr,
            )
            decisions.append({
                **target, "method": "qwen3_short_completion",
                "choice": KEEP, "error": error["error"],
            })
            continue

        decisions.append(decision)
        if replacement.casefold() != target["original"].casefold():
            predictions.append({
                "offset": target["offset"],
                "original": target["original"],
                "replacement": replacement,
                "context": target["sentence"],
                "method": "qwen3_short_completion",
                "edit_distance": distance,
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
        "strategy": "qwen3_unfiltered_stage_b_with_short_completion",
        "model": model,
        "candidate_positions": len(targets),
        "ranker_requests": len(targets),
        "ranker_successful_requests": len(targets) - len(errors),
        "ranker_errors": len(errors),
        "corrections": len(predictions),
        "tokens_scanned": tokens_scanned,
        "short_tokens_dictionary_known_skipped": short_tokens_dictionary_known,
        "short_tokens_unknown_sent_to_qwen": short_tokens_unknown,
        "short_word_completion_requests": len(short_targets),
        "short_word_completion_errors": len(short_errors),
        "short_word_completion_corrections": sum(
            1 for item in predictions
            if item.get("method") == "qwen3_short_completion"
        ),
        "short_word_max_edit_distance": SHORT_WORD_MAX_EDIT_DISTANCE,
        "short_word_dictionary": "SCOWL en_US + en_GB-large union",
        "short_fragments_skipped": short_fragments_skipped,
        "short_word_method": "Method A minimum-edit completion",
        "model_requests_total": len(targets) + len(short_targets),
        "candidate_words_generated": sum(len(item["candidates"]) for item in targets),
        "pos_filter_applied": False,
    }
    return corrected, predictions, {
        **stats,
        "decisions": decisions,
        "errors": errors + short_errors,
    }
