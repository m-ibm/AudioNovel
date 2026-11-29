"""Token- and character-budgeted, sentence-preserving XTTS chunk planning."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

TokenCounter = Callable[[str], int]


def _fits(text: str, token_count: TokenCounter, max_tokens: int, max_chars: int | None) -> bool:
    return token_count(text) <= max_tokens and (max_chars is None or len(text.strip()) <= max_chars)


def split_oversized_sentence(
    sentence: str, token_count: TokenCounter, max_tokens: int, max_chars: int | None = None
) -> list[str]:
    """Split an over-budget sentence at word boundaries without exceeding either cap."""
    words = str(sentence or "").split()
    if not words:
        return []
    result: list[str] = []
    current: list[str] = []
    for word in words:
        candidate = " ".join((*current, word))
        if _fits(candidate, token_count, max_tokens, max_chars):
            current.append(word)
            continue
        if not current or not _fits(word, token_count, max_tokens, max_chars):
            limits = f"{max_tokens} tokens" + (f" and {max_chars} characters" if max_chars is not None else "")
            raise ValueError(f"A single word exceeds the XTTS chunk budget ({limits}): {word!r}")
        result.append(" ".join(current))
        current = [word]
    if current:
        result.append(" ".join(current))
    return result


def greedy_token_chunks(
    sentences: Sequence[str], token_count: TokenCounter, max_tokens: int = 350,
    max_chars: int | None = None,
) -> list[str]:
    """Greedily pack complete sentences; split oversized sentences at word boundaries."""
    if max_tokens < 1:
        raise ValueError("max_tokens must be positive")
    if max_chars is not None and max_chars < 1:
        raise ValueError("max_chars must be positive")
    chunks: list[str] = []
    current = ""
    for raw_sentence in sentences:
        sentence = str(raw_sentence or "").strip()
        if not sentence:
            continue
        candidate = f"{current} {sentence}".strip() if current else sentence
        if _fits(candidate, token_count, max_tokens, max_chars):
            current = candidate
            continue
        if current:
            chunks.append(current)
            current = ""
        if _fits(sentence, token_count, max_tokens, max_chars):
            current = sentence
            continue
        pieces = split_oversized_sentence(sentence, token_count, max_tokens, max_chars)
        if pieces:
            chunks.extend(pieces[:-1])
            current = pieces[-1]
    if current:
        chunks.append(current)
    for chunk in chunks:
        if not _fits(chunk, token_count, max_tokens, max_chars):
            raise RuntimeError("Chunk planner produced text above an XTTS token or character budget")
    return chunks


def padded_text_if_fits(
    source_text: str, padding_text: str, token_count: TokenCounter, max_tokens: int,
    max_chars: int | None = None,
) -> tuple[str, bool, int]:
    """Return padded text only when it remains inside both XTTS input budgets."""
    candidate = f"{source_text.rstrip()} {padding_text.strip()}".strip()
    count = token_count(candidate)
    if _fits(candidate, token_count, max_tokens, max_chars):
        return candidate, True, count
    return source_text, False, token_count(source_text)


def punctuation_pause_ms(text: str, pause_durations: dict[str, int] | None = None) -> int:
    """Target total inter-chunk pause from configured preceding-boundary punctuation."""
    pauses = pause_durations or {
        "ellipsis": 480, "question": 400, "exclamation": 400, "period": 320,
        "semicolon": 240, "colon": 240, "comma": 180, "fallback": 160,
    }
    value = str(text or "").rstrip()
    if value.endswith(("…", "...")): return pauses["ellipsis"]
    if value.endswith("?"): return pauses["question"]
    if value.endswith("!"): return pauses["exclamation"]
    if value.endswith("."): return pauses["period"]
    if value.endswith(";"): return pauses["semicolon"]
    if value.endswith(":"): return pauses["colon"]
    if value.endswith(","): return pauses["comma"]
    return pauses["fallback"]


def trim_trailing_silence(waveform: Any, sample_rate: int, keep_ms: int = 80, threshold: float = 0.003):
    """Remove near-silence after the last active sample, retaining a short natural tail."""
    if waveform.ndim != 2 or waveform.shape[1] == 0:
        return waveform
    active = (waveform.abs().amax(dim=0) > threshold).nonzero(as_tuple=False)
    if active.numel() == 0:
        return waveform
    last_active = int(active[-1, 0].item()) + 1
    keep_frames = max(1, round(sample_rate * keep_ms / 1000))
    end = min(waveform.shape[1], last_active + keep_frames)
    return waveform[:, :end]
