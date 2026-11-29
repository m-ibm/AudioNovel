"""Token-budgeted, sentence-preserving XTTS chunk planning."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

TokenCounter = Callable[[str], int]


def split_oversized_sentence(sentence: str, token_count: TokenCounter, max_tokens: int) -> list[str]:
    """Split an over-budget sentence at word boundaries without exceeding the cap."""
    words = str(sentence or "").split()
    if not words:
        return []
    result: list[str] = []
    current: list[str] = []
    for word in words:
        candidate = " ".join((*current, word))
        if token_count(candidate) <= max_tokens:
            current.append(word)
            continue
        if not current or token_count(word) > max_tokens:
            raise ValueError(f"A single word exceeds the XTTS token budget ({max_tokens}): {word!r}")
        result.append(" ".join(current))
        current = [word]
    if current:
        result.append(" ".join(current))
    return result


def greedy_token_chunks(sentences: Sequence[str], token_count: TokenCounter, max_tokens: int = 350) -> list[str]:
    """Greedily pack complete sentences; split only an individually oversized sentence."""
    if max_tokens < 1:
        raise ValueError("max_tokens must be positive")
    chunks: list[str] = []
    current = ""
    for raw_sentence in sentences:
        sentence = str(raw_sentence or "").strip()
        if not sentence:
            continue
        candidate = f"{current} {sentence}".strip() if current else sentence
        if token_count(candidate) <= max_tokens:
            current = candidate
            continue
        if current:
            chunks.append(current)
            current = ""
        if token_count(sentence) <= max_tokens:
            current = sentence
            continue
        pieces = split_oversized_sentence(sentence, token_count, max_tokens)
        if pieces:
            chunks.extend(pieces[:-1])
            current = pieces[-1]
    if current:
        chunks.append(current)
    for chunk in chunks:
        count = token_count(chunk)
        if count > max_tokens:
            raise RuntimeError(f"Chunk planner produced {count} tokens, above the {max_tokens}-token cap")
    return chunks


def padded_text_if_fits(source_text: str, padding_text: str, token_count: TokenCounter, max_tokens: int) -> tuple[str, bool, int]:
    """Return padded text only when padding itself remains inside the XTTS token cap."""
    candidate = f"{source_text.rstrip()} {padding_text.strip()}".strip()
    count = token_count(candidate)
    if count <= max_tokens:
        return candidate, True, count
    return source_text, False, token_count(source_text)


def punctuation_pause_ms(text: str) -> int:
    """Target total inter-chunk pause from the punctuation at the preceding boundary."""
    value = str(text or "").rstrip()
    if value.endswith(("…", "...")):
        return 480
    if value.endswith(("?", "!")):
        return 400
    if value.endswith("."):
        return 320
    if value.endswith((";", ":")):
        return 240
    if value.endswith(","):
        return 180
    return 160  # emergency split inside an overlong sentence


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
