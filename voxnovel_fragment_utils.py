"""Small dependency-free helpers for incremental audio fragment handling."""
from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path


_OPENING_MARKS = frozenset("“‘«‹([{（「『")


def merge_punctuation_fragments(fragments: Iterable[str]) -> list[str]:
    """Keep punctuation-only tokens attached to speech, never as audio fragments.

    Leading formatting markers are discarded. Standalone opening quotation/
    bracket marks are carried forward to the next spoken fragment; other
    punctuation-only tokens are appended to the preceding spoken fragment.
    """
    merged: list[str] = []
    pending_prefix = ""

    for fragment in fragments:
        part = str(fragment or "").strip()
        if not part:
            continue

        if any(character.isalnum() for character in part):
            merged.append(pending_prefix + part)
            pending_prefix = ""
        elif all(character in _OPENING_MARKS for character in part):
            pending_prefix += part
        elif merged:
            # Closing quotes, ellipses, and standalone markup stay on the
            # preceding speech fragment, avoiding a zero-character alignment.
            merged[-1] += part
        # A leading non-opening punctuation/markup token has no spoken content
        # and is intentionally omitted.

    return merged
