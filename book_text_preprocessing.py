"""Generic preprocessing for extracted book text, independent of quote/dialogue parsing."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable, Optional, Union

PathLike = Union[str, Path]
DEFAULT_VOCABULARY_PATH = Path("Working_files/Book/protected_vocabulary.txt")
MIN_CORRECTABLE_WORD_LENGTH = 5
MIN_FREQUENCY_MARGIN = 3.0

_OPENING_QUOTES = '“‘"\''
_CLOSING_QUOTES = '”’"\''
_OPEN = re.compile(r'(?<=\S)—(?=[' + re.escape(_OPENING_QUOTES) + r'])')
_CLOSE_TEXT = re.compile(r'(?<=[' + re.escape(_CLOSING_QUOTES) + r'])—(?=\S)')
_CLOSE_SPACE = re.compile(r'(?<=[' + re.escape(_CLOSING_QUOTES) + r'])—(?=\s)')
_DASH_OPEN = re.compile(r'—(?=[' + re.escape(_OPENING_QUOTES) + r'])')
_WORD = re.compile(r"(?<![^\W\d_])[^\W\d_]+(?![^\W\d_])", re.UNICODE)
_SENTENCE_END = re.compile(r"[.!?]+(?:[\"'”’)]*)")


def normalize_em_dash_quote_spacing(text):
    """Separate em dashes from immediately adjacent straight/curly quotation marks."""
    text = _OPEN.sub(" — ", text)
    text = _CLOSE_TEXT.sub(" — ", text)
    text = _CLOSE_SPACE.sub(" —", text)
    return _DASH_OPEN.sub("— ", text)


def _one_edit_apart(left, right):
    if left == right or abs(len(left) - len(right)) > 1:
        return False
    if len(left) > len(right):
        left, right = right, left
    i = j = edits = 0
    while i < len(left) and j < len(right):
        if left[i] == right[j]:
            i += 1
            j += 1
            continue
        edits += 1
        if edits > 1:
            return False
        if len(left) == len(right):
            i += 1
            j += 1
        else:
            j += 1
    if j < len(right) or i < len(left):
        edits += 1
    return edits == 1


def _load_vocabulary(vocabulary=None, vocabulary_path=None):
    protected = set()

    def add_lines(lines):
        for line in lines:
            line = line.split("#", 1)[0]
            protected.update(
                word.casefold() for word in re.findall(r"[^\W\d_]+", line, re.UNICODE)
            )

    if isinstance(vocabulary, (str, Path)):
        vocab_path = Path(vocabulary)
        if vocab_path.is_file():
            add_lines(vocab_path.read_text(encoding="utf-8").splitlines())
        else:
            add_lines([str(vocabulary)])
    elif vocabulary is not None:
        add_lines(vocabulary)

    vocab_path = Path(vocabulary_path) if vocabulary_path is not None else DEFAULT_VOCABULARY_PATH
    if vocab_path.is_file():
        add_lines(vocab_path.read_text(encoding="utf-8").splitlines())
    return protected


def _make_spellchecker(spellchecker=None):
    if spellchecker is not None:
        return spellchecker
    try:
        from spellchecker import SpellChecker
    except ImportError as exc:
        raise RuntimeError(
            "Typo correction requires pyspellchecker; install pyspellchecker==0.8.4."
        ) from exc
    return SpellChecker(language="en", distance=1)


def _sentence_context(text, start, end):
    left = 0
    for match in _SENTENCE_END.finditer(text, 0, start):
        left = match.end()
    right_match = _SENTENCE_END.search(text, end)
    right = right_match.end() if right_match else len(text)
    return text[left:right].strip()


def correct_obvious_typos(text, vocabulary=None, vocabulary_path=None, spellchecker=None):
    """Correct conservative, high-confidence English spelling candidates.

    Only lowercase alphabetic words of at least five characters are considered.
    Replacements must be one edit away; the most frequent candidate must be at
    least three times as common as the runner-up. Ambiguous candidates, short
    words, capitalized/mixed-case words and protected vocabulary are preserved.
    """
    protected = _load_vocabulary(vocabulary, vocabulary_path)
    spell = _make_spellchecker(spellchecker)
    corrections, output, cursor = [], [], 0

    for match in _WORD.finditer(text):
        word = match.group(0)
        output.append(text[cursor:match.start()])
        replacement = word

        if (len(word) >= MIN_CORRECTABLE_WORD_LENGTH
                and word == word.lower()
                and word.casefold() not in protected
                and not spell.known([word])):
            ranked = []
            for candidate in (spell.candidates(word) or set()):
                candidate = str(candidate)
                if (candidate == word or candidate != candidate.lower()
                        or not candidate.isalpha() or not _one_edit_apart(word, candidate)):
                    continue
                frequency = float(spell.word_usage_frequency(candidate) or 0.0)
                ranked.append((frequency, candidate))
            ranked.sort(key=lambda item: (-item[0], item[1]))
            if ranked:
                best_frequency, best_candidate = ranked[0]
                runner_up = ranked[1][0] if len(ranked) > 1 else 0.0
                if best_frequency > 0 and (
                    runner_up == 0.0 or best_frequency >= MIN_FREQUENCY_MARGIN * runner_up
                ):
                    replacement = best_candidate

        if replacement != word:
            corrections.append({
                "original": word,
                "replacement": replacement,
                "offset": match.start(),
                "context": _sentence_context(text, match.start(), match.end()),
            })
        output.append(replacement)
        cursor = match.end()

    output.append(text[cursor:])
    return "".join(output), corrections


def preprocess_book_text(text, vocabulary=None, vocabulary_path=None, spellchecker=None):
    normalized = normalize_em_dash_quote_spacing(text)
    corrected, corrections = correct_obvious_typos(
        normalized, vocabulary=vocabulary,
        vocabulary_path=vocabulary_path, spellchecker=spellchecker,
    )
    dash_changes = (
        sum(1 for _ in _OPEN.finditer(text))
        + sum(1 for _ in _CLOSE_TEXT.finditer(text))
        + sum(1 for _ in _CLOSE_SPACE.finditer(text))
    )
    return corrected, {
        "schema_version": 1,
        "dash_quote_spacing_changes": dash_changes,
        "typo_corrections": corrections,
    }


def _write_report(report, destination, report_path=None):
    report_file = Path(report_path) if report_path is not None else Path(
        str(destination) + ".preprocessing.json"
    )
    report_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report_file


def preprocess_book_file(input_path, output_path=None, vocabulary=None,
                         vocabulary_path=None, spellchecker=None, report_path=None):
    source = Path(input_path)
    destination = Path(output_path) if output_path is not None else source
    processed, report = preprocess_book_text(
        source.read_text(encoding="utf-8"), vocabulary=vocabulary,
        vocabulary_path=vocabulary_path, spellchecker=spellchecker,
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as handle:
        handle.write(processed)
    report["source"] = str(source)
    report["output"] = str(destination)
    report_file = _write_report(report, destination, report_path)
    report["report_path"] = str(report_file)
    return report


def prepare_chapter_book_text(text, output_path="Working_files/Book/Chapter_Book.txt",
                              vocabulary=None, vocabulary_path=None, spellchecker=None):
    destination = Path(output_path)
    processed, report = preprocess_book_text(
        text, vocabulary=vocabulary,
        vocabulary_path=vocabulary_path, spellchecker=spellchecker,
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as handle:
        handle.write(processed)
    report["source"] = "<extracted text>"
    report["output"] = str(destination)
    _write_report(report, destination)
    return str(destination)


def prepare_chapter_book_file(source_path, output_path="Working_files/Book/Chapter_Book.txt",
                              vocabulary=None, vocabulary_path=None, spellchecker=None):
    source = Path(source_path)
    return prepare_chapter_book_text(
        source.read_text(encoding="utf-8"), output_path=output_path,
        vocabulary=vocabulary, vocabulary_path=vocabulary_path,
        spellchecker=spellchecker,
    )
