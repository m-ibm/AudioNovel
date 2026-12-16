"""Generic extracted-book normalization and conservative OCR typo correction."""
from __future__ import annotations
import json
import os
import re
import sys
from pathlib import Path

DEFAULT_VOCABULARY_PATH = None  # No book-specific vocabulary is loaded automatically.
DEFAULT_SPACY_MODEL = "en_core_web_sm"
def _environment_flag(name, default=False):
    """Read a conventional boolean environment variable without guessing."""
    value = os.environ.get(name)
    if value is None:
        return bool(default)
    normalized = value.strip().casefold()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off", ""}:
        return False
    raise ValueError(
        f"{name} must be one of 1/0, true/false, yes/no, or on/off; "
        f"got {value!r}"
    )


DEFAULT_ERROR_CHECKING = False
DEFAULT_QWEN_MODEL = "qwen3:8b"
DEFAULT_QWEN_HOST = "http://127.0.0.1:11434"
MIN_CORRECTABLE_WORD_LENGTH = 3
_OPEN_QUOTES = '“‘"\''
_CLOSE_QUOTES = '”’"\''
_APOSTROPHES = frozenset(("'", "’", "‘"))
_HYPHENS = frozenset(("-", "‐", "‑", "\u00ad"))
_OPEN = re.compile(r'(?<=\S)—(?=[' + re.escape(_OPEN_QUOTES) + r'])')
_CLOSE_TEXT = re.compile(r'(?<=[' + re.escape(_CLOSE_QUOTES) + r'])—(?=\S)')
_CLOSE_SPACE = re.compile(r'(?<=[' + re.escape(_CLOSE_QUOTES) + r'])—(?=\s)')
_DASH_OPEN = re.compile(r'—(?=[' + re.escape(_OPEN_QUOTES) + r'])')
_WORD = re.compile(r"(?<![^\W\d_])[^\W\d_]+(?![^\W\d_])", re.UNICODE)
_SENTENCE_END = re.compile(r"[.!?]+(?:[\"'”’)]*)")
_SUBJECT = {"i", "you", "we", "they", "he", "she", "it", "who", "what"}
_VERB_SELECTORS = {"can", "could", "may", "might", "must", "shall", "should", "will", "would", "do", "does", "did", "don't", "doesn't", "didn't"}
_DETERMINERS = {"a", "an", "the", "this", "that", "these", "those", "each", "every", "some", "any", "no", "another", "my", "your", "his", "her", "its", "our", "their"}
_PREPOSITIONS = set("about above across after against among around at before behind below beneath beside between by despite down during for from in inside into near of off on onto out outside over past since through throughout to toward under until up upon with within without".split())
_DEGREE = {"very", "quite", "rather", "too", "so", "more", "most", "less", "least"}


def normalize_em_dash_quote_spacing(text):
    """Separate em dashes from immediately adjacent straight/curly quotation marks."""
    text = _OPEN.sub(" — ", text)
    text = _CLOSE_TEXT.sub(" — ", text)
    text = _CLOSE_SPACE.sub(" —", text)
    return _DASH_OPEN.sub("— ", text)


def _one_edit_apart(a, b):
    if a == b or abs(len(a) - len(b)) > 1: return False
    if len(a) > len(b): a, b = b, a
    i = j = edits = 0
    while i < len(a) and j < len(b):
        if a[i] == b[j]: i += 1; j += 1; continue
        edits += 1
        if edits > 1: return False
        if len(a) == len(b): i += 1
        j += 1
    if i < len(a) or j < len(b): edits += 1
    return edits == 1


def _load_vocabulary(vocabulary=None, vocabulary_path=None):
    protected = set()
    def add(lines):
        for line in lines:
            protected.update(w.casefold() for w in re.findall(r"[^\W\d_]+", line.split("#", 1)[0], re.UNICODE))
    if isinstance(vocabulary, (str, Path)):
        p = Path(vocabulary)
        add(p.read_text(encoding="utf-8").splitlines() if p.is_file() else [str(vocabulary)])
    elif vocabulary is not None: add(vocabulary)
    # A vocabulary is opt-in only. Never auto-load a book-specific terminology file:
    # the correction workflow must work without someone having read the book.
    p = Path(vocabulary_path) if vocabulary_path is not None else None
    if p is not None and p.is_file(): add(p.read_text(encoding="utf-8").splitlines())
    return protected


class DictionaryUnionSpellChecker:
    """One spelling interface backed by both US and British SCOWL word lists."""

    def __init__(self, checkers):
        if not checkers:
            raise ValueError("At least one spelling dictionary is required.")
        self.checkers = tuple(checkers)

    def known(self, words):
        result = set()
        for checker in self.checkers:
            result.update(checker.known(words))
        return result

    def candidates(self, word):
        result = set()
        for checker in self.checkers:
            result.update(checker.candidates(word) or set())
        return result


def _spellchecker(injected=None):
    if injected is not None:
        return injected
    try:
        from spellchecker import SpellChecker
    except ImportError as exc:
        raise RuntimeError("Typo correction requires pyspellchecker==0.8.4.") from exc

    dictionary_dir = Path(__file__).resolve().parent / "dictionaries"
    dictionary_paths = (dictionary_dir / "en_US.txt", dictionary_dir / "en_GB-large.txt")
    missing = [str(path) for path in dictionary_paths if not path.is_file()]
    if missing:
        raise RuntimeError("The US and British SCOWL dictionaries are required. Missing: " + ", ".join(missing))

    checkers = []
    for path in dictionary_paths:
        checker = SpellChecker(language=None, distance=1)
        checker.word_frequency.load_text_file(str(path))
        checkers.append(checker)
    return DictionaryUnionSpellChecker(checkers)


def _is_apostrophe_fragment(text, start, end):
    """Identify tokenizer fragments on either side of an internal apostrophe."""
    if start >= 2 and text[start - 1] in _APOSTROPHES and text[start - 2].isalpha():
        return True
    if (end + 1 < len(text) and text[end] in _APOSTROPHES
            and end > 0 and text[end - 1].isalpha() and text[end + 1].isalpha()):
        return True
    return False


def _is_hyphen_fragment(text, start, end):
    """Identify alphabetic pieces of a hyphenated compound.

    Candidate correction of one fragment in a compound can destroy a valid
    expression (bric-a-brac, describ-able, glad-handers). Leave the entire
    compound unchanged for a later compound-aware pass.
    """
    return (
        (start > 0 and text[start - 1] in _HYPHENS)
        or (end < len(text) and text[end] in _HYPHENS)
    )

def _pos_tagger(injected=None, model=DEFAULT_SPACY_MODEL):
    if injected is not None: return injected
    try:
        import spacy
        return spacy.load(model, disable=["ner"])
    except (ImportError, OSError) as exc:
        raise RuntimeError("Stage A requires spaCy and en_core_web_sm (already listed in project requirements).") from exc


def _pipe(nlp, texts, batch=64):
    return list(nlp.pipe(texts, batch_size=batch)) if hasattr(nlp, "pipe") else [nlp(t) for t in texts]


def _bounds(text, start, end):
    left = 0
    for m in _SENTENCE_END.finditer(text, 0, start): left = m.end()
    m = _SENTENCE_END.search(text, end)
    return left, m.end() if m else len(text)


def _context(text, start, end):
    a, b = _bounds(text, start, end)
    return text[a:b].strip()


def _token_at(doc, pos):
    for i, token in enumerate(doc):
        if getattr(token, "idx", None) is not None and token.idx <= pos < token.idx + len(token.text): return i, token
    return None, None


def _expected_pos(doc, i):
    prevtok = doc[i - 1] if i > 0 else None
    prev2 = doc[i - 2] if i > 1 else None
    if prevtok is None: return set()
    prev = prevtok.text.casefold()
    p2 = prev2.text.casefold() if prev2 is not None else ""
    if prev in _SUBJECT or prev in _VERB_SELECTORS: return {"VERB"}
    if prev in _DEGREE: return {"ADJ", "ADV"}
    if prev in _DETERMINERS: return {"NOUN", "ADJ"}
    if prev == "to":
        tag = getattr(prevtok, "tag_", "")
        if tag == "TO": return {"VERB"}
        if tag == "IN": return {"NOUN", "PROPN", "PRON"}
        return set()
    if prev in _PREPOSITIONS: return {"NOUN", "PROPN", "PRON"}
    if prev in {"and", "or", "but"} and p2 in _SUBJECT: return {"VERB"}
    dep = getattr(doc[i], "dep_", "")
    if dep in {"nsubj", "nsubjpass", "dobj", "obj", "pobj", "attr", "dative"}: return {"NOUN", "PROPN", "PRON"}
    if dep in {"amod", "acomp"}: return {"ADJ"}
    if dep == "advmod": return {"ADV"}
    if dep in {"ROOT", "conj", "ccomp", "xcomp", "advcl", "relcl"}: return {"VERB"}
    return set()


def _candidates(word, spell):
    if len(word) < MIN_CORRECTABLE_WORD_LENGTH or word != word.lower() or spell.known([word]): return []
    return sorted({str(c) for c in (spell.candidates(word) or set())
                   if str(c) != word and str(c) == str(c).lower() and str(c).isalpha()
                   and _one_edit_apart(word, str(c))})


def _correct_stage_a(text, vocabulary=None, vocabulary_path=None, spellchecker=None,
                     pos_tagger=None, spacy_model=DEFAULT_SPACY_MODEL, batch_size=64):
    protected, spell = _load_vocabulary(vocabulary, vocabulary_path), _spellchecker(spellchecker)
    entries, stats = [], {"tokens_scanned": 0, "unknown_tokens_considered": 0,
        "short_unknown_tokens_considered": 0, "candidate_words_generated": 0,
        "tokens_with_context_pos": 0, "tokens_with_one_pos_candidate": 0,
        "ambiguous_after_pos_filter": 0, "no_context_pos": 0,
        "apostrophe_fragments_skipped": 0, "hyphenated_fragments_skipped": 0}
    for m in _WORD.finditer(text):
        stats["tokens_scanned"] += 1
        word = m.group()
        if _is_apostrophe_fragment(text, m.start(), m.end()):
            stats["apostrophe_fragments_skipped"] += 1
            continue
        if _is_hyphen_fragment(text, m.start(), m.end()):
            stats["hyphenated_fragments_skipped"] += 1
            continue
        if word != word.lower() or word.casefold() in protected: continue
        candidates = _candidates(word, spell)
        if not candidates: continue
        stats["unknown_tokens_considered"] += 1
        if len(word) < 5: stats["short_unknown_tokens_considered"] += 1
        stats["candidate_words_generated"] += len(candidates)
        a, b = _bounds(text, m.start(), m.end())
        sentence = text[a:b]
        entries.append({"word": word, "start": m.start(), "end": m.end(), "sentence": sentence,
                        "relative_start": m.start() - a, "candidates": candidates})
    if not entries: return text, [], stats
    nlp = _pos_tagger(pos_tagger, spacy_model)
    sentences = list(dict.fromkeys(e["sentence"] for e in entries))
    docs = dict(zip(sentences, _pipe(nlp, sentences, batch_size)))
    variants = []
    for e in entries:
        doc = docs[e["sentence"]]
        i, _ = _token_at(doc, e["relative_start"])
        expected = _expected_pos(doc, i) if i is not None else set()
        if not expected: stats["no_context_pos"] += 1; continue
        stats["tokens_with_context_pos"] += 1
        for candidate in e["candidates"]:
            at = e["relative_start"]
            variants.append((e, candidate, expected, e["sentence"][:at] + candidate + e["sentence"][at + len(e["word"]):], at))
    vdocs = _pipe(nlp, [v[3] for v in variants], batch_size)
    compatible = {}
    for (e, candidate, expected, _, at), doc in zip(variants, vdocs):
        _, token = _token_at(doc, at)
        if token is None or token.idx != at or token.text.casefold() != candidate: continue
        if token.pos_ in expected: compatible.setdefault((e["start"], e["end"]), []).append((candidate, sorted(expected)))
    replacements = {}
    for e in entries:
        candidates = compatible.get((e["start"], e["end"]), [])
        if len(candidates) == 1:
            stats["tokens_with_one_pos_candidate"] += 1
            replacements[(e["start"], e["end"])] = candidates[0]
        elif len(candidates) > 1: stats["ambiguous_after_pos_filter"] += 1
    corrections = []
    for m in _WORD.finditer(text):
        r = replacements.get((m.start(), m.end()))
        if r:
            corrections.append({"original": m.group(), "replacement": r[0], "offset": m.start(),
                                "context": _context(text, m.start(), m.end()), "expected_pos": r[1]})
    if not corrections: return text, [], stats
    by_offset = {(c["offset"], len(c["original"])): c["replacement"] for c in corrections}
    pieces, cursor = [], 0
    for m in _WORD.finditer(text):
        pieces.extend((text[cursor:m.start()], by_offset.get((m.start(), len(m.group())), m.group())))
        cursor = m.end()
    pieces.append(text[cursor:])
    return "".join(pieces), corrections, stats


def correct_obvious_typos(text, vocabulary=None, vocabulary_path=None, spellchecker=None,
                           pos_tagger=None, spacy_model=DEFAULT_SPACY_MODEL):
    """Stage A: correct unknown 3+ character words only with a unique contextual POS match.

    Valid-word substitutions (e.g. ``form`` for ``from``) are out of scope: known
    dictionary words are not examined. See the preprocessing report limitation.
    """
    corrected, changes, _ = _correct_stage_a(text, vocabulary, vocabulary_path, spellchecker, pos_tagger, spacy_model)
    return corrected, changes


def _run_selected_correction_strategy(
    text, vocabulary=None, vocabulary_path=None, spellchecker=None,
    pos_tagger=None, spacy_model=DEFAULT_SPACY_MODEL,
    correction_strategy=None, qwen_model=DEFAULT_QWEN_MODEL,
    qwen_host=DEFAULT_QWEN_HOST, qwen_timeout=120, qwen_ranker=None,
    error_checking=None,
):
    """Run optional Qwen error checking; never fall back to weak Stage A.

    Error checking is opt-in through VOXNOVEL_ERROR_CHECKING=1. Passing an
    explicit correction_strategy is also an intentional programmatic override.
    If Qwen is requested but unavailable, the text is returned unchanged and
    the user is told how to install/start Ollama.
    """
    enabled = (
        _environment_flag("VOXNOVEL_ERROR_CHECKING", DEFAULT_ERROR_CHECKING)
        if error_checking is None else bool(error_checking)
    )
    requested = correction_strategy
    if requested is None:
        requested = "qwen_unfiltered" if enabled else "disabled"
    requested = str(requested).strip().lower()
    if requested == "auto":
        # Backwards-compatible spelling, but "auto" now means Qwen only:
        # there is deliberately no Stage A fallback.
        requested = "qwen_unfiltered" if enabled else "disabled"

    if requested not in {"disabled", "stage_a", "qwen_unfiltered"}:
        raise ValueError(
            "correction_strategy must be 'disabled', 'stage_a', or "
            "'qwen_unfiltered'"
        )

    if requested == "disabled":
        return text, [], {
            "strategy": "disabled",
            "requested_strategy": "disabled",
            "fallback_reason": None,
            "stats": {
                "enabled": False,
                "reason": "Error checking is disabled. Set "
                          "VOXNOVEL_ERROR_CHECKING=1 to enable it.",
            },
            "decisions": [],
            "errors": [],
        }

    if requested == "stage_a":
        corrected, changes, stats = _correct_stage_a(
            text, vocabulary, vocabulary_path, spellchecker,
            pos_tagger, spacy_model,
        )
        return corrected, changes, {
            "strategy": "stage_a",
            "requested_strategy": requested,
            "fallback_reason": None,
            "stats": stats,
            "decisions": [],
            "errors": [],
        }

    if qwen_ranker is None:
        from local_qwen_correction import (
            QwenOllamaRanker, ollama_model_available,
            correct_with_local_qwen,
        )
        available, reason = ollama_model_available(
            qwen_model, qwen_host, timeout=2.0
        )
        if not available:
            warning = (
                "WARNING: book error checking is enabled, but the local Qwen "
                f"model {qwen_model!r} is unavailable ({reason}). No typo "
                "correction will be attempted; dash/quote spacing normalization is retained, " 
                "and all other text is left unchanged. "
                "There is no Stage A fallback. Install Ollama from "
                "https://ollama.com/download, start Ollama, then run "
                f"'ollama pull {qwen_model}'."
            )
            print(warning, file=sys.stderr)
            return text, [], {
                "strategy": "qwen_unavailable",
                "requested_strategy": requested,
                "fallback_reason": reason,
                "stats": {
                    "enabled": True,
                    "model": qwen_model,
                    "qwen_available": False,
                    "reason": reason,
                },
                "decisions": [],
                "errors": [],
            }
        ranker = QwenOllamaRanker(qwen_model, qwen_host, qwen_timeout)
    else:
        from local_qwen_correction import correct_with_local_qwen
        ranker = qwen_ranker

    protected = _load_vocabulary(vocabulary, vocabulary_path)
    spell = _spellchecker(spellchecker)
    corrected, changes, details = correct_with_local_qwen(
        text, spell, protected, qwen_model, qwen_host, qwen_timeout, ranker
    )
    stats = {
        key: value for key, value in details.items()
        if key not in {"decisions", "errors"}
    }
    return corrected, changes, {
        "strategy": "qwen_unfiltered",
        "requested_strategy": requested,
        "fallback_reason": None,
        "stats": stats,
        "decisions": details.get("decisions", []),
        "errors": details.get("errors", []),
    }


def preprocess_book_text(
    text, vocabulary=None, vocabulary_path=None, spellchecker=None,
    pos_tagger=None, spacy_model=DEFAULT_SPACY_MODEL,
    correction_strategy=None, qwen_model=DEFAULT_QWEN_MODEL,
    qwen_host=DEFAULT_QWEN_HOST, qwen_timeout=120, qwen_ranker=None,
    error_checking=None,
):
    normalized = normalize_em_dash_quote_spacing(text)
    corrected, changes, selected = _run_selected_correction_strategy(
        normalized, vocabulary, vocabulary_path, spellchecker,
        pos_tagger, spacy_model, correction_strategy,
        qwen_model, qwen_host, qwen_timeout, qwen_ranker, error_checking,
    )
    dash_count = sum(
        1 for pattern in (_OPEN, _CLOSE_TEXT, _CLOSE_SPACE)
        for _ in pattern.finditer(text)
    )
    report = {
        "schema_version": 4,
        "correction_strategy": selected["strategy"],
        "requested_correction_strategy": selected["requested_strategy"],
        "correction_fallback_reason": selected["fallback_reason"],
        "error_checking_enabled": selected["strategy"] not in {"disabled"},
        "qwen_model": qwen_model if selected["strategy"] in {
            "qwen_unfiltered", "qwen_unavailable"
        } else None,
        "dash_quote_spacing_changes": dash_count,
        "typo_corrections": changes,
        "typo_correction_stats": selected["stats"],
        "typo_correction_decisions": selected["decisions"],
        "typo_correction_errors": selected["errors"],
        "limitations": {
            "valid_word_substitution_errors": (
                "Not attempted in the ordinary 3+ character Stage B path. "
                "Dictionary-known source words are not candidate-ranked."
            ),
            "short_word_errors": (
                "When Qwen error checking is enabled, standalone 1-2 character "
                "tokens are sent through Method A only when neither the US nor "
                "British dictionary recognizes the token. Dictionary-known short "
                "words are skipped. Apostrophe and hyphen fragments remain on "
                "their separate handling path."
            ),
            "contractions_and_hyphenated_fragments": (
                "Apostrophe and hyphen fragments remain unchanged. The tested "
                "contraction POS repair accepted zero cases and is not enabled."
            ),
            "pos_filtering": (
                "No contextual POS hard filter is applied in the production Qwen "
                "path; both POS-filtered experiments performed worse than the "
                "unfiltered baseline."
            ),
        },
    }
    return corrected, report


def _write_report(report, destination, report_path=None):
    path = Path(report_path) if report_path is not None else Path(str(destination) + ".preprocessing.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def preprocess_book_file(
    input_path, output_path=None, vocabulary=None, vocabulary_path=None,
    spellchecker=None, report_path=None, pos_tagger=None,
    spacy_model=DEFAULT_SPACY_MODEL, correction_strategy=None,
    qwen_model=DEFAULT_QWEN_MODEL, qwen_host=DEFAULT_QWEN_HOST,
    qwen_timeout=120, qwen_ranker=None, error_checking=None,
):
    source = Path(input_path)
    destination = Path(output_path) if output_path is not None else source
    processed, report = preprocess_book_text(
        source.read_text(encoding="utf-8"), vocabulary, vocabulary_path,
        spellchecker, pos_tagger, spacy_model, correction_strategy,
        qwen_model, qwen_host, qwen_timeout, qwen_ranker, error_checking,
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(processed, encoding="utf-8", newline="")
    report.update({"source": str(source), "output": str(destination)})
    report["report_path"] = str(_write_report(report, destination, report_path))
    return report


def prepare_chapter_book_text(
    text, output_path="Working_files/Book/Chapter_Book.txt",
    vocabulary=None, vocabulary_path=None, spellchecker=None,
    pos_tagger=None, spacy_model=DEFAULT_SPACY_MODEL,
    correction_strategy=None, qwen_model=DEFAULT_QWEN_MODEL,
    qwen_host=DEFAULT_QWEN_HOST, qwen_timeout=120, qwen_ranker=None,
    error_checking=None,
):
    destination = Path(output_path)
    processed, report = preprocess_book_text(
        text, vocabulary, vocabulary_path, spellchecker, pos_tagger,
        spacy_model, correction_strategy, qwen_model, qwen_host,
        qwen_timeout, qwen_ranker, error_checking,
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(processed, encoding="utf-8", newline="")
    report.update({"source": "<extracted text>", "output": str(destination)})
    _write_report(report, destination)
    return str(destination)


def prepare_chapter_book_file(
    source_path, output_path="Working_files/Book/Chapter_Book.txt",
    vocabulary=None, vocabulary_path=None, spellchecker=None,
    pos_tagger=None, spacy_model=DEFAULT_SPACY_MODEL,
    correction_strategy=None, qwen_model=DEFAULT_QWEN_MODEL,
    qwen_host=DEFAULT_QWEN_HOST, qwen_timeout=120, qwen_ranker=None,
    error_checking=None,
):
    source = Path(source_path)
    return prepare_chapter_book_text(
        source.read_text(encoding="utf-8"), output_path, vocabulary,
        vocabulary_path, spellchecker, pos_tagger, spacy_model,
        correction_strategy, qwen_model, qwen_host, qwen_timeout,
        qwen_ranker, error_checking,
    )
