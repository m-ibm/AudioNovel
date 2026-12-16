"""Lexical POS compatibility filter for the separate Stage B experiment.

Candidates are looked up once in WordNet. The source sentence is POS-tagged once;
candidate words are not substituted into and re-tagged in the sentence.
"""
from __future__ import annotations

from collections import Counter
from typing import Callable, Iterable

CONTEXT_POS = {"NOUN", "PROPN", "PRON", "VERB", "ADJ", "ADV"}

TAG_TO_POS = {
    "NN": "NOUN", "NNS": "NOUN", "NNP": "PROPN", "NNPS": "PROPN",
    "VB": "VERB", "VBD": "VERB", "VBG": "VERB", "VBN": "VERB",
    "VBP": "VERB", "VBZ": "VERB", "MD": "VERB", "JJ": "ADJ", "JJR": "ADJ",
    "JJS": "ADJ", "RB": "ADV", "RBR": "ADV", "RBS": "ADV",
    "PRP": "PRON", "PRP$": "PRON", "WP": "PRON", "WP$": "PRON",
}


WORDNET_TO_SPACY = {
    "n": "NOUN",
    "v": "VERB",
    "a": "ADJ",
    "s": "ADJ",
    "r": "ADV",
}


def wordnet_pos_options(word: str, wordnet=None) -> set[str]:
    """Return lexical POS options for a word, using WordNet synsets.

    WordNet location terms are distinguished by lemma capitalization: place
    names such as Italy map to PROPN, while common nouns such as city map to
    NOUN. Unknown words return an empty set and are retained by the filter
    rather than being discarded on incomplete lexical evidence.
    """
    if wordnet is None:
        from nltk.corpus import wordnet as wordnet
    options = set()
    for synset in wordnet.synsets(word.casefold()):
        pos = synset.pos()
        mapped = WORDNET_TO_SPACY.get(pos)
        if mapped == "NOUN" and synset.lexname() == "noun.location":
            # WordNet uses the noun POS for both common locations and place
            # names. Preserve its lemma's capitalization to distinguish proper
            # names (Italy -> PROPN) from ordinary nouns (city -> NOUN).
            matching_lemmas = [
                lemma.name() for lemma in synset.lemmas()
                if lemma.name().casefold() == word.casefold()
            ]
            if any(name[:1].isupper() for name in matching_lemmas):
                options.add("PROPN")
            else:
                options.add("NOUN")
        elif mapped:
            options.add(mapped)
    return options


def _normal_pos(value: str) -> str | None:
    value = (value or "").upper()
    if value == "AUX":
        return "VERB"
    if value in CONTEXT_POS:
        return value
    return None


def infer_context_pos(doc, token_index: int) -> tuple[set[str], list[str]]:
    """Infer a permissive POS set from the parsed *original* sentence.

    This replaces Stage A's previous-word lookup rules. It uses the suspect
    token's own spaCy tag, fine-grained tag and morphology, then augments that
    with dependency-role evidence and local syntactic dependents. Conflicting
    signals are unioned, not resolved by arbitrary precedence. If the parser
    cannot establish a useful role, the empty set disables filtering for that
    position.

    Importantly, this parses each original sentence once. Candidate spellings
    are never inserted into the sentence or re-tagged.
    """
    token = doc[token_index]
    expected: set[str] = set()
    evidence: list[str] = []

    coarse = _normal_pos(getattr(token, "pos_", ""))
    if coarse:
        expected.add(coarse)
        evidence.append(f"token.pos_={coarse}")

    fine_tag = getattr(token, "tag_", "")
    fine = TAG_TO_POS.get(fine_tag)
    if fine:
        expected.add(fine)
        evidence.append(f"token.tag_={fine_tag}")

    morph = getattr(token, "morph", None)
    verb_forms = set(morph.get("VerbForm")) if morph is not None else set()
    degrees = set(morph.get("Degree")) if morph is not None else set()
    if verb_forms & {"Inf", "Fin", "Ger"}:
        expected.add("VERB")
        evidence.append("morph.VerbForm=" + ",".join(sorted(verb_forms)))
    if "Part" in verb_forms:
        expected.update({"VERB", "ADJ"})
        evidence.append("participle morphology allows VERB/ADJ")
    if degrees:
        expected.update({"ADJ", "ADV"})
        evidence.append("degree morphology allows ADJ/ADV")

    dep = (getattr(token, "dep_", "") or "").lower()
    children = list(getattr(token, "children", []))
    child_deps = {(getattr(child, "dep_", "") or "").lower() for child in children}

    if dep == "advmod":
        expected.add("ADV")
        evidence.append("dependency advmod")
    elif dep == "amod":
        expected.add("ADJ")
        evidence.append("dependency amod")
    elif dep == "acomp":
        expected.update({"ADJ", "VERB"})
        evidence.append("dependency acomp permits adjective/participial complement")
    elif dep in {"nsubj", "nsubjpass", "csubj", "csubjpass", "obj", "dobj",
                 "iobj", "pobj", "dative", "appos", "attr", "oprd"}:
        if dep in {"attr", "oprd"}:
            expected.update({"NOUN", "PROPN", "PRON", "ADJ"})
            evidence.append(f"dependency {dep} permits predicate nominal/adjective")
        else:
            expected.update({"NOUN", "PROPN", "PRON"})
            evidence.append(f"dependency {dep} indicates nominal argument")
            if "Ger" in verb_forms:
                expected.add("VERB")
                evidence.append("gerund can occupy nominal argument position")
    elif dep in {"compound", "nmod", "poss", "flat", "fixed"}:
        expected.update({"NOUN", "PROPN"})
        evidence.append(f"dependency {dep} indicates nominal modifier/name")
    elif dep == "obl":
        expected.update({"NOUN", "PROPN", "PRON"})
        if "Ger" in verb_forms:
            expected.add("VERB")
        evidence.append("dependency obl indicates oblique nominal/gerund")
    elif dep == "aux":
        expected.add("VERB")
        evidence.append("dependency aux")

    # Infinitival 'to' is commonly attached to the infinitive as aux/mark.
    has_infinitival_to = any(
        (getattr(child, "text", "").casefold() == "to"
         or getattr(child, "tag_", "") == "TO")
        and (getattr(child, "dep_", "") or "").lower() in {"aux", "mark"}
        for child in children
    )
    if has_infinitival_to:
        expected.add("VERB")
        evidence.append("infinitival-to dependent")

    has_subject = bool(child_deps & {"nsubj", "nsubjpass", "csubj", "csubjpass"})
    copula_lemmas = {"be", "become", "seem", "remain", "feel", "look", "appear"}
    has_copula = any(
        (getattr(child, "lemma_", "") or getattr(child, "text", "")).casefold()
        in copula_lemmas
        and (getattr(child, "dep_", "") or "").lower() in {"cop", "aux"}
        for child in children
    )
    if has_copula or dep in {"acomp", "attr"}:
        expected.update({"ADJ", "NOUN", "PROPN", "PRON"})
        evidence.append("copular/predicative complement frame")
    elif has_subject and dep in {"root", "conj", "xcomp", "ccomp"}:
        expected.add("VERB")
        evidence.append("predicate with an explicit subject dependent")

    if dep == "conj":
        head = getattr(token, "head", None)
        head_pos = _normal_pos(getattr(head, "pos_", "")) if head is not None else None
        if head_pos:
            expected.add(head_pos)
            evidence.append(f"conjunct agrees with head POS={head_pos}")

    return expected & CONTEXT_POS, evidence


def filter_candidate_words(
    candidates: Iterable[str],
    expected_pos: set[str],
    pos_provider: Callable[[str], set[str]] = wordnet_pos_options,
) -> tuple[list[str], dict[str, list[str]]]:
    """Retain candidate words whose lexical POS intersects contextual POS.

    Unknown lexical inventories and unknown contextual POS are deliberately
    permissive. A filter should remove candidates only when both sides provide
    positive, compatible evidence.
    """
    retained = []
    options_by_candidate = {}
    for candidate in candidates:
        options = set(pos_provider(candidate))
        options_by_candidate[candidate] = sorted(options)
        if not expected_pos or not options or options.intersection(expected_pos):
            retained.append(candidate)
    return retained, options_by_candidate


def filter_candidate_targets_by_pos(
    targets: list[dict],
    spacy_model: str = "en_core_web_sm",
    pos_provider: Callable[[str], set[str]] = wordnet_pos_options,
) -> tuple[list[dict], dict]:
    """Apply one lexical POS inventory lookup per distinct candidate.

    spaCy runs once per unique original sentence. The original token is never
    replaced with each candidate and re-tagged. The expected category comes from
    local syntactic context; lexical candidate options come from WordNet.
    """
    import spacy
    from book_text_preprocessing import _token_at

    try:
        from nltk.corpus import wordnet
        # Force the lazy corpus reader to verify that the data are installed.
        wordnet.synsets("tell")
    except LookupError as exc:
        raise RuntimeError(
            "The POS experiment requires NLTK WordNet data. Install it once with: "
            "python -m nltk.downloader wordnet"
        ) from exc

    try:
        nlp = spacy.load(spacy_model, disable=["ner"])
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            f"The POS experiment requires spaCy model {spacy_model!r}."
        ) from exc

    sentences = list(dict.fromkeys(item["sentence"] for item in targets))
    docs = dict(zip(sentences, nlp.pipe(sentences, batch_size=64)))
    lexical_cache: dict[str, set[str]] = {}

    def cached_pos(word: str) -> set[str]:
        key = word.casefold()
        if key not in lexical_cache:
            lexical_cache[key] = set(pos_provider(word))
        return lexical_cache[key]

    stats = Counter()
    for target in targets:
        doc = docs[target["sentence"]]
        token_index, _ = _token_at(doc, int(target["target_start"]))
        expected, pos_evidence = (
            infer_context_pos(doc, token_index)
            if token_index is not None else (set(), [])
        )
        original_candidates = list(target["candidates"])
        filtered, options = filter_candidate_words(
            original_candidates,
            expected,
            cached_pos,
        )
        target["candidates_before_pos_filter"] = original_candidates
        target["expected_pos"] = sorted(expected)
        target["context_pos_evidence"] = pos_evidence
        target["candidate_pos_options"] = options
        target["pos_filtered_candidates"] = [
            word for word in original_candidates if word not in filtered
        ]
        target["candidates"] = filtered
        stats["candidate_positions"] += 1
        stats["candidate_words_before"] += len(original_candidates)
        stats["candidate_words_after"] += len(filtered)
        stats["candidate_words_removed"] += len(original_candidates) - len(filtered)
        if not expected:
            stats["positions_without_context_pos"] += 1
        if any(not options.get(word) for word in original_candidates):
            stats["positions_with_unknown_lexical_pos"] += 1
        if not filtered:
            stats["positions_with_no_candidates_after_filter"] += 1

    return targets, {
        "method": "WordNet lexical POS intersected with ambiguity-preserving dependency/morphology POS from the original sentence",
        "candidate_positions": stats["candidate_positions"],
        "candidate_words_before": stats["candidate_words_before"],
        "candidate_words_after": stats["candidate_words_after"],
        "candidate_words_removed": stats["candidate_words_removed"],
        "positions_without_context_pos": stats["positions_without_context_pos"],
        "positions_with_unknown_lexical_pos": stats["positions_with_unknown_lexical_pos"],
        "positions_with_no_candidates_after_filter": stats["positions_with_no_candidates_after_filter"],
        "unique_lexical_words_looked_up": len(lexical_cache),
        "unknown_lexical_words": sorted(
            word for word, options in lexical_cache.items() if not options
        ),
    }
