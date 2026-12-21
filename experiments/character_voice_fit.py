#!/usr/bin/env python3
"""Character-specific Pocket voice/cadence fit experiment.

Reads Speaker/Text (and optionally assigned_gender) from book.csv. The
existing voice_actor column is intentionally never accessed. By default the
experiment reuses the committed Pocket benchmark/analysis ZIPs and the
cumulative voice-quality CSV. Rendering is opt-in via --render.

This is an experiment only: it never edits book.csv or production audio.
"""
from __future__ import annotations

import argparse
import array
import csv
import difflib
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
import wave
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from scripts.voice_library.assignment import (
    TIER_ORDER,
    canonicalize_speaker_rows,
    has_usable_reference,
    is_engine_eligible,
    profile_gender,
    profile_tier,
    resolve_speaker_aliases,
    speaker_genders,
)

SCRIPT_VERSION = 3
SAMPLE_IDS = [f"B{i:02d}" for i in range(1, 9)]
CATEGORY_NAMES = {
    "B01": "neutral_narration_paragraph",
    "B02": "descriptive_paragraph_with_commas",
    "B03": "brisk_short_statements",
    "B04": "short_questions_sequence",
    "B05": "long_multi_clause_question",
    "B06": "hesitation_and_self_correction",
    "B07": "emphatic_urgent_exclamations",
    "B08": "reflective_dialogue_paragraph",
}
WORD_RE = re.compile(r"[A-Za-z0-9]+(?:['’][A-Za-z0-9]+)*(?:-[A-Za-z0-9]+(?:['’][A-Za-z0-9]+)*)*")
SENTENCE_RE = re.compile(r".+?(?:[.!?…]+[”’\"']*|$)", re.DOTALL)
PUNCTUATION_MS = {
    "comma": 180, "semicolon": 240, "colon": 240, "period": 320,
    "question": 400, "exclamation": 400, "ellipsis": 480, "dash": 240,
}
DEFAULT_ARTICULATION_WPM = 160.0
MIN_REFERENCE_SPEED = 0.80
MAX_REFERENCE_SPEED = 1.00
MAX_TRIES_LIMIT = 5


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"CSV not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"CSV has no header: {path}")
        return list(reader)


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def words(text: str) -> list[str]:
    return WORD_RE.findall(str(text or ""))


def sentence_spans(text: str) -> list[str]:
    # Preserve source punctuation and quotation marks. This is intentionally
    # conservative: it selects auditable excerpts, not a linguistic parse.
    result = [part.strip() for part in SENTENCE_RE.findall(str(text or "")) if words(part)]
    return result or ([str(text).strip()] if words(str(text or "")) else [])


def punctuation_counts(text: str) -> dict[str, int]:
    value = str(text or "")
    ellipses = len(re.findall(r"…|\.\.\.", value))
    without_ellipses = re.sub(r"…|\.\.\.", "", value)
    return {
        "comma": without_ellipses.count(","),
        "semicolon": without_ellipses.count(";"),
        "colon": without_ellipses.count(":"),
        "period": without_ellipses.count("."),
        "question": without_ellipses.count("?"),
        "exclamation": without_ellipses.count("!"),
        "ellipsis": ellipses,
        "dash": len(re.findall(r"[—–]", value)),
    }


def classify_delivery(text: str) -> str:
    value = str(text or "")
    count = len(words(value))
    p = punctuation_counts(value)
    sentence_count = max(1, len(sentence_spans(value)))
    question_count = p["question"]
    # One primary class makes the benchmark weighting mutually exclusive.
    if p["dash"] or p["ellipsis"]:
        return "B06"
    if p["exclamation"]:
        return "B07"
    if question_count:
        if question_count >= 2 or (count <= 14 and sentence_count == 1):
            return "B04"
        if count >= 15 or p["comma"] >= 2:
            return "B05"
        return "B04"
    if count <= 18 and sentence_count <= 2 and p["comma"] == 0:
        return "B03"
    if p["comma"] >= 2 or (p["comma"] / max(1, count) >= 0.035):
        return "B02"
    if count >= 28 or sentence_count >= 3:
        return "B08"
    return "B01"


def load_pause_durations(path: Path) -> dict[str, int]:
    durations = dict(PUNCTUATION_MS)
    if not path.is_file():
        return durations
    try:
        configured = json.loads(path.read_text(encoding="utf-8")).get("chunk_pauses_ms", {})
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read pause configuration {path}: {exc}") from exc
    for key in ("comma", "semicolon", "colon", "period", "question", "exclamation", "ellipsis"):
        if key in configured:
            value = int(configured[key])
            if value < 0:
                raise ValueError(f"Negative pause duration for {key}: {value}")
            durations[key] = value
    # Dashes do not have a separate production setting; use the configured
    # fallback as a conservative estimate of their expected internal break.
    if "fallback" in configured:
        fallback = int(configured["fallback"])
        if fallback < 0:
            raise ValueError(f"Negative fallback pause duration: {fallback}")
        durations["dash"] = fallback
    return durations


def expected_pause_seconds(text: str, include_terminal: bool = False) -> float:
    value = str(text or "").rstrip()
    p = punctuation_counts(value)
    if not include_terminal:
        # Strip closing quotation/bracket marks before checking terminal
        # punctuation: dialogue rows commonly end with “...?”.
        terminal = value
        while terminal and terminal[-1] in ("”", "’", '"', "'", ")", "]", "}"):
            terminal = terminal[:-1].rstrip()
        if terminal.endswith(("...", "…")):
            p["ellipsis"] = max(0, p["ellipsis"] - 1)
        elif terminal.endswith("?"):
            p["question"] = max(0, p["question"] - 1)
        elif terminal.endswith("!"):
            p["exclamation"] = max(0, p["exclamation"] - 1)
        elif terminal.endswith("."):
            p["period"] = max(0, p["period"] - 1)
        elif terminal.endswith(";"):
            p["semicolon"] = max(0, p["semicolon"] - 1)
        elif terminal.endswith(":"):
            p["colon"] = max(0, p["colon"] - 1)
    return sum(p[key] * PUNCTUATION_MS[key] for key in PUNCTUATION_MS) / 1000.0


def select_speaker_rows(rows: list[dict[str, Any]], max_speakers: int = 0) -> list[dict[str, Any]]:
    """Keep all characters, or the highest-line-count characters for a smoke run."""
    if max_speakers < 0:
        raise ValueError("max_speakers cannot be negative")
    if max_speakers == 0:
        return list(rows)
    selected = {
        str(row["speaker"])
        for row in sorted(
            rows,
            key=lambda item: (
                -int(item.get("line_count", 0)),
                -int(item.get("word_count", 0)),
                str(item.get("speaker", "")).casefold(),
            ),
        )[:max_speakers]
    }
    return [row for row in rows if str(row.get("speaker", "")) in selected]

def speaker_gender(rows: list[dict[str, str]]) -> dict[str, str]:
    votes: dict[str, Counter[str]] = defaultdict(Counter)
    for row in rows:
        speaker = (row.get("Speaker") or "").strip()
        gender = (row.get("assigned_gender") or "").strip().casefold()
        if speaker and gender in {"male", "female"}:
            votes[speaker][gender] += 1
    result: dict[str, str] = {}
    for speaker, counts in votes.items():
        if counts:
            result[speaker] = counts.most_common(1)[0][0]
    return result


def _summary(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "mean": None, "median": None, "p90": None}
    ordered = sorted(values)
    p90_index = min(len(ordered) - 1, math.ceil(0.90 * len(ordered)) - 1)
    return {
        "count": len(values),
        "mean": round(statistics.mean(values), 3),
        "median": round(statistics.median(values), 3),
        "p90": round(ordered[p90_index], 3),
    }


def analyze_speakers(rows: list[dict[str, str]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    grouped: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        speaker = (row.get("Speaker") or "").strip()
        text = (row.get("Text") or "").strip()
        if speaker and words(text):
            grouped[speaker].append(text)

    profiles: dict[str, Any] = {}
    summary_rows: list[dict[str, Any]] = []
    for speaker in sorted(grouped, key=str.casefold):
        texts = grouped[speaker]
        all_sentences = [sentence for text in texts for sentence in sentence_spans(text)]
        punc = Counter()
        for text in texts:
            punc.update(punctuation_counts(text))
        category_rows: dict[str, list[str]] = defaultdict(list)
        for text in texts:
            category_rows[classify_delivery(text)].append(text)

        category_profile: dict[str, Any] = {}
        word_weights: dict[str, int] = {}
        for sample_id in SAMPLE_IDS:
            items = category_rows.get(sample_id, [])
            item_words = [len(words(item)) for item in items]
            item_punc = Counter()
            for item in items:
                item_punc.update(punctuation_counts(item))
            category_word_count = sum(item_words)
            category_pause_seconds = sum(expected_pause_seconds(item) for item in items)
            category_profile[sample_id] = {
                "category": CATEGORY_NAMES[sample_id],
                "line_count": len(items),
                "word_count": category_word_count,
                "word_weight": round(category_word_count / max(1, sum(len(words(t)) for t in texts)), 5),
                "line_words": _summary([float(n) for n in item_words]),
                "expected_internal_pause_seconds": round(category_pause_seconds, 3),
                "punctuation_counts": {key: item_punc.get(key, 0) for key in PUNCTUATION_MS},
                "punctuation_per_100_words": {
                    key: round(item_punc.get(key, 0) * 100 / max(1, category_word_count), 3)
                    for key in PUNCTUATION_MS
                },
            }
            word_weights[sample_id] = sum(item_words)

        total_words = sum(len(words(text)) for text in texts)
        internal_pause_seconds = sum(expected_pause_seconds(text) for text in texts)
        profile = {
            "speaker": speaker,
            "line_count": len(texts),
            "word_count": total_words,
            "gender": "",
            "line_words": _summary([float(len(words(t))) for t in texts]),
            "sentences": _summary([float(len(words(s))) for s in all_sentences]),
            "punctuation_counts": dict(punc),
            "punctuation_per_100_words": {
                key: round(value * 100 / max(1, total_words), 3)
                for key, value in punc.items()
            },
            "expected_internal_pause_seconds": round(internal_pause_seconds, 3),
            "delivery_types": category_profile,
            "delivery_word_weights": word_weights,
        }
        profiles[speaker] = profile
        summary_rows.append({
            "speaker": speaker,
            "line_count": len(texts),
            "word_count": total_words,
            "gender": "",
            "expected_internal_pause_seconds": profile["expected_internal_pause_seconds"],
            **{f"{key}_count": punc.get(key, 0) for key in PUNCTUATION_MS},
            **{f"{sample_id}_line_count": category_profile[sample_id]["line_count"] for sample_id in SAMPLE_IDS},
            **{f"{sample_id}_word_count": category_profile[sample_id]["word_count"] for sample_id in SAMPLE_IDS},
            **{f"{sample_id}_word_weight": category_profile[sample_id]["word_weight"] for sample_id in SAMPLE_IDS},
            **{f"{sample_id}_expected_pause_seconds": category_profile[sample_id]["expected_internal_pause_seconds"] for sample_id in SAMPLE_IDS},
            **{
                f"{sample_id}_{metric}": category_profile[sample_id]["line_words"].get(statistic) or ""
                for sample_id in SAMPLE_IDS
                for metric, statistic in (("line_mean_words", "mean"), ("line_median_words", "median"), ("line_p90_words", "p90"))
            },
            **{
                f"{sample_id}_{punctuation}_per_100_words":
                    category_profile[sample_id]["punctuation_per_100_words"][punctuation]
                for sample_id in SAMPLE_IDS
                for punctuation in PUNCTUATION_MS
            },
        })
    genders = speaker_gender(rows)
    for item in summary_rows:
        item["gender"] = genders.get(item["speaker"], "unknown")
        profiles[item["speaker"]]["gender"] = item["gender"]
    return summary_rows, profiles


def _rank_percentiles(values: dict[str, float]) -> dict[str, float]:
    if not values:
        return {}
    ordered = sorted(values.items(), key=lambda item: (item[1], item[0]))
    n = len(ordered)
    if n == 1:
        return {ordered[0][0]: 0.5}
    # Average ranks for ties; larger gross WPM is faster, so 1.0 is fastest.
    result: dict[str, float] = {}
    index = 0
    while index < n:
        end = index + 1
        while end < n and ordered[end][1] == ordered[index][1]:
            end += 1
        avg_rank = ((index + 1) + end) / 2.0
        percentile = (avg_rank - 1) / (n - 1)
        for j in range(index, end):
            result[ordered[j][0]] = percentile
        index = end
    return result


def speed_rows_from_cadence(rows: list[dict[str, str]]) -> dict[str, dict[str, float]]:
    grouped: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        actor = (row.get("voice_actor") or "").strip()
        sample = (row.get("sample_id") or "").strip()
        try:
            value = float(row.get("gross_wpm") or "")
        except ValueError:
            continue
        if actor and sample in SAMPLE_IDS and math.isfinite(value):
            grouped[sample][actor].append(value)
    means = {
        sample: {actor: statistics.mean(values) for actor, values in voices.items()}
        for sample, voices in grouped.items()
    }
    percentiles = {
        sample: _rank_percentiles(values) for sample, values in means.items()
    }
    result: dict[str, dict[str, float]] = defaultdict(dict)
    for sample in SAMPLE_IDS:
        for actor, value in means.get(sample, {}).items():
            result[actor][f"{sample}_gross_wpm"] = value
            result[actor][f"{sample}_speed_percentile"] = percentiles[sample].get(actor, 0.5)
    return result


def load_zip_csv(path: Path, basename: str) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Benchmark archive not found: {path}")
    with zipfile.ZipFile(path) as archive:
        matches = [name for name in archive.namelist() if Path(name).name == basename]
        if not matches:
            raise FileNotFoundError(f"{basename} not present in {path}")
        # Prefer the shortest path (normally the archive root).
        member = min(matches, key=len)
        with archive.open(member) as raw:
            import io
            return list(csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8-sig", newline="")))


def load_speed_profiles(root: Path, benchmark_zip: Path, analysis_zip: Path,
                        refreshed_cadence_csv: Path | None = None,
                        benchmark_dir: Path | None = None) -> dict[str, dict[str, float]]:
    if refreshed_cadence_csv and refreshed_cadence_csv.is_file():
        return speed_rows_from_cadence(read_csv(refreshed_cadence_csv))
    live_cadence = (benchmark_dir / "cadence_rows.csv") if benchmark_dir else None
    if live_cadence and live_cadence.is_file():
        return speed_rows_from_cadence(read_csv(live_cadence))
    analysis_csv = root / "Working_files" / "pocket_cadence_analysis" / "voice_speed_grades.csv"
    if analysis_csv.is_file():
        rows = read_csv(analysis_csv)
    else:
        rows = load_zip_csv(analysis_zip, "voice_speed_grades.csv")
    result: dict[str, dict[str, float]] = {}
    for row in rows:
        actor = (row.get("voice_actor") or "").strip()
        if not actor:
            continue
        values: dict[str, float] = {}
        for sample in SAMPLE_IDS:
            for suffix in ("gross_wpm", "speed_percentile"):
                key = f"{sample}_{suffix}"
                try:
                    value = float(row.get(key) or "")
                except ValueError:
                    continue
                if math.isfinite(value):
                    values[key] = value
        if actor:
            result[actor] = values
    if not result:
        # The benchmark archive is still useful if only the analysis ZIP is
        # missing: compute per-sample percentiles from its original WAV index.
        cadence = load_zip_csv(benchmark_zip, "cadence_rows.csv")
        return speed_rows_from_cadence(cadence)
    return result


def load_quality(path: Path) -> dict[str, dict[str, float]]:
    rows = read_csv(path)
    result: dict[str, dict[str, float]] = {}
    for row in rows:
        actor = (row.get("voice_actor") or "").strip()
        if not actor:
            continue
        item: dict[str, float] = {}
        for field in ("machine_quality_percentile", "user_rating", "machine_quality_rank"):
            try:
                value = float(row.get(field) or "")
            except ValueError:
                continue
            if math.isfinite(value):
                item[field] = value
        if item:
            result[actor] = item
    return result

def approved_profiles(registry_path: Path, project_root: Path) -> dict[str, dict[str, Any]]:
    data = json.loads(registry_path.read_text(encoding="utf-8"))
    profiles = data.get("profiles", {})
    ready_ids = data.get("engines", {}).get("pocket", {}).get("assignment_ready_profile_ids", [])
    legacy_ids = [
        actor for actor, profile in profiles.items()
        if profile.get("profile_type") == "legacy" and actor.startswith("train_")
    ]
    # assign_voices.py deliberately permits these local/internal legacy controls
    # as the second candidate tier even though their provenance is still on hold.
    candidate_ids = dict.fromkeys([*ready_ids, *legacy_ids])
    result: dict[str, dict[str, Any]] = {}
    for actor in candidate_ids:
        profile = profiles.get(actor)
        if not isinstance(profile, dict):
            continue
        if not is_engine_eligible(actor, profile, "pocket"):
            continue
        if not has_usable_reference(project_root, profile):
            continue
        assessment = profile.get("user_assessments", {}).get("pocket", {})
        source = profile.get("source", {})
        gender = profile_gender(actor, profile, "pocket") or "unknown"
        result[actor] = {
            "voice_actor": actor,
            "gender": gender,
            "user_rating": float(assessment.get("rating") or 0),
            "priority_tier": profile_tier(actor, profile),
            "profile_type": profile.get("profile_type", ""),
            "source_pool": source.get("pool", ""),
            "source_priority": source.get("assignment_priority", 1),
            "source_license": source.get("license", ""),
            "source_attribution": source.get("attribution", ""),
            "source_citation": source.get("citation", ""),
            "assignment_permitted": source.get("assignment_permitted", True) is not False,
            "usage_status": source.get("usage_status", ""),
            "reference": profile.get("reference", {}),
        }
    return result

def order_candidates(
    profile: dict[str, Any],
    candidates: dict[str, dict[str, Any]],
    quality: dict[str, dict[str, float]],
    priority: str = "user_rating",
) -> list[dict[str, Any]]:
    """Order actors by static voice information, not by cadence from another test."""
    if priority not in {"user_rating", "machine_quality"}:
        raise ValueError("priority must be user_rating or machine_quality")
    role_gender = profile.get("gender", "unknown")
    ordered: list[dict[str, Any]] = []
    for actor, candidate in candidates.items():
        # Match the production assignment contract: unknown-gender references
        # are not silently treated as either male or female.
        if candidate.get("gender") != role_gender:
            continue
        info = quality.get(actor, {})
        quality_rank = info.get("machine_quality_rank")
        quality_pct = info.get("machine_quality_percentile", 0.0)
        rating = info.get("user_rating", candidate.get("user_rating", 0.0))
        tier = candidate.get("priority_tier", "other_approved")
        tier_rank = TIER_ORDER.index(tier) if tier in TIER_ORDER else len(TIER_ORDER)
        ordered.append({
            **candidate,
            "speaker": profile["speaker"],
            "priority": priority,
            "priority_tier": tier,
            "machine_quality_rank": quality_rank,
            "machine_quality_percentile": quality_pct,
            "user_rating": rating,
            "tier_rank": tier_rank,
        })
    if priority == "user_rating":
        ordered.sort(key=lambda item: (
            item["tier_rank"],
            -item["user_rating"],
            -item["machine_quality_percentile"],
            item["voice_actor"].casefold(),
        ))
    else:
        ordered.sort(key=lambda item: (
            item["machine_quality_rank"] is None,
            item["machine_quality_rank"] if item["machine_quality_rank"] is not None else math.inf,
            -item["user_rating"],
            item["voice_actor"].casefold(),
        ))
    for index, item in enumerate(ordered, start=1):
        item["static_rank"] = index
    return ordered

def reference_speed(target_gross_wpm: float, benchmark_gross_wpm: float) -> float:
    if target_gross_wpm <= 0 or benchmark_gross_wpm <= 0:
        return 1.0
    # This is only a starting estimate: slowing a reference does not scale
    # generated WPM linearly, so rendered cadence is measured and refined.
    return min(MAX_REFERENCE_SPEED, max(MIN_REFERENCE_SPEED, target_gross_wpm / benchmark_gross_wpm))


REFERENCE_SPEED_GRID = (1.00, 0.95, 0.90, 0.85, 0.80)


def reference_speed_options(base: float = 1.00, attempts: int = 5, refine: bool = True) -> list[float]:
    """Return the fixed, fair comparison grid with the original reference first."""
    if not 1 <= attempts <= MAX_TRIES_LIMIT:
        raise ValueError(f"attempts must be between 1 and {MAX_TRIES_LIMIT}")
    if not refine:
        return [1.00]
    return list(REFERENCE_SPEED_GRID[:attempts])

def choose_best_trial(
    attempts: list[dict[str, Any]],
    minimum_relative_improvement: float = 0.05,
) -> dict[str, Any] | None:
    """Prefer the original reference unless a variant beats it by a clear margin."""
    if not 0.0 <= minimum_relative_improvement <= 1.0:
        raise ValueError("minimum_relative_improvement must be between 0 and 1")
    baseline = next(
        (item for item in attempts
         if math.isclose(float(item.get("reference_speed", 0)), 1.0, abs_tol=0.001)),
        None,
    )
    if baseline is None or not math.isfinite(float(baseline.get("trial_score", math.inf))):
        return None
    best = min(
        attempts,
        key=lambda item: (float(item.get("trial_score", math.inf)),
                          -float(item.get("reference_speed", 0))),
    )
    baseline_score = float(baseline["trial_score"])
    best_score = float(best["trial_score"])
    if best is baseline or baseline_score <= 0:
        return baseline
    relative_improvement = (baseline_score - best_score) / baseline_score
    if relative_improvement + 1e-12 < minimum_relative_improvement:
        return baseline
    return best

def representative_lines(
    texts: list[str],
    max_punctuation_examples: int = 2,
) -> list[dict[str, Any]]:
    """Select distinct excerpts that cover delivery forms and varied punctuation."""
    sentences = [sentence for text in texts for sentence in sentence_spans(text)]
    if not sentences:
        return []

    candidates: list[dict[str, Any]] = []
    for index, text in enumerate(sentences):
        candidates.append({
            "line_id": f"L{index + 1:03d}",
            "text": text,
            "word_count": len(words(text)),
            "punctuation": punctuation_counts(text),
            "tokens": {token.casefold() for token in words(text)},
        })

    selected: list[dict[str, Any]] = []

    def novelty(candidate: dict[str, Any]) -> float:
        tokens = candidate["tokens"]
        if not selected or not tokens:
            return 1.0
        similarities = []
        for prior in selected:
            prior_tokens = prior["tokens"]
            union = tokens | prior_tokens
            similarities.append(len(tokens & prior_tokens) / max(1, len(union)))
        return 1.0 - max(similarities, default=0.0)

    def add(kind: str, candidate: dict[str, Any] | None) -> dict[str, Any] | None:
        if candidate is None:
            return None
        existing = next((item for item in selected if item["text"] == candidate["text"]), None)
        if existing is not None:
            if kind not in existing["line_types"]:
                existing["line_types"].append(kind)
            return existing
        result = {**candidate, "line_types": [kind]}
        selected.append(result)
        return result

    short_lines = [
        item for item in candidates
        if 1 <= item["word_count"] <= 12
        and item["punctuation"]["question"] == 0
        and item["punctuation"]["exclamation"] == 0
        and item["punctuation"]["dash"] == 0
        and item["punctuation"]["ellipsis"] == 0
    ]
    short = max(
        short_lines or candidates,
        key=lambda item: (
            -abs(item["word_count"] - 7) + 3.0 * novelty(item),
            item["line_id"],
        ),
    )
    add("short_statement", short)

    long_lines = [item for item in candidates if item["word_count"] >= 20]
    if long_lines:
        long_choice = max(
            long_lines,
            key=lambda item: (
                min(item["word_count"], 60) + 8.0 * novelty(item),
                -item["word_count"],
                item["line_id"],
            ),
        )
    else:
        long_choice = max(
            candidates,
            key=lambda item: (item["word_count"] + 8.0 * novelty(item), item["line_id"]),
        )
    add("long_sentence", long_choice)

    questions = [item for item in candidates if item["punctuation"]["question"] > 0]
    question_choice = max(
        questions,
        key=lambda item: (
            item["punctuation"]["question"] * 3
            + min(item["word_count"], 35) / 10.0
            + 5.0 * novelty(item),
            item["line_id"],
        ),
    ) if questions else None
    add("question", question_choice)

    # A punctuation example is chosen for its *new* features and dissimilarity
    # from the already-selected excerpts, not merely because one symbol is frequent.
    punctuation_priority = ("comma", "dash", "ellipsis", "semicolon", "colon", "exclamation")
    aggregate = Counter()
    for item in candidates:
        aggregate.update(item["punctuation"])
    total_words = max(1, sum(len(words(text)) for text in texts))
    feature_weights = {
        punctuation: aggregate[punctuation] * 100.0 / total_words
        for punctuation in punctuation_priority
    }
    for _ in range(max_punctuation_examples):
        covered = {
            punctuation
            for item in selected
            for punctuation in punctuation_priority
            if item["punctuation"].get(punctuation, 0) > 0
        }
        remaining = [p for p in punctuation_priority if p not in covered and aggregate[p] > 0]
        if not remaining:
            break
        choices = []
        for item in candidates:
            if any(item["text"] == prior["text"] for prior in selected):
                continue
            newly_covered = [
                punctuation for punctuation in remaining
                if item["punctuation"].get(punctuation, 0) > 0
            ]
            if not newly_covered:
                continue
            feature_gain = sum(feature_weights[p] for p in newly_covered)
            distinctness = novelty(item)
            score = feature_gain + 2.0 * len(newly_covered) + 3.0 * distinctness
            choices.append((score, item["line_id"], item, newly_covered))
        if not choices:
            break
        _score, _line_id, chosen, newly_covered = max(choices, key=lambda item: (item[0], item[1]))
        added = add("punctuation_example", chosen)
        if added is not None:
            for punctuation in newly_covered:
                label = f"punctuation:{punctuation}"
                if label not in added["line_types"]:
                    added["line_types"].append(label)

    for index, item in enumerate(selected, start=1):
        item["line_id"] = f"A{index:02d}"
        item.pop("tokens", None)
        item["expected_pause_seconds"] = round(expected_pause_seconds(item["text"]), 3)
    return selected

def wav_metrics(path: Path, text: str) -> dict[str, float]:
    with wave.open(str(path), "rb") as wav:
        channels = wav.getnchannels()
        width = wav.getsampwidth()
        rate = wav.getframerate()
        frames = wav.getnframes()
        raw = wav.readframes(frames)
    if channels != 1 or width != 2 or rate <= 0 or frames <= 0:
        raise ValueError(f"Unexpected Pocket WAV format: {path}")
    samples = array.array("h")
    samples.frombytes(raw)
    if sys.byteorder != "little":
        samples.byteswap()
    frame_samples = max(1, int(rate * 0.01))
    silent_flags = []
    threshold = 260.0  # approx -42 dBFS in PCM16
    for start in range(0, len(samples), frame_samples):
        part = samples[start:start + frame_samples]
        if not part:
            continue
        rms = math.sqrt(sum(float(value) * value for value in part) / len(part))
        silent_flags.append(rms <= threshold)
    pauses = 0.0
    run_start = None
    for i, is_silent in enumerate(silent_flags + [False]):
        if is_silent and run_start is None:
            run_start = i
        elif not is_silent and run_start is not None:
            length = (i - run_start) * frame_samples / rate
            bounded = run_start > 0 and i < len(silent_flags)
            if bounded and length >= 0.12:
                pauses += length
            run_start = None
    duration = frames / float(rate)
    pause_seconds = min(duration * 0.8, pauses)
    speech_seconds = max(0.001, duration - pause_seconds)
    word_count = len(words(text))
    return {
        "duration_seconds": round(duration, 4),
        "estimated_internal_pause_seconds": round(pause_seconds, 4),
        "expected_internal_pause_seconds": round(expected_pause_seconds(text), 4),
        "gross_wpm": round(word_count * 60.0 / duration, 2),
        "articulation_wpm": round(word_count * 60.0 / speech_seconds, 2),
    }


def minimum_row_gap(left: list[int], right: list[int]) -> int | None:
    """Minimum absolute source-row distance between two characters' book.csv lines."""
    if not left or not right:
        return None
    a = sorted(left)
    b = sorted(right)
    i = j = 0
    best = math.inf
    while i < len(a) and j < len(b):
        best = min(best, abs(a[i] - b[j]))
        if best == 0:
            return 0
        if a[i] < b[j]:
            i += 1
        else:
            j += 1
    return int(best) if math.isfinite(best) else None


def reusable_actor_is_safe(
    actor: str,
    speaker: str,
    assigned_roles_by_actor: dict[str, list[str]],
    row_positions: dict[str, list[int]],
    minimum_separation_rows: int,
) -> tuple[bool, int | None, list[str]]:
    """A reused actor is safe only when none of its existing roles is nearby in the book."""
    existing_roles = assigned_roles_by_actor.get(actor, [])
    gaps = [
        minimum_row_gap(row_positions.get(speaker, []), row_positions.get(other, []))
        for other in existing_roles
    ]
    known_gaps = [gap for gap in gaps if gap is not None]
    minimum_gap = min(known_gaps) if known_gaps else None
    safe = minimum_gap is None or minimum_gap > minimum_separation_rows
    return safe, minimum_gap, existing_roles


def _punctuation_pause_ms(separator: str) -> int:
    counts = punctuation_counts(separator)
    return int(sum(counts[key] * PUNCTUATION_MS[key] for key in PUNCTUATION_MS))


def text_word_boundaries(text: str) -> list[dict[str, Any]]:
    """Describe punctuation between source words; terminal punctuation has no following word."""
    matches = list(WORD_RE.finditer(str(text or "")))
    result: list[dict[str, Any]] = []
    for index, match in enumerate(matches[:-1]):
        following = matches[index + 1]
        separator = str(text)[match.end():following.start()]
        expected_ms = _punctuation_pause_ms(separator)
        result.append({
            "left_word": match.group(0),
            "right_word": following.group(0),
            "separator": separator,
            "expected_pause_ms": expected_ms,
            "punctuation_expected": expected_ms > 0,
        })
    return result


def load_pause_aligner(model_name: str) -> Any:
    """Load local faster-whisper once for optional word-timed punctuation checks."""
    from faster_whisper import WhisperModel
    return WhisperModel(
        model_name,
        device="cpu",
        compute_type="int8",
        cpu_threads=max(1, min(4, (os.cpu_count() or 2) - 1)),
    )


def pause_alignment_metrics(model: Any, wav_path: Path, text: str) -> dict[str, Any]:
    """Check whether ASR-aligned word gaps occur at source punctuation boundaries."""
    segments, _info = model.transcribe(
        str(wav_path),
        language="en",
        beam_size=5,
        condition_on_previous_text=False,
        vad_filter=False,
        word_timestamps=True,
    )
    timed_words: list[dict[str, Any]] = []
    for segment in segments:
        for item in (getattr(segment, "words", None) or []):
            tokens = words(str(getattr(item, "word", "")))
            if not tokens:
                continue
            timed_words.append({
                "token": tokens[0].casefold(),
                "start": float(item.start),
                "end": float(item.end),
            })

    source_matches = [token.casefold() for token in words(text)]
    asr_tokens = [item["token"] for item in timed_words]
    mapping: dict[int, int] = {}
    matcher = difflib.SequenceMatcher(a=source_matches, b=asr_tokens, autojunk=False)
    for tag, a1, a2, b1, b2 in matcher.get_opcodes():
        if tag == "equal":
            for offset in range(a2 - a1):
                mapping[a1 + offset] = b1 + offset
        elif tag == "replace" and (a2 - a1) == (b2 - b1):
            for offset in range(a2 - a1):
                mapping[a1 + offset] = b1 + offset

    boundaries = text_word_boundaries(text)
    matched: list[dict[str, Any]] = []
    unmatched = 0
    unexpected_pause_count = 0
    unexpected_pause_ms = 0.0
    expected_total = 0.0
    actual_at_expected = 0.0
    for index, boundary in enumerate(boundaries):
        left_index = index
        right_index = index + 1
        if left_index not in mapping or right_index not in mapping:
            unmatched += 1
            continue
        left_time = timed_words[mapping[left_index]]
        right_time = timed_words[mapping[right_index]]
        actual_ms = max(0.0, (right_time["start"] - left_time["end"]) * 1000.0)
        expected_ms = float(boundary["expected_pause_ms"])
        if expected_ms > 0:
            expected_total += expected_ms
            actual_at_expected += actual_ms
            matched.append({
                **boundary,
                "actual_pause_ms": round(actual_ms, 1),
                "error_ms": round(actual_ms - expected_ms, 1),
                "pause_detected": actual_ms >= max(80.0, expected_ms * 0.50),
            })
        elif actual_ms >= 250.0:
            unexpected_pause_count += 1
            unexpected_pause_ms += actual_ms

    expected_count = sum(1 for item in boundaries if item["punctuation_expected"])
    aligned_count = len(matched)
    matched_count = sum(1 for item in matched if item["pause_detected"])
    return {
        "status": "ok" if aligned_count else "no_aligned_punctuation_boundaries",
        "source_word_count": len(source_matches),
        "asr_word_count": len(asr_tokens),
        "aligned_word_count": len(mapping),
        "expected_punctuation_boundaries": expected_count,
        "aligned_punctuation_boundaries": aligned_count,
        "pause_detected_at_expected_boundaries": matched_count,
        "expected_pause_ms": round(expected_total, 1),
        "actual_pause_ms_at_expected_boundaries": round(actual_at_expected, 1),
        "unexpected_pause_count": unexpected_pause_count,
        "unexpected_pause_ms": round(unexpected_pause_ms, 1),
        "unmatched_boundaries": unmatched,
        "boundaries": matched,
    }


def static_priority_index(candidate: dict[str, Any], priority: str) -> tuple[Any, ...]:
    """The two cast suggestions mirror assign_voices.py's static priority modes."""
    if priority == "user_rating":
        tier = candidate.get("priority_tier", "other_approved")
        tier_rank = TIER_ORDER.index(tier) if tier in TIER_ORDER else len(TIER_ORDER)
        return (
            tier_rank,
            -float(candidate.get("user_rating", 0)),
            -float(candidate.get("machine_quality_percentile", 0)),
            str(candidate["voice_actor"]).casefold(),
        )
    if priority == "machine_quality":
        raw_rank = candidate.get("machine_quality_rank")
        return (
            raw_rank is None,
            float(raw_rank) if raw_rank is not None else math.inf,
            -float(candidate.get("user_rating", 0)),
            str(candidate["voice_actor"]).casefold(),
        )
    raise ValueError(f"Unknown cast priority: {priority}")

def safe_name(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("._")
    return cleaned[:90] or "speaker"


def prepare_speed_prompt(ffmpeg: str, source_prompt: Path, destination: Path, speed: float) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
         "-i", str(source_prompt), "-af", f"atempo={speed:.2f}",
         "-ac", "1", "-ar", "24000", "-c:a", "pcm_s16le", str(destination)],
        check=True,
    )


def refresh_benchmark(project_root: Path, output_dir: Path, registry: Path,
                      tts_python: str | None) -> Path:
    """Rebenchmark the approved roster without reading the user's book assignments."""
    benchmark_script = project_root / "experiments" / "pocket_cadence_benchmark.py"
    if not benchmark_script.is_file():
        raise FileNotFoundError(f"Benchmark script missing: {benchmark_script}")
    benchmark_dir = output_dir / "refreshed_benchmark"
    benchmark_dir.mkdir(parents=True, exist_ok=True)
    # The upstream benchmark requires a Pocket book roster for legacy controls.
    # Use a synthetic roster with one known-good legacy control; never pass the
    # user's book.csv here, so its voice_actor values cannot affect the roster.
    roster_csv = output_dir / ".approved_voice_benchmark_roster.csv"
    write_csv(roster_csv, [{
        "voice_actor": "train_dotrice.M",
        "voice_assignment_engine": "pocket",
    }], ["voice_actor", "voice_assignment_engine"])
    command = [
        sys.executable, str(benchmark_script),
        "--book-csv", str(roster_csv),
        "--voice-registry", str(registry),
        "--output-dir", str(benchmark_dir),
        "--force",
    ]
    if tts_python:
        command.extend(["--tts-python", tts_python])
    subprocess.run(command, cwd=project_root, check=True)
    return benchmark_dir / "cadence_rows.csv"


def write_outputs(
    output_dir: Path,
    speaker_rows: list[dict[str, Any]],
    profiles: dict[str, Any],
    candidate_test_order: list[dict[str, Any]],
    auditions: list[dict[str, Any]],
    casts: list[dict[str, Any]],
    results: dict[str, Any],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(
        output_dir / "speaker_delivery_profiles.csv",
        speaker_rows,
        list(speaker_rows[0].keys()) if speaker_rows else
        ["speaker", "line_count", "word_count", "gender"],
    )
    write_csv(output_dir / "candidate_test_order.csv", candidate_test_order, [
        "cast_priority", "speaker", "role_order", "line_count", "word_count",
        "gender", "test_order", "voice_actor", "static_rank", "priority_tier",
        "user_rating", "machine_quality_rank", "machine_quality_percentile",
        "baseline_status", "speed_refined", "speed_trials",
    ])
    write_csv(output_dir / "auditions.csv", auditions, [
        "speaker", "cast_priorities", "candidate_test_order", "voice_actor",
        "phase", "reference_speed", "try_number", "line_id", "line_types",
        "text", "output_file", "status", "generation_seconds",
        "duration_seconds", "estimated_internal_pause_seconds",
        "expected_internal_pause_seconds", "gross_wpm", "articulation_wpm",
        "pause_alignment_status", "pause_alignment_json", "error",
    ])
    write_csv(output_dir / "cast_suggestions.csv", casts, [
        "cast_priority", "role_order", "speaker", "aliases", "line_count",
        "word_count", "gender", "voice_actor", "priority_tier", "user_rating",
        "machine_quality_rank", "machine_quality_percentile",
        "assignment_permitted", "usage_status", "assignment_kind", "auditioned_for_this_role", "reuse_source_speakers",
        "minimum_reuse_row_gap", "default_reference_speed", "available_voice_count",
    ])
    # The old single-score ranking is intentionally removed. An audition now
    # presents actor priorities, measured samples and two whole-book cast plans.
    (output_dir / "candidate_rankings.csv").unlink(missing_ok=True)
    results["speaker_profiles"] = profiles
    results["candidate_test_order"] = candidate_test_order
    results["auditions"] = auditions
    results["cast_suggestions"] = casts
    write_json(output_dir / "results.json", results)

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--book-csv", type=Path, default=Path("Working_files/Book/book.csv"))
    parser.add_argument("--voice-registry", type=Path, default=Path("voice_library/voice_registry.json"))
    parser.add_argument("--quality-csv", type=Path, default=Path("voice_library/pocket_machine_quality.csv"))
    parser.add_argument("--pause-config", type=Path, default=Path("pause_defaults.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("Working_files/character_voice_fit"))
    parser.add_argument("--alias", action="append", default=[], metavar="ALIAS=CANONICAL",
                        help="Merge Speaker labels as one identity; may be repeated (same syntax as assign_voices.py).")
    parser.add_argument("--cast-priority", action="append", choices=("user_rating", "machine_quality"),
                        dest="cast_priorities", default=None,
                        help="Static actor priority for a suggested cast; repeat to create multiple casts. Default: both.")
    parser.add_argument("--max-speakers", type=int, default=0,
                        help="Limit the number of characters auditioned, choosing the highest line counts first; 0 means all.")
    parser.add_argument("--max-voices-per-character", type=int, default=0,
                        help="Maximum currently-unused, gender-matched voices auditioned per character; 0 means all.")
    parser.add_argument("--refine-top", type=int, default=10,
                        help="Number of statically highest-priority voices per character to test at additional speeds.")
    parser.add_argument("--max-speed-tries", type=int, default=5,
                        help="Total speed settings including 1.00; fixed grid is 1.00, 0.95, 0.90, 0.85, 0.80.")
    parser.add_argument("--max-punctuation-examples", type=int, default=2)
    parser.add_argument("--reuse-separation-rows", type=int, default=5,
                        help="Minimum book.csv row gap required before a minor role may reuse an actor.")
    parser.add_argument("--pause-asr-model", default="base.en",
                        help="Local faster-whisper model used for punctuation-to-pause alignment (default: base.en).")
    parser.add_argument("--skip-pause-alignment", action="store_true",
                        help="Skip word-timestamp pause-location checks; still reports whole-clip silence.")
    parser.add_argument("--render", action="store_true", help="Generate local Pocket audition WAVs.")
    parser.add_argument("--tts-python", default=None, help="Optional Pocket worker interpreter override.")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()

    if args.max_speakers < 0:
        parser.error("--max-speakers cannot be negative.")
    if args.max_voices_per_character < 0:
        parser.error("--max-voices-per-character cannot be negative.")
    if args.refine_top < 0:
        parser.error("--refine-top cannot be negative.")
    if not 1 <= args.max_speed_tries <= MAX_TRIES_LIMIT:
        parser.error(f"--max-speed-tries must be between 1 and {MAX_TRIES_LIMIT}.")
    if args.max_punctuation_examples < 0:
        parser.error("--max-punctuation-examples cannot be negative.")
    if args.reuse_separation_rows < 0:
        parser.error("--reuse-separation-rows cannot be negative.")

    project_root = Path.cwd().resolve()
    resolve = lambda value: value if value.is_absolute() else project_root / value
    book_path = resolve(args.book_csv)
    registry_path = resolve(args.voice_registry)
    quality_path = resolve(args.quality_csv)
    pause_config_path = resolve(args.pause_config)
    output_dir = resolve(args.output_dir)
    priorities = args.cast_priorities or ["user_rating", "machine_quality"]
    global PUNCTUATION_MS
    PUNCTUATION_MS = load_pause_durations(pause_config_path)

    book_rows = read_csv(book_path)
    required = {"Speaker", "Text"}
    available = set(book_rows[0].keys()) if book_rows else set()
    missing = required - available
    if missing:
        raise ValueError(f"book.csv needs columns {sorted(missing)}; missing {sorted(missing)}")
    if not book_rows:
        raise ValueError(f"book.csv contains no rows: {book_path}")

    # Reuse the exact alias and gender-validation behavior of assign_voices.py.
    alias_map = resolve_speaker_aliases(book_rows, args.alias)
    canonical_rows = canonicalize_speaker_rows(book_rows, alias_map)
    genders = speaker_genders(canonical_rows)
    aliases_by_canonical: dict[str, list[str]] = defaultdict(list)
    for original, canonical in alias_map.items():
        if original != canonical:
            aliases_by_canonical[canonical].append(original)

    speaker_rows, speaker_profiles = analyze_speakers(canonical_rows)
    for speaker, profile in speaker_profiles.items():
        profile["gender"] = genders.get(speaker) or "unknown"
        profile["aliases"] = sorted(aliases_by_canonical.get(speaker, []), key=str.casefold)

    # Keep source row positions for dialogue-proximity checks. This is based on
    # book.csv order, not CSV line numbers, and aliases share one position set.
    row_positions: dict[str, list[int]] = defaultdict(list)
    for row_index, row in enumerate(canonical_rows):
        speaker = str(row.get("Speaker", "") or "").strip()
        if speaker and words(str(row.get("Text", "") or "")):
            row_positions[speaker].append(row_index)

    if args.max_speakers:
        speaker_rows = select_speaker_rows(speaker_rows, args.max_speakers)
        selected_names = {row["speaker"] for row in speaker_rows}
        speaker_profiles = {
            name: profile for name, profile in speaker_profiles.items()
            if name in selected_names
        }
        row_positions = {
            name: positions for name, positions in row_positions.items()
            if name in selected_names
        }

    # Explicit line-count ordering: the most frequently occurring role is cast first.
    roles = sorted(
        speaker_profiles,
        key=lambda name: (
            -int(speaker_profiles[name]["line_count"]),
            -int(speaker_profiles[name]["word_count"]),
            name.casefold(),
        ),
    )
    role_order = {speaker: index for index, speaker in enumerate(roles, start=1)}

    candidates = approved_profiles(registry_path, project_root)
    quality_table = load_quality(quality_path)
    candidate_gender_counts = Counter(item["gender"] for item in candidates.values())
    role_gender_counts = Counter(profile.get("gender", "unknown") for profile in speaker_profiles.values())

    selected_lines: dict[str, list[dict[str, Any]]] = {}
    for speaker in roles:
        texts = [
            str(row.get("Text", "") or "")
            for row in canonical_rows
            if str(row.get("Speaker", "") or "").strip() == speaker
        ]
        selected_lines[speaker] = representative_lines(
            texts, args.max_punctuation_examples
        )
    if not any(selected_lines.values()):
        raise ValueError("No representative lines could be selected from the supplied book.csv.")

    results: dict[str, Any] = {
        "script_version": SCRIPT_VERSION,
        "book_csv": str(book_path),
        "voice_registry": str(registry_path),
        "quality_source": str(quality_path),
        "pause_config_source": str(pause_config_path),
        "pause_durations_ms": PUNCTUATION_MS,
        "voice_actor_column_policy": "Ignored. Only Speaker, Text and assigned_gender are read from book.csv.",
        "alias_map": alias_map,
        "aliases_by_canonical": dict(aliases_by_canonical),
        "character_priority": "Descending count of book.csv rows containing words for each canonical character identity.",
        "speaker_count": len(speaker_profiles),
        "candidate_count": len(candidates),
        "candidate_gender_counts": dict(candidate_gender_counts),
        "candidate_roster_note": (
            "Includes assignment-ready Pocket profiles plus local train_* legacy references "
            "allowed by assign_voices.py for internal audition; train_* remain on provenance hold."
        ),
        "role_gender_counts": dict(role_gender_counts),
        "cast_priorities": priorities,
        "max_voices_per_character": args.max_voices_per_character,
        "refine_top": args.refine_top,
        "reference_speed_grid": reference_speed_options(attempts=args.max_speed_tries),
        "reuse_separation_rows": args.reuse_separation_rows,
        "rendered": bool(args.render),
        "pause_alignment_requested": bool(args.render and not args.skip_pause_alignment),
        "pause_alignment_model": args.pause_asr_model if args.render and not args.skip_pause_alignment else None,
        "generated_at_local": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "render_policy": {
            "stage_1": "Every currently-unused eligible Pocket voice with an exact gender match is auditioned at 1.00 for the current role; this includes local train_* legacy audition controls with provenance hold.",
            "stage_2": "The statically highest-priority --refine-top voices receive the full fixed speed grid; the 1.00 WAV is reused.",
            "cast_options": "One role-by-role cast per static priority mode: user_rating and machine_quality by default.",
            "voice_exclusivity": "Within a cast, a selected actor is removed from later auditions. Reuse is only for the lower half of the static candidate pool, and only when the nearest dialogue rows are sufficiently far apart.",
            "speed_choice": "All tested speeds are retained for listening; no single WPM/pause scalar decides which actor is cast.",
            "pause_location_analysis": "faster-whisper word timestamps compare actual gaps after words with source punctuation boundaries. Whole-clip silence remains a separate approximate metric.",
        },
    }

    # Select all eligible references once; prompt tempo variants are created lazily.
    audition_rows: list[dict[str, Any]] = []
    test_order_rows: list[dict[str, Any]] = []
    cast_rows: list[dict[str, Any]] = []
    render_cache: dict[tuple[str, str, float], dict[str, Any]] = {}
    base_assets: dict[str, dict[str, Any]] = {}
    worker_assets: dict[str, dict[str, Any]] = {}
    prompt_paths: dict[tuple[str, float], Path] = {}
    worker = None
    pause_aligner = None
    pause_alignment_status = "not_rendered"

    if args.render:
        import shutil
        if shutil.which(args.ffmpeg) is None:
            raise FileNotFoundError(f"ffmpeg not found: {args.ffmpeg}")
        sys.path.insert(0, str(project_root))
        from voxnovel_tts_engine import JsonlTTSWorker, prepare_reference_assets

        actor_ids = sorted(candidates, key=str.casefold)
        if not actor_ids:
            raise RuntimeError("No approved Pocket voices are available.")
        base_assets = prepare_reference_assets(
            project_root, actor_ids, output_dir / ".voice_assets", "pocket"
        )
        for actor in actor_ids:
            for speed_value in REFERENCE_SPEED_GRID:
                if math.isclose(speed_value, 1.00, abs_tol=0.001):
                    prompt_path = Path(base_assets[actor]["pocket_prompt"])
                else:
                    prompt_path = (
                        output_dir / ".speed_refs" / actor /
                        f"reference_{int(round(speed_value * 100)):03d}.wav"
                    )
                prompt_paths[(actor, speed_value)] = prompt_path
                synthetic_actor = f"{actor}__tempo_{int(round(speed_value * 100)):03d}"
                worker_assets[synthetic_actor] = {
                    **base_assets[actor],
                    "pocket_prompt": str(prompt_path.resolve()),
                }

        if not args.skip_pause_alignment:
            try:
                pause_aligner = load_pause_aligner(args.pause_asr_model)
                pause_alignment_status = f"enabled:{args.pause_asr_model}"
            except Exception as exc:
                pause_alignment_status = f"unavailable:{type(exc).__name__}: {exc}"
                print(
                    f"WARNING: punctuation pause alignment is unavailable "
                    f"({type(exc).__name__}: {exc}); whole-clip silence metrics will still be saved.",
                    file=sys.stderr,
                )
        else:
            pause_alignment_status = "disabled_by_flag"

        worker = JsonlTTSWorker(
            project_root, "pocket", "cpu", worker_assets,
            python=args.tts_python,
        )
        results["pocket_worker"] = worker.info
        results["pause_alignment_status"] = pause_alignment_status

    def run_candidate_audition(
        speaker: str,
        candidate: dict[str, Any],
        speed_value: float,
        phase: str,
        test_order: int,
        cast_priority: str,
        pause_check: bool = False,
    ) -> dict[str, Any]:
        actor = str(candidate["voice_actor"])
        cache_key = (speaker, actor, float(speed_value))
        existing = render_cache.get(cache_key)
        if existing is not None:
            existing["cast_priorities"].add(cast_priority)
            if pause_check and pause_aligner is not None:
                for record in existing["records"]:
                    if record["status"] == "generated" and expected_pause_seconds(record["text"]) > 0:
                        if record.get("pause_alignment_status") in {
                            "not_checked", "unavailable", "not_requested_for_initial_screen"
                        }:
                            try:
                                aligned = pause_alignment_metrics(
                                    pause_aligner, output_dir / record["output_file"], record["text"]
                                )
                                record["pause_alignment_status"] = aligned["status"]
                                record["pause_alignment_json"] = json.dumps(aligned, ensure_ascii=False)
                            except Exception as exc:
                                record["pause_alignment_status"] = f"error:{type(exc).__name__}"
                                record["pause_alignment_json"] = json.dumps({"error": str(exc)})
            return existing

        lines = selected_lines[speaker]
        line_metrics: list[dict[str, Any]] = []
        records: list[dict[str, Any]] = []
        prompt_path = prompt_paths[(actor, float(speed_value))]
        if speed_value < 0.999 and not prompt_path.is_file():
            prepare_speed_prompt(
                args.ffmpeg,
                Path(base_assets[actor]["pocket_prompt"]),
                prompt_path,
                speed_value,
            )
        synthetic_actor = f"{actor}__tempo_{int(round(speed_value * 100)):03d}"
        for line in lines:
            output_path = (
                output_dir / "auditions" / safe_name(speaker) / actor /
                f"tempo_{speed_value:.2f}" / f"{line['line_id']}.wav"
            )
            record: dict[str, Any] = {
                "speaker": speaker,
                "cast_priorities": cast_priority,
                "candidate_test_order": test_order,
                "voice_actor": actor,
                "phase": phase,
                "reference_speed": speed_value,
                "try_number": list(REFERENCE_SPEED_GRID).index(speed_value) + 1,
                "line_id": line["line_id"],
                "line_types": ",".join(line["line_types"]),
                "text": line["text"],
                "output_file": str(output_path.relative_to(output_dir)),
                "pause_alignment_status": "not_checked",
                "pause_alignment_json": "",
            }
            try:
                response = worker.synthesize(
                    line["text"], synthetic_actor, "en", output_path
                )
                measured = wav_metrics(output_path, line["text"])
                alignment: dict[str, Any] | None = None
                if pause_check and pause_aligner is not None and expected_pause_seconds(line["text"]) > 0:
                    try:
                        alignment = pause_alignment_metrics(pause_aligner, output_path, line["text"])
                        record["pause_alignment_status"] = alignment["status"]
                        record["pause_alignment_json"] = json.dumps(alignment, ensure_ascii=False)
                    except Exception as exc:
                        record["pause_alignment_status"] = f"error:{type(exc).__name__}"
                        record["pause_alignment_json"] = json.dumps({"error": str(exc)})
                elif pause_check and pause_aligner is not None:
                    record["pause_alignment_status"] = "no_internal_punctuation"
                elif pause_check:
                    record["pause_alignment_status"] = pause_alignment_status
                else:
                    record["pause_alignment_status"] = "not_requested_for_initial_screen"
                line_metric = {
                    **measured,
                    "line_id": line["line_id"],
                    "line_types": line["line_types"],
                    "text": line["text"],
                    "output_file": record["output_file"],
                    "pause_alignment": alignment,
                }
                line_metrics.append(line_metric)
                record.update({
                    "status": "generated",
                    "generation_seconds": response.get("generation_seconds", ""),
                    "duration_seconds": measured["duration_seconds"],
                    "estimated_internal_pause_seconds": measured["estimated_internal_pause_seconds"],
                    "expected_internal_pause_seconds": measured["expected_internal_pause_seconds"],
                    "gross_wpm": measured["gross_wpm"],
                    "articulation_wpm": measured["articulation_wpm"],
                    "error": "",
                })
            except Exception as exc:
                record.update({
                    "status": "failed",
                    "generation_seconds": "",
                    "duration_seconds": "",
                    "estimated_internal_pause_seconds": "",
                    "expected_internal_pause_seconds": line["expected_pause_seconds"],
                    "gross_wpm": "",
                    "articulation_wpm": "",
                    "pause_alignment_status": "not_available",
                    "pause_alignment_json": "",
                    "error": f"{type(exc).__name__}: {exc}",
                })
            audition_rows.append(record)
            records.append(record)

        result = {
            "speaker": speaker,
            "voice_actor": actor,
            "reference_speed": float(speed_value),
            "phase": phase,
            "status": "complete" if len(line_metrics) == len(lines) and line_metrics else "incomplete",
            "line_metrics": line_metrics,
            "records": records,
            "cast_priorities": {cast_priority},
            "gross_wpm": None,
            "internal_pause_seconds": None,
            "expected_pause_seconds": None,
        }
        if line_metrics:
            total_words = sum(len(words(item["text"])) for item in line_metrics)
            total_duration = sum(float(item["duration_seconds"]) for item in line_metrics)
            result["gross_wpm"] = round(total_words * 60.0 / max(0.001, total_duration), 2)
            result["internal_pause_seconds"] = round(sum(
                float(item["estimated_internal_pause_seconds"]) for item in line_metrics
            ), 3)
            result["expected_pause_seconds"] = round(sum(
                float(item["expected_internal_pause_seconds"]) for item in line_metrics
            ), 3)
        render_cache[cache_key] = result
        return result

    try:
        for priority in priorities:
            used_actors: set[str] = set()
            assignment_counts: Counter[str] = Counter()
            assigned_roles_by_actor: dict[str, list[str]] = defaultdict(list)

            for role_index, speaker in enumerate(roles, start=1):
                profile = speaker_profiles[speaker]
                gender = profile.get("gender", "unknown")
                ordered = order_candidates(profile, candidates, quality_table, priority)
                eligible_pool = ordered
                available = [item for item in ordered if item["voice_actor"] not in used_actors]
                if args.max_voices_per_character:
                    available = available[:args.max_voices_per_character]

                # Stage one: test every still-unused exact-gender candidate at 1.00.
                baseline_by_actor: dict[str, dict[str, Any]] = {}
                test_order_by_actor: dict[str, int] = {}
                for index, candidate in enumerate(available, start=1):
                    actor = candidate["voice_actor"]
                    test_order_by_actor[actor] = index
                    baseline = None
                    if args.render:
                        baseline = run_candidate_audition(
                            speaker, candidate, 1.00, "baseline", index, priority,
                            pause_check=False,
                        )
                    baseline_by_actor[actor] = baseline or {"status": "planned"}

                    test_order_rows.append({
                        "cast_priority": priority,
                        "speaker": speaker,
                        "role_order": role_index,
                        "line_count": profile["line_count"],
                        "word_count": profile["word_count"],
                        "gender": gender,
                        "test_order": index,
                        "voice_actor": actor,
                        "static_rank": candidate["static_rank"],
                        "priority_tier": candidate["priority_tier"],
                        "user_rating": candidate["user_rating"],
                        "machine_quality_rank": candidate.get("machine_quality_rank", ""),
                        "machine_quality_percentile": candidate.get("machine_quality_percentile", ""),
                        "baseline_status": baseline_by_actor[actor]["status"],
                        "speed_refined": False,
                        "speed_trials": "1.00",
                    })

                # Stage two: the top N *static actors* receive all requested tempos.
                # The base 1.00 WAV is reused; no candidate gets an untested tempo estimate.
                refine_candidates = available[:args.refine_top]
                if args.render:
                    for candidate in refine_candidates:
                        actor = candidate["voice_actor"]
                        baseline = baseline_by_actor.get(actor, {})
                        if baseline.get("status") != "complete":
                            continue
                        test_order = test_order_by_actor[actor]
                        # Run word-timestamp pause checks on the 1.00 baseline for this shortlist.
                        run_candidate_audition(
                            speaker, candidate, 1.00, "baseline", test_order, priority,
                            pause_check=True,
                        )
                        for speed_value in reference_speed_options(attempts=args.max_speed_tries)[1:]:
                            run_candidate_audition(
                                speaker, candidate, speed_value, "speed_refinement",
                                test_order, priority, pause_check=True,
                            )
                        order_entry = next(
                            (item for item in reversed(test_order_rows)
                             if item["cast_priority"] == priority
                             and item["speaker"] == speaker
                             and item["voice_actor"] == actor),
                            None,
                        )
                        if order_entry is not None:
                            order_entry["speed_refined"] = True
                            order_entry["speed_trials"] = ",".join(
                                f"{value:.2f}" for value in REFERENCE_SPEED_GRID[:args.max_speed_tries]
                            )

                # Cast choice is driven by the selected static priority policy.
                # Role-specific audio measurements are retained for human review,
                # but gross WPM is not allowed to masquerade as character suitability.
                selected = None
                for candidate in available:
                    actor = candidate["voice_actor"]
                    if not args.render or baseline_by_actor.get(actor, {}).get("status") == "complete":
                        selected = candidate
                        break

                if selected is not None:
                    actor = selected["voice_actor"]
                    used_actors.add(actor)
                    assigned_roles_by_actor[actor].append(speaker)
                    assignment_counts[actor] += 1
                    cast_rows.append({
                        "cast_priority": priority,
                        "role_order": role_index,
                        "speaker": speaker,
                        "aliases": "; ".join(profile.get("aliases", [])),
                        "line_count": profile["line_count"],
                        "word_count": profile["word_count"],
                        "gender": gender,
                        "voice_actor": actor,
                        "priority_tier": selected["priority_tier"],
                        "user_rating": selected["user_rating"],
                        "machine_quality_rank": selected.get("machine_quality_rank", ""),
                        "machine_quality_percentile": selected.get("machine_quality_percentile", ""),
                        "assignment_permitted": selected.get("assignment_permitted", True),
                        "usage_status": selected.get("usage_status", ""),
                        "assignment_kind": "unique",
                        "auditioned_for_this_role": bool(args.render),
                        "reuse_source_speakers": "",
                        "minimum_reuse_row_gap": "",
                        "default_reference_speed": 1.00,
                        "available_voice_count": len(eligible_pool),
                    })
                    continue

                # No unused actor remains. Match assign_voices.py's lower-half
                # reuse rule, then add the requested dialogue-proximity safeguard.
                protected_count = (len(eligible_pool) + 1) // 2
                reusable = eligible_pool[protected_count:]
                safe_reuse: list[tuple[int, int, dict[str, Any], int | None, list[str]]] = []
                pool_position = {
                    item["voice_actor"]: index for index, item in enumerate(eligible_pool)
                }
                for candidate in reusable:
                    actor = candidate["voice_actor"]
                    if actor not in assigned_roles_by_actor:
                        continue
                    safe, gap, existing_roles = reusable_actor_is_safe(
                        actor, speaker, assigned_roles_by_actor, row_positions,
                        args.reuse_separation_rows,
                    )
                    if safe:
                        safe_reuse.append((
                            assignment_counts[actor],
                            pool_position[actor],
                            candidate,
                            gap,
                            existing_roles,
                        ))
                if safe_reuse:
                    safe_reuse.sort(key=lambda item: (item[0], item[1]))
                    _count, _position, reused, gap, existing_roles = safe_reuse[0]
                    actor = reused["voice_actor"]
                    assigned_roles_by_actor[actor].append(speaker)
                    assignment_counts[actor] += 1
                    cast_rows.append({
                        "cast_priority": priority,
                        "role_order": role_index,
                        "speaker": speaker,
                        "aliases": "; ".join(profile.get("aliases", [])),
                        "line_count": profile["line_count"],
                        "word_count": profile["word_count"],
                        "gender": gender,
                        "voice_actor": actor,
                        "priority_tier": reused["priority_tier"],
                        "user_rating": reused["user_rating"],
                        "machine_quality_rank": reused.get("machine_quality_rank", ""),
                        "machine_quality_percentile": reused.get("machine_quality_percentile", ""),
                        "assignment_permitted": reused.get("assignment_permitted", True),
                        "usage_status": reused.get("usage_status", ""),
                        "assignment_kind": "reused_lower_half",
                        "auditioned_for_this_role": False,
                        "reuse_source_speakers": "; ".join(existing_roles),
                        "minimum_reuse_row_gap": gap if gap is not None else "",
                        "default_reference_speed": 1.00,
                        "available_voice_count": 0,
                    })
                else:
                    cast_rows.append({
                        "cast_priority": priority,
                        "role_order": role_index,
                        "speaker": speaker,
                        "aliases": "; ".join(profile.get("aliases", [])),
                        "line_count": profile["line_count"],
                        "word_count": profile["word_count"],
                        "gender": gender,
                        "voice_actor": "",
                        "priority_tier": "",
                        "user_rating": "",
                        "machine_quality_rank": "",
                        "machine_quality_percentile": "",
                        "assignment_permitted": "",
                        "usage_status": "",
                        "assignment_kind": "unassigned_no_safe_reuse",
                        "auditioned_for_this_role": False,
                        "reuse_source_speakers": "",
                        "minimum_reuse_row_gap": "",
                        "default_reference_speed": "",
                        "available_voice_count": 0,
                    })
    finally:
        if worker is not None:
            worker.close()

    # Update cache rows with all cast strategies that reused the same generated clips.
    for item in render_cache.values():
        priorities_for_clip = ";".join(sorted(item["cast_priorities"]))
        for record in item["records"]:
            record["cast_priorities"] = priorities_for_clip

    results["pause_alignment_status"] = pause_alignment_status
    results["render_cache_entries"] = len(render_cache)
    results["candidate_test_order_count"] = len(test_order_rows)
    results["cast_suggestion_count"] = len(cast_rows)
    results["representative_lines"] = selected_lines
    results["cast_summary"] = {
        priority: {
            "unique_assignments": sum(
                row["cast_priority"] == priority and row["assignment_kind"] == "unique"
                for row in cast_rows
            ),
            "reused_assignments": sum(
                row["cast_priority"] == priority and row["assignment_kind"] == "reused_lower_half"
                for row in cast_rows
            ),
            "unassigned": sum(
                row["cast_priority"] == priority and row["assignment_kind"] == "unassigned_no_safe_reuse"
                for row in cast_rows
            ),
        }
        for priority in priorities
    }

    write_outputs(
        output_dir, speaker_rows, speaker_profiles, test_order_rows,
        audition_rows, cast_rows, results,
    )
    print(f"Characters analysed: {len(speaker_profiles)}")
    print(f"Approved Pocket voices: {len(candidates)}")
    print(
        "Approved Pocket voices by reviewed gender: "
        + ", ".join(f"{gender}={candidate_gender_counts.get(gender, 0)}"
                    for gender in ("male", "female", "unknown"))
    )
    print(f"Roles ordered by line count: {len(roles)}")
    print(f"Output: {output_dir}")
    if not args.render:
        print("Rendering: disabled (cast suggestions and audition order only)")
    else:
        print(f"Rendering: enabled; {len(audition_rows)} WAVs generated or attempted")
        print(f"Word-timestamp pause alignment: {pause_alignment_status}")
    for priority in priorities:
        summary = results["cast_summary"][priority]
        print(
            f"  Cast ({priority}): {summary['unique_assignments']} unique, "
            f"{summary['reused_assignments']} reused, {summary['unassigned']} unassigned"
        )
    print("  Role order: " + " -> ".join(
        f"{speaker} ({speaker_profiles[speaker]['line_count']})"
        for speaker in roles[:5]
    ))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
