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
            category_target_wpm = (
                category_word_count * 60.0 /
                (category_word_count * 60.0 / DEFAULT_ARTICULATION_WPM + category_pause_seconds)
                if category_word_count else None
            )
            category_profile[sample_id] = {
                "category": CATEGORY_NAMES[sample_id],
                "line_count": len(items),
                "word_count": category_word_count,
                "word_weight": round(category_word_count / max(1, sum(len(words(t)) for t in texts)), 5),
                "line_words": _summary([float(n) for n in item_words]),
                "expected_internal_pause_seconds": round(category_pause_seconds, 3),
                "target_gross_wpm": round(category_target_wpm, 2) if category_target_wpm else None,
                "punctuation_counts": {key: item_punc.get(key, 0) for key in PUNCTUATION_MS},
                "punctuation_per_100_words": {
                    key: round(item_punc.get(key, 0) * 100 / max(1, category_word_count), 3)
                    for key in PUNCTUATION_MS
                },
            }
            word_weights[sample_id] = sum(item_words)

        total_words = sum(len(words(text)) for text in texts)
        internal_pause_seconds = sum(expected_pause_seconds(text) for text in texts)
        expected_gross_wpm = (
            total_words * 60.0 /
            (total_words * 60.0 / DEFAULT_ARTICULATION_WPM + internal_pause_seconds)
            if total_words else DEFAULT_ARTICULATION_WPM
        )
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
            "target_gross_wpm": round(expected_gross_wpm, 2),
            "delivery_types": category_profile,
            "delivery_word_weights": word_weights,
        }
        profiles[speaker] = profile
        summary_rows.append({
            "speaker": speaker,
            "line_count": len(texts),
            "word_count": total_words,
            "gender": "",
            "target_gross_wpm": profile["target_gross_wpm"],
            "expected_internal_pause_seconds": profile["expected_internal_pause_seconds"],
            **{f"{key}_count": punc.get(key, 0) for key in PUNCTUATION_MS},
            **{f"{sample_id}_line_count": category_profile[sample_id]["line_count"] for sample_id in SAMPLE_IDS},
            **{f"{sample_id}_word_count": category_profile[sample_id]["word_count"] for sample_id in SAMPLE_IDS},
            **{f"{sample_id}_word_weight": category_profile[sample_id]["word_weight"] for sample_id in SAMPLE_IDS},
            **{f"{sample_id}_expected_pause_seconds": category_profile[sample_id]["expected_internal_pause_seconds"] for sample_id in SAMPLE_IDS},
            **{f"{sample_id}_target_gross_wpm": category_profile[sample_id]["target_gross_wpm"] or "" for sample_id in SAMPLE_IDS},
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

def approved_profiles(registry_path: Path) -> dict[str, dict[str, Any]]:
    data = json.loads(registry_path.read_text(encoding="utf-8"))
    profiles = data.get("profiles", {})
    result: dict[str, dict[str, Any]] = {}
    for actor in data.get("engines", {}).get("pocket", {}).get("assignment_ready_profile_ids", []):
        profile = profiles.get(actor)
        if not isinstance(profile, dict):
            continue
        state = profile.get("engines", {}).get("pocket", {})
        source = profile.get("source", {})
        if not (
            state.get("assignment_ready") is True
            and state.get("generation_test") == "passed"
            and state.get("user_review") == "approved"
            and source.get("assignment_permitted", True) is not False
        ):
            continue
        assessment = profile.get("user_assessments", {}).get("pocket", {})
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
        if role_gender in {"male", "female"} and candidate.get("gender") != role_gender:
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

def representative_lines(texts: list[str], max_punctuation_examples: int = 2) -> list[dict[str, Any]]:
    sentences = [s for text in texts for s in sentence_spans(text)]
    if not sentences:
        return []
    candidates = []
    for index, text in enumerate(sentences):
        p = punctuation_counts(text)
        wc = len(words(text))
        candidates.append({"line_id": f"L{index + 1:03d}", "text": text, "word_count": wc, "punctuation": p})

    selected: list[dict[str, Any]] = []
    def add(kind: str, candidate: dict[str, Any] | None) -> None:
        if candidate is None:
            return
        existing = next((item for item in selected if item["text"] == candidate["text"]), None)
        if existing:
            existing["line_types"].append(kind)
            return
        selected.append({**candidate, "line_types": [kind]})

    short = [item for item in candidates if 1 <= item["word_count"] <= 12
             and item["punctuation"]["question"] == 0
             and item["punctuation"]["exclamation"] == 0
             and item["punctuation"]["dash"] == 0
             and item["punctuation"]["ellipsis"] == 0]
    add("short_statement", min(short, key=lambda item: (abs(item["word_count"] - 7), item["line_id"])) if short else
        min(candidates, key=lambda item: (abs(item["word_count"] - 7), item["line_id"])))
    long_lines = [item for item in candidates if item["word_count"] >= 20]
    add("long_sentence", max(long_lines, key=lambda item: (item["word_count"], item["line_id"])) if long_lines else
        max(candidates, key=lambda item: (item["word_count"], item["line_id"])))
    questions = [item for item in candidates if item["punctuation"]["question"]]
    add("question", max(questions, key=lambda item: (item["word_count"], item["line_id"])) if questions else None)

    # Pick up to two punctuation types with the highest speaker-specific rate,
    # excluding '?' (already tested) and common sentence-final full stops.
    aggregate = Counter()
    for item in candidates:
        aggregate.update(item["punctuation"])
    punctuation_priority = ("comma", "dash", "ellipsis", "semicolon", "colon", "exclamation")
    total_speaker_words = max(1, sum(len(words(text)) for text in texts))
    characteristic_types = sorted(
        punctuation_priority,
        key=lambda key: (
            -(aggregate[key] * 100.0 / total_speaker_words),
            punctuation_priority.index(key),
        ),
    )
    for punctuation in characteristic_types:
        if len([x for x in selected if any(t.startswith("punctuation:") for t in x["line_types"])]) >= max_punctuation_examples:
            break
        if aggregate[punctuation] <= 0:
            continue
        options = [item for item in candidates if item["punctuation"][punctuation] > 0]
        if options:
            chosen = max(options, key=lambda item: (
                item["punctuation"][punctuation], min(item["word_count"], 40), item["line_id"]
            ))
            add(f"punctuation:{punctuation}", chosen)
    for index, item in enumerate(selected, start=1):
        item["line_id"] = f"A{index:02d}"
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
    test_order: dict[str, list[dict[str, Any]]],
    rankings: dict[str, list[dict[str, Any]]] | None,
    audition_rows: list[dict[str, Any]],
    results: dict[str, Any],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "speaker_delivery_profiles.csv", speaker_rows,
              list(speaker_rows[0].keys()) if speaker_rows else
              ["speaker", "line_count", "word_count", "gender", "target_gross_wpm"])
    flat_order = [
        item for speaker in sorted(test_order, key=str.casefold)
        for item in test_order[speaker]
    ]
    write_csv(output_dir / "candidate_test_order.csv", flat_order, [
        "speaker", "test_order", "voice_actor", "gender", "benchmark_order_score",
        "benchmark_cadence_fit", "machine_quality_percentile", "user_rating",
        "benchmark_weighted_gross_wpm", "benchmark_order_data_available",
        "target_gross_wpm", "estimated_reference_speed",
        "baseline_trial_score", "best_reference_speed", "best_trial_score",
        "render_status", "source_license", "source_attribution", "source_citation",
    ])
    rankings_path = output_dir / "candidate_rankings.csv"
    if rankings is None:
        # Do not leave a stale ranking from an earlier render in an analysis-only run.
        rankings_path.unlink(missing_ok=True)
        results.pop("candidate_rankings", None)
    else:
        flat_rankings = [
            item for speaker in sorted(rankings, key=str.casefold)
            for item in rankings[speaker]
        ]
        write_csv(output_dir / "candidate_rankings.csv", flat_rankings, [
            "speaker", "rank", "voice_actor", "gender", "book_trial_score",
            "baseline_trial_score", "best_reference_speed", "benchmark_order_score",
            "machine_quality_percentile", "user_rating", "render_status",
            "source_license", "source_attribution", "source_citation",
        ])
        results["candidate_rankings"] = rankings
    write_csv(output_dir / "auditions.csv", audition_rows, [
        "speaker", "candidate_test_order", "voice_actor", "phase", "reference_speed",
        "try_number", "line_id", "line_types", "text", "output_file", "status",
        "duration_seconds", "estimated_internal_pause_seconds",
        "expected_internal_pause_seconds", "gross_wpm", "articulation_wpm",
        "trial_score", "error",
    ])
    results["speaker_profiles"] = profiles
    results["candidate_test_order"] = test_order
    results["auditions"] = audition_rows
    write_json(output_dir / "results.json", results)

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--book-csv", type=Path, default=Path("Working_files/Book/book.csv"))
    parser.add_argument("--voice-registry", type=Path, default=Path("voice_library/voice_registry.json"))
    parser.add_argument("--quality-csv", type=Path, default=Path("voice_library/pocket_machine_quality.csv"))
    parser.add_argument("--pause-config", type=Path, default=Path("pause_defaults.json"),
                        help="Punctuation pause durations used as the target pause budget.")
    parser.add_argument("--benchmark-zip", type=Path, default=Path("experiments/results/pocket_cadence_benchmark.zip"))
    parser.add_argument("--analysis-zip", type=Path, default=Path("experiments/results/pocket_cadence_analysis.zip"))
    parser.add_argument("--benchmark-dir", type=Path, default=Path("Working_files/pocket_cadence_benchmark"))
    parser.add_argument("--output-dir", type=Path, default=Path("Working_files/character_voice_fit"))
    parser.add_argument(
        "--max-voices-per-character", "--top-k",
        dest="max_voices_per_character", type=int, default=25,
        help="Maximum approved voices to audition per character, in benchmark-based test order; 0 means all.",
    )
    parser.add_argument("--target-speed-percentile", type=float, default=0.50,
                        help="Desired relative pace within each benchmark delivery type; 0.5 is cohort median.")
    parser.add_argument("--target-articulation-wpm", type=float, default=DEFAULT_ARTICULATION_WPM,
                        help="Soft starting pace used with expected punctuation pauses.")
    parser.add_argument("--max-punctuation-examples", type=int, default=2)
    parser.add_argument("--max-speakers", type=int, default=0,
                        help="Limit the number of book characters to test; 0 means all.")
    parser.add_argument("--max-speed-tries", type=int, default=3,
                        help="Total tempo trials for refined voices, including the mandatory 1.00 baseline (1-5).")
    parser.add_argument("--refine-top", type=int, default=2,
                        help="After baseline auditions, try alternate tempos for this many best-measured voices per character.")
    parser.add_argument("--minimum-speed-improvement", type=float, default=0.05,
                        help="Minimum relative trial-score improvement required to replace 1.00 (default 0.05 = 5%%).")
    parser.add_argument("--render", action="store_true", help="Generate Pocket audition WAVs and measured rankings.")
    parser.add_argument("--rerun-benchmark", action="store_true",
                        help="Regenerate the approved-voice Pocket benchmark into the experiment output directory.")
    parser.add_argument("--tts-python", default=None, help="Optional Pocket worker interpreter override.")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()

    if args.max_voices_per_character < 0:
        parser.error("--max-voices-per-character cannot be negative (0 means all).")
    if not 1 <= args.max_speed_tries <= MAX_TRIES_LIMIT:
        parser.error(f"--max-speed-tries must be between 1 and {MAX_TRIES_LIMIT}.")
    if args.max_speakers < 0:
        parser.error("--max-speakers cannot be negative.")
    if args.max_punctuation_examples < 0:
        parser.error("--max-punctuation-examples cannot be negative.")
    if args.refine_top < 0:
        parser.error("--refine-top cannot be negative.")
    if not 0.0 <= args.minimum_speed_improvement <= 1.0:
        parser.error("--minimum-speed-improvement must be between 0 and 1.")
    if not 0.0 <= args.target_speed_percentile <= 1.0:
        parser.error("--target-speed-percentile must be between 0 and 1.")
    if args.target_articulation_wpm <= 0:
        parser.error("--target-articulation-wpm must be positive.")

    project_root = Path.cwd().resolve()
    resolve = lambda value: value if value.is_absolute() else project_root / value
    book_path = resolve(args.book_csv)
    registry_path = resolve(args.voice_registry)
    quality_path = resolve(args.quality_csv)
    pause_config_path = resolve(args.pause_config)
    global PUNCTUATION_MS
    PUNCTUATION_MS = load_pause_durations(pause_config_path)
    benchmark_zip = resolve(args.benchmark_zip)
    analysis_zip = resolve(args.analysis_zip)
    output_dir = resolve(args.output_dir)
    book_rows = read_csv(book_path)
    required = {"Speaker", "Text"}
    available = set(book_rows[0].keys()) if book_rows else set()
    missing = required - available
    if missing:
        raise ValueError(f"book.csv needs columns {sorted(missing)}; missing {sorted(missing)}")
    if not book_rows:
        raise ValueError(f"book.csv contains no rows: {book_path}")

    speaker_rows, speaker_profiles = analyze_speakers(book_rows)
    candidates = approved_profiles(registry_path)
    for profile in speaker_profiles.values():
        total_words = int(profile["word_count"])
        pause_seconds = float(profile["expected_internal_pause_seconds"])
        profile["target_articulation_wpm"] = args.target_articulation_wpm
        profile["target_gross_wpm"] = round(
            total_words * 60.0 / (total_words * 60.0 / args.target_articulation_wpm + pause_seconds)
            if total_words else args.target_articulation_wpm, 2
        )
        for category in profile["delivery_types"].values():
            category_words = int(category["word_count"])
            category_pauses = float(category["expected_internal_pause_seconds"])
            category["target_gross_wpm"] = round(
                category_words * 60.0 /
                (category_words * 60.0 / args.target_articulation_wpm + category_pauses), 2
            ) if category_words else None
    for row in speaker_rows:
        speaker_profile = speaker_profiles[row["speaker"]]
        row["gender"] = speaker_profile["gender"]
        row["target_gross_wpm"] = speaker_profile["target_gross_wpm"]
        for category_id, category in speaker_profile["delivery_types"].items():
            row[f"{category_id}_target_gross_wpm"] = category["target_gross_wpm"] or ""
    if args.max_speakers:
        speaker_rows = select_speaker_rows(speaker_rows, args.max_speakers)
        selected_names = {row["speaker"] for row in speaker_rows}
        speaker_profiles = {
            key: value for key, value in speaker_profiles.items() if key in selected_names
        }

    refreshed_cadence = None
    if args.rerun_benchmark:
        if not args.render:
            parser.error("--rerun-benchmark requires --render (it actually generates benchmark audio).")
        refreshed_cadence = refresh_benchmark(project_root, output_dir, registry_path, args.tts_python)
    speed_table = load_speed_profiles(
        project_root, benchmark_zip, analysis_zip, refreshed_cadence, resolve(args.benchmark_dir)
    )
    quality_table = load_quality(quality_path)

    # The historical benchmark determines audition order only. It must not be
    # represented as a book-specific voice ranking.
    test_order: dict[str, list[dict[str, Any]]] = {}
    for speaker, profile in speaker_profiles.items():
        ordered = order_candidates(
            profile, candidates, speed_table, quality_table, args.target_speed_percentile
        )
        selected = ordered[:args.max_voices_per_character] if args.max_voices_per_character else ordered
        test_order[speaker] = selected
    for row in test_order.values():
        for index, candidate in enumerate(row, start=1):
            candidate["test_order"] = index

    live_cadence_csv = resolve(args.benchmark_dir) / "cadence_rows.csv"
    local_speed_grades_csv = project_root / "Working_files" / "pocket_cadence_analysis" / "voice_speed_grades.csv"
    if refreshed_cadence is not None:
        speed_data_source = refreshed_cadence
    elif live_cadence_csv.is_file():
        speed_data_source = live_cadence_csv
    elif local_speed_grades_csv.is_file():
        speed_data_source = local_speed_grades_csv
    else:
        speed_data_source = analysis_zip

    results: dict[str, Any] = {
        "script_version": SCRIPT_VERSION,
        "book_csv": str(book_path),
        "voice_registry": str(registry_path),
        "benchmark_source": str(refreshed_cadence or benchmark_zip),
        "speed_data_source": str(speed_data_source),
        "benchmark_refreshed": bool(args.rerun_benchmark),
        "quality_source": str(quality_path),
        "pause_config_source": str(pause_config_path),
        "pause_durations_ms": PUNCTUATION_MS,
        "target_speed_percentile": args.target_speed_percentile,
        "target_articulation_wpm": args.target_articulation_wpm,
        "speed_reference_note": (
            "Benchmark speed and quality data determine test order only. Every tested "
            "voice is rendered at the original 1.00 reference tempo. Only generated "
            "book-specific measurements determine the final ranking."
        ),
        "voice_actor_column_policy": "Ignored. Only Speaker, Text and assigned_gender are read from book.csv.",
        "candidate_count": len(candidates),
        "speaker_count": len(speaker_profiles),
        "voices_tested_per_character_limit": args.max_voices_per_character,
        "generated_at_local": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "final_ranking_status": "pending_render" if args.render else "not_created_analysis_only",
    }

    audition_rows: list[dict[str, Any]] = []
    selected_lines: dict[str, list[dict[str, Any]]] = {}
    for speaker in speaker_profiles:
        selected_lines[speaker] = representative_lines(
            [row.get("Text", "") for row in book_rows
             if (row.get("Speaker") or "").strip() == speaker],
            args.max_punctuation_examples,
        )
    results["representative_lines"] = selected_lines
    results["render_policy"] = {
        "benchmark_use": "test_order_only",
        "max_voices_per_character": args.max_voices_per_character,
        "baseline_reference_speed": 1.00,
        "every_tested_voice_gets_baseline": True,
        "refined_candidates_per_character": args.refine_top,
        "max_tempo_trials_for_refined_candidate_including_baseline": args.max_speed_tries,
        "reference_speed_grid": list(REFERENCE_SPEED_GRID),
        "minimum_relative_improvement_to_replace_baseline": args.minimum_speed_improvement,
        "refinement_selection": "best complete book-specific 1.00 baseline audition scores",
        "final_ranking": "book-specific generated audition trial score only",
        "pause_measurement": "Approximate internal silence from 10ms RMS frames; not word-level forced alignment.",
    }

    candidate_rankings: dict[str, list[dict[str, Any]]] | None = None
    if args.render:
        import shutil
        if shutil.which(args.ffmpeg) is None:
            raise FileNotFoundError(f"ffmpeg not found: {args.ffmpeg}")
        sys.path.insert(0, str(project_root))
        from voxnovel_tts_engine import JsonlTTSWorker, prepare_reference_assets

        actor_ids = sorted({
            item["voice_actor"]
            for shortlist in test_order.values()
            for item in shortlist
        })
        if not actor_ids:
            raise RuntimeError(
                "No gender-compatible approved Pocket candidates were available to audition."
            )

        base_assets = prepare_reference_assets(
            project_root, actor_ids, output_dir / ".voice_assets", "pocket"
        )
        # The persistent worker receives its complete actor map at startup.
        # Prepare all prompt variants up front; actual TTS is still limited to
        # baseline auditions plus variants for the best measured baseline voices.
        worker_assets: dict[str, dict[str, Any]] = {}
        prompt_cache: dict[tuple[str, float], Path] = {}
        for actor in actor_ids:
            base_prompt = Path(base_assets[actor]["pocket_prompt"])
            for speed_value in REFERENCE_SPEED_GRID:
                if math.isclose(speed_value, 1.0, abs_tol=0.001):
                    prompt_path = base_prompt
                else:
                    prompt_path = (
                        output_dir / ".speed_refs" / actor /
                        f"reference_{int(round(speed_value * 100)):03d}.wav"
                    )
                    if not prompt_path.is_file():
                        prepare_speed_prompt(args.ffmpeg, base_prompt, prompt_path, speed_value)
                prompt_cache[(actor, speed_value)] = prompt_path
                synthetic_actor = f"{actor}__tempo_{int(round(speed_value * 100)):03d}"
                worker_assets[synthetic_actor] = {
                    **base_assets[actor],
                    "pocket_prompt": str(prompt_path.resolve()),
                }

        baseline_jobs: list[dict[str, Any]] = []
        for speaker, shortlist in test_order.items():
            lines = selected_lines.get(speaker, [])
            if not lines:
                continue
            profile = speaker_profiles[speaker]
            for candidate in shortlist:
                actor = candidate["voice_actor"]
                baseline_jobs.append({
                    "speaker": speaker,
                    "profile": profile,
                    "candidate": candidate,
                    "actor": actor,
                    "reference_speed": 1.00,
                    "try_number": 1,
                    "phase": "baseline",
                    "lines": lines,
                })

        attempts_by_candidate: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        worker = JsonlTTSWorker(
            project_root, "pocket", "cpu", worker_assets,
            python=args.tts_python,
        )
        results["pocket_worker"] = worker.info

        def execute_jobs(jobs: list[dict[str, Any]]) -> None:
            for job_index, job in enumerate(jobs, start=1):
                speaker = job["speaker"]
                candidate = job["candidate"]
                actor = job["actor"]
                speed_value = job["reference_speed"]
                synthetic_actor = f"{actor}__tempo_{int(round(speed_value * 100)):03d}"
                line_metrics: list[dict[str, Any]] = []
                print(
                    f"[{job['phase']} {job_index}/{len(jobs)}] {speaker} / {actor} / "
                    f"reference {speed_value:.2f}",
                    flush=True,
                )
                job_records: list[dict[str, Any]] = []
                for line in job["lines"]:
                    output_path = (
                        output_dir / "auditions" / safe_name(speaker) / actor /
                        f"tempo_{speed_value:.2f}" / f"{line['line_id']}.wav"
                    )
                    record = {
                        "speaker": speaker,
                        "candidate_test_order": candidate["test_order"],
                        "voice_actor": actor,
                        "phase": job["phase"],
                        "reference_speed": speed_value,
                        "try_number": job["try_number"],
                        "line_id": line["line_id"],
                        "line_types": ",".join(line["line_types"]),
                        "text": line["text"],
                        "output_file": str(output_path.relative_to(output_dir)),
                    }
                    try:
                        worker.synthesize(line["text"], synthetic_actor, "en", output_path)
                        measured = wav_metrics(output_path, line["text"])
                        line_metrics.append({
                            **measured,
                            "line_id": line["line_id"],
                            "line_types": line["line_types"],
                            "text": line["text"],
                            "output_file": record["output_file"],
                        })
                        record.update({
                            "status": "generated",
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
                            "duration_seconds": "",
                            "estimated_internal_pause_seconds": "",
                            "expected_internal_pause_seconds": line["expected_pause_seconds"],
                            "gross_wpm": "",
                            "articulation_wpm": "",
                            "error": f"{type(exc).__name__}: {exc}",
                        })
                    audition_rows.append(record)
                    job_records.append(record)

                # A trial is comparable only when every selected representative
                # line was generated and measured successfully.
                if len(line_metrics) == len(job["lines"]) and line_metrics:
                    trial_score = score_trial(
                        line_metrics, float(job["profile"]["target_gross_wpm"])
                    )
                    attempts_by_candidate[(speaker, actor)].append({
                        "reference_speed": speed_value,
                        "try_number": job["try_number"],
                        "phase": job["phase"],
                        "trial_score": trial_score,
                        "line_metrics": line_metrics,
                    })
                    for record in job_records:
                        record["trial_score"] = trial_score
                else:
                    for record in job_records:
                        record["trial_score"] = ""

        try:
            # Phase one: every selected voice gets the original, unmodified 1.00 reference.
            execute_jobs(baseline_jobs)

            # Phase two: choose refinement candidates using measured 1.00 book auditions,
            # not the benchmark order. Baseline is already a completed attempt.
            refinement_jobs: list[dict[str, Any]] = []
            for speaker, shortlist in test_order.items():
                measured_baselines = []
                for candidate in shortlist:
                    attempts = attempts_by_candidate.get((speaker, candidate["voice_actor"]), [])
                    baseline = next(
                        (item for item in attempts
                         if math.isclose(item["reference_speed"], 1.0, abs_tol=0.001)),
                        None,
                    )
                    if baseline is not None:
                        measured_baselines.append((baseline["trial_score"], candidate))
                measured_baselines.sort(
                    key=lambda item: (item[0], item[1]["test_order"], item[1]["voice_actor"])
                )
                for _baseline_score, candidate in measured_baselines[:args.refine_top]:
                    actor = candidate["voice_actor"]
                    options = reference_speed_options(
                        float(candidate["estimated_reference_speed"]),
                        args.max_speed_tries,
                        refine=True,
                    )
                    for try_number, speed_value in enumerate(options[1:], start=2):
                        refinement_jobs.append({
                            "speaker": speaker,
                            "profile": speaker_profiles[speaker],
                            "candidate": candidate,
                            "actor": actor,
                            "reference_speed": speed_value,
                            "try_number": try_number,
                            "phase": "refinement",
                            "lines": selected_lines[speaker],
                        })
            execute_jobs(refinement_jobs)
        finally:
            worker.close()

        candidate_rankings = {}
        for speaker, shortlist in test_order.items():
            measured_candidates = []
            for candidate in shortlist:
                attempts = attempts_by_candidate.get((speaker, candidate["voice_actor"]), [])
                baseline = next(
                    (item for item in attempts
                     if math.isclose(item["reference_speed"], 1.0, abs_tol=0.001)),
                    None,
                )
                if baseline is None:
                    candidate["render_status"] = "baseline_failed"
                    candidate["baseline_trial_score"] = None
                    candidate["best_trial_score"] = None
                    candidate["best_reference_speed"] = None
                    continue
                best = choose_best_trial(attempts, args.minimum_speed_improvement)
                candidate["baseline_trial_score"] = baseline["trial_score"]
                candidate["best_reference_speed"] = best["reference_speed"] if best else 1.00
                candidate["best_trial_score"] = best["trial_score"] if best else baseline["trial_score"]
                candidate["render_status"] = "measured"
                candidate["best_rendered_metrics"] = best["line_metrics"] if best else baseline["line_metrics"]
                candidate["speed_trials"] = [
                    {
                        "reference_speed": item["reference_speed"],
                        "trial_score": item["trial_score"],
                        "rendered_line_count": len(item["line_metrics"]),
                        "phase": item["phase"],
                    }
                    for item in attempts
                ]
                candidate["book_trial_score"] = candidate["best_trial_score"]
                measured_candidates.append(candidate)
            measured_candidates.sort(key=lambda item: (
                item["book_trial_score"],
                item["voice_actor"],
            ))
            candidate_rankings[speaker] = measured_candidates
            for rank, candidate in enumerate(measured_candidates, start=1):
                candidate["rank"] = rank
        results["final_ranking_status"] = "based_on_book_specific_generated_auditions"
        results["ranking_score_definition"] = (
            "Lower is better: measured book-specific audition score (70% relative gross-WPM "
            "error, 30% approximate internal-pause error). Benchmark scores do not contribute."
        )
        results["speed_selection_rule"] = (
            "The 1.00 original reference is mandatory and remains selected unless an alternative "
            "tempo improves the measured trial score by at least the configured relative threshold."
        )

    write_outputs(
        output_dir, speaker_rows, speaker_profiles, test_order,
        candidate_rankings, audition_rows, results,
    )
    print(f"Characters analysed: {len(speaker_profiles)}")
    print(f"Approved Pocket candidates: {len(candidates)}")
    print(f"Maximum voices tested per character: {args.max_voices_per_character or 'all'}")
    print(f"Output: {output_dir}")
    if not args.render:
        print("Rendering: disabled (benchmark order only; no book-specific voice ranking)")
    else:
        print("Rendering: enabled; final ranking uses generated book-specific measurements")
    for speaker in sorted(test_order, key=lambda name: -speaker_profiles[name]["word_count"])[:10]:
        candidates_for_speaker = (
            candidate_rankings.get(speaker, []) if candidate_rankings is not None
            else test_order[speaker]
        )
        top = candidates_for_speaker[:3]
        if args.render:
            shown = ", ".join(
                f"{item['voice_actor']}@{item.get('best_reference_speed', 1.00):.2f}"
                for item in top
            )
            label = "measured"
        else:
            shown = ", ".join(item["voice_actor"] for item in top)
            label = "test order"
        print(f"  {speaker} ({label}): {shown}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
