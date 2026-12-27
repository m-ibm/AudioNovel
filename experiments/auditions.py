#!/usr/bin/env python3
"""Audition Pocket voices for characters and build pace and acting whole-book casts.

Reads Speaker/Text/assigned_gender and chapter metadata from book.csv while
deliberately ignoring existing voice_actor assignments.
"""
from __future__ import annotations

import argparse
import array
import csv
import difflib
import hashlib
import inspect
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
import wave
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

# Support direct execution as `python experiments/auditions.py` as well as
# module execution. Python otherwise puts only the experiments/ directory on
# sys.path, so the repository-level scripts package cannot be imported.
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


from scripts.voice_library.assignment import (
    canonicalize_speaker_rows,
    has_usable_reference,
    is_engine_eligible,
    profile_gender,
    resolve_speaker_aliases,
    speaker_genders,
)

SCRIPT_VERSION = 12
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



def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def existing_audition_wav(path: Path) -> Path | None:
    """Always reuse an existing exact output path; never rerender it in place."""
    return path if path.is_file() else None


def audition_clip_cache_key(
    *, speaker: str, voice_actor: str, reference_speed: float, text: str,
    prompt_sha256: str, speed_prompt_generator_sha256: str,
    worker_versions: dict[str, Any], worker_script_sha256: str,
    engine_wrapper_sha256: str,
) -> str:
    """Fingerprint only inputs that can change the synthesized WAV.

    Pace-band limits and acting weights are intentionally excluded: they change
    ranking, not audio. The effective voice prompt and TTS runtime/code versions
    are included so changed references or generators invalidate the cache.
    """
    payload = {
        "engine": "pocket",
        "speaker": speaker,
        "voice_actor": voice_actor,
        "reference_speed": round(float(reference_speed), 2),
        "text": str(text or "").strip(),
        "language": "en",
        "prompt_sha256": prompt_sha256,
        "speed_prompt_generator_sha256": speed_prompt_generator_sha256,
        "worker_versions": worker_versions,
        "worker_script_sha256": worker_script_sha256,
        "engine_wrapper_sha256": engine_wrapper_sha256,
        "pocket_options": {
            "max_tokens": None,
            "teacher_force_previous_chunk": False,
            "frames_after_eos": None,
        },
    }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


class AuditionClipCache:
    """Persistent, integrity-checked cache for already generated Pocket WAVs."""

    def __init__(self, output_dir: Path) -> None:
        self.output_dir = output_dir.resolve()
        self.path = self.output_dir / ".audition_clip_cache.json"
        try:
            loaded = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(loaded, dict) or loaded.get("version") != 1:
                raise ValueError("unsupported clip-cache manifest")
        except FileNotFoundError:
            loaded = {}
        except (OSError, json.JSONDecodeError, ValueError):
            loaded = {}
        self.data: dict[str, Any] = loaded
        self.data.setdefault("version", 1)
        if not isinstance(self.data.get("clips"), dict):
            self.data["clips"] = {}
        if not isinstance(self.data.get("speed_prompt_sources"), dict):
            self.data["speed_prompt_sources"] = {}
        if not isinstance(self.data.get("reference_assets"), dict):
            self.data["reference_assets"] = {}

    def save(self) -> None:
        write_json(self.path, self.data)

    def lookup(self, fingerprint: str) -> Path | None:
        entry = self.data["clips"].get(fingerprint)
        if not isinstance(entry, dict):
            return None
        try:
            relative = Path(str(entry["output_file"]))
            path = (self.output_dir / relative).resolve()
            path.relative_to(self.output_dir)
            if not path.is_file():
                self.data["clips"].pop(fingerprint, None)
                self.save()
                return None
            stat = path.stat()
            recorded_size = entry.get("size_bytes")
            recorded_mtime = entry.get("mtime_ns")
            if recorded_size == stat.st_size and (
                recorded_mtime == stat.st_mtime_ns or recorded_mtime is None
            ):
                # Older manifests recorded a SHA-256 and size at creation time
                # but not mtime. Trust that existing digest once, then remember
                # the current mtime so future hits are a stat-only operation.
                entry["mtime_ns"] = stat.st_mtime_ns
                return path
            if sha256_file(path) != entry.get("wav_sha256"):
                self.data["clips"].pop(fingerprint, None)
                self.save()
                return None
            entry["size_bytes"] = stat.st_size
            entry["mtime_ns"] = stat.st_mtime_ns
            return path
        except (KeyError, OSError, ValueError):
            self.data["clips"].pop(fingerprint, None)
            self.save()
            return None

    def store(self, fingerprint: str, wav_path: Path) -> None:
        resolved = wav_path.resolve()
        relative = resolved.relative_to(self.output_dir)
        stat = resolved.stat()
        self.data["clips"][fingerprint] = {
            "output_file": relative.as_posix(),
            "wav_sha256": sha256_file(resolved),
            "size_bytes": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        }
        self.save()

    def discard(self, fingerprint: str) -> None:
        if self.data["clips"].pop(fingerprint, None) is not None:
            self.save()

    def speed_prompt_source(self, key: str) -> str | None:
        value = self.data["speed_prompt_sources"].get(key)
        return str(value) if value else None

    def set_speed_prompt_source(self, key: str, source_sha256: str) -> None:
        self.data["speed_prompt_sources"][key] = source_sha256
        self.save()


def index_legacy_audition_clips(
    rows: list[dict[str, str]], output_dir: Path,
) -> dict[tuple[str, str, float, str], Path]:
    """Index successful clips from pre-cache auditions.csv for one-time migration."""
    indexed: dict[tuple[str, str, float, str], Path] = {}
    root = output_dir.resolve()
    for row in rows:
        if row.get("status") != "generated":
            continue
        try:
            key = (
                str(row.get("speaker", "")),
                str(row.get("voice_actor", "")),
                round(float(row.get("reference_speed") or 0), 2),
                str(row.get("text", "")).strip(),
            )
            raw_path = Path(str(row.get("output_file", "")))
            path = (root / raw_path).resolve() if not raw_path.is_absolute() else raw_path.resolve()
            path.relative_to(root)
            if key[0] and key[1] and key[3] and path.is_file():
                indexed.setdefault(key, path)
        except (OSError, TypeError, ValueError):
            continue
    return indexed


def index_previous_audition_analysis(
    rows: list[dict[str, str]], output_dir: Path,
) -> dict[tuple[str, str, float, str, str], dict[str, Any]]:
    """Index prior WAV measurements and pause alignment by their exact WAV path."""
    indexed: dict[tuple[str, str, float, str, str], dict[str, Any]] = {}
    root = output_dir.resolve()
    metric_fields = (
        "duration_seconds", "estimated_internal_pause_seconds",
        "expected_internal_pause_seconds", "gross_wpm", "articulation_wpm",
    )
    for row in rows:
        if row.get("status") != "generated":
            continue
        try:
            speaker = str(row.get("speaker", ""))
            actor = str(row.get("voice_actor", ""))
            speed = round(float(row.get("reference_speed") or 0), 2)
            text = str(row.get("text", "")).strip()
            raw_path = Path(str(row.get("output_file", "")))
            path = (root / raw_path).resolve() if not raw_path.is_absolute() else raw_path.resolve()
            path.relative_to(root)
            if not speaker or not actor or not text or not path.is_file():
                continue

            metrics = {
                name: float(row[name])
                for name in metric_fields
                if str(row.get(name, "")).strip() != ""
            }
            if metrics.get("duration_seconds", 0.0) <= 0:
                continue
            metrics.setdefault("expected_internal_pause_seconds", expected_pause_seconds(text))

            alignment = None
            raw_alignment = str(row.get("pause_alignment_json", "") or "").strip()
            if raw_alignment:
                parsed = json.loads(raw_alignment)
                alignment = parsed if isinstance(parsed, dict) else None
            alignment_status = str(row.get("pause_alignment_status", "") or "")
            alignment_available = (
                alignment_status == "no_internal_punctuation"
                or (
                    isinstance(alignment, dict)
                    and not alignment.get("error")
                    and alignment.get("status") in {
                        "ok", "no_aligned_punctuation_boundaries",
                    }
                )
            )
            key = (speaker, actor, speed, text, path.as_posix())
            candidate = {
                "metrics": metrics,
                "pause_alignment": alignment,
                "pause_alignment_status": alignment_status,
                "alignment_available": alignment_available,
            }
            prior = indexed.get(key)
            # Prefer a row containing a completed alignment over a pace-only row.
            if prior is None or (
                not prior["alignment_available"] and alignment_available
            ):
                indexed[key] = candidate
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            continue
    return indexed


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





def audition_profiles(registry_path: Path, project_root: Path) -> dict[str, dict[str, Any]]:
    data = json.loads(registry_path.read_text(encoding="utf-8"))
    profiles = data.get("profiles", {})
    ready_ids = data.get("engines", {}).get("pocket", {}).get("assignment_ready_profile_ids", [])
    legacy_ids = [
        actor for actor, profile in profiles.items()
        if profile.get("profile_type") == "legacy" and actor.startswith("train_")
    ]
    # Screen the complete auditionable roster: approved Pocket references plus
    # locally available train_* controls. Gender filters are applied per role.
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
        pocket_state = profile.get("engines", {}).get("pocket", {})
        naturalness_state = pocket_state.get("naturalness")
        latest_naturalness = (
            naturalness_state.get("latest", {})
            if isinstance(naturalness_state, dict) else {}
        )
        nisqa_record = (
            latest_naturalness.get("nisqa_tts", {})
            if isinstance(latest_naturalness, dict) else {}
        )
        nisqa_score_raw = nisqa_record.get("naturalness_median") if isinstance(nisqa_record, dict) else None
        try:
            nisqa_score = float(nisqa_score_raw)
            if not math.isfinite(nisqa_score):
                nisqa_score = None
        except (TypeError, ValueError):
            nisqa_score = None
        source = profile.get("source", {})
        gender = profile_gender(actor, profile, "pocket") or "unknown"
        result[actor] = {
            "voice_actor": actor,
            "gender": gender,
            "user_rating": float(assessment.get("rating") or 0),
            "nisqa_tts_naturalness": nisqa_score,
            "profile_type": profile.get("profile_type", ""),
            "source_pool": source.get("pool", ""),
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
    quality: dict[str, dict[str, float]] | None = None,
    priority: str = "audition_score",
) -> list[dict[str, Any]]:
    """Return every renderable candidate whose reviewed gender matches the role.

    The ordering here is only a stable iteration order. Cast selection is based
    exclusively on measured audition scores, never registry tiers or actor IDs.
    """
    role_gender = profile.get("gender", "unknown")
    ordered = [
        {**candidate, "speaker": profile["speaker"]}
        for candidate in candidates.values()
        if candidate.get("gender") == role_gender
    ]
    ordered.sort(key=lambda item: str(item["voice_actor"]).casefold())
    for index, item in enumerate(ordered, start=1):
        item["candidate_order"] = index
    return ordered


def build_naturalness_shortlists(
    roles: list[str],
    speaker_profiles: dict[str, dict[str, Any]],
    candidates: dict[str, dict[str, Any]],
    fixed_assignments: dict[str, str],
) -> tuple[dict[str, set[str]], dict[str, dict[str, Any]]]:
    """Limit leading-role candidates to the top two NISQA voices per unfilled role.

    The limit is calculated independently by gender and after fixed assignments
    and overrides have reserved their voices. Missing NISQA scores are ineligible
    for leading-role shortlists, but remain available for minor roles.
    """
    leading_counts = Counter(
        str(speaker_profiles[speaker].get("gender") or "unknown")
        for speaker in roles
        if speaker not in fixed_assignments
        and bool(speaker_profiles[speaker].get("important_role"))
    )
    reserved_actors = set(fixed_assignments.values())
    shortlist_by_gender: dict[str, set[str]] = {}
    details: dict[str, dict[str, Any]] = {}

    for gender, leading_role_count in sorted(leading_counts.items()):
        scored: list[tuple[float, str]] = []
        for actor, candidate in candidates.items():
            if actor in reserved_actors or candidate.get("gender") != gender:
                continue
            raw_score = candidate.get("nisqa_tts_naturalness")
            try:
                score = float(raw_score)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(score):
                continue
            scored.append((score, actor))

        scored.sort(key=lambda item: (-item[0], item[1].casefold(), item[1]))
        maximum = 2 * leading_role_count
        selected = scored[:maximum]
        shortlist_by_gender[gender] = {actor for _score, actor in selected}
        details[gender] = {
            "leading_roles_requiring_assignment": leading_role_count,
            "maximum_voice_count": maximum,
            "scored_candidate_count": len(scored),
            "selected_voice_count": len(selected),
            "selected_voices": [
                {"voice_actor": actor, "nisqa_tts_naturalness": score}
                for score, actor in selected
            ],
        }

    return shortlist_by_gender, details


def score_audition_result(
    result: dict[str, Any],
    min_target_wpm: float = 155.0,
    max_target_wpm: float | None = 165.0,
    acting_weight_percent: float = 50.0,
) -> dict[str, Any]:
    """Return pace, punctuation-acting, and configurable composite scores.

    Pace receives 100 inside the inclusive acceptable WPM band. Outside the
    band, the score decreases linearly with relative distance from the nearest
    boundary. A None maximum means there is no upper WPM limit.
    """
    if min_target_wpm <= 0:
        raise ValueError("min_target_wpm must be positive")
    if max_target_wpm is not None and max_target_wpm > 0 and max_target_wpm < min_target_wpm:
        raise ValueError("max_target_wpm must be zero/None or at least min_target_wpm")
    if not 0.0 <= acting_weight_percent <= 100.0:
        raise ValueError("acting_weight_percent must be between 0 and 100")

    line_metrics = result.get("line_metrics") or []
    total_words = sum(len(words(item.get("text", ""))) for item in line_metrics)
    total_duration = sum(float(item.get("duration_seconds") or 0) for item in line_metrics)
    if total_words <= 0 or total_duration <= 0:
        pace_score = None
        gross_wpm = None
        pace_error_percent = None
        pace_band_status = "unmeasured"
    else:
        gross_wpm = total_words * 60.0 / total_duration
        if gross_wpm < min_target_wpm:
            error_ratio = (min_target_wpm - gross_wpm) / min_target_wpm
            pace_band_status = "below_range"
        elif max_target_wpm is not None and max_target_wpm > 0 and gross_wpm > max_target_wpm:
            error_ratio = (gross_wpm - max_target_wpm) / max_target_wpm
            pace_band_status = "above_range"
        else:
            error_ratio = 0.0
            pace_band_status = "within_range"
        pace_error_percent = error_ratio * 100.0
        pace_score = max(0.0, 100.0 * (1.0 - error_ratio))

    expected_boundaries = 0
    aligned_boundaries = 0
    unmeasured_expected_boundaries = 0
    boundary_scores: list[float] = []
    for item in line_metrics:
        alignment = item.get("pause_alignment")
        if alignment is None:
            unmeasured_expected_boundaries += sum(
                1 for boundary in text_word_boundaries(item.get("text", ""))
                if boundary["punctuation_expected"]
            )
            continue
        expected_boundaries += int(alignment.get("expected_punctuation_boundaries") or 0)
        aligned_boundaries += int(alignment.get("aligned_punctuation_boundaries") or 0)
        for boundary in alignment.get("boundaries") or []:
            expected_ms = max(1.0, float(boundary.get("expected_pause_ms") or 0))
            actual_ms = max(0.0, float(boundary.get("actual_pause_ms") or 0))
            detection_threshold_ms = max(80.0, expected_ms * 0.50)
            detected_score = min(100.0, actual_ms * 100.0 / detection_threshold_ms)
            timing_score = max(
                0.0,
                100.0 * (1.0 - abs(actual_ms - expected_ms) / max(200.0, expected_ms)),
            )
            boundary_scores.append(0.70 * detected_score + 0.30 * timing_score)

    if unmeasured_expected_boundaries:
        acting_score = None
        acting_coverage = None
        acting_status = "alignment_not_run"
    elif expected_boundaries == 0:
        acting_score = 50.0
        acting_coverage = None
        acting_status = "no_expected_punctuation_neutral"
    elif not aligned_boundaries or not boundary_scores:
        acting_score = 0.0
        acting_coverage = 0.0
        acting_status = "no_aligned_punctuation_boundaries"
    else:
        acting_coverage = min(1.0, aligned_boundaries / expected_boundaries)
        acting_score = statistics.mean(boundary_scores) * acting_coverage
        acting_status = "measured"

    pace_weight_percent = 100.0 - acting_weight_percent
    acting_composite = (
        (pace_weight_percent / 100.0) * pace_score
        + (acting_weight_percent / 100.0) * acting_score
        if pace_score is not None and acting_score is not None else None
    )
    return {
        "target_wpm_min": round(float(min_target_wpm), 2),
        "target_wpm_max": round(float(max_target_wpm), 2) if max_target_wpm is not None and max_target_wpm > 0 else None,
        "pace_band_status": pace_band_status,
        "gross_wpm": round(gross_wpm, 2) if gross_wpm is not None else None,
        "pace_error_percent": round(pace_error_percent, 2) if pace_error_percent is not None else None,
        "pace_score": round(pace_score, 2) if pace_score is not None else None,
        "acting_score": round(acting_score, 2) if acting_score is not None else None,
        "acting_coverage": round(acting_coverage, 4) if acting_coverage is not None else "",
        "acting_expected_boundaries": expected_boundaries,
        "acting_aligned_boundaries": aligned_boundaries,
        "acting_unmeasured_boundaries": unmeasured_expected_boundaries,
        "acting_status": acting_status,
        "acting_weight_percent": round(float(acting_weight_percent), 2),
        "pace_weight_percent": round(pace_weight_percent, 2),
        "acting_composite_score": round(acting_composite, 2) if acting_composite is not None else None,
        "audition_score": round(pace_score, 2) if pace_score is not None else None,
        "scoring_mode": "pace_gross_wpm",
    }


def score_for_cast(result: dict[str, Any], cast_priority: str) -> dict[str, Any]:
    """Return a result copy with the score that drives this alternative cast."""
    scored = dict(result)
    if cast_priority == "pace":
        selected_score = result.get("pace_score")
        mode = "pace_gross_wpm"
    elif cast_priority == "acting":
        selected_score = result.get("acting_score")
        mode = "acting_punctuation_only"
    elif cast_priority == "blend":
        selected_score = result.get("acting_composite_score")
        acting_weight = float(result.get("acting_weight_percent", 50.0))
        pace_weight = 100.0 - acting_weight
        mode = f"blend_{acting_weight:g}_acting_{pace_weight:g}_pace"
    else:
        raise ValueError(f"Unknown cast scoring mode: {cast_priority}")
    scored["audition_score"] = selected_score
    scored["scoring_mode"] = mode
    return scored



def select_role_audition_lines(
    texts: list[str],
    important: bool,
    max_punctuation_examples: int = 2,
    minor_sample_lines: int = 1,
) -> list[dict[str, Any]]:
    """Use the diverse five-line sample for major roles and 1-2 lines for minor roles."""
    selected = representative_lines(texts, max_punctuation_examples)
    if important or len(selected) <= minor_sample_lines:
        return selected
    short = next((item for item in selected if "short_statement" in item["line_types"]), None)
    short_with_pause = next(
        (
            item for item in selected
            if "short_statement" in item["line_types"]
            and any(item["punctuation"].get(mark, 0) for mark in ("comma", "semicolon", "colon", "dash", "ellipsis"))
        ),
        None,
    )
    punctuation_line = next(
        (
            item for item in selected
            if any(item["punctuation"].get(mark, 0) for mark in ("comma", "semicolon", "colon", "dash", "ellipsis"))
        ),
        None,
    )
    question = next((item for item in selected if "question" in item["line_types"]), None)
    long_line = next((item for item in selected if "long_sentence" in item["line_types"]), None)
    first = short_with_pause or punctuation_line or short or question or long_line or selected[0]
    if minor_sample_lines == 1:
        return [first]
    second = question if question and question["text"] != first["text"] else long_line
    if second is None or second["text"] == first["text"]:
        second = next((item for item in selected if item["text"] != first["text"]), None)
    return [first] if second is None else [first, second]



REFERENCE_SPEED_GRID = (1.00, 0.95, 0.90, 0.85, 0.80)


def gross_wpm_speed_column(reference_speed: float) -> str:
    """Return the candidate_test_order column for one measured reference speed."""
    return f"gross_wpm_{reference_speed:.2f}".replace(".", "_")


def reference_speed_options(attempts: int = 5, refine: bool = True) -> list[float]:
    """Return the fixed, fair comparison grid with the original reference first."""
    if not 1 <= attempts <= MAX_TRIES_LIMIT:
        raise ValueError(f"attempts must be between 1 and {MAX_TRIES_LIMIT}")
    return list(REFERENCE_SPEED_GRID[:attempts]) if refine else [1.00]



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


def chapter_distance(
    left: set[str],
    right: set[str],
    chapter_order: dict[str, int],
) -> int | None:
    """Return closest distance between chapter sets; overlap is distance zero."""
    if not left or not right:
        return None
    if left.intersection(right):
        return 0
    if any(chapter not in chapter_order for chapter in left | right):
        return None
    return min(
        abs(chapter_order[a] - chapter_order[b])
        for a in left
        for b in right
    )


def reusable_actor_is_safe(
    actor: str,
    speaker: str,
    assigned_roles_by_actor: dict[str, list[str]],
    chapter_positions: dict[str, set[str]],
    chapter_order: dict[str, int],
    minimum_chapter_gap: int = 1,
    protected_actors: set[str] | None = None,
) -> tuple[bool, int | None, list[str]]:
    """Reuse only minor-role voices with complete, non-overlapping chapter metadata."""
    existing_roles = assigned_roles_by_actor.get(actor, [])
    if protected_actors and actor in protected_actors:
        return False, None, existing_roles
    if not existing_roles:
        return False, None, existing_roles
    gaps = [
        chapter_distance(
            chapter_positions.get(speaker, set()),
            chapter_positions.get(other, set()),
            chapter_order,
        )
        for other in existing_roles
    ]
    if any(gap is None for gap in gaps):
        return False, None, existing_roles
    nearest_gap = min(gap for gap in gaps if gap is not None)
    return nearest_gap >= minimum_chapter_gap, nearest_gap, existing_roles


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
    """Load Faster-Whisper on MPS when available, otherwise use CPU/int8."""
    from faster_whisper import WhisperModel
    import ctranslate2

    # Do not rely on device="auto": CTranslate2 deliberately maps that to CPU
    # on Apple Silicon. Check the CTranslate2 runtime itself, not just whether
    # this machine has an Apple GPU, because MPS support is build-dependent.
    get_mps_device_count = getattr(ctranslate2, "get_mps_device_count", None)
    try:
        mps_device_count = int(get_mps_device_count()) if callable(get_mps_device_count) else 0
    except Exception as exc:
        mps_device_count = 0
        print(
            f"WARNING: Could not query CTranslate2 MPS availability ({exc}); falling back to CPU.",
            file=sys.stderr,
        )

    if mps_device_count > 0:
        try:
            model = WhisperModel(model_name, device="mps", compute_type="auto")
        except Exception as exc:
            print(
                f"WARNING: Faster-Whisper could not initialize on MPS ({exc}); falling back to CPU/int8.",
                file=sys.stderr,
            )
        else:
            print(
                f"Using Faster-Whisper {model_name} on MPS ({mps_device_count} device(s), compute_type=auto).",
                file=sys.stderr,
            )
            return model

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




def add_candidate_speed_wpm(
    candidate_test_order: list[dict[str, Any]],
    auditions: list[dict[str, Any]],
) -> None:
    """Aggregate per-excerpt durations into candidate WPM at each tested speed."""
    totals: dict[tuple[str, str, str, float], list[float]] = defaultdict(lambda: [0.0, 0.0])
    for record in auditions:
        if str(record.get("status", "")) != "generated":
            continue
        try:
            duration = float(record.get("duration_seconds") or 0)
            speed = round(float(record.get("reference_speed") or 0), 2)
        except (TypeError, ValueError):
            continue
        if duration <= 0 or speed not in REFERENCE_SPEED_GRID:
            continue
        word_count = len(words(str(record.get("text", "") or "")))
        for priority in str(record.get("cast_priorities", "")).split(";"):
            priority = priority.strip()
            if not priority:
                continue
            key = (priority, str(record.get("speaker", "")), str(record.get("voice_actor", "")), speed)
            totals[key][0] += word_count
            totals[key][1] += duration

    for entry in candidate_test_order:
        priority = str(entry.get("cast_priority", ""))
        speaker = str(entry.get("speaker", ""))
        actor = str(entry.get("voice_actor", ""))
        for speed in REFERENCE_SPEED_GRID:
            word_count, duration = totals.get((priority, speaker, actor, speed), (0.0, 0.0))
            entry[gross_wpm_speed_column(speed)] = (
                round(word_count * 60.0 / duration, 2) if word_count > 0 and duration > 0 else ""
            )


def refresh_speed_wpm_reports(output_dir: Path) -> tuple[int, int]:
    """Rebuild per-reference-speed WPM columns from an existing auditions.csv."""
    auditions_path = output_dir / "auditions.csv"
    candidate_path = output_dir / "candidate_test_order.csv"
    cast_paths = [
        output_dir / "cast_suggestions.csv",
        *(output_dir / f"cast_suggestions_{priority}.csv" for priority in ("pace", "acting", "blend")),
    ]
    auditions = read_csv(auditions_path)
    candidates = read_csv(candidate_path)
    casts_by_path = {path: read_csv(path) for path in cast_paths if path.is_file()}
    required = {
        "cast_priorities", "speaker", "voice_actor", "reference_speed",
        "text", "duration_seconds", "status",
    }
    missing = required - set(auditions[0].keys()) if auditions else required
    if missing:
        raise ValueError(f"{auditions_path} is missing required columns: {sorted(missing)}")

    add_candidate_speed_wpm(candidates, auditions)
    for rows in casts_by_path.values():
        add_candidate_speed_wpm(rows, auditions)
    speed_columns = [gross_wpm_speed_column(speed) for speed in REFERENCE_SPEED_GRID]

    def rewrite(path: Path, rows: list[dict[str, Any]]) -> None:
        fields = list(rows[0].keys()) if rows else []
        fields.extend(column for column in speed_columns if column not in fields)
        write_csv(path, rows, fields)

    rewrite(candidate_path, candidates)
    for path, rows in casts_by_path.items():
        rewrite(path, rows)

    results_path = output_dir / "results.json"
    if results_path.is_file():
        results = json.loads(results_path.read_text(encoding="utf-8"))
        results["candidate_test_order"] = candidates
        results["cast_suggestions"] = [
            row for priority in ("pace", "acting", "blend")
            for row in casts_by_path.get(output_dir / f"cast_suggestions_{priority}.csv", [])
        ]
        results["speed_wpm_refresh"] = {
            "source": "existing auditions.csv",
            "rendering_performed": False,
            "reference_speeds": list(REFERENCE_SPEED_GRID),
        }
        write_json(results_path, results)
    return len(candidates), sum(len(rows) for rows in casts_by_path.values())


def _merge_output_rows(
    previous: list[dict[str, Any]],
    current: list[dict[str, Any]],
    key_fields: tuple[str, ...],
    *,
    preserve_alignment: bool = False,
) -> list[dict[str, Any]]:
    """Merge an incremental run into prior CSV evidence without duplicating rows."""
    merged: list[dict[str, Any]] = []
    by_key: dict[tuple[str, ...], dict[str, Any]] = {}
    positions: dict[tuple[str, ...], int] = {}

    def key_for(row: dict[str, Any]) -> tuple[str, ...]:
        return tuple(str(row.get(field, "") or "") for field in key_fields)

    for row in previous:
        key = key_for(row)
        if key in by_key:
            by_key[key].update(row)
        else:
            item = dict(row)
            by_key[key] = item
            positions[key] = len(merged)
            merged.append(item)

    for row in current:
        key = key_for(row)
        old = by_key.get(key)
        if old is None:
            item = dict(row)
            by_key[key] = item
            positions[key] = len(merged)
            merged.append(item)
            continue
        item = dict(old)
        item.update(row)
        if preserve_alignment and str(old.get("text", "")) == str(row.get("text", "")):
            old_alignment = str(old.get("pause_alignment_json", "") or "")
            new_alignment = str(row.get("pause_alignment_json", "") or "")
            old_status = str(old.get("pause_alignment_status", "") or "")
            new_status = str(row.get("pause_alignment_status", "") or "")
            if old_alignment and not new_alignment:
                item["pause_alignment_json"] = old_alignment
            if old_status and new_status in {"", "not_checked", "not_requested_for_initial_screen"}:
                item["pause_alignment_status"] = old_status
            priorities = {
                part.strip()
                for value in (old.get("cast_priorities", ""), row.get("cast_priorities", ""))
                for part in str(value).split(";") if part.strip()
            }
            item["cast_priorities"] = ";".join(
                priority for priority in ("pace", "acting", "blend") if priority in priorities
            )
        by_key[key] = item
        merged[positions[key]] = item
    return merged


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
    candidate_path = output_dir / "candidate_test_order.csv"
    auditions_path = output_dir / "auditions.csv"
    combined_cast_path = output_dir / "cast_suggestions.csv"
    previous_candidates = read_csv(candidate_path) if candidate_path.is_file() else []
    previous_auditions = read_csv(auditions_path) if auditions_path.is_file() else []
    # In PR #57's old schema, "acting" meant the weighted blend. Preserve
    # that history under its correct new name before introducing raw acting.
    legacy_blend_migration = not (output_dir / "cast_suggestions_blend.csv").is_file()
    if legacy_blend_migration:
        for row in previous_candidates:
            if row.get("cast_priority") == "acting":
                row["cast_priority"] = "blend"
        for row in previous_auditions:
            priorities = {
                part.strip()
                for part in str(row.get("cast_priorities", "")).split(";")
                if part.strip()
            }
            if "acting" in priorities:
                priorities.discard("acting")
                priorities.add("blend")
                row["cast_priorities"] = ";".join(
                    priority for priority in ("pace", "acting", "blend") if priority in priorities
                )
    candidate_test_order = _merge_output_rows(
        previous_candidates, candidate_test_order, ("cast_priority", "speaker", "voice_actor")
    )
    auditions = _merge_output_rows(
        previous_auditions, auditions, ("speaker", "voice_actor", "reference_speed", "line_id"),
        preserve_alignment=True,
    )
    add_candidate_speed_wpm(candidate_test_order, auditions)

    write_csv(
        output_dir / "speaker_delivery_profiles.csv", speaker_rows,
        list(speaker_rows[0].keys()) if speaker_rows else ["speaker", "line_count", "word_count", "gender"],
    )
    write_csv(candidate_path, candidate_test_order, [
        "cast_priority", "speaker", "role_order", "role_importance_percent",
        "important_role", "sample_line_count", "line_count", "word_count",
        "gender", "test_order", "voice_actor", "candidate_order", "profile_type",
        "source_pool", "assignment_permitted", "usage_status", "user_rating",
        "nisqa_tts_naturalness",
        "target_wpm_min", "target_wpm_max", "acting_weight_percent", "pace_weight_percent",
        "baseline_status", "baseline_gross_wpm", "baseline_score",
        "baseline_pace_score", "baseline_acting_score", "baseline_acting_status",
        *[gross_wpm_speed_column(speed) for speed in REFERENCE_SPEED_GRID],
        "best_gross_wpm", "best_score", "best_pace_score", "best_acting_score",
        "best_acting_status", "best_speed", "speed_refined", "speed_trials",
    ])
    write_csv(auditions_path, auditions, [
        "speaker", "cast_priorities", "candidate_test_order", "voice_actor",
        "phase", "reference_speed", "try_number", "line_id", "line_types",
        "text", "output_file", "status", "generation_seconds",
        "duration_seconds", "estimated_internal_pause_seconds",
        "expected_internal_pause_seconds", "gross_wpm", "articulation_wpm",
        "target_wpm_min", "target_wpm_max", "acting_weight_percent", "pace_weight_percent",
        "audition_score", "pace_score", "acting_score", "acting_coverage",
        "acting_composite_score", "acting_status", "acting_unmeasured_boundaries", "scoring_mode",
        "clip_cache_key", "clip_cache_status", "pause_alignment_status", "pause_alignment_json", "error",
    ])

    cast_fields = [
        "cast_priority", "role_order", "speaker", "aliases", "line_count",
        "word_count", "role_importance_percent", "important_role", "gender",
        "voice_actor", "profile_type", "source_pool", "source_license",
        "source_attribution", "source_citation", "assignment_permitted",
        "usage_status", "nisqa_tts_naturalness", "assignment_kind", "auditioned_for_this_role",
        "audition_score", "pace_score", "acting_score", "acting_composite_score",
        "acting_coverage", "acting_status", "scoring_mode", "score_source_speaker", "gross_wpm",
        "target_wpm_min", "target_wpm_max", "acting_weight_percent", "pace_weight_percent",
        "selected_reference_speed",
        *[gross_wpm_speed_column(speed) for speed in REFERENCE_SPEED_GRID],
        "reuse_source_speakers", "minimum_reuse_chapter_gap", "available_voice_count",
    ]
    # In the old report, "acting" represented the weighted blend; migrate it as blend.
    legacy_rows = read_csv(combined_cast_path) if combined_cast_path.is_file() else []
    for old_priority, new_priority in (("pace", "pace"), ("acting", "blend")):
        mode_path = output_dir / f"cast_suggestions_{new_priority}.csv"
        if not mode_path.is_file():
            migrated = [dict(row, cast_priority=new_priority) for row in legacy_rows
                        if row.get("cast_priority") == old_priority]
            if migrated:
                write_csv(mode_path, migrated, cast_fields)

    current_priorities = {str(row.get("cast_priority", "")) for row in casts}
    cast_by_priority: dict[str, list[dict[str, Any]]] = {}
    for priority in ("pace", "acting", "blend"):
        mode_path = output_dir / f"cast_suggestions_{priority}.csv"
        current_rows = [dict(row) for row in casts if row.get("cast_priority") == priority]
        if current_rows:
            pending_only = all(
                row.get("assignment_kind") == "pending_rendered_auditions"
                for row in current_rows
            )
            if not (pending_only and mode_path.is_file()):
                add_candidate_speed_wpm(current_rows, auditions)
                write_csv(mode_path, current_rows, cast_fields)
        if mode_path.is_file():
            saved_rows = read_csv(mode_path)
            add_candidate_speed_wpm(saved_rows, auditions)
            for row in saved_rows:
                row["cast_priority"] = priority
            write_csv(mode_path, saved_rows, cast_fields)
            cast_by_priority[priority] = saved_rows

    all_casts = [
        row for priority in ("pace", "acting", "blend")
        for row in cast_by_priority.get(priority, [])
    ]
    write_csv(combined_cast_path, all_casts, cast_fields)
    (output_dir / "candidate_rankings.csv").unlink(missing_ok=True)

    results_path = output_dir / "results.json"
    prior_results: dict[str, Any] = {}
    if results_path.is_file():
        try:
            loaded = json.loads(results_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                prior_results = loaded
        except (OSError, json.JSONDecodeError):
            pass
    prior_results.update(results)
    prior_results["speaker_profiles"] = profiles
    prior_results["candidate_test_order"] = candidate_test_order
    prior_results["auditions"] = auditions
    prior_results["cast_suggestions_by_priority"] = cast_by_priority
    prior_results["cast_suggestions"] = all_casts
    prior_results["priorities_available"] = sorted(cast_by_priority)
    prior_results["last_run_priorities"] = sorted(current_priorities)
    prior_results["cast_suggestion_count"] = len(all_casts)
    prior_results["candidate_test_order_count"] = len(candidate_test_order)
    prior_results["cast_summary"] = {
        priority: {
            "unique_assignments": sum(
                row.get("assignment_kind") == "unique_audition_score"
                for row in cast_by_priority.get(priority, [])
            ),
            "fixed_assignments": sum(
                row.get("assignment_kind") == "fixed_assignment"
                for row in cast_by_priority.get(priority, [])
            ),
            "reused_assignments": sum(
                row.get("assignment_kind") == "reused_farthest_chapter_gap"
                for row in cast_by_priority.get(priority, [])
            ),
            "unassigned": sum(
                str(row.get("assignment_kind", "")).startswith("unassigned_")
                for row in cast_by_priority.get(priority, [])
            ),
        }
        for priority in ("pace", "acting", "blend") if priority in cast_by_priority
    }
    write_json(results_path, prior_results)

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--book-csv", type=Path, default=Path("Working_files/Book/book.csv"))
    parser.add_argument("--voice-registry", type=Path, default=Path("voice_library/voice_registry.json"))
    parser.add_argument("--pause-config", type=Path, default=Path("pause_defaults.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("Working_files/auditions"))
    parser.add_argument("--priority", choices=("pace", "acting", "blend", "all"), default="all",
                        help="Cast strategy to calculate; all runs all three (default).")
    parser.add_argument("--assignment-mode", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--fixed-assignment", action="append", default=[], metavar="SPEAKER=PROFILE_ID",
                        help=argparse.SUPPRESS)
    parser.add_argument("--alias", action="append", default=[], metavar="ALIAS=CANONICAL",
                        help="Merge Speaker labels as one identity; may be repeated (same syntax as assign_voices.py).")
    parser.add_argument("--max-speakers", type=int, default=0,
                        help="Limit the number of characters auditioned, choosing the highest line counts first; 0 means all.")
    parser.add_argument("--max-voices-per-character", type=int, default=0,
                        help="Maximum currently-unused, gender-matched voices auditioned per character; 0 means all.")
    parser.add_argument("--min-target-wpm", "--target-wpm", dest="min_target_wpm", type=float, default=155.0,
                        help="Minimum acceptable gross WPM; --target-wpm remains an alias (default: 155).")
    parser.add_argument("--max-target-wpm", type=float, default=165.0,
                        help="Maximum acceptable gross WPM; 0 disables the upper limit (default: 165).")
    parser.add_argument("--acting-weight", type=float, default=50.0,
                        help="Acting share (percent) in the blend score; pace gets the remainder (default: 50).")
    parser.add_argument("--important-role-percent", type=float, default=1.0,
                        help="Line-share threshold for full audition screening (default: 1.0%%).")
    parser.add_argument("--major-refine-top", type=int, default=3,
                        help="Number of top-scoring major-role voices to refine (default: 3).")
    parser.add_argument("--minor-refine-top", type=int, default=1,
                        help="Number of top-scoring minor-role voices to refine (default: 1).")
    parser.add_argument("--major-speed-tries", type=int, default=5,
                        help="Total speeds including 1.00 for major roles (default: 5).")
    parser.add_argument("--minor-speed-tries", type=int, default=2,
                        help="Total speeds including 1.00 for minor roles (default: 2).")
    parser.add_argument("--max-punctuation-examples", type=int, default=2)
    parser.add_argument("--minor-sample-lines", type=int, choices=(1, 2), default=1,
                        help="Representative excerpts per minor-role candidate (default: 1).")
    parser.add_argument("--reuse-min-chapter-gap", type=int, default=1,
                        help="Minimum distance in chapter order for actor reuse; same-chapter reuse is forbidden (default: 1).")
    parser.add_argument("--pause-asr-model", default="base.en",
                        help="Local faster-whisper model used for punctuation-to-pause alignment (default: base.en).")
    parser.add_argument("--render", action="store_true", help="Generate local Pocket audition WAVs.")
    parser.add_argument("--refresh-speed-wpm", action="store_true",
                        help="Rebuild per-reference-speed WPM columns from an existing output directory; does not render WAVs.")
    parser.add_argument("--tts-python", default=None, help="Optional Pocket worker interpreter override.")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()

    if args.max_speakers < 0:
        parser.error("--max-speakers cannot be negative.")
    if args.max_voices_per_character < 0:
        parser.error("--max-voices-per-character cannot be negative.")
    if args.min_target_wpm <= 0:
        parser.error("--min-target-wpm must be positive.")
    if args.max_target_wpm < 0 or (args.max_target_wpm > 0 and args.max_target_wpm < args.min_target_wpm):
        parser.error("--max-target-wpm must be 0 (no upper limit) or at least --min-target-wpm.")
    if not 0.0 <= args.acting_weight <= 100.0:
        parser.error("--acting-weight must be between 0 and 100.")
    max_target_wpm = None if args.max_target_wpm == 0 else args.max_target_wpm
    if args.important_role_percent < 0:
        parser.error("--important-role-percent cannot be negative.")
    if args.major_refine_top < 0 or args.minor_refine_top < 0:
        parser.error("Refinement candidate counts cannot be negative.")
    if not 1 <= args.major_speed_tries <= MAX_TRIES_LIMIT:
        parser.error(f"--major-speed-tries must be between 1 and {MAX_TRIES_LIMIT}.")
    if not 1 <= args.minor_speed_tries <= MAX_TRIES_LIMIT:
        parser.error(f"--minor-speed-tries must be between 1 and {MAX_TRIES_LIMIT}.")
    if args.max_punctuation_examples < 0:
        parser.error("--max-punctuation-examples cannot be negative.")
    if args.reuse_min_chapter_gap < 1:
        parser.error("--reuse-min-chapter-gap must be at least 1.")

    project_root = Path.cwd().resolve()
    resolve = lambda value: value if value.is_absolute() else project_root / value
    book_path = resolve(args.book_csv)
    registry_path = resolve(args.voice_registry)
    pause_config_path = resolve(args.pause_config)
    output_dir = resolve(args.output_dir)
    if args.refresh_speed_wpm:
        if args.render:
            parser.error("--refresh-speed-wpm cannot be combined with --render.")
        candidate_count, cast_count = refresh_speed_wpm_reports(output_dir)
        print(f"Refreshed per-speed WPM for {candidate_count} candidate rows and {cast_count} cast rows.")
        print(f"Source: {output_dir / 'auditions.csv'} (no WAVs rendered or modified)")
        return 0
    priorities = ["pace", "acting", "blend"] if args.priority == "all" else [args.priority]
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

    # Chapter metadata lets voice reuse be checked across chapter boundaries.
    chapter_positions: dict[str, set[str]] = defaultdict(set)
    chapter_missing_speakers: set[str] = set()
    chapter_order: dict[str, int] = {}
    for row in canonical_rows:
        speaker = str(row.get("Speaker", "") or "").strip()
        if not speaker or not words(str(row.get("Text", "") or "")):
            continue
        chapter = str(row.get("chapter") or row.get("chapter_title") or "").strip()
        if not chapter:
            chapter_missing_speakers.add(speaker)
            continue
        if chapter not in chapter_order:
            chapter_order[chapter] = len(chapter_order)
        chapter_positions[speaker].add(chapter)

    total_dialogue_lines = sum(int(profile["line_count"]) for profile in speaker_profiles.values())
    if args.max_speakers:
        speaker_rows = select_speaker_rows(speaker_rows, args.max_speakers)
        selected_names = {row["speaker"] for row in speaker_rows}
        speaker_profiles = {
            name: profile for name, profile in speaker_profiles.items()
            if name in selected_names
        }
        chapter_positions = {
            name: positions for name, positions in chapter_positions.items()
            if name in selected_names
        }
        chapter_missing_speakers.intersection_update(selected_names)

    # Explicit line-count ordering: the most frequently occurring role is cast first.
    roles = sorted(
        speaker_profiles,
        key=lambda name: (
            -int(speaker_profiles[name]["line_count"]),
            -int(speaker_profiles[name]["word_count"]),
            name.casefold(),
        ),
    )

    candidates = audition_profiles(registry_path, project_root)
    fixed_assignments: dict[str, str] = {}
    for raw in args.fixed_assignment:
        speaker, separator, actor = str(raw).partition("=")
        if not separator or not speaker.strip() or not actor.strip():
            raise ValueError(f"Invalid fixed assignment {raw!r}; expected SPEAKER=PROFILE_ID")
        original_speaker, actor = speaker.strip(), actor.strip()
        if original_speaker not in alias_map:
            raise ValueError(f"Fixed assignment refers to unknown speaker {original_speaker!r}")
        canonical = alias_map[original_speaker]
        if canonical not in speaker_profiles:
            raise ValueError(f"Fixed assignment refers to unselected speaker {original_speaker!r}")
        previous_actor = fixed_assignments.get(canonical)
        if previous_actor and previous_actor != actor:
            raise ValueError(
                f"Aliases for {canonical!r} have conflicting fixed assignments: "
                f"{previous_actor!r} and {actor!r}"
            )
        fixed_assignments[canonical] = actor
    candidate_gender_counts = Counter(item["gender"] for item in candidates.values())
    role_gender_counts = Counter(profile.get("gender", "unknown") for profile in speaker_profiles.values())

    selected_lines: dict[str, list[dict[str, Any]]] = {}
    for speaker in roles:
        profile = speaker_profiles[speaker]
        importance_percent = (
            100.0 * int(profile["line_count"]) / max(1, total_dialogue_lines)
        )
        important = importance_percent >= args.important_role_percent
        profile["role_importance_percent"] = round(importance_percent, 4)
        profile["important_role"] = important
        for row in speaker_rows:
            if row["speaker"] == speaker:
                row["role_importance_percent"] = round(importance_percent, 4)
                row["important_role"] = important
        texts = [
            str(row.get("Text", "") or "")
            for row in canonical_rows
            if str(row.get("Speaker", "") or "").strip() == speaker
        ]
        selected_lines[speaker] = select_role_audition_lines(
            texts, important, args.max_punctuation_examples, args.minor_sample_lines
        )
    if not any(selected_lines.values()):
        raise ValueError("No representative lines could be selected from the supplied book.csv.")

    naturalness_shortlists, naturalness_shortlist_details = build_naturalness_shortlists(
        roles, speaker_profiles, candidates, fixed_assignments
    )

    results: dict[str, Any] = {
        "script_version": SCRIPT_VERSION,
        "book_csv": str(book_path),
        "voice_registry": str(registry_path),
        "pause_config_source": str(pause_config_path),
        "pause_durations_ms": PUNCTUATION_MS,
        "voice_actor_column_policy": "Existing voice_actor values are ignored. Speaker, Text, assigned_gender, and chapter/chapter_title metadata are read from book.csv.",
        "alias_map": alias_map,
        "aliases_by_canonical": dict(aliases_by_canonical),
        "character_priority": "Descending count of book.csv rows containing words for each canonical character identity.",
        "speaker_count": len(speaker_profiles),
        "candidate_count": len(candidates),
        "candidate_gender_counts": dict(candidate_gender_counts),
        "candidate_roster_note": (
            "Includes assignment-ready Pocket profiles plus locally available train_* "
            "reference controls; provenance status is recorded per voice."
        ),
        "role_gender_counts": dict(role_gender_counts),
        "cast_policy": "Three independent greedy whole-book casts. Leading-role candidates are prefiltered to at most two highest-NISQA-TTS voices per unfilled leading role and gender; minor roles use the full eligible pool. Pace, raw acting, and blend scores then select the cast.",
        "naturalness_metric": "NISQA-TTS naturalness median from engines.pocket.naturalness.latest; higher is better. UTMOSv2 is not used for shortlist selection.",
        "naturalness_shortlist_per_leading_role": 2,
        "naturalness_shortlist_by_gender": naturalness_shortlist_details,
        "priorities_requested": priorities,
        "fixed_assignments": fixed_assignments,
        "assignment_mode": bool(args.assignment_mode),
        "target_wpm_min": args.min_target_wpm,
        "target_wpm_max": max_target_wpm,
        "acting_weight_percent": args.acting_weight,
        "pace_weight_percent": 100.0 - args.acting_weight,
        "wpm_measurement": "Gross WPM = source words / full WAV duration; pauses are included.",
        "pace_score_formula": "100 inside the inclusive WPM band; outside it, 100 times one minus relative distance from the nearest band edge. A null maximum means no upper limit.",
        "acting_score_formula": "Expected punctuation boundaries are scored by alignment coverage multiplied by the mean of 70% pause-detection strength (linear up to max(80 ms, half the expected pause)) and 30% pause-duration fit; neutral 50 when no internal punctuation exists; unavailable when alignment was not run.",
        "acting_cast_formula": "acting_score only (punctuation-to-pause alignment).",
        "blend_cast_formula": f"{100.0 - args.acting_weight:g}% * pace_score + {args.acting_weight:g}% * acting_score.",
        "important_role_percent": args.important_role_percent,
        "minor_sample_lines": args.minor_sample_lines,
        "major_refine_top": args.major_refine_top,
        "minor_refine_top": args.minor_refine_top,
        "major_speed_grid": reference_speed_options(attempts=args.major_speed_tries),
        "minor_speed_grid": reference_speed_options(attempts=args.minor_speed_tries),
        "reuse_min_chapter_gap": args.reuse_min_chapter_gap,
        "rendered": bool(args.render),
        "pause_alignment_requested": bool(args.render),
        "pause_alignment_model": args.pause_asr_model if args.render else None,
        "generated_at_local": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "render_policy": {
            "stage_1": "Leading roles screen only the top two unreserved, NISQA-TTS-ranked voices per leading role and gender; minor roles screen the full still-unassigned, gender-matched eligible Pocket pool.",
            "important_roles": "At or above the importance threshold: up to five excerpts; the three highest baseline audition scores get a five-speed comparison.",
            "minor_roles": "Below the threshold: one excerpt by default (optionally two); all remaining eligible voices are screened and only the top baseline scorer gets a two-speed comparison.",
            "cast": f"Independent whole-book casts are assigned in descending role line-count order: pace uses gross-WPM band fit; acting uses punctuation-to-pause alignment only; blend uses {100.0 - args.acting_weight:g}% pace plus {args.acting_weight:g}% acting.",
            "selected_priorities": priorities,
            "reuse": "Voices assigned to important roles are protected from reuse. Only voices assigned to minor roles may be reused, only across non-overlapping chapters, and greatest chapter distance takes precedence. An impossible reuse leaves the role unassigned and emits a warning.",
            "pace_score": "100 inside the configured acceptable gross-WPM band; outside the band, score decreases with relative distance from the nearest boundary.",
            "acting_score": "Expected punctuation boundaries are checked with word timestamps. Boundary score is 70% pause detection plus 30% pause-duration fit, multiplied by alignment coverage.",
            "acting_cast_score": "Raw punctuation-to-pause alignment score.",
            "blend_cast_score": f"{100.0 - args.acting_weight:g}% pace score plus {args.acting_weight:g}% acting score.",
            "pause_location_analysis": "faster-whisper word timestamps compare actual gaps after words with source punctuation boundaries.",
        },
    }

    # Select all eligible references once; prompt tempo variants are created lazily.
    audition_rows: list[dict[str, Any]] = []
    test_order_rows: list[dict[str, Any]] = []
    cast_rows: list[dict[str, Any]] = []
    render_cache: dict[tuple[str, str, float], dict[str, Any]] = {}
    clip_cache: AuditionClipCache | None = None
    legacy_clip_index: dict[tuple[str, str, float, str], Path] = {}
    previous_base_prompt_hashes: dict[str, str] = {}
    previous_analysis_index: dict[tuple[str, str, float, str, str], dict[str, Any]] = {}
    legacy_cache_compatible = False
    clip_cache_stats = {
        "existing_path_hits": 0, "manifest_hits": 0, "legacy_hits": 0, "rendered": 0,
        "analysis_csv_hits": 0, "alignment_csv_hits": 0, "alignments_computed": 0,
    }
    clip_cache_warnings: list[str] = []
    reference_asset_cache_stats: dict[str, int] = {}
    worker_script_sha256 = ""
    engine_wrapper_sha256 = ""
    worker_versions: dict[str, Any] = {}
    pause_aligner_error: Exception | None = None
    base_assets: dict[str, dict[str, Any]] = {}
    worker_assets: dict[str, dict[str, Any]] = {}
    prompt_paths: dict[tuple[str, float], Path] = {}
    prompt_sha256_cache: dict[tuple[str, float], str] = {}
    base_prompt_sha256_cache: dict[str, str] = {}
    worker = None
    pause_aligner = None
    pause_alignment_status = "not_rendered"

    if args.render:
        print("Starting cache-aware audition setup...", flush=True)
        import shutil
        if shutil.which(args.ffmpeg) is None:
            raise FileNotFoundError(f"ffmpeg not found: {args.ffmpeg}")
        sys.path.insert(0, str(project_root))
        from voxnovel_tts_engine import (
            JsonlTTSWorker, inspect_worker_environment, prepare_reference_assets,
        )

        audition_genders = {profile.get("gender", "unknown") for profile in speaker_profiles.values()}
        actor_ids = sorted(
            (
                actor for actor, candidate in candidates.items()
                if candidate.get("gender") in audition_genders
            ),
            key=str.casefold,
        )
        if not actor_ids:
            raise RuntimeError("No auditionable Pocket references are available.")

        # Read the prior outputs and cache before preparing references, so
        # cached WAV metrics and reference prompts can be reused in place.
        clip_cache = AuditionClipCache(output_dir)
        previous_audition_rows = (
            read_csv(output_dir / "auditions.csv")
            if (output_dir / "auditions.csv").is_file() else []
        )
        previous_results: dict[str, Any] = {}
        previous_results_path = output_dir / "results.json"
        if previous_results_path.is_file():
            try:
                previous_results = json.loads(previous_results_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                previous_results = {}
        legacy_clip_index = index_legacy_audition_clips(previous_audition_rows, output_dir)
        previous_analysis_index = index_previous_audition_analysis(
            previous_audition_rows, output_dir
        )
        print(
            f"Loaded {len(previous_audition_rows)} prior audition rows, "
            f"{len(clip_cache.data['clips'])} WAV cache entries, "
            f"and {len(previous_analysis_index)} prior measurement/alignment entries.",
            flush=True,
        )
        previous_worker_versions = (
            (previous_results.get("pocket_worker") or {}).get("versions")
            if isinstance(previous_results.get("pocket_worker"), dict) else None
        )
        previous_script_version = previous_results.get("script_version")
        # Only hash a prior base prompt when an existing speed reference lacks
        # cache metadata and needs the guarded legacy migration check.
        legacy_speed_prompt_actors = {
            actor for actor in actor_ids
            if any(
                not math.isclose(speed_value, 1.00, abs_tol=0.001)
                and (
                    output_dir / ".speed_refs" / actor
                    / f"reference_{int(round(speed_value * 100)):03d}.wav"
                ).is_file()
                and clip_cache.speed_prompt_source(f"{actor}|{speed_value:.2f}") is None
                for speed_value in REFERENCE_SPEED_GRID
            )
        }
        if legacy_speed_prompt_actors:
            print(
                f"Checking legacy speed-reference metadata for {len(legacy_speed_prompt_actors)} voices...",
                flush=True,
            )
        for actor in legacy_speed_prompt_actors:
            prior_prompt = output_dir / ".voice_assets" / actor / "pocket_prompt.wav"
            if prior_prompt.is_file():
                previous_base_prompt_hashes[actor] = sha256_file(prior_prompt)

        print(
            f"Validating cached reference assets for {len(actor_ids)} Pocket voices...",
            flush=True,
        )
        base_assets = prepare_reference_assets(
            project_root,
            actor_ids,
            output_dir / ".voice_assets",
            "pocket",
            cache=clip_cache.data["reference_assets"],
            cache_stats=reference_asset_cache_stats,
        )
        print(
            "Voice references: "
            f"{reference_asset_cache_stats.get('normalized_refs_reused', 0)} reused, "
            f"{reference_asset_cache_stats.get('normalized_refs_created', 0)} normalized; "
            f"{reference_asset_cache_stats.get('prompts_reused', 0)} prompts reused, "
            f"{reference_asset_cache_stats.get('prompts_created', 0)} rebuilt.",
            flush=True,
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

        # Read the relevant runtime versions without loading the Pocket model.
        # The actual TTS worker is started only if a WAV cache miss occurs.
        print("Checking Pocket/Torch package versions without importing the ML stack...", flush=True)
        inspected_versions = inspect_worker_environment(
            project_root,
            "pocket",
            explicit_python=args.tts_python,
            verify_imports=False,
        )
        worker_versions = {
            key: inspected_versions[key] for key in ("pocket-tts", "torch")
        }
        results["pocket_worker"] = {
            "versions": worker_versions,
            "python": inspected_versions.get("python", ""),
            "initialization": "deferred_until_cache_miss",
        }
        pause_alignment_status = "cached_or_not_needed"
        legacy_cache_compatible = (
            previous_script_version in {7, 8, 9}
            and bool(previous_worker_versions)
            and previous_worker_versions == worker_versions
        )
        worker_script_path = project_root / "voxnovel_tts_worker.py"
        worker_script_sha256 = sha256_file(worker_script_path)
        # Compatibility fingerprint for the Pocket worker adapter contract used
        # to create the existing v8/v9 cache entries. Changes to reference-file
        # preparation or package preflight must not invalidate every WAV. Bump
        # this deliberately only if JsonlTTSWorker's Pocket synthesis contract
        # or request parameters change.
        engine_wrapper_sha256 = (
            "56acb0282c87754f20fa84a0bfd3fd6570edfaa25ae75d904dc15aa898985dec"
        )
        speed_prompt_generator_sha256 = hashlib.sha256(
            inspect.getsource(prepare_speed_prompt).encode("utf-8")
        ).hexdigest()
        results["clip_cache"] = {
            "manifest": ".audition_clip_cache.json",
            "legacy_auditions_csv_migration": legacy_cache_compatible,
            "fingerprint_inputs": [
                "speaker", "voice_actor", "text", "reference_speed",
                "effective_reference_prompt_sha256", "speed-prompt generator source hash",
                "Pocket/torch versions", "Pocket worker source hash",
                "stable Pocket adapter-contract fingerprint",
            ],
            "scoring_parameters_invalidate_audio": False,
        }

    def base_prompt_sha256(actor: str) -> str:
        value = base_prompt_sha256_cache.get(actor)
        if value is None:
            value = sha256_file(Path(base_assets[actor]["pocket_prompt"]))
            base_prompt_sha256_cache[actor] = value
        return value

    def effective_prompt_sha256(actor: str, speed_value: float, prompt_path: Path) -> str:
        key = (actor, round(float(speed_value), 2))
        value = prompt_sha256_cache.get(key)
        if value is None:
            value = sha256_file(prompt_path)
            prompt_sha256_cache[key] = value
        return value

    def ensure_speed_prompt(actor: str, speed_value: float) -> Path:
        base_prompt = Path(base_assets[actor]["pocket_prompt"])
        if math.isclose(speed_value, 1.00, abs_tol=0.001):
            return base_prompt
        prompt_path = prompt_paths[(actor, float(speed_value))]
        base_prompt_sha256_value = base_prompt_sha256(actor)
        source_fingerprint = hashlib.sha256(
            f"{base_prompt_sha256_value}:{speed_prompt_generator_sha256}".encode("utf-8")
        ).hexdigest()
        source_key = f"{actor}|{speed_value:.2f}"
        recorded_source = clip_cache.speed_prompt_source(source_key) if clip_cache else None
        if prompt_path.is_file() and recorded_source == source_fingerprint:
            return prompt_path
        # Migrate old speed references only when the prior base prompt is byte-identical.
        if (
            prompt_path.is_file()
            and recorded_source is None
            and previous_base_prompt_hashes.get(actor) == base_prompt_sha256_value
        ):
            if clip_cache:
                clip_cache.set_speed_prompt_source(source_key, source_fingerprint)
            return prompt_path
        prepare_speed_prompt(args.ffmpeg, base_prompt, prompt_path, speed_value)
        if clip_cache:
            clip_cache.set_speed_prompt_source(source_key, source_fingerprint)
        return prompt_path

    def get_worker() -> Any:
        nonlocal worker
        if worker is None:
            worker = JsonlTTSWorker(
                project_root, "pocket", "cpu", worker_assets,
                python=args.tts_python,
            )
            actual_versions = worker.info.get("versions", {})
            if actual_versions != worker_versions:
                worker.close(force=True)
                worker = None
                raise RuntimeError(
                    "Pocket worker runtime versions differ from the preflight fingerprint: "
                    f"preflight={worker_versions}, worker={actual_versions}"
                )
            results["pocket_worker"] = worker.info
        return worker

    def get_pause_aligner() -> Any:
        nonlocal pause_aligner, pause_alignment_status, pause_aligner_error
        if pause_aligner is not None:
            return pause_aligner
        if pause_aligner_error is not None:
            raise RuntimeError(str(pause_aligner_error))
        try:
            pause_aligner = load_pause_aligner(args.pause_asr_model)
            pause_alignment_status = f"enabled:{args.pause_asr_model}"
            return pause_aligner
        except Exception as exc:
            pause_aligner_error = exc
            raise RuntimeError(
                "A new punctuation-to-pause alignment is required, but local Faster-Whisper "
                f"model {args.pause_asr_model!r} could not be loaded: "
                f"{type(exc).__name__}: {exc}."
            ) from exc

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
            if pause_check:
                for record in existing["records"]:
                    if record["status"] != "generated":
                        continue
                    if expected_pause_seconds(record["text"]) <= 0:
                        if record.get("pause_alignment_status") == "not_requested_for_initial_screen":
                            record["pause_alignment_status"] = "no_internal_punctuation"
                        continue
                    previous_alignment_status = str(record.get("pause_alignment_status") or "")
                    if (
                        previous_alignment_status in {
                            "not_checked", "unavailable", "not_requested_for_initial_screen"
                        }
                        or previous_alignment_status.startswith("error:")
                    ):
                        try:
                            aligned = pause_alignment_metrics(
                                get_pause_aligner(),
                                output_dir / record["output_file"],
                                record["text"],
                            )
                            clip_cache_stats["alignments_computed"] += 1
                            record["pause_alignment_status"] = aligned["status"]
                            record["pause_alignment_json"] = json.dumps(aligned, ensure_ascii=False)
                            metric = next(
                                (item for item in existing["line_metrics"]
                                 if item.get("line_id") == record.get("line_id")),
                                None,
                            )
                            if metric is not None:
                                metric["pause_alignment"] = aligned
                        except Exception as exc:
                            record["pause_alignment_status"] = f"error:{type(exc).__name__}"
                            record["pause_alignment_json"] = json.dumps({"error": str(exc)})
                            metric = next(
                                (item for item in existing["line_metrics"]
                                 if item.get("line_id") == record.get("line_id")),
                                None,
                            )
                            if metric is not None:
                                expected_count = sum(
                                    1 for boundary in text_word_boundaries(record["text"])
                                    if boundary["punctuation_expected"]
                                )
                                metric["pause_alignment"] = {
                                    "status": "alignment_error",
                                    "expected_punctuation_boundaries": expected_count,
                                    "aligned_punctuation_boundaries": 0,
                                    "boundaries": [],
                                }
            existing.update(score_audition_result(existing, args.min_target_wpm, max_target_wpm, args.acting_weight))
            for cached_record in existing["records"]:
                cached_record.update({
                    "target_wpm_min": args.min_target_wpm,
                    "target_wpm_max": max_target_wpm if max_target_wpm is not None else "",
                    "acting_weight_percent": args.acting_weight,
                    "pace_weight_percent": 100.0 - args.acting_weight,
                    "audition_score": existing.get("audition_score", ""),
                    "pace_score": existing.get("pace_score", ""),
                    "acting_score": existing.get("acting_score", ""),
                    "acting_coverage": existing.get("acting_coverage", ""),
                    "acting_composite_score": existing.get("acting_composite_score", ""),
                    "acting_status": existing.get("acting_status", ""),
                    "acting_unmeasured_boundaries": existing.get("acting_unmeasured_boundaries", ""),
                    "scoring_mode": "pace_and_acting_components",
                })
            return existing

        lines = selected_lines[speaker]
        line_metrics: list[dict[str, Any]] = []
        records: list[dict[str, Any]] = []
        # Do not prepare/hash a speed prompt unless at least one requested clip
        # is absent and therefore genuinely needs either manifest lookup or synthesis.
        prompt_path: Path | None = None
        prompt_sha256: str | None = None
        synthetic_actor = f"{actor}__tempo_{int(round(speed_value * 100)):03d}"
        for line in lines:
            output_path = (
                output_dir / "auditions" / safe_name(speaker) / actor /
                f"tempo_{speed_value:.2f}" / f"{line['line_id']}.wav"
            )
            cached_path = existing_audition_wav(output_path)
            cache_status = "reused_existing_path" if cached_path is not None else "rendered"
            line_fingerprint = ""
            if cached_path is None:
                if prompt_path is None:
                    prompt_path = ensure_speed_prompt(actor, float(speed_value))
                    prompt_sha256 = effective_prompt_sha256(actor, speed_value, prompt_path)
                line_fingerprint = audition_clip_cache_key(
                    speaker=speaker,
                    voice_actor=actor,
                    reference_speed=speed_value,
                    text=line["text"],
                    prompt_sha256=prompt_sha256 or "",
                    speed_prompt_generator_sha256=(
                        speed_prompt_generator_sha256 if speed_value < 0.999 else "not_applicable"
                    ),
                    worker_versions=worker_versions,
                    worker_script_sha256=worker_script_sha256,
                    engine_wrapper_sha256=engine_wrapper_sha256,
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
                "clip_cache_key": line_fingerprint,
                "clip_cache_status": "rendered",
                "pause_alignment_status": "not_checked",
                "pause_alignment_json": "",
            }
            try:
                if cached_path is None and clip_cache is not None:
                    cached_path = clip_cache.lookup(line_fingerprint)
                    if cached_path is not None:
                        cache_status = "reused_manifest"
                    elif (
                        legacy_cache_compatible
                        and previous_base_prompt_hashes.get(actor)
                        == base_prompt_sha256(actor)
                    ):
                        legacy_key = (
                            speaker, actor, round(float(speed_value), 2), line["text"].strip()
                        )
                        legacy_path = legacy_clip_index.get(legacy_key)
                        if legacy_path is not None and legacy_path.is_file():
                            cached_path = legacy_path
                            cache_status = "reused_previous_auditions_csv"

                prior_analysis: dict[str, Any] | None = None
                if cached_path is not None:
                    output_path = cached_path
                    record["output_file"] = str(output_path.relative_to(output_dir))
                    response = {"generation_seconds": 0.0}
                    analysis_key = (
                        speaker, actor, round(float(speed_value), 2),
                        line["text"].strip(), output_path.resolve().as_posix(),
                    )
                    prior_analysis = previous_analysis_index.get(analysis_key)
                    try:
                        if prior_analysis is not None:
                            measured = dict(prior_analysis["metrics"])
                            clip_cache_stats["analysis_csv_hits"] += 1
                        else:
                            measured = wav_metrics(output_path, line["text"])
                        if cache_status == "reused_existing_path":
                            clip_cache_stats["existing_path_hits"] += 1
                        elif cache_status == "reused_manifest":
                            clip_cache_stats["manifest_hits"] += 1
                        elif cache_status == "reused_previous_auditions_csv":
                            clip_cache_stats["legacy_hits"] += 1
                    except Exception:
                        # An existing requested file is never overwritten implicitly.
                        # Surface a corrupt/unreadable WAV as a failed audition instead.
                        if cache_status == "reused_existing_path":
                            raise
                        if clip_cache is not None:
                            clip_cache.discard(line_fingerprint)
                        cached_path = None
                        prior_analysis = None
                        cache_status = "rendered"

                rendered_now = cached_path is None
                if rendered_now:
                    response = get_worker().synthesize(
                        line["text"], synthetic_actor, "en", output_path
                    )
                    measured = wav_metrics(output_path, line["text"])
                    clip_cache_stats["rendered"] += 1

                record["clip_cache_status"] = cache_status
                record.update({
                    "status": "generated",
                    "generation_seconds": response.get("generation_seconds", 0.0),
                    "duration_seconds": measured["duration_seconds"],
                    "estimated_internal_pause_seconds": measured["estimated_internal_pause_seconds"],
                    "expected_internal_pause_seconds": measured["expected_internal_pause_seconds"],
                    "gross_wpm": measured["gross_wpm"],
                    "articulation_wpm": measured["articulation_wpm"],
                    "error": "",
                })
                # Persist only new WAVs, or a one-time legacy CSV migration.
                # A validated manifest hit must not rewrite the whole manifest.
                if clip_cache is not None and (
                    rendered_now or cache_status == "reused_previous_auditions_csv"
                ):
                    try:
                        clip_cache.store(line_fingerprint, output_path)
                    except Exception as cache_exc:
                        record["clip_cache_status"] = "rendered_cache_write_failed"
                        clip_cache_warnings.append(
                            f"Could not persist audition clip cache entry for {speaker}/{actor}: "
                            f"{type(cache_exc).__name__}: {cache_exc}"
                        )

                alignment: dict[str, Any] | None = None
                alignment_status = "not_checked"
                alignment_available = False
                alignment_error = ""
                if prior_analysis is not None:
                    alignment = prior_analysis.get("pause_alignment")
                    alignment_status = str(prior_analysis.get("pause_alignment_status") or "")
                    alignment_available = bool(prior_analysis.get("alignment_available"))
                expected_pause = expected_pause_seconds(line["text"])
                if prior_analysis is not None and prior_analysis.get("alignment_available") and expected_pause > 0:
                    clip_cache_stats["alignment_csv_hits"] += 1
                if expected_pause <= 0:
                    alignment = None
                    alignment_status = "no_internal_punctuation"
                    alignment_available = True
                elif pause_check and not alignment_available:
                    try:
                        alignment = pause_alignment_metrics(
                            get_pause_aligner(), output_path, line["text"]
                        )
                        clip_cache_stats["alignments_computed"] += 1
                        alignment_status = alignment["status"]
                        alignment_available = True
                    except Exception as exc:
                        alignment_status = f"error:{type(exc).__name__}"
                        alignment_error = str(exc)
                        alignment = None
                elif not pause_check and alignment_status in {"", "not_checked"}:
                    alignment_status = "not_requested_for_initial_screen"

                record["pause_alignment_status"] = alignment_status
                record["pause_alignment_json"] = (
                    json.dumps({"error": alignment_error}, ensure_ascii=False)
                    if alignment_error else (
                        json.dumps(alignment, ensure_ascii=False) if alignment is not None else ""
                    )
                )
                if pause_check and alignment is None and expected_pause > 0:
                    expected_count = sum(
                        1 for boundary in text_word_boundaries(line["text"])
                        if boundary["punctuation_expected"]
                    )
                    alignment = {
                        "status": "alignment_error",
                        "expected_punctuation_boundaries": expected_count,
                        "aligned_punctuation_boundaries": 0,
                        "boundaries": [],
                    }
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
                    "clip_cache_status": "failed",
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
        result.update(score_audition_result(result, args.min_target_wpm, max_target_wpm, args.acting_weight))
        for record in records:
            record["target_wpm_min"] = args.min_target_wpm
            record["target_wpm_max"] = max_target_wpm if max_target_wpm is not None else ""
            record["acting_weight_percent"] = args.acting_weight
            record["pace_weight_percent"] = 100.0 - args.acting_weight
            record["audition_score"] = result.get("audition_score", "")
            record["pace_score"] = result.get("pace_score", "")
            record["acting_score"] = result.get("acting_score", "")
            record["acting_coverage"] = result.get("acting_coverage", "")
            record["acting_composite_score"] = result.get("acting_composite_score", "")
            record["acting_status"] = result.get("acting_status", "")
            record["acting_unmeasured_boundaries"] = result.get("acting_unmeasured_boundaries", "")
            record["scoring_mode"] = "pace_and_acting_components"
        render_cache[cache_key] = result
        return result

    reuse_warnings: list[str] = []
    try:
        for priority in priorities:
            used_actors: set[str] = set(fixed_assignments.values())
            protected_actors: set[str] = set(fixed_assignments.values())
            assigned_roles_by_actor: dict[str, list[str]] = defaultdict(list)
            for fixed_speaker, fixed_actor in fixed_assignments.items():
                assigned_roles_by_actor[fixed_actor].append(fixed_speaker)
            assigned_audition_by_actor: dict[str, dict[str, Any]] = {}
            assigned_score_source_by_actor: dict[str, str] = {}

            for role_index, speaker in enumerate(roles, start=1):
                profile = speaker_profiles[speaker]
                if speaker in fixed_assignments:
                    actor = fixed_assignments[speaker]
                    candidate = candidates.get(actor, {})
                    cast_rows.append({
                        "cast_priority": priority,
                        "role_order": role_index,
                        "speaker": speaker,
                        "aliases": "; ".join(profile.get("aliases", [])),
                        "line_count": profile["line_count"],
                        "word_count": profile["word_count"],
                        "role_importance_percent": round(float(profile.get("role_importance_percent") or 0), 4),
                        "important_role": bool(profile.get("important_role")),
                        "gender": profile.get("gender", "unknown"),
                        "voice_actor": actor,
                        "profile_type": candidate.get("profile_type", ""),
                        "source_pool": candidate.get("source_pool", ""),
                        "source_license": candidate.get("source_license", ""),
                        "source_attribution": candidate.get("source_attribution", ""),
                        "source_citation": candidate.get("source_citation", ""),
                        "assignment_permitted": candidate.get("assignment_permitted", ""),
                        "usage_status": candidate.get("usage_status", ""),
                        "nisqa_tts_naturalness": candidate.get("nisqa_tts_naturalness", ""),
                        "assignment_kind": "fixed_assignment",
                        "auditioned_for_this_role": False,
                        "audition_score": "",
                        "pace_score": "",
                        "acting_score": "",
                        "acting_composite_score": "",
                        "acting_coverage": "",
                        "acting_status": "fixed_without_audition",
                        "scoring_mode": "fixed_assignment",
                        "score_source_speaker": speaker,
                        "gross_wpm": "",
                        "target_wpm_min": args.min_target_wpm,
                        "target_wpm_max": max_target_wpm if max_target_wpm is not None else "",
                        "acting_weight_percent": args.acting_weight,
                        "pace_weight_percent": 100.0 - args.acting_weight,
                        "selected_reference_speed": "",
                        "reuse_source_speakers": "",
                        "minimum_reuse_chapter_gap": "",
                        "available_voice_count": len(candidates),
                    })
                    continue
                gender = profile.get("gender", "unknown")
                important = bool(profile.get("important_role"))
                importance = float(profile.get("role_importance_percent") or 0)
                speed_tries = args.major_speed_tries if important else args.minor_speed_tries
                refine_top = args.major_refine_top if important else args.minor_refine_top
                speed_options = reference_speed_options(attempts=speed_tries)
                eligible_pool = order_candidates(profile, candidates)
                if important:
                    allowed_voices = naturalness_shortlists.get(gender, set())
                    eligible_pool = [
                        item for item in eligible_pool
                        if item["voice_actor"] in allowed_voices
                    ]
                available = [
                    item for item in eligible_pool
                    if item["voice_actor"] not in used_actors
                ]
                if args.max_voices_per_character:
                    available = available[:args.max_voices_per_character]

                # Baseline screen: every unused exact-gender voice is tested at 1.00.
                baseline_by_actor: dict[str, dict[str, Any]] = {}
                test_order_by_actor: dict[str, int] = {}
                order_entry_by_actor: dict[str, dict[str, Any]] = {}
                for index, candidate in enumerate(available, start=1):
                    actor = candidate["voice_actor"]
                    test_order_by_actor[actor] = index
                    baseline = None
                    if args.render:
                        baseline = run_candidate_audition(
                            speaker, candidate, 1.00, "baseline", index, priority,
                            pause_check=(priority in {"acting", "blend"}),
                        )
                    baseline_by_actor[actor] = baseline or {"status": "planned"}
                    entry = {
                        "cast_priority": priority,
                        "speaker": speaker,
                        "role_order": role_index,
                        "role_importance_percent": round(importance, 4),
                        "important_role": important,
                        "sample_line_count": len(selected_lines[speaker]),
                        "line_count": profile["line_count"],
                        "word_count": profile["word_count"],
                        "gender": gender,
                        "test_order": index,
                        "voice_actor": actor,
                        "candidate_order": candidate["candidate_order"],
                        "profile_type": candidate.get("profile_type", ""),
                        "source_pool": candidate.get("source_pool", ""),
                        "assignment_permitted": candidate.get("assignment_permitted", True),
                        "usage_status": candidate.get("usage_status", ""),
                        "user_rating": candidate.get("user_rating", ""),
                        "nisqa_tts_naturalness": candidate.get("nisqa_tts_naturalness", ""),
                        "target_wpm_min": args.min_target_wpm,
                        "target_wpm_max": max_target_wpm if max_target_wpm is not None else "",
                        "acting_weight_percent": args.acting_weight,
                        "pace_weight_percent": 100.0 - args.acting_weight,
                        "baseline_status": baseline_by_actor[actor]["status"],
                        "baseline_gross_wpm": baseline_by_actor[actor].get("gross_wpm", ""),
                        "baseline_score": score_for_cast(baseline_by_actor[actor], priority).get("audition_score", ""),
                        "baseline_pace_score": baseline_by_actor[actor].get("pace_score", ""),
                        "baseline_acting_score": baseline_by_actor[actor].get("acting_score", ""),
                        "baseline_acting_status": baseline_by_actor[actor].get("acting_status", ""),
                        "best_gross_wpm": baseline_by_actor[actor].get("gross_wpm", ""),
                        "best_score": score_for_cast(baseline_by_actor[actor], priority).get("audition_score", ""),
                        "best_pace_score": baseline_by_actor[actor].get("pace_score", ""),
                        "best_acting_score": baseline_by_actor[actor].get("acting_score", ""),
                        "best_speed": 1.00,
                        "speed_refined": False,
                        "speed_trials": "1.00",
                        **{gross_wpm_speed_column(speed): "" for speed in REFERENCE_SPEED_GRID},
                    }
                    test_order_rows.append(entry)
                    order_entry_by_actor[actor] = entry

                if not args.render:
                    cast_rows.append({
                        "cast_priority": priority,
                        "role_order": role_index,
                        "speaker": speaker,
                        "aliases": "; ".join(profile.get("aliases", [])),
                        "line_count": profile["line_count"],
                        "word_count": profile["word_count"],
                        "role_importance_percent": round(importance, 4),
                        "important_role": important,
                        "gender": gender,
                        "voice_actor": "",
                        "assignment_kind": "pending_rendered_auditions",
                        "auditioned_for_this_role": False,
                        "available_voice_count": len(available),
                    })
                    continue

                # The shortlist is ranked by measured baseline WPM score, not profile metadata.
                baseline_ranked = sorted(
                    (
                        candidate for candidate in available
                        if baseline_by_actor[candidate["voice_actor"]].get("status") == "complete"
                        and score_for_cast(baseline_by_actor[candidate["voice_actor"]], priority).get("audition_score") is not None
                    ),
                    key=lambda candidate: (
                        -float(score_for_cast(baseline_by_actor[candidate["voice_actor"]], priority)["audition_score"]),
                        candidate["voice_actor"].casefold(),
                    ),
                )
                refine_candidates = baseline_ranked[:refine_top]
                candidate_results: dict[str, list[dict[str, Any]]] = {
                    candidate["voice_actor"]: [
                        score_for_cast(baseline_by_actor[candidate["voice_actor"]], priority)
                    ]
                    for candidate in baseline_ranked
                }
                for candidate in refine_candidates:
                    actor = candidate["voice_actor"]
                    test_order = test_order_by_actor[actor]
                    # Add punctuation-location diagnostics to the shortlist baseline only.
                    run_candidate_audition(
                        speaker, candidate, 1.00, "baseline", test_order, priority,
                        pause_check=(priority in {"acting", "blend"}),
                    )
                    for speed_value in speed_options[1:]:
                        variant = run_candidate_audition(
                            speaker, candidate, speed_value, "speed_refinement",
                            test_order, priority, pause_check=(priority in {"acting", "blend"}),
                        )
                        if variant.get("status") == "complete":
                            candidate_results[actor].append(score_for_cast(variant, priority))
                    entry = order_entry_by_actor[actor]
                    entry["speed_refined"] = True
                    entry["speed_trials"] = ",".join(f"{value:.2f}" for value in speed_options)

                best_result_by_actor: dict[str, dict[str, Any]] = {}
                for actor, variants in candidate_results.items():
                    best = max(
                        variants,
                        key=lambda item: (
                            float(item.get("audition_score") or -1.0),
                            -abs(1.0 - float(item.get("reference_speed", 1.0))),
                        ),
                    )
                    best_result_by_actor[actor] = best
                    entry = order_entry_by_actor[actor]
                    entry["best_gross_wpm"] = best.get("gross_wpm", "")
                    entry["best_score"] = best.get("audition_score", "")
                    entry["best_pace_score"] = best.get("pace_score", "")
                    entry["best_acting_score"] = best.get("acting_score", "")
                    entry["best_acting_status"] = best.get("acting_status", "")
                    entry["best_speed"] = best.get("reference_speed", 1.0)

                selected = None
                selected_result = None
                assignment_kind = "unique_audition_score"
                reuse_gap = ""
                reuse_source_speakers: list[str] = []

                if best_result_by_actor:
                    selected_actor = min(
                        best_result_by_actor,
                        key=lambda actor: (
                            -float(best_result_by_actor[actor].get("audition_score")
                                   if best_result_by_actor[actor].get("audition_score") is not None else -1.0),
                            actor.casefold(),
                        ),
                    )
                    selected = next(item for item in available if item["voice_actor"] == selected_actor)
                    selected_result = best_result_by_actor[selected_actor]
                elif available:
                    # There were unused matching candidates, but all baseline renders failed.
                    # Do not substitute a previously-used voice without trying the unused pool.
                    assignment_kind = "unassigned_baseline_failures"

                else:
                    # No unused voice remains. Chapter metadata must exist and overlap is forbidden.
                    safe_reuse: list[tuple[int, dict[str, Any], list[str]]] = []
                    for candidate in eligible_pool:
                        actor = candidate["voice_actor"]
                        if actor not in assigned_roles_by_actor or actor not in assigned_audition_by_actor:
                            continue
                        if speaker in chapter_missing_speakers or not chapter_positions.get(speaker):
                            continue
                        if any(
                            role in chapter_missing_speakers or not chapter_positions.get(role)
                            for role in assigned_roles_by_actor[actor]
                        ):
                            continue
                        safe, gap, existing_roles = reusable_actor_is_safe(
                            actor, speaker, assigned_roles_by_actor, chapter_positions,
                            chapter_order, args.reuse_min_chapter_gap,
                            protected_actors=protected_actors,
                        )
                        if safe and gap is not None:
                            safe_reuse.append((gap, candidate, existing_roles))

                    if safe_reuse:
                        # Separation is the primary rule. Only among voices tied at the
                        # greatest chapter distance does the recorded audition score decide.
                        greatest_gap = max(item[0] for item in safe_reuse)
                        farthest = [item for item in safe_reuse if item[0] == greatest_gap]
                        gap, selected, reuse_source_speakers = min(
                            farthest,
                            key=lambda item: (
                                -float(assigned_audition_by_actor[item[1]["voice_actor"]].get("audition_score")
                                       if assigned_audition_by_actor[item[1]["voice_actor"]].get("audition_score") is not None else -1.0),
                                item[1]["voice_actor"].casefold(),
                            ),
                        )
                        actor = selected["voice_actor"]
                        selected_result = assigned_audition_by_actor[actor]
                        reuse_gap = gap
                        reuse_score_source = assigned_score_source_by_actor[actor]
                        assignment_kind = "reused_farthest_chapter_gap"
                        assigned_roles_by_actor[actor].append(speaker)
                    else:
                        assignment_kind = "unassigned_no_safe_minor_role_voice"
                        warning = (
                            f"WARNING [{priority} cast]: no reusable minor-role voice was available "
                            f"for '{speaker}'. {len(protected_actors)} voice(s) assigned to important "
                            "roles are protected; other used voices failed chapter-separation checks. "
                            "The role remains unassigned rather than reusing a main-character voice."
                        )
                        reuse_warnings.append(warning)

                if selected is None or selected_result is None:
                    cast_rows.append({
                        "cast_priority": priority,
                        "role_order": role_index,
                        "speaker": speaker,
                        "aliases": "; ".join(profile.get("aliases", [])),
                        "line_count": profile["line_count"],
                        "word_count": profile["word_count"],
                        "role_importance_percent": round(importance, 4),
                        "important_role": important,
                        "gender": gender,
                        "voice_actor": "",
                        "assignment_kind": assignment_kind,
                        "auditioned_for_this_role": bool(args.render and assignment_kind == "unassigned_baseline_failures"),
                        "available_voice_count": len(available),
                    })
                    continue

                actor = selected["voice_actor"]
                if assignment_kind == "unique_audition_score":
                    used_actors.add(actor)
                    assigned_roles_by_actor[actor].append(speaker)
                    assigned_audition_by_actor[actor] = selected_result
                    assigned_score_source_by_actor[actor] = speaker
                    if important:
                        protected_actors.add(actor)
                cast_rows.append({
                    "cast_priority": priority,
                    "role_order": role_index,
                    "speaker": speaker,
                    "aliases": "; ".join(profile.get("aliases", [])),
                    "line_count": profile["line_count"],
                    "word_count": profile["word_count"],
                    "role_importance_percent": round(importance, 4),
                    "important_role": important,
                    "gender": gender,
                    "voice_actor": actor,
                    "profile_type": selected.get("profile_type", ""),
                    "source_pool": selected.get("source_pool", ""),
                    "source_license": selected.get("source_license", ""),
                    "source_attribution": selected.get("source_attribution", ""),
                    "source_citation": selected.get("source_citation", ""),
                    "assignment_permitted": selected.get("assignment_permitted", True),
                    "usage_status": selected.get("usage_status", ""),
                    "nisqa_tts_naturalness": selected.get("nisqa_tts_naturalness", ""),
                    "assignment_kind": assignment_kind,
                    "auditioned_for_this_role": assignment_kind == "unique_audition_score",
                    "audition_score": selected_result.get("audition_score", ""),
                    "pace_score": selected_result.get("pace_score", ""),
                    "acting_score": selected_result.get("acting_score", ""),
                    "acting_composite_score": selected_result.get("acting_composite_score", ""),
                    "acting_coverage": selected_result.get("acting_coverage", ""),
                    "acting_status": selected_result.get("acting_status", ""),
                    "scoring_mode": selected_result.get("scoring_mode", ""),
                    "score_source_speaker": (
                        speaker if assignment_kind == "unique_audition_score"
                        else reuse_score_source
                    ),
                    "gross_wpm": selected_result.get("gross_wpm", ""),
                    "target_wpm_min": args.min_target_wpm,
                    "target_wpm_max": max_target_wpm if max_target_wpm is not None else "",
                    "acting_weight_percent": args.acting_weight,
                    "pace_weight_percent": 100.0 - args.acting_weight,
                    "selected_reference_speed": selected_result.get("reference_speed", 1.00),
                    "reuse_source_speakers": "; ".join(reuse_source_speakers),
                    "minimum_reuse_chapter_gap": reuse_gap,
                    "available_voice_count": len(eligible_pool),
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
    results["warnings"] = reuse_warnings + clip_cache_warnings
    results["render_cache_entries"] = len(render_cache)
    results["clip_cache_stats"] = dict(clip_cache_stats)
    results["reference_asset_cache_stats"] = dict(reference_asset_cache_stats)
    results["clip_cache_manifest"] = ".audition_clip_cache.json" if args.render else None
    results["candidate_test_order_count"] = len(test_order_rows)
    results["cast_suggestion_count"] = len(cast_rows)
    results["representative_lines"] = selected_lines
    results["cast_summary"] = {
        priority: {
            "unique_assignments": sum(
                row["cast_priority"] == priority and row["assignment_kind"] == "unique_audition_score"
                for row in cast_rows
            ),
            "reused_assignments": sum(
                row["cast_priority"] == priority and row["assignment_kind"] == "reused_farthest_chapter_gap"
                for row in cast_rows
            ),
            "unassigned": sum(
                row["cast_priority"] == priority
                and str(row["assignment_kind"]).startswith("unassigned_")
                for row in cast_rows
            ),
        }
        for priority in priorities
    }

    if clip_cache is not None:
        clip_cache.save()
    write_outputs(
        output_dir, speaker_rows, speaker_profiles, test_order_rows,
        audition_rows, cast_rows, results,
    )
    print(f"Characters analysed: {len(speaker_profiles)}")
    print(f"Auditionable Pocket voices (including local train_* controls): {len(candidates)}")
    print(
        "Auditionable Pocket candidates by reviewed gender: "
        + ", ".join(f"{gender}={candidate_gender_counts.get(gender, 0)}"
                    for gender in ("male", "female", "unknown"))
    )
    print(f"Roles ordered by line count: {len(roles)}")
    for gender, detail in naturalness_shortlist_details.items():
        print(
            f"NISQA-TTS shortlist ({gender}): "
            f"{detail['selected_voice_count']}/{detail['maximum_voice_count']} voices "
            f"for {detail['leading_roles_requiring_assignment']} unfilled leading role(s)"
        )
        if detail["selected_voice_count"] < detail["maximum_voice_count"]:
            print(
                f"WARNING: only {detail['scored_candidate_count']} eligible {gender} "
                "voices have a saved NISQA-TTS naturalness score.",
                file=sys.stderr,
            )
    print(f"Output: {output_dir}")
    if not args.render:
        print("Rendering: disabled (cast suggestions and audition order only)")
    else:
        print(f"Audition clips rendered: {clip_cache_stats['rendered']}")
        print(f"Audition clips reused from existing output paths: {clip_cache_stats['existing_path_hits']}")
        print(f"Audition clips reused from manifest: {clip_cache_stats['manifest_hits']}")
        print(f"Audition clips migrated from previous auditions.csv: {clip_cache_stats['legacy_hits']}")
        print(f"Prior WAV measurements reused from auditions.csv: {clip_cache_stats['analysis_csv_hits']}")
        print(f"Prior punctuation alignments reused from auditions.csv: {clip_cache_stats['alignment_csv_hits']}")
        print(f"New word-timestamp alignments computed: {clip_cache_stats['alignments_computed']}")
        print(f"Word-timestamp pause alignment: {pause_alignment_status}")
        print(
            "Reference asset cache: "
            f"{reference_asset_cache_stats.get('normalized_refs_reused', 0)} references reused, "
            f"{reference_asset_cache_stats.get('normalized_refs_created', 0)} normalized."
        )
    for warning in reuse_warnings:
        print(warning, file=sys.stderr)
    for priority in priorities:
        summary = results["cast_summary"].get(priority, {})
        print(
            f"  Cast ({priority}): {summary.get('unique_assignments', 0)} unique, "
            f"{summary.get('fixed_assignments', 0)} fixed, "
            f"{summary.get('reused_assignments', 0)} reused, "
            f"{summary.get('unassigned', 0)} unassigned"
        )
    upper = f"-{max_target_wpm:g}" if max_target_wpm is not None else "+"
    print(f"Acceptable gross WPM: {args.min_target_wpm:g}{upper}")
    print(f"Blend cast weights: acting {args.acting_weight:g}%, pace {100.0 - args.acting_weight:g}%")
    print("  Role order: " + " -> ".join(
        f"{speaker} ({speaker_profiles[speaker]['line_count']})"
        for speaker in roles[:5]
    ))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
