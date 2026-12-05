#!/usr/bin/env python3
"""Download, language-identify and technically screen Kyutai English voice candidates.

A profile enters voice_registry.json only after it passes every automatic gate.
The registry is updated atomically after each passing profile, so an interrupted
run retains all earlier passes. No source recording is modified.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from typing import Any

from scripts.voice_library.inventory import inspect_reference
from scripts.voice_library.registry import (
    ENGINES,
    add_automatic_pass,
    load_registry,
    save_registry,
)

REPO_ID = "kyutai/tts-voices"
REPO_REVISION = "323332d33f997de8394f24a193e1a76df720e01a"
EXPECTED_COUNTS = {"unmute": 228, "vctk": 110, "ears": 107}

POOL_CONFIG: dict[str, dict[str, str]] = {
    "unmute": {
        "path": "voice-donations",
        "source_name": "Unmute voice donations",
        "license": "CC0",
        "attribution": "No CC0 attribution requirement; cite Volhejn (2025) in academic work.",
        "usage": "Permitted for personal use under the published CC0 release; respect the donation project's acceptable-use and privacy conditions.",
        "dataset_language": "Not individually labelled by the Kyutai model card; verify each reference by speech language identification.",
        "citation": "Volhejn, V. (2025). Unmute Voice Donation Project. https://unmute.sh/voice-donation",
    },
    "vctk": {
        "path": "vctk",
        "source_name": "VCTK",
        "license": "CC BY 4.0",
        "attribution": "Attribution and license notice required; Veaux, Yamagishi & MacDonald (2017).",
        "usage": "Permitted with CC BY 4.0 attribution and license notice.",
        "dataset_language": "English corpus; source documentation reports 110 English speakers with varied accents. Whisper language identification is still run for every clip.",
        "citation": "Veaux, C., Yamagishi, J. & MacDonald, K. (2017). CSTR VCTK Corpus.",
    },
    "ears": {
        "path": "ears",
        "source_name": "EARS",
        "license": "CC BY-NC 4.0",
        "attribution": "Attribution and license notice required; Richter et al. (2024), Interspeech.",
        "usage": "Permitted for this personal, non-commercial project only; do not use commercially.",
        "dataset_language": "Not individually labelled by the Kyutai model card; verify each reference by speech language identification.",
        "citation": "Richter et al. (2024). EARS: An Anechoic Fullband Speech Dataset Benchmarked for Speech Enhancement and Dereverberation. Interspeech.",
    },
}

CSV_FIELDS = [
    "profile_id", "pool", "source_speaker_id", "source_file", "selected_variant",
    "source_license", "detected_language", "language_probability", "transcript_word_count",
    "duration_seconds", "sample_rate_hz", "channels", "mean_volume_dbfs",
    "peak_volume_dbfs", "silence_percent", "automatic_status", "reason_codes",
]


def sha256_file(path: Path) -> str:
    import hashlib
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_candidates(api: HfApi, pool: str) -> list[dict[str, str]]:
    folder = POOL_CONFIG[pool]["path"]
    files = list(
        api.list_repo_tree(
            repo_id=REPO_ID,
            repo_type="model",
            revision=REPO_REVISION,
            path_in_repo=folder,
            recursive=True,
            expand=False,
        )
    )
    paths = {
        item.path
        for item in files
        if item.__class__.__name__ == "RepoFile"
    }
    candidates: list[dict[str, str]] = []

    if pool == "unmute":
        pattern = re.compile(r"^voice-donations/([^/]+)\.wav$")
        for path in sorted(paths):
            match = pattern.match(path)
            if not match or match.group(1).endswith("_enhanced"):
                continue
            speaker_id = match.group(1)
            candidates.append({
                "profile_id": f"unmute-{speaker_id.lower()}",
                "source_speaker_id": speaker_id,
                "original_path": path,
                "enhanced_path": f"voice-donations/{speaker_id}_enhanced.wav",
            })
    elif pool == "vctk":
        pattern = re.compile(r"^vctk/(p\d+)_023\.wav$")
        for path in sorted(paths):
            match = pattern.match(path)
            if not match:
                continue
            speaker_id = match.group(1)
            candidates.append({
                "profile_id": f"vctk-{speaker_id}",
                "source_speaker_id": speaker_id,
                "original_path": path,
                "enhanced_path": f"vctk/{speaker_id}_023_enhanced.wav",
            })
    elif pool == "ears":
        pattern = re.compile(r"^ears/(p\d{3})/freeform_speech_01\.wav$")
        for path in sorted(paths):
            match = pattern.match(path)
            if not match:
                continue
            speaker_id = match.group(1)
            candidates.append({
                "profile_id": f"ears-{speaker_id}",
                "source_speaker_id": speaker_id,
                "original_path": path,
                "enhanced_path": f"ears/{speaker_id}/freeform_speech_01_enhanced.wav",
            })

    # Only include enhanced variants that exist at the pinned source revision.
    for candidate in candidates:
        if candidate["enhanced_path"] not in paths:
            candidate["enhanced_path"] = ""
    return candidates


def download_variant(
    repo_path: str,
    download_dir: Path,
) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(
        hf_hub_download(
            repo_id=REPO_ID,
            filename=repo_path,
            repo_type="model",
            revision=REPO_REVISION,
            cache_dir=str(download_dir / "hf-cache"),
        )
    )


class EnglishLanguageDetector:
    def __init__(self, model_name: str = "tiny") -> None:
        from faster_whisper import WhisperModel

        self.model = WhisperModel(
            model_name,
            device="cpu",
            compute_type="int8",
            cpu_threads=2,
            num_workers=1,
        )
        self.model_name = model_name

    def detect(self, audio_path: Path) -> dict[str, Any]:
        segments, info = self.model.transcribe(
            str(audio_path),
            language=None,
            task="transcribe",
            beam_size=1,
            best_of=1,
            temperature=0.0,
            condition_on_previous_text=False,
            vad_filter=False,
            without_timestamps=True,
        )
        words = 0
        nonempty_segments = 0
        no_speech: list[float] = []
        for segment in segments:
            text = str(segment.text or "").strip()
            if text:
                words += len(text.split())
                nonempty_segments += 1
            try:
                no_speech.append(float(segment.no_speech_prob))
            except (AttributeError, TypeError, ValueError):
                pass
        return {
            "language": str(info.language),
            "language_probability": float(info.language_probability),
            "transcript_word_count": words,
            "nonempty_segment_count": nonempty_segments,
            "mean_no_speech_probability": (
                sum(no_speech) / len(no_speech) if no_speech else None
            ),
            "model": f"faster-whisper/{self.model_name}",
        }


def audio_gate(metrics: dict[str, Any]) -> tuple[str, list[str]]:
    """Return pass/review/fail for source-audio facts, not subjective quality."""
    reasons: list[str] = []
    fail: list[str] = []
    review: list[str] = []

    duration = float(metrics.get("duration_seconds") or 0)
    sample_rate = int(metrics.get("sample_rate_hz") or 0)
    channels = int(metrics.get("channels") or 0)
    mean_volume = metrics.get("mean_volume_dbfs")
    peak_volume = metrics.get("peak_volume_dbfs")
    silence = metrics.get("silence_percent")

    if duration <= 0:
        fail.append("invalid_or_missing_duration")
    elif duration < 3.0:
        fail.append("duration_under_3s")
    elif duration < 5.0:
        review.append("duration_under_5s")
    elif duration > 60.0:
        fail.append("duration_over_60s")
    elif duration > 30.0:
        review.append("duration_over_30s")

    if sample_rate < 8000:
        fail.append("sample_rate_under_8khz")
    elif sample_rate < 16000:
        review.append("sample_rate_under_16khz")

    if channels not in (1, 2):
        fail.append("unsupported_channel_count")

    if mean_volume is None:
        fail.append("missing_volume_measurement")
    elif float(mean_volume) < -55.0:
        fail.append("extremely_low_mean_level")
    elif float(mean_volume) < -45.0:
        review.append("low_mean_level")
    elif float(mean_volume) > -3.0:
        fail.append("extremely_high_mean_level")
    elif float(mean_volume) > -8.0:
        review.append("high_mean_level")

    if silence is None:
        fail.append("missing_silence_measurement")
    elif float(silence) > 60.0:
        fail.append("silence_over_60_percent")
    elif float(silence) > 35.0:
        review.append("silence_over_35_percent")

    if peak_volume is not None and float(peak_volume) >= -0.1:
        # Peak alone does not prove clipping, so retain it as a warning.
        review.append("peak_near_full_scale")

    reasons.extend(fail)
    reasons.extend(review)
    if fail:
        return "fail", reasons
    if review:
        return "review", reasons
    return "pass", reasons


def classify_candidate(
    language: dict[str, Any] | None,
    audio_status: str,
    audio_reasons: list[str],
    metrics: dict[str, Any] | None,
) -> tuple[str, list[str]]:
    reasons = list(audio_reasons)
    if language is None:
        return "review", reasons + ["language_id_unavailable"]

    detected = language["language"]
    probability = float(language["language_probability"])
    word_count = int(language["transcript_word_count"])
    mean_no_speech = language.get("mean_no_speech_probability")

    if detected != "en":
        if probability >= 0.70:
            return "fail", reasons + [f"non_english_{detected}"]
        return "review", reasons + ["language_uncertain"]

    if probability < 0.70:
        reasons.append("english_probability_under_0_70")
    if word_count < 4:
        reasons.append("fewer_than_4_transcribed_words")
    if mean_no_speech is not None and mean_no_speech >= 0.60:
        reasons.append("whisper_detected_mostly_non_speech")

    if audio_status == "fail":
        return "fail", reasons
    if audio_status == "review" or reasons:
        return "review", reasons
    return "pass", []


def build_profile(
    pool: str,
    candidate: dict[str, str],
    selected_path: Path,
    selected_source_path: str,
    metrics: dict[str, Any],
    language: dict[str, Any],
    reasons: list[str],
) -> dict[str, Any]:
    config = POOL_CONFIG[pool]
    profile_id = candidate["profile_id"]
    reference_hash = sha256_file(selected_path)
    local_path = f"Working_files/voice_library/references/{profile_id}.wav"
    reference_url = (
        f"https://huggingface.co/{REPO_ID}/resolve/{REPO_REVISION}/{selected_source_path}"
    )
    now = datetime.now(timezone.utc).isoformat()
    engine_states = {
        engine: {
            "reference_compatibility": "not_tested",
            "generation_test": "not_run",
            "user_review": "pending",
            "assignment_ready": False,
        }
        for engine in ENGINES
    }
    return {
        "profile_id": profile_id,
        "display_name": profile_id,
        "source": {
            "repository": REPO_ID,
            "revision": REPO_REVISION,
            "collection": config["source_name"],
            "pool": pool,
            "source_speaker_id": candidate["source_speaker_id"],
            "source_file": selected_source_path,
            "license": config["license"],
            "attribution": config["attribution"],
            "usage_conditions": config["usage"],
            "dataset_language_note": config["dataset_language"],
            "citation": config["citation"],
        },
        "reference": {
            "url": reference_url,
            "sha256": reference_hash,
            "local_path": local_path,
            "selected_variant": "enhanced" if "_enhanced.wav" in selected_source_path else "original",
            "format": "source audio; renderer performs engine-required conversion without modifying this file",
        },
        "automatic_audit": {
            "status": "pass",
            "audited_at": now,
            "language": language,
            "audio": {
                "duration_seconds": metrics.get("duration_seconds"),
                "codec": metrics.get("codec"),
                "sample_rate_hz": metrics.get("sample_rate_hz"),
                "channels": metrics.get("channels"),
                "channel_layout": metrics.get("channel_layout"),
                "mean_volume_dbfs": metrics.get("mean_volume_dbfs"),
                "peak_volume_dbfs": metrics.get("peak_volume_dbfs"),
                "silence_percent": metrics.get("silence_percent"),
            },
            "warnings": reasons,
            "checks": {
                "spoken_language_is_english": True,
                "speech_transcript_has_at_least_4_words": True,
                "duration_5_to_30_seconds": True,
                "sample_rate_at_least_16khz": True,
                "mono_or_stereo": True,
                "mean_volume_between_minus45_and_minus8_dbfs": True,
                "silence_at_most_35_percent": True,
                "decodable_audio": True,
            },
            "not_assessed": [
                "perceived voice quality and naturalness",
                "speaker identity consistency",
                "background noise type and acceptability",
                "accent suitability and narration performance",
                "long-form fatigue",
                "generation success or listening approval in any TTS engine",
            ],
        },
        "engines": engine_states,
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", choices=["unmute", "vctk", "ears", "all"], default="all")
    parser.add_argument("--limit", type=int, default=0, help="Limit profiles per pool (0 = all)")
    parser.add_argument("--whisper-model", default="tiny", help="Multilingual faster-whisper model (default: tiny)")
    parser.add_argument("--download-dir", type=Path, default=Path("Working_files/voice_library/source_downloads"))
    parser.add_argument("--output-dir", type=Path, default=Path("Working_files/voice_library/audit"))
    parser.add_argument("--registry", type=Path, default=Path("voice_library/voice_registry.json"))
    args = parser.parse_args(argv)
    if args.limit < 0:
        parser.error("--limit cannot be negative")

    pools = ("unmute", "vctk", "ears") if args.pool == "all" else (args.pool,)
    args.download_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    from huggingface_hub import HfApi

    api = HfApi()
    detector: EnglishLanguageDetector | None = None
    registry = load_registry(args.registry, REPO_REVISION)
    summaries: dict[str, Any] = {}

    for pool in pools:
        rows: list[dict[str, Any]] = []
        candidates = source_candidates(api, pool)
        if args.limit:
            candidates = candidates[:args.limit]
        expected = EXPECTED_COUNTS[pool]
        print(
            f"{pool}: discovered {len(candidates)} candidates"
            + (f" (source README reports {expected})" if len(candidates) != expected else ""),
            flush=True,
        )
        pool_summary = {
            "discovered": len(candidates),
            "automatic_pass": 0,
            "review": 0,
            "fail": 0,
            "download_or_probe_errors": 0,
        }

        for number, candidate in enumerate(candidates, start=1):
            print(
                f"[{pool} {number}/{len(candidates)}] {candidate['profile_id']}",
                flush=True,
            )
            variants: list[tuple[str, str, Path, dict[str, Any], str, list[str]]] = []
            download_errors: list[str] = []
            for variant_name, path_key in (
                ("original", "original_path"),
                ("enhanced", "enhanced_path"),
            ):
                source_path = candidate.get(path_key, "")
                if not source_path:
                    continue
                try:
                    local_audio = download_variant(source_path, args.download_dir)
                    metrics = inspect_reference(local_audio, local_audio.parent)
                    audio_status, audio_reasons = audio_gate(metrics)
                    variants.append((
                        variant_name, source_path, local_audio, metrics,
                        audio_status, audio_reasons,
                    ))
                except Exception as exc:
                    download_errors.append(f"{variant_name}:{type(exc).__name__}:{exc}")

            if not variants:
                pool_summary["download_or_probe_errors"] += 1
                pool_summary["fail"] += 1
                row = {
                    "profile_id": candidate["profile_id"],
                    "pool": pool,
                    "source_speaker_id": candidate["source_speaker_id"],
                    "source_file": candidate["original_path"],
                    "selected_variant": "",
                    "source_license": POOL_CONFIG[pool]["license"],
                    "detected_language": "",
                    "language_probability": "",
                    "transcript_word_count": "",
                    "duration_seconds": "",
                    "sample_rate_hz": "",
                    "channels": "",
                    "mean_volume_dbfs": "",
                    "peak_volume_dbfs": "",
                    "silence_percent": "",
                    "automatic_status": "fail",
                    "reason_codes": ";".join(download_errors or ["no_readable_variant"]),
                }
                rows.append(row)
                write_csv(args.output_dir / f"{pool}-audit-results.csv", rows)
                continue

            # Keep the original when it passes; use the enhanced alternative only
            # when it is the first variant to pass the technical screen.
            selected = next((item for item in variants if item[4] == "pass"), variants[0])
            selected_variant, selected_source_path, selected_path, metrics, audio_status, audio_reasons = selected

            if detector is None:
                detector = EnglishLanguageDetector(args.whisper_model)
            try:
                language = detector.detect(selected_path)
            except Exception as exc:
                language = None
                download_errors.append(f"language_id:{type(exc).__name__}:{exc}")

            status, reasons = classify_candidate(language, audio_status, audio_reasons, metrics)
            if download_errors:
                reasons = reasons + download_errors

            row = {
                "profile_id": candidate["profile_id"],
                "pool": pool,
                "source_speaker_id": candidate["source_speaker_id"],
                "source_file": selected_source_path,
                "selected_variant": selected_variant,
                "source_license": POOL_CONFIG[pool]["license"],
                "detected_language": language.get("language", "") if language else "",
                "language_probability": language.get("language_probability", "") if language else "",
                "transcript_word_count": language.get("transcript_word_count", "") if language else "",
                "duration_seconds": metrics.get("duration_seconds", ""),
                "sample_rate_hz": metrics.get("sample_rate_hz", ""),
                "channels": metrics.get("channels", ""),
                "mean_volume_dbfs": metrics.get("mean_volume_dbfs", ""),
                "peak_volume_dbfs": metrics.get("peak_volume_dbfs", ""),
                "silence_percent": metrics.get("silence_percent", ""),
                "automatic_status": status,
                "reason_codes": ";".join(reasons),
            }
            rows.append(row)

            if status == "pass" and language is not None:
                profile = build_profile(
                    pool, candidate, selected_path, selected_source_path,
                    metrics, language, reasons,
                )
                add_automatic_pass(registry, profile)
                save_registry(registry, args.registry)
                pool_summary["automatic_pass"] += 1
                print(
                    f"  PASS -> added to voice registry ({len(registry['profiles'])} total)",
                    flush=True,
                )
            elif status == "review":
                pool_summary["review"] += 1
                print(f"  REVIEW: {', '.join(reasons)}", flush=True)
            else:
                pool_summary["fail"] += 1
                print(f"  FAIL: {', '.join(reasons)}", flush=True)

            write_csv(args.output_dir / f"{pool}-audit-results.csv", rows)

        summaries[pool] = pool_summary
        save_registry(registry, args.registry)
        summary_path = args.output_dir / f"{pool}-summary.json"
        summary_path.write_text(json.dumps(pool_summary, indent=2) + "\n", encoding="utf-8")
        print(f"{pool} complete: {pool_summary}", flush=True)

    # Keep a combined summary for --pool all and a stable copy of the registry.
    combined = {
        "source_repository": REPO_ID,
        "source_revision": REPO_REVISION,
        "audit_model": f"faster-whisper/{args.whisper_model}",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "pools": summaries,
        "registry_profile_count": len(registry["profiles"]),
        "engine_candidate_counts": {
            engine: len(registry["engines"][engine]["auto_candidate_profile_ids"])
            for engine in ENGINES
        },
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(combined, indent=2) + "\n", encoding="utf-8"
    )
    # Also store the final registry beside audit results for easy artifact upload.
    (args.output_dir / "voice_registry.json").write_text(
        json.dumps(registry, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(combined, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
