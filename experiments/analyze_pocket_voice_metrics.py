#!/usr/bin/env python3
"""Analyse the existing Pocket cadence benchmark WAVs.

Reads the files produced by experiments/pocket_cadence_benchmark.py and writes:
  voice_speed_grades.csv
  voice_quality_rows.csv
  voice_quality_summary.csv
  voice_quality_gender_summary.csv
  analysis_run.json

The script is read-only with respect to the benchmark WAVs, manifest and source
CSV files. It never re-renders audio.

Optional model integrations:
  * UTMOSv2: install the official sarulab-speech/UTMOSv2 package.
  * NISQA-TTS: point --nisqa-repo at a local clone of gabrielmittag/NISQA and
    --nisqa-weights at its nisqa_tts.tar checkpoint.
  * ASR/WER: install faster-whisper and pass --asr-model (e.g. base.en).

Examples:
  python analyze_pocket_voice_metrics.py \
      --benchmark-dir Working_files/pocket_cadence_benchmark \
      --voice-registry voice_library/voice_registry.json \
      --output-dir Working_files/pocket_cadence_analysis

  # Add NISQA-TTS and optional ASR after setting up their environments:
  python analyze_pocket_voice_metrics.py --benchmark-dir Working_files/pocket_cadence_benchmark --voice-registry voice_library/voice_registry.json --output-dir Working_files/pocket_cadence_analysis --nisqa-repo /path/to/NISQA --nisqa-weights /path/to/NISQA/weights/nisqa_tts.tar --asr-model base.en

  # Add missing metrics to the existing result set without rescoring UTMOSv2:
  python analyze_pocket_voice_metrics.py --augment-existing --nisqa-repo /path/to/NISQA --nisqa-weights /path/to/nisqa_tts.tar --nisqa-python "$METRICS_PY" --asr-model small.en

  # First validate NISQA/ASR on up to 16 missing clips; rerun without the limit to finish:
  python analyze_pocket_voice_metrics.py --augment-existing --augment-limit 16 --nisqa-repo /path/to/NISQA --nisqa-weights /path/to/nisqa_tts.tar --nisqa-python "$METRICS_PY" --asr-model small.en

Notes:
  * Speed grades are relative quintiles across voices. Each of the eight fixed
    texts contributes equally: a voice's two-repeat mean WPM is percentile-ranked
    against other voices for that text, then the eight percentiles are averaged.
  * The 155-WPM audiobook reference is context only, not a hard target. These
    are short benchmark clips and their WAV durations include clip pauses/padding.
  * HNR, CPPS, spectral tilt and F0 are acoustic descriptors, not direct measures
    of listener preference. They are exported individually; no arbitrary
    composite of these acoustic metrics is imposed.
  * Naturalness averages the complete UTMOSv2 and NISQA-TTS percentile ranks;
    NISQA is excluded until its scores cover the full voice cohort. Raw predictor
    scores are always retained so the ranking remains auditable.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

AUDIOBOOK_REFERENCE_WPM = 155.0
SAMPLE_IDS = [f"B{i:02d}" for i in range(1, 9)]
METRIC_FIELDS = [
    "utmosv2_mos",
    "nisqa_tts_naturalness",
    "asr_wer",
    "hnr_mean_db",
    "cpps_mean_db",
    "spectral_tilt_db_per_octave",
    "f0_median_hz",
    "f0_p10_hz",
    "f0_p90_hz",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def csv_read(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def csv_write(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def percentile(values: list[float], p: float) -> float | None:
    vals = sorted(float(v) for v in values if _is_finite(v))
    if not vals:
        return None
    if len(vals) == 1:
        return vals[0]
    index = (len(vals) - 1) * p
    lo = int(math.floor(index))
    hi = int(math.ceil(index))
    return vals[lo] + (vals[hi] - vals[lo]) * (index - lo)


def _is_finite(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def summarize_hnr_frames(values: Any) -> dict[str, Any]:
    """Summarize Praat HNR while excluding its -200 dB unvoiced sentinel."""
    import numpy as np

    raw = np.asarray(values, dtype=float).reshape(-1)
    finite = raw[np.isfinite(raw)]
    valid = finite[finite > -199.9]
    return {
        "hnr_mean_db": float(np.mean(valid)) if valid.size else "",
        "hnr_valid_frames": int(valid.size),
        "hnr_unvoiced_frames": int(finite.size - valid.size),
    }


def average_rank_percentiles(values_by_key: dict[str, float], *, higher_is_better: bool) -> dict[str, float]:
    """Percentile ranks in [0,1], with ties receiving their average rank."""
    usable = [(key, float(value)) for key, value in values_by_key.items() if _is_finite(value)]
    if not usable:
        return {}
    usable.sort(key=lambda item: item[1], reverse=higher_is_better)
    if len(usable) == 1:
        return {usable[0][0]: 0.5}
    output: dict[str, float] = {}
    index = 0
    while index < len(usable):
        end = index + 1
        while end < len(usable) and usable[end][1] == usable[index][1]:
            end += 1
        average_position = (index + end - 1) / 2.0
        # First-ranked voice = 1.0; last-ranked voice = 0.0.
        tied_percentile = 1.0 - average_position / (len(usable) - 1)
        for tied_index in range(index, end):
            output[usable[tied_index][0]] = tied_percentile
        index = end
    return output


def grade_from_percentile(score: float | None) -> str:
    if score is None or not _is_finite(score):
        return ""
    # Five equal-sized relative bands. Top fifth is A, bottom fifth is E.
    if score >= 0.8:
        return "A"
    if score >= 0.6:
        return "B"
    if score >= 0.4:
        return "C"
    if score >= 0.2:
        return "D"
    return "E"


def load_voice_metadata(registry_path: Path | None) -> dict[str, dict[str, Any]]:
    if not registry_path or not registry_path.is_file():
        return {}
    try:
        registry = json.loads(registry_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"WARNING: cannot read voice registry ({exc}); gender/user ratings unavailable.")
        return {}
    profiles = registry.get("profiles", {})
    result: dict[str, dict[str, Any]] = {}
    for voice_id, profile in profiles.items():
        assessment = profile.get("user_assessments", {}).get("pocket", {})
        gender = str(assessment.get("perceived_gender", "")).strip().lower()
        if gender not in {"male", "female"}:
            # Legacy profile IDs explicitly encode the perceived voice gender.
            if voice_id.endswith(".M"):
                gender = "male"
            elif voice_id.endswith(".F"):
                gender = "female"
            else:
                gender = "unknown"
        rating = assessment.get("rating", "")
        result[voice_id] = {
            "perceived_gender": gender,
            "user_rating": rating if _is_finite(rating) else "",
            "display_name": profile.get("display_name", voice_id),
        }
    return result


def load_book_voice_ids(book_csv: Path | None) -> set[str]:
    if not book_csv or not book_csv.is_file():
        return set()
    try:
        rows = csv_read(book_csv)
    except Exception as exc:
        print(f"WARNING: cannot read book.csv ({exc}); current-book flags unavailable.")
        return set()
    voices = set()
    for row in rows:
        engine = str(row.get("voice_assignment_engine", "pocket")).strip().lower()
        actor = str(row.get("voice_actor", "")).strip()
        if actor and engine == "pocket":
            voices.add(actor)
    return voices


def build_speed_grades(source_rows: list[dict[str, str]], book_voice_ids: set[str] | None = None) -> list[dict[str, Any]]:
    """Create text-balanced per-voice speed scores and relative A-E grades."""
    book_voice_ids = book_voice_ids or set()
    by_voice_text: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    meta: dict[str, dict[str, Any]] = {}
    for row in source_rows:
        voice = row.get("voice_actor", "").strip()
        sample = row.get("sample_id", "").strip()
        try:
            rate = float(row.get("gross_wpm", ""))
        except (TypeError, ValueError):
            try:
                rate = float(row["word_count"]) * 60.0 / float(row["duration_seconds"])
            except (KeyError, TypeError, ValueError, ZeroDivisionError):
                continue
        if voice and sample and _is_finite(rate):
            by_voice_text[voice][sample].append(rate)
            meta.setdefault(voice, {
                "selection_reason": row.get("selection_reason", ""),
                "benchmark_rows": 0,
            })["benchmark_rows"] += 1

    voices = sorted(by_voice_text)
    text_mean: dict[str, dict[str, float]] = {}
    text_rank: dict[str, dict[str, float]] = defaultdict(dict)
    for voice in voices:
        text_mean[voice] = {}
        for sample in SAMPLE_IDS:
            values = by_voice_text[voice].get(sample, [])
            if values:
                text_mean[voice][sample] = statistics.mean(values)

    for sample in SAMPLE_IDS:
        ranks = average_rank_percentiles(
            {voice: text_mean[voice][sample] for voice in voices if sample in text_mean[voice]},
            higher_is_better=True,
        )
        for voice, rank in ranks.items():
            text_rank[voice][sample] = rank

    rows: list[dict[str, Any]] = []
    for voice in voices:
        ranks = list(text_rank[voice].values())
        rates = list(text_mean[voice].values())
        balanced_score = statistics.mean(ranks) if ranks else None
        balanced_wpm = statistics.mean(rates) if rates else None
        row: dict[str, Any] = {
            "voice_actor": voice,
            "book_voice_status": ("current_book" if voice in book_voice_ids else "benchmark_only") if book_voice_ids else "unknown",
            "selection_reason": meta[voice]["selection_reason"],
            "benchmark_rows": meta[voice]["benchmark_rows"],
            "texts_covered": len(rates),
            "text_balanced_gross_wpm": round(balanced_wpm, 2) if balanced_wpm is not None else "",
            "speed_component_score": round(balanced_score, 6) if balanced_score is not None else "",
            "speed_percentile": "",
            "speed_grade": "",
            "reference_155_wpm_ratio": round(balanced_wpm / AUDIOBOOK_REFERENCE_WPM, 3)
                if balanced_wpm is not None else "",
            "reference_155_wpm_note": "Context only; short controlled clips are not finished-book WPM",
        }
        for sample in SAMPLE_IDS:
            row[f"{sample}_gross_wpm"] = round(text_mean[voice][sample], 2) if sample in text_mean[voice] else ""
            row[f"{sample}_speed_percentile"] = round(text_rank[voice][sample], 4) if sample in text_rank[voice] else ""
        rows.append(row)

    final_speed_ranks = average_rank_percentiles(
        {
            row["voice_actor"]: float(row["speed_component_score"])
            for row in rows if _is_finite(row.get("speed_component_score"))
        },
        higher_is_better=True,
    )
    for row in rows:
        rank = final_speed_ranks.get(row["voice_actor"])
        row["speed_percentile"] = round(rank, 4) if rank is not None else ""
        row["speed_grade"] = grade_from_percentile(rank)

    rows.sort(key=lambda item: (item["speed_percentile"] if item["speed_percentile"] != "" else -1), reverse=True)
    for index, row in enumerate(rows, start=1):
        row["speed_rank"] = index
    return rows


def load_audio(path: Path) -> tuple[Any, int]:
    import soundfile as sf
    import numpy as np

    audio, sample_rate = sf.read(str(path), dtype="float32", always_2d=True)
    if audio.size == 0 or sample_rate <= 0:
        raise ValueError("empty or invalid WAV")
    mono = np.mean(audio, axis=1, dtype=np.float32)
    if not np.all(np.isfinite(mono)):
        raise ValueError("audio contains NaN/Inf samples")
    return mono, int(sample_rate)


def resample_audio(audio: Any, source_rate: int, target_rate: int) -> Any:
    if source_rate == target_rate:
        return audio
    from scipy.signal import resample_poly
    divisor = math.gcd(source_rate, target_rate)
    return resample_poly(audio, target_rate // divisor, source_rate // divisor).astype("float32", copy=False)


def acoustic_metrics(path: Path) -> dict[str, Any]:
    """Extract Praat HNR/CPPS/F0 and an explicit long-term spectral-tilt slope."""
    import numpy as np
    import parselmouth
    from parselmouth.praat import call
    from scipy.signal import welch
    from scipy.stats import linregress

    audio, sample_rate = load_audio(path)
    sound = parselmouth.Sound(audio, sampling_frequency=sample_rate)

    result: dict[str, Any] = {}
    # Use broad adult pitch bounds, identical for every voice so the measures
    # remain comparable. This is a characterization pass, not speaker-gender ID.
    try:
        pitch = sound.to_pitch_ac(time_step=0.01, pitch_floor=50.0, pitch_ceiling=600.0)
        f0 = np.asarray(pitch.selected_array["frequency"], dtype=float)
        f0 = f0[np.isfinite(f0) & (f0 > 0)]
        result["f0_median_hz"] = float(np.median(f0)) if f0.size else ""
        result["f0_p10_hz"] = float(np.percentile(f0, 10)) if f0.size else ""
        result["f0_p90_hz"] = float(np.percentile(f0, 90)) if f0.size else ""
        result["f0_voiced_frames"] = int(f0.size)
    except Exception as exc:
        result.update({"f0_median_hz": "", "f0_p10_hz": "", "f0_p90_hz": "", "f0_error": f"{type(exc).__name__}: {exc}"})

    try:
        harmonicity = sound.to_harmonicity_cc(
            time_step=0.01,
            minimum_pitch=60.0,
            silence_threshold=0.1,
            periods_per_window=1.0,
        )
        result.update(summarize_hnr_frames(harmonicity.values))
    except Exception as exc:
        result.update({"hnr_mean_db": "", "hnr_error": f"{type(exc).__name__}: {exc}"})

    try:
        power_cepstrogram = call(sound, "To PowerCepstrogram", 60.0, 0.002, 5000.0, 50.0)
        # Praat CPPS: robust straight trend, fixed settings across the entire cast.
        cpps = call(
            power_cepstrogram,
            "Get CPPS",
            False,       # do not subtract trend before smoothing
            0.01,        # time averaging window (s)
            0.001,       # quefrency averaging window (s)
            60.0, 330.0, # peak-search pitch range (Hz)
            0.05,        # tolerance
            "Parabolic",
            0.001, 0.0,  # trendline quefrency range (s)
            "Straight",
            "Robust",
        )
        result["cpps_mean_db"] = float(cpps) if _is_finite(cpps) else ""
    except Exception as exc:
        result.update({"cpps_mean_db": "", "cpps_error": f"{type(exc).__name__}: {exc}"})

    try:
        # Long-term average spectral slope in dB/octave over 100-5000 Hz.
        # This is a transparent timbre descriptor, not AVQI's regression term.
        nperseg = min(4096, max(512, len(audio)))
        frequencies, power = welch(audio, fs=sample_rate, nperseg=nperseg)
        valid = (frequencies >= 100.0) & (frequencies <= min(5000.0, sample_rate / 2.0)) & (power > 0)
        if int(np.count_nonzero(valid)) >= 10:
            x = np.log2(frequencies[valid])
            y = 10.0 * np.log10(power[valid])
            fit = linregress(x, y)
            result["spectral_tilt_db_per_octave"] = float(fit.slope)
            result["spectral_tilt_r_squared"] = float(fit.rvalue ** 2)
        else:
            result["spectral_tilt_db_per_octave"] = ""
            result["spectral_tilt_r_squared"] = ""
    except Exception as exc:
        result.update({"spectral_tilt_db_per_octave": "", "spectral_tilt_error": f"{type(exc).__name__}: {exc}"})
    return result


def acoustic_hnr_metrics(path: Path) -> dict[str, Any]:
    """Recompute only HNR, leaving existing CPPS/F0/spectral tilt untouched."""
    import parselmouth

    audio, sample_rate = load_audio(path)
    sound = parselmouth.Sound(audio, sampling_frequency=sample_rate)
    harmonicity = sound.to_harmonicity_cc(
        time_step=0.01,
        minimum_pitch=60.0,
        silence_threshold=0.1,
        periods_per_window=1.0,
    )
    return summarize_hnr_frames(harmonicity.values)


def load_utmosv2() -> tuple[Any | None, str]:
    """Load UTMOSv2 explicitly on CPU (the safe path on Apple Silicon)."""
    try:
        import utmosv2
    except ImportError:
        return None, "not_installed"
    try:
        # create_model supports device="cpu". The prediction API separately
        # defaults to cuda:0, so score_utmosv2_batch also passes device="cpu".
        model = utmosv2.create_model(pretrained=True, device="cpu")
        return model, "loaded_cpu"
    except Exception as exc:
        return None, f"load_error:{type(exc).__name__}:{exc}"


def score_utmosv2_batch(
    model: Any,
    rows: list[dict[str, Any]],
    domain: str,
    batch_size: int,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Score all WAVs using the official directory API and a stable row join."""
    if not rows:
        return {}, {"status": "no_inputs", "domain": domain}
    results: dict[str, float] = {}
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="pocket_utmosv2_") as temp_name:
        input_dir = Path(temp_name)
        name_to_key: dict[str, str] = {}
        for index, row in enumerate(rows):
            name = f"{index:05d}.wav"
            target = input_dir / name
            try:
                target.symlink_to(row["wav_path"].resolve())
            except (OSError, NotImplementedError):
                shutil.copy2(row["wav_path"], target)
            name_to_key[name] = row["row_key"]

        predictions = model.predict(
            input_dir=str(input_dir),
            predict_dataset=domain,
            device="cpu",
            batch_size=batch_size,
            num_workers=0,
            num_repetitions=1,
            remove_silent_section=True,
            verbose=False,
        )
        if not isinstance(predictions, list):
            raise TypeError(
                "UTMOSv2 directory inference should return a list of "
                "{file_path, predicted_mos} records; got "
                f"{type(predictions).__name__}"
            )
        for item in predictions:
            if not isinstance(item, dict):
                continue
            row_key = name_to_key.get(Path(str(item.get("file_path", ""))).name)
            score = item.get("predicted_mos")
            if row_key and _is_finite(score):
                results[row_key] = float(score)

    elapsed = time.perf_counter() - started
    audio_seconds = sum(float(row.get("duration_seconds") or 0) for row in rows)
    info = {
        "status": "complete" if len(results) == len(rows) else "partial",
        "domain": domain,
        "device": "cpu",
        "batch_size": batch_size,
        "num_repetitions": 1,
        "clips_submitted": len(rows),
        "clips_scored": len(results),
        "clips_per_minute": round(len(results) / elapsed * 60, 2) if elapsed else None,
        "elapsed_seconds": round(elapsed, 2),
        "audio_real_time_factor": round(audio_seconds / elapsed, 3) if elapsed else None,
    }
    if len(results) != len(rows):
        info["unmatched_predictions"] = len(rows) - len(results)
    return results, info


def run_nisqa(
    rows: list[dict[str, Any]],
    output_dir: Path,
    repo_dir: Path,
    weights_path: Path,
    python_executable: str,
    batch_size: int,
    num_workers: int,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Run the official NISQA-TTS CLI once over an absolute-path CSV."""
    run_info: dict[str, Any] = {"status": "not_run"}
    if not repo_dir.is_dir():
        raise FileNotFoundError(f"NISQA repository directory not found: {repo_dir}")
    run_predict = repo_dir / "run_predict.py"
    if not run_predict.is_file():
        raise FileNotFoundError(f"NISQA run_predict.py not found under {repo_dir}")
    if not weights_path.is_file():
        raise FileNotFoundError(f"NISQA weights not found: {weights_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="pocket_nisqa_") as temp_name:
        temp_dir = Path(temp_name)
        input_csv = temp_dir / "nisqa_input.csv"
        with input_csv.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["filepath"])
            writer.writeheader()
            for row in rows:
                writer.writerow({"filepath": str(row["wav_path"].resolve())})
        nisqa_output = temp_dir / "nisqa_output"
        nisqa_output.mkdir()
        command = [
            python_executable,
            str(run_predict),
            "--mode", "predict_csv",
            "--pretrained_model", str(weights_path.resolve()),
            "--csv_file", str(input_csv.resolve()),
            "--csv_deg", "filepath",
            "--output_dir", str(nisqa_output.resolve()),
            "--num_workers", str(num_workers),
            "--bs", str(batch_size),
        ]
        start = time.perf_counter()
        # Upstream NISQA calls torch.load(checkpoint, map_location=...) without
        # specifying weights_only. PyTorch 2.6+ defaults that to True, but this
        # trusted official NISQA checkpoint includes legacy metadata. Scope the
        # documented compatibility override to this subprocess only.
        nisqa_env = os.environ.copy()
        nisqa_env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
        completed = subprocess.run(
            command,
            cwd=str(repo_dir),
            env=nisqa_env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
        )
        elapsed = time.perf_counter() - start
        (output_dir / "nisqa_console.log").write_text(completed.stdout, encoding="utf-8")
        if completed.returncode != 0:
            tail = "\n".join(completed.stdout.splitlines()[-40:])
            raise RuntimeError(f"NISQA failed (exit {completed.returncode}). Last output:\n{tail}")
        result_files = list(nisqa_output.rglob("NISQA_results.csv")) + list(nisqa_output.rglob("*.csv"))
        result_files = list(dict.fromkeys(p for p in result_files if p.name != input_csv.name))
        if not result_files:
            raise RuntimeError("NISQA finished but no NISQA_results.csv (or output CSV) was found")
        result_csv = max(result_files, key=lambda path: path.stat().st_mtime)
        scored_rows = csv_read(result_csv)
        if not scored_rows:
            raise RuntimeError(f"NISQA output CSV is empty: {result_csv}")

        # Identify the NISQA prediction column without assuming a fixed output
        # schema across NISQA releases.
        headers = list(scored_rows[0])
        score_column = next((name for name in headers if name.lower() in {
            "mos_pred", "naturalness_pred", "nisqa_tts_pred", "predicted_mos"
        }), None)
        if score_column is None:
            candidates = [name for name in headers if "pred" in name.lower() and any(x in name.lower() for x in ("mos", "natural", "tts"))]
            score_column = candidates[0] if candidates else None
        if score_column is None:
            raise RuntimeError(f"Cannot identify NISQA-TTS naturalness prediction column. Columns: {headers}")

        # Match by absolute WAV path when available. Fall back to output row order
        # only if NISQA's output preserved the exact submitted row count.
        path_col = next((name for name in headers if name.lower() in {"filepath", "deg", "filepath_deg", "file_path"}), None)
        results: dict[str, float] = {}
        if path_col:
            by_path = {str(Path(row[path_col]).resolve()): row for row in scored_rows if row.get(path_col)}
            for row in rows:
                item = by_path.get(str(row["wav_path"].resolve()))
                if item and _is_finite(item.get(score_column)):
                    results[row["row_key"]] = float(item[score_column])
        elif len(scored_rows) == len(rows):
            for source, scored in zip(rows, scored_rows):
                if _is_finite(scored.get(score_column)):
                    results[source["row_key"]] = float(scored[score_column])
        else:
            raise RuntimeError(
                f"NISQA output has no filepath column and {len(scored_rows)} rows for {len(rows)} inputs"
            )
        run_info = {
            "status": "complete" if len(results) == len(rows) else "partial",
            "engine": "NISQA-TTS",
            "score_column": score_column,
            "scores": len(results),
            "elapsed_seconds": round(elapsed, 2),
            "clips_per_minute": round(len(results) / elapsed * 60, 2) if elapsed else None,
            "real_time_factor": round(sum(float(r.get("duration_seconds", 0)) for r in rows) / elapsed, 3) if elapsed else None,
            "command": command,
        }
        return results, run_info


def word_tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:['’][a-z0-9]+)*", text.lower().replace("’", "'"))


# Only these explicit British/American variants are normalized, and only when
# the expected fixture uses the British spelling. All other recognized words
# remain untouched.
EXPECTED_SPELLING_VARIANTS = {
    "recognised": ("recognized",),
    "realised": ("realized",),
}


def normalize_asr_hypothesis(reference: str, hypothesis: str) -> str:
    """Correct only known spelling variants to the spelling used by the fixture."""
    expected = set(word_tokens(reference))
    replacements = {
        variant: expected_spelling
        for expected_spelling, variants in EXPECTED_SPELLING_VARIANTS.items()
        if expected_spelling in expected
        for variant in variants
    }
    if not replacements:
        return hypothesis
    pattern = re.compile(
        r"(?<![a-z0-9])(" + "|".join(re.escape(word) for word in replacements) + r")(?![a-z0-9])",
        re.IGNORECASE,
    )

    def replace_word(match: re.Match[str]) -> str:
        recognized = match.group(0)
        expected_spelling = replacements[recognized.casefold()]
        if recognized.isupper():
            return expected_spelling.upper()
        if recognized[:1].isupper():
            return expected_spelling.capitalize()
        return expected_spelling

    return pattern.sub(replace_word, hypothesis)


def word_error_rate(reference: str, hypothesis: str) -> float:
    hypothesis = normalize_asr_hypothesis(reference, hypothesis)
    ref = word_tokens(reference)
    hyp = word_tokens(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    previous = list(range(len(hyp) + 1))
    for i, token in enumerate(ref, start=1):
        current = [i]
        for j, predicted in enumerate(hyp, start=1):
            cost = 0 if token == predicted else 1
            current.append(min(
                current[j - 1] + 1,
                previous[j] + 1,
                previous[j - 1] + cost,
            ))
        previous = current
    return previous[-1] / len(ref)


def load_asr(model_name: str, device: str, compute_type: str, cpu_threads: int) -> Any:
    from faster_whisper import WhisperModel
    return WhisperModel(
        model_name,
        device=device,
        compute_type=compute_type,
        cpu_threads=cpu_threads,
    )


def score_asr(model: Any, wav_path: Path, reference_text: str) -> tuple[float, str, str]:
    import numpy as np

    audio, sample_rate = load_audio(wav_path)
    audio_16k = resample_audio(audio, sample_rate, 16000)
    segments, _info = model.transcribe(
        audio_16k,
        language="en",
        beam_size=5,
        condition_on_previous_text=False,
        vad_filter=False,
    )
    raw_hypothesis = " ".join(segment.text.strip() for segment in segments).strip()
    hypothesis = normalize_asr_hypothesis(reference_text, raw_hypothesis)
    return word_error_rate(reference_text, hypothesis), hypothesis, raw_hypothesis


def aggregate_quality(rows: list[dict[str, Any]], voice_metadata: dict[str, dict[str, Any]], book_voice_ids: set[str]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    by_voice: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_voice[row["voice_actor"]].append(row)

    summary: list[dict[str, Any]] = []
    for voice, items in by_voice.items():
        meta = voice_metadata.get(voice, {})
        voice_row: dict[str, Any] = {
            "voice_actor": voice,
            "book_voice_status": ("current_book" if voice in book_voice_ids else "benchmark_only") if book_voice_ids else "unknown",
            "selection_reason": items[0].get("selection_reason", ""),
            "perceived_gender": meta.get("perceived_gender", "unknown"),
            "user_rating": meta.get("user_rating", ""),
            "renders_attempted": len(items),
            "renders_with_wav": sum(1 for item in items if item.get("audio_status") == "ok"),
        }
        for metric in METRIC_FIELDS:
            values = [float(item[metric]) for item in items if _is_finite(item.get(metric))]
            voice_row[f"{metric}_median"] = round(statistics.median(values), 5) if values else ""
            voice_row[f"{metric}_p25"] = round(percentile(values, 0.25), 5) if values else ""
            voice_row[f"{metric}_p75"] = round(percentile(values, 0.75), 5) if values else ""
            voice_row[f"{metric}_valid_renders"] = len(values)
        summary.append(voice_row)

    # Separate each quality predictor into relative percentiles before combining.
    # This avoids averaging raw scores from different scales.
    utmos_ranks = average_rank_percentiles(
        {r["voice_actor"]: float(r["utmosv2_mos_median"]) for r in summary if _is_finite(r.get("utmosv2_mos_median"))},
        higher_is_better=True,
    )
    nisqa_ranks = average_rank_percentiles(
        {r["voice_actor"]: float(r["nisqa_tts_naturalness_median"]) for r in summary if _is_finite(r.get("nisqa_tts_naturalness_median"))},
        higher_is_better=True,
    )
    nisqa_is_complete = bool(summary) and all(
        int(row.get("nisqa_tts_naturalness_valid_renders") or 0) == int(row.get("renders_with_wav") or 0)
        and int(row.get("renders_with_wav") or 0) > 0
        for row in summary
    )
    composite_scores: dict[str, float] = {}
    for row in summary:
        voice = row["voice_actor"]
        components = [utmos_ranks[voice]] if voice in utmos_ranks else []
        if nisqa_is_complete and voice in nisqa_ranks:
            components.append(nisqa_ranks[voice])
        score = statistics.mean(components) if components else float("nan")
        composite_scores[voice] = score
        row["naturalness_component_score"] = round(score, 6) if math.isfinite(score) else ""
        row["utmosv2_percentile"] = round(utmos_ranks[voice], 4) if voice in utmos_ranks else ""
        row["nisqa_tts_percentile"] = round(nisqa_ranks[voice], 4) if nisqa_is_complete and voice in nisqa_ranks else ""
        row["naturalness_formula"] = (
            "mean of complete UTMOSv2 and NISQA-TTS per-voice percentile ranks"
            if nisqa_is_complete else
            "UTMOSv2 percentile rank (NISQA-TTS incomplete/unavailable; excluded from composite)"
        )
    final_quality_ranks = average_rank_percentiles(
        {voice: score for voice, score in composite_scores.items() if math.isfinite(score)},
        higher_is_better=True,
    )
    for row in summary:
        rank = final_quality_ranks.get(row["voice_actor"])
        row["naturalness_score_percentile"] = round(rank, 4) if rank is not None else ""
        row["naturalness_grade"] = grade_from_percentile(rank)
    summary.sort(key=lambda r: (r["naturalness_score_percentile"] if r["naturalness_score_percentile"] != "" else -1), reverse=True)

    # Descriptive male/female splits; no gender is inferred from F0. Only use the
    # registry's perceived-gender assessment or explicit legacy .M/.F suffix.
    by_gender: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in summary:
        gender = row.get("perceived_gender", "unknown") or "unknown"
        by_gender[gender].append(row)
    gender_rows: list[dict[str, Any]] = []
    for gender, items in sorted(by_gender.items()):
        result: dict[str, Any] = {"perceived_gender": gender, "voices": len(items)}
        for metric in METRIC_FIELDS:
            medians = [float(item[f"{metric}_median"]) for item in items if _is_finite(item.get(f"{metric}_median"))]
            result[f"{metric}_group_median"] = round(statistics.median(medians), 5) if medians else ""
            result[f"{metric}_group_p25"] = round(percentile(medians, 0.25), 5) if medians else ""
            result[f"{metric}_group_p75"] = round(percentile(medians, 0.75), 5) if medians else ""
        ratings = [float(item["user_rating"]) for item in items if _is_finite(item.get("user_rating"))]
        result["user_rating_median"] = round(statistics.median(ratings), 3) if ratings else ""
        scores = [float(item["naturalness_score_percentile"]) for item in items if _is_finite(item.get("naturalness_score_percentile"))]
        result["naturalness_percentile_median"] = round(statistics.median(scores), 4) if scores else ""
        gender_rows.append(result)
    return summary, gender_rows




def write_analysis_outputs(
    output_dir: Path,
    quality_rows: list[dict[str, Any]],
    speed_rows: list[dict[str, Any]],
    voice_metadata: dict[str, dict[str, Any]],
    book_voice_ids: set[str],
) -> None:
    quality_fields = list(dict.fromkeys(key for result in quality_rows for key in result))
    csv_write(output_dir / "voice_quality_rows.csv", quality_rows, quality_fields)
    quality_summary, gender_summary = aggregate_quality(quality_rows, voice_metadata, book_voice_ids)
    summary_fields = [
        "voice_actor", "book_voice_status", "selection_reason", "perceived_gender", "user_rating", "renders_attempted",
        "renders_with_wav", "naturalness_component_score", "naturalness_score_percentile", "naturalness_grade",
        "utmosv2_percentile", "nisqa_tts_percentile", "naturalness_formula", "utmosv2_domain",
    ]
    for metric in METRIC_FIELDS:
        summary_fields.extend([f"{metric}_median", f"{metric}_p25", f"{metric}_p75", f"{metric}_valid_renders"])
    csv_write(output_dir / "voice_quality_summary.csv", quality_summary, summary_fields)

    gender_fields = ["perceived_gender", "voices"]
    for metric in METRIC_FIELDS:
        gender_fields.extend([f"{metric}_group_median", f"{metric}_group_p25", f"{metric}_group_p75"])
    gender_fields.extend(["user_rating_median", "naturalness_percentile_median"])
    csv_write(output_dir / "voice_quality_gender_summary.csv", gender_summary, gender_fields)

    speed_fields = [
        "speed_rank", "voice_actor", "book_voice_status", "selection_reason", "benchmark_rows", "texts_covered",
        "text_balanced_gross_wpm", "speed_component_score", "speed_percentile", "speed_grade",
        "reference_155_wpm_ratio", "reference_155_wpm_note",
    ]
    for sample in SAMPLE_IDS:
        speed_fields.extend([f"{sample}_gross_wpm", f"{sample}_speed_percentile"])
    csv_write(output_dir / "voice_speed_grades.csv", speed_rows, speed_fields)


def augment_existing_analysis(
    args: argparse.Namespace,
    work: list[dict[str, Any]],
    speed_rows: list[dict[str, Any]],
    output_dir: Path,
    voice_metadata: dict[str, dict[str, Any]],
    book_voice_ids: set[str],
) -> int:
    """Append missing NISQA/ASR and corrected HNR to an existing result set."""
    if args.max_renders:
        raise ValueError("--augment-existing requires all benchmark WAVs; do not use --max-renders.")
    if args.augment_limit < 0:
        raise ValueError("--augment-limit cannot be negative.")
    if args.no_acoustic:
        raise ValueError("--augment-existing recomputes HNR; do not use --no-acoustic.")
    detail_path = output_dir / "voice_quality_rows.csv"
    metadata_path = output_dir / "analysis_run.json"
    if not detail_path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError("--augment-existing requires existing voice_quality_rows.csv and analysis_run.json.")

    # Keep a one-time, byte-for-byte baseline before the first in-place update.
    # Subsequent resumptions never replace that original backup.
    rows_backup = output_dir / "voice_quality_rows.csv.pre_augmentation.bak"
    metadata_backup = output_dir / "analysis_run.json.pre_augmentation.bak"
    if not rows_backup.exists():
        shutil.copy2(detail_path, rows_backup)
    if not metadata_backup.exists():
        shutil.copy2(metadata_path, metadata_backup)

    started_augmentation = time.perf_counter()
    old_rows = csv_read(detail_path)
    old_by_key: dict[str, dict[str, Any]] = {}
    for row in old_rows:
        key = row.get("row_key", "")
        if not key or key in old_by_key:
            raise ValueError(f"Existing analysis has an empty or duplicate row_key: {key!r}")
        old_by_key[key] = row

    expected_by_key = {item["row_key"]: item for item in work}
    if len(expected_by_key) != len(work) or set(old_by_key) != set(expected_by_key):
        missing = sorted(set(expected_by_key) - set(old_by_key))
        extra = sorted(set(old_by_key) - set(expected_by_key))
        raise ValueError(f"Existing result set does not match benchmark: missing={missing[:5]}, extra={extra[:5]}.")

    for key, item in expected_by_key.items():
        expected_hash = str(item.get("expected_sha256") or "").lower()
        stored_hash = str(old_by_key[key].get("wav_sha256") or "").lower()
        if not expected_hash or stored_hash != expected_hash:
            raise ValueError(f"Stored WAV hash does not match benchmark source for {key}.")
        actual_hash = sha256_file(item["wav_path"]).lower()
        if actual_hash != expected_hash:
            raise ValueError(f"Current WAV hash does not match benchmark source for {key}.")

    quality_rows = [old_by_key[item["row_key"]] for item in work]
    by_key = {row["row_key"]: row for row in quality_rows}

    # Correct HNR once. On later augmentation runs, --skip-hnr reuses those
    # saved values so only missing NISQA/ASR scores are computed.
    hnr_ok = hnr_errors = 0
    hnr_seconds = 0.0
    if args.skip_hnr:
        print(f"Skipping HNR recomputation; reusing the existing corrected values for {len(work)} rows.")
    else:
        hnr_started = time.perf_counter()
        for i, item in enumerate(work, start=1):
            row = by_key[item["row_key"]]
            try:
                row.update(acoustic_hnr_metrics(item["wav_path"]))
                row.pop("hnr_error", None)
                hnr_ok += 1
            except Exception as exc:
                row.update({"hnr_mean_db": "", "hnr_valid_frames": 0, "hnr_unvoiced_frames": 0})
                row["hnr_error"] = f"{type(exc).__name__}: {exc}"
                hnr_errors += 1
            if i == 1 or i % 100 == 0 or i == len(work):
                print(f"[HNR {i}/{len(work)}] {item['voice_actor']} {item['sample_id']} repeat {item['repeat']}")
        hnr_seconds = time.perf_counter() - hnr_started
        fields = list(dict.fromkeys(key for result in quality_rows for key in result))
        csv_write(detail_path, quality_rows, fields)

    if bool(args.nisqa_repo) != bool(args.nisqa_weights):
        raise ValueError("NISQA requires both --nisqa-repo and --nisqa-weights.")
    nisqa_started = time.perf_counter()
    nisqa_pending = [
        item for item in work
        if not _is_finite(by_key[item["row_key"]].get("nisqa_tts_naturalness"))
    ]
    if args.augment_limit:
        nisqa_pending = nisqa_pending[:args.augment_limit]
    nisqa_info: dict[str, Any] = {"status": "not_requested"}
    if args.nisqa_repo and args.nisqa_weights:
        if nisqa_pending:
            try:
                print(f"Running NISQA-TTS on {len(nisqa_pending)} WAVs...")
                scores, nisqa_info = run_nisqa(
                    nisqa_pending, output_dir, args.nisqa_repo.resolve(), args.nisqa_weights.resolve(),
                    args.nisqa_python, args.nisqa_batch_size, args.nisqa_workers
                )
                for key, score in scores.items():
                    if key in by_key:
                        by_key[key]["nisqa_tts_naturalness"] = score
                        by_key[key].pop("nisqa_error", None)
                nisqa_info["scores_this_run"] = len(scores)
            except Exception as exc:
                nisqa_info = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
                print(f"WARNING: NISQA-TTS failed: {nisqa_info['error']}")
        else:
            nisqa_info = {"status": "already_complete", "scores_this_run": 0, "reused": True}
        nisqa_total_scored = sum(
            1 for row in quality_rows if _is_finite(row.get("nisqa_tts_naturalness"))
        )
        nisqa_info["scores"] = nisqa_total_scored
        if nisqa_total_scored == len(work):
            nisqa_info["status"] = "complete"
        elif nisqa_total_scored > 0:
            nisqa_info["status"] = "partial"
        else:
            nisqa_info["status"] = "failed"
            nisqa_info.setdefault("error", "NISQA-TTS produced no scores.")
    else:
        nisqa_info = {"status": "not_requested"}
    nisqa_seconds = time.perf_counter() - nisqa_started
    fields = list(dict.fromkeys(key for result in quality_rows for key in result))
    csv_write(detail_path, quality_rows, fields)

    asr_info: dict[str, Any] = {"status": "not_requested"}
    asr_load_seconds = asr_seconds = 0.0
    asr_pending = [
        item for item in work
        if not _is_finite(by_key[item["row_key"]].get("asr_wer"))
    ]
    if args.augment_limit:
        asr_pending = asr_pending[:args.augment_limit]
    if args.asr_model:
        if asr_pending:
            try:
                t0 = time.perf_counter()
                model = load_asr(args.asr_model, args.asr_device, args.asr_compute_type, args.asr_cpu_threads)
                asr_load_seconds = time.perf_counter() - t0
                t0 = time.perf_counter()
                scored = failed = 0
                for i, item in enumerate(asr_pending, start=1):
                    row = by_key[item["row_key"]]
                    try:
                        wer, hypothesis, raw_hypothesis = score_asr(model, item["wav_path"], item["expected_text"])
                        row["asr_wer"] = wer
                        row["asr_hypothesis"] = hypothesis
                        row["asr_hypothesis_raw"] = raw_hypothesis
                        row.pop("asr_error", None)
                        scored += 1
                    except Exception as exc:
                        row["asr_error"] = f"{type(exc).__name__}: {exc}"
                        failed += 1
                    if i == 1 or i % 25 == 0 or i == len(asr_pending):
                        print(f"[ASR {i}/{len(asr_pending)}] {item['voice_actor']} {item['sample_id']} repeat {item['repeat']}")
                        fields = list(dict.fromkeys(key for result in quality_rows for key in result))
                        csv_write(detail_path, quality_rows, fields)
                asr_seconds = time.perf_counter() - t0
                asr_total_scored = sum(1 for row in quality_rows if _is_finite(row.get("asr_wer")))
                asr_info = {
                    "status": "complete" if asr_total_scored == len(work) else "partial",
                    "model": args.asr_model, "device": args.asr_device,
                    "compute_type": args.asr_compute_type, "scores": asr_total_scored,
                    "scores_this_run": scored, "failed_this_run": failed,
                    "elapsed_seconds": round(asr_seconds, 2),
                }
            except Exception as exc:
                asr_info = {"status": "failed", "model": args.asr_model, "error": f"{type(exc).__name__}: {exc}"}
                print(f"WARNING: ASR failed: {asr_info['error']}")
        else:
            asr_info = {"status": "complete", "scores": len(work), "scores_this_run": 0, "reused": True}

    # Recalculate every stored WER from the saved raw recognizer transcript.
    # This is cheap and makes spelling-policy changes resumable without rerunning ASR.
    wer_rows_recalculated = 0
    wer_hypotheses_changed = 0
    recognized_tokens_normalized = 0
    realized_tokens_normalized = 0
    for item in work:
        row = by_key[item["row_key"]]
        raw_hypothesis = str(
            row.get("asr_hypothesis_raw") or row.get("asr_hypothesis") or ""
        )
        if not raw_hypothesis:
            continue
        normalized_hypothesis = normalize_asr_hypothesis(
            item["expected_text"], raw_hypothesis
        )
        if normalized_hypothesis != raw_hypothesis:
            wer_hypotheses_changed += 1
        recognized_tokens_normalized += len(re.findall(
            r"(?<![a-z0-9])recognized(?![a-z0-9])", raw_hypothesis, flags=re.IGNORECASE
        )) if "recognised" in word_tokens(item["expected_text"]) else 0
        realized_tokens_normalized += len(re.findall(
            r"(?<![a-z0-9])realized(?![a-z0-9])", raw_hypothesis, flags=re.IGNORECASE
        )) if "realised" in word_tokens(item["expected_text"]) else 0
        row["asr_hypothesis_raw"] = raw_hypothesis
        row["asr_hypothesis"] = normalized_hypothesis
        row["asr_wer"] = word_error_rate(item["expected_text"], normalized_hypothesis)
        wer_rows_recalculated += 1

    write_analysis_outputs(output_dir, quality_rows, speed_rows, voice_metadata, book_voice_ids)

    run_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    prior_total = float(run_metadata.get("total_analysis_seconds") or 0.0)
    already_applied_correction = run_metadata.get("total_analysis_seconds_initial_timer_correction") is not None
    utmos_correction = (
        float(run_metadata.get("total_analysis_seconds_initial_timer_correction") or 0.0)
        if already_applied_correction else
        float(run_metadata.get("utmosv2_load_seconds") or 0.0) + float(run_metadata.get("utmosv2_inference_seconds") or 0.0)
    )
    corrected_initial = prior_total if already_applied_correction else prior_total + utmos_correction
    augmentation_seconds = time.perf_counter() - started_augmentation
    total_seconds = corrected_initial + augmentation_seconds
    audio_seconds = sum(float(row.get("duration_seconds") or 0) for row in quality_rows)
    nisqa_scored = sum(1 for row in quality_rows if _is_finite(row.get("nisqa_tts_naturalness")))
    asr_scored = sum(1 for row in quality_rows if _is_finite(row.get("asr_wer")))
    previous_nisqa_seconds = float(run_metadata.get("nisqa_tts_total_seconds") or 0.0)
    if not previous_nisqa_seconds:
        previous_nisqa_seconds = float((run_metadata.get("nisqa_tts") or {}).get("elapsed_seconds") or 0.0)
    total_nisqa_seconds = previous_nisqa_seconds + nisqa_seconds
    total_asr_load_seconds = float(run_metadata.get("asr_load_seconds") or 0.0) + asr_load_seconds
    total_asr_seconds = float(run_metadata.get("asr_inference_seconds") or 0.0) + asr_seconds
    total_augmentation_seconds = float(run_metadata.get("augmentation_seconds_total") or 0.0) + augmentation_seconds
    run_metadata.update({
        "script_version": 3,
        "speed_formula": "eight-text mean percentile, then ranked across voices into cohort quintiles",
        "naturalness_formula": "complete UTMOSv2/NISQA-TTS percentile components averaged, then ranked across voices; incomplete NISQA excluded",
        "nisqa_tts": nisqa_info,
        "nisqa_tts_scored_clips": nisqa_scored,
        "nisqa_tts_total_seconds": round(total_nisqa_seconds, 3),
        "asr_model": args.asr_model or run_metadata.get("asr_model", "not_run"),
        "asr_load_seconds": round(total_asr_load_seconds, 3),
        "asr_inference_seconds": round(total_asr_seconds, 3),
        "asr_scored_clips": asr_scored,
        "asr_wer_spelling_normalization": {
            "status": "complete" if wer_rows_recalculated == asr_scored else "partial",
            "rows_recalculated": wer_rows_recalculated,
            "rows_with_changed_hypothesis": wer_hypotheses_changed,
            "recognized_to_recognised_token_count": recognized_tokens_normalized,
            "realized_to_realised_token_count": realized_tokens_normalized,
            "mappings": {"recognized": "recognised", "realized": "realised"},
            "policy": "Only these explicit spelling variants are corrected when the expected fixture uses the corresponding British spelling. All other recognized words remain unchanged.",
        },
        "asr_clips_per_minute": round(asr_scored / total_asr_seconds * 60, 2) if total_asr_seconds else None,
        "asr_real_time_factor": round(audio_seconds / total_asr_seconds, 3) if total_asr_seconds else None,
        "total_analysis_seconds_legacy_reported": round(
            float(run_metadata.get("total_analysis_seconds_legacy_reported", prior_total)), 3
        ),
        "total_analysis_seconds_initial_timer_correction": round(utmos_correction, 3),
        "total_analysis_seconds": round(total_seconds, 3),
        "total_analysis_seconds_scope": (
            "Legacy baseline reconstructed from the old measured interval plus separately recorded "
            "UTMOSv2 load/inference, then accumulated augmentation time. Legacy pre-analysis setup "
            "before the old timer started is not recoverable."
        ),
        "augmentation_seconds_total": round(total_augmentation_seconds, 3),
        "overall_clips_per_minute": round(len(work) / total_seconds * 60, 2) if total_seconds else None,
        "overall_audio_real_time_factor": round(audio_seconds / total_seconds, 3) if total_seconds else None,
        "augmentation": {
            "status": "complete" if hnr_errors == 0 and nisqa_info.get("status") in {"complete", "already_complete", "not_requested"} and asr_info.get("status") in {"complete", "already_complete", "not_requested"} else "partial",
            "hnr_recomputed": hnr_ok, "hnr_reused": len(work) if args.skip_hnr else 0,
            "hnr_skipped": bool(args.skip_hnr), "hnr_errors": hnr_errors, "hnr_seconds": round(hnr_seconds, 3),
            "nisqa": nisqa_info, "nisqa_seconds": round(nisqa_seconds, 3),
            "asr": asr_info, "asr_seconds": round(asr_seconds, 3),
            "augmentation_seconds": round(augmentation_seconds, 3),
        },
    })
    run_metadata.setdefault("metric_notes", {})["hnr_mean_db"] = "Praat cross-correlation HNR; -200 dB unvoiced frames excluded; periodicity descriptor, not aesthetic quality."
    metadata_path.write_text(json.dumps(run_metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("\nAugmentation finished.")
    if args.skip_hnr:
        print(f"  HNR reused: {len(work)} existing rows (no recomputation)")
    else:
        print(f"  HNR corrected: {hnr_ok}/{len(work)}")
    print(f"  NISQA-TTS: {nisqa_info.get('status')} ({nisqa_scored}/{len(work)})")
    print(f"  ASR/WER: {asr_info.get('status')} ({asr_scored}/{len(work)})")
    print(f"  Total corrected+augmentation time: {total_seconds / 60:.1f} minutes")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--benchmark-dir", type=Path, default=Path("Working_files/pocket_cadence_benchmark"),
                        help="Directory containing cadence_rows.csv, manifest.json and voice/sample/repeat WAVs.")
    parser.add_argument("--rows-csv", type=Path, default=None,
                        help="Optional explicit cadence_rows.csv path; defaults to BENCHMARK_DIR/cadence_rows.csv.")
    parser.add_argument("--manifest", type=Path, default=None,
                        help="Optional explicit manifest.json path; defaults to BENCHMARK_DIR/manifest.json.")
    parser.add_argument("--wav-root", type=Path, default=None,
                        help="Root for output_file paths; defaults to BENCHMARK_DIR.")
    parser.add_argument("--voice-registry", type=Path, default=Path("voice_library/voice_registry.json"))
    parser.add_argument("--book-csv", type=Path, default=Path("Working_files/Book/book.csv"),
                        help="Optional current Pocket book.csv, used to mark current-book voices vs benchmark-only voices.")
    parser.add_argument("--output-dir", type=Path, default=Path("Working_files/pocket_cadence_analysis"))
    parser.add_argument("--max-renders", type=int, default=0, help="Smoke test only the first N successful rows (0 = all).")
    parser.add_argument("--augment-existing", action="store_true", help="Reuse existing voice_quality_rows.csv, preserve UTMOS/CPPS/F0/tilt, recompute HNR, and append NISQA/ASR.")
    parser.add_argument("--augment-limit", type=int, default=0, help="Cap newly scored NISQA/ASR rows per model; 0 = all pending rows. Does not limit HNR.")
    parser.add_argument("--skip-hnr", action="store_true", help="Reuse HNR already corrected by an earlier augmentation run; do not recompute it.")
    parser.add_argument("--skip-hash-check", action="store_true", help="Do not compare WAV SHA-256 with the cadence CSV.")
    parser.add_argument("--no-acoustic", action="store_true", help="Skip HNR, CPPS, spectral tilt and F0.")
    parser.add_argument("--no-utmosv2", action="store_true", help="Skip UTMOSv2 even if installed.")
    parser.add_argument("--utmos-domain", default="somos", choices=[
        "sarulab", "bvcc", "blizzard2008", "blizzard2009", "blizzard2010-EH1",
        "blizzard2010-EH2", "blizzard2010-ES1", "blizzard2010-ES3", "blizzard2011", "somos",
    ], help="UTMOSv2 score-calibration domain; SOMOS is the synthetic-speech-oriented default.")
    parser.add_argument("--utmos-batch-size", type=int, default=8,
                        help="CPU batch size for UTMOSv2 folder inference.")
    parser.add_argument("--nisqa-repo", type=Path, default=None, help="Path to a local clone of github.com/gabrielmittag/NISQA.")
    parser.add_argument("--nisqa-weights", type=Path, default=None, help="Path to NISQA-TTS checkpoint nisqa_tts.tar (not nisqa.tar).")
    parser.add_argument("--nisqa-python", default=sys.executable, help="Python interpreter in the NISQA environment.")
    parser.add_argument("--nisqa-batch-size", type=int, default=4)
    parser.add_argument("--nisqa-workers", type=int, default=0)
    parser.add_argument("--asr-model", default=None, help="Optional faster-whisper model, e.g. base.en; CPU/int8 is the default.")
    parser.add_argument("--asr-device", default="cpu", choices=["cpu"], help="ASR runs on CPU for Apple Silicon compatibility.")
    parser.add_argument("--asr-compute-type", default="int8")
    parser.add_argument("--asr-cpu-threads", type=int, default=max(1, min(8, os.cpu_count() or 1)))
    args = parser.parse_args()
    if args.skip_hnr and not args.augment_existing:
        parser.error("--skip-hnr can only be used with --augment-existing")
    started_total = time.perf_counter()

    benchmark_dir = args.benchmark_dir.resolve()
    rows_csv = (args.rows_csv or (benchmark_dir / "cadence_rows.csv")).resolve()
    manifest_path = (args.manifest or (benchmark_dir / "manifest.json")).resolve()
    wav_root = (args.wav_root or benchmark_dir).resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.max_renders < 0:
        parser.error("--max-renders cannot be negative")
    if args.utmos_batch_size < 1:
        parser.error("--utmos-batch-size must be at least 1")
    if not rows_csv.is_file():
        raise FileNotFoundError(f"cadence_rows.csv not found: {rows_csv}")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"manifest.json not found: {manifest_path}")

    source_rows = csv_read(rows_csv)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_entries = manifest.get("entries", {})
    if not isinstance(manifest_entries, dict):
        raise ValueError("Benchmark manifest does not contain an entries object")

    # Speed grading does not require loading any ML model.
    book_voice_ids = load_book_voice_ids(args.book_csv.resolve() if args.book_csv else None)
    speed_rows = build_speed_grades(source_rows, book_voice_ids)
    speed_fields = [
        "speed_rank", "voice_actor", "book_voice_status", "selection_reason", "benchmark_rows", "texts_covered",
        "text_balanced_gross_wpm", "speed_component_score", "speed_percentile", "speed_grade", "reference_155_wpm_ratio",
        "reference_155_wpm_note",
    ]
    for sample in SAMPLE_IDS:
        speed_fields.extend([f"{sample}_gross_wpm", f"{sample}_speed_percentile"])
    csv_write(output_dir / "voice_speed_grades.csv", speed_rows, speed_fields)
    print(f"Wrote speed grades for {len(speed_rows)} voices: {output_dir / 'voice_speed_grades.csv'}")

    voice_metadata = load_voice_metadata(args.voice_registry.resolve() if args.voice_registry else None)

    # Create the exact list of source rows and resolve each audio path.
    work: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for source in source_rows:
        voice = (source.get("voice_actor") or "").strip()
        sample = (source.get("sample_id") or "").strip()
        repeat = str(source.get("repeat") or "").strip()
        row_key = f"{voice}::{sample}::r{repeat}"
        manifest_entry = manifest_entries.get(row_key, {})
        relative = source.get("output_file") or manifest_entry.get("output_file") or ""
        wav_path = (wav_root / relative).resolve() if relative else None
        base = {
            "row_key": row_key,
            "voice_actor": voice,
            "selection_reason": source.get("selection_reason", ""),
            "sample_id": sample,
            "category": source.get("category", ""),
            "repeat": repeat,
            "word_count": source.get("word_count", ""),
            "duration_seconds": source.get("duration_seconds", ""),
            "gross_wpm": source.get("gross_wpm", ""),
            "wav_path": wav_path,
            "expected_text": manifest_entry.get("text", ""),
            "expected_sha256": source.get("sha256", ""),
        }
        reason = ""
        if not voice or not sample:
            reason = "missing_voice_or_sample_id"
        elif not manifest_entry:
            reason = "missing_manifest_entry"
        elif manifest_entry.get("status") != "generated":
            reason = f"manifest_status_{manifest_entry.get('status', 'unknown')}"
        elif not wav_path or not wav_path.is_file():
            reason = "wav_missing"
        if not reason and not args.skip_hash_check and base["expected_sha256"]:
            actual = sha256_file(wav_path)
            if actual.lower() != str(base["expected_sha256"]).lower():
                reason = "wav_sha256_mismatch"
        if reason:
            skipped.append({"row_key": row_key, "voice_actor": voice, "sample_id": sample, "reason": reason})
        else:
            work.append(base)

    if args.max_renders:
        work = work[:args.max_renders]
    print(f"Usable WAVs: {len(work)}; excluded/missing rows: {len(skipped)}")
    if skipped:
        csv_write(output_dir / "voice_quality_exclusions.csv", skipped,
                  ["row_key", "voice_actor", "sample_id", "reason"])

    if args.augment_existing:
        return augment_existing_analysis(
            args, work, speed_rows, output_dir, voice_metadata, book_voice_ids
        )

    # Optional models are loaded once per run. UTMOS uses one batched folder
    # prediction pass so 1,648 clips do not create 1,648 model/data-loader calls.
    utmos_model = None
    utmos_status = "disabled" if args.no_utmosv2 else "not_available"
    utmos_load_seconds = 0.0
    utmos_seconds = 0.0
    utmos_scores: dict[str, float] = {}
    utmos_info: dict[str, Any] = {"status": "disabled" if args.no_utmosv2 else "not_run"}
    if not args.no_utmosv2:
        started = time.perf_counter()
        utmos_model, utmos_status = load_utmosv2()
        utmos_load_seconds = time.perf_counter() - started
        if utmos_model is None:
            print(f"WARNING: UTMOSv2 unavailable ({utmos_status}); install the official package to enable it.")
            utmos_info = {"status": utmos_status, "device": "cpu", "domain": args.utmos_domain}
        else:
            print(
                f"UTMOSv2 loaded on CPU in {utmos_load_seconds:.1f}s; "
                f"scoring {len(work)} WAVs (domain={args.utmos_domain})..."
            )
            try:
                utmos_scores, utmos_info = score_utmosv2_batch(
                    utmos_model, work, args.utmos_domain, args.utmos_batch_size
                )
                utmos_status = str(utmos_info.get("status", "unknown"))
                utmos_seconds = float(utmos_info.get("elapsed_seconds", 0.0))
                print(
                    f"UTMOSv2 scored {len(utmos_scores)}/{len(work)} WAVs in "
                    f"{utmos_seconds / 60:.1f} min "
                    f"({utmos_info.get('clips_per_minute')} clips/min)."
                )
            except Exception as exc:
                utmos_status = f"inference_error:{type(exc).__name__}:{exc}"
                utmos_info = {
                    "status": "failed", "device": "cpu", "domain": args.utmos_domain,
                    "error": utmos_status,
                }
                print(f"WARNING: UTMOSv2 inference failed: {utmos_status}")

    asr_model = None
    asr_load_seconds = 0.0
    if args.asr_model:
        started = time.perf_counter()
        try:
            asr_model = load_asr(args.asr_model, args.asr_device, args.asr_compute_type, args.asr_cpu_threads)
            asr_load_seconds = time.perf_counter() - started
            print(f"faster-whisper {args.asr_model} loaded in {asr_load_seconds:.1f}s (CPU/{args.asr_compute_type}).")
        except Exception as exc:
            print(f"WARNING: ASR disabled because model loading failed: {type(exc).__name__}: {exc}")
            asr_model = None

    quality_rows: list[dict[str, Any]] = []
    acoustic_seconds = 0.0
    asr_seconds = 0.0
    for index, item in enumerate(work, start=1):
        row: dict[str, Any] = {
            "row_key": item["row_key"],
            "voice_actor": item["voice_actor"],
            "selection_reason": item["selection_reason"],
            "sample_id": item["sample_id"],
            "category": item["category"],
            "repeat": item["repeat"],
            "word_count": item["word_count"],
            "duration_seconds": item["duration_seconds"],
            "gross_wpm": item["gross_wpm"],
            "wav_path": str(item["wav_path"]),
            "wav_sha256": item["expected_sha256"],
            "audio_status": "ok",
            "utmosv2_mos": utmos_scores.get(item["row_key"], ""),
            "utmosv2_domain": args.utmos_domain if item["row_key"] in utmos_scores else "",
            "nisqa_tts_naturalness": "",
            "asr_wer": "",
            "asr_hypothesis": "",
            "asr_hypothesis_raw": "",
            "hnr_mean_db": "",
            "cpps_mean_db": "",
            "spectral_tilt_db_per_octave": "",
            "f0_median_hz": "",
            "f0_p10_hz": "",
            "f0_p90_hz": "",
        }
        try:
            if not args.no_acoustic:
                start = time.perf_counter()
                row.update(acoustic_metrics(item["wav_path"]))
                acoustic_seconds += time.perf_counter() - start
        except Exception as exc:
            row["acoustic_error"] = f"{type(exc).__name__}: {exc}"

        if asr_model is not None:
            try:
                start = time.perf_counter()
                row["asr_wer"], row["asr_hypothesis"], row["asr_hypothesis_raw"] = score_asr(
                    asr_model, item["wav_path"], item["expected_text"]
                )
                asr_seconds += time.perf_counter() - start
            except Exception as exc:
                row["asr_error"] = f"{type(exc).__name__}: {exc}"

        quality_rows.append(row)
        if index == 1 or index % 25 == 0 or index == len(work):
            print(f"[{index}/{len(work)}] analysed {item['voice_actor']} {item['sample_id']} repeat {item['repeat']}")
        # Incremental checkpoint protects completed per-WAV calculations.
        quality_fields = list(dict.fromkeys(key for result in quality_rows for key in result))
        csv_write(output_dir / "voice_quality_rows.csv", quality_rows, quality_fields)

    nisqa_info: dict[str, Any] = {"status": "not_requested"}
    if args.nisqa_repo or args.nisqa_weights:
        if not args.nisqa_repo or not args.nisqa_weights:
            print("WARNING: NISQA needs both --nisqa-repo and --nisqa-weights; skipping it.")
            nisqa_info = {"status": "incomplete_arguments"}
        else:
            try:
                print("Running NISQA-TTS on the same WAV set...")
                nisqa_scores, nisqa_info = run_nisqa(
                    work,
                    output_dir,
                    args.nisqa_repo.resolve(),
                    args.nisqa_weights.resolve(),
                    args.nisqa_python,
                    args.nisqa_batch_size,
                    args.nisqa_workers,
                )
                by_key = {row["row_key"]: row for row in quality_rows}
                for key, score in nisqa_scores.items():
                    if key in by_key:
                        by_key[key]["nisqa_tts_naturalness"] = score
                quality_fields = list(dict.fromkeys(key for result in quality_rows for key in result))
                csv_write(output_dir / "voice_quality_rows.csv", quality_rows, quality_fields)
            except Exception as exc:
                nisqa_info = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
                print(f"WARNING: NISQA-TTS failed: {nisqa_info['error']}")

    quality_summary, gender_summary = aggregate_quality(quality_rows, voice_metadata, book_voice_ids)
    summary_fields = [
        "voice_actor", "book_voice_status", "selection_reason", "perceived_gender", "user_rating", "renders_attempted",
        "renders_with_wav", "naturalness_component_score", "naturalness_score_percentile", "naturalness_grade",
        "utmosv2_percentile", "nisqa_tts_percentile", "naturalness_formula", "utmosv2_domain",
    ]
    for metric in METRIC_FIELDS:
        summary_fields.extend([f"{metric}_median", f"{metric}_p25", f"{metric}_p75", f"{metric}_valid_renders"])
    csv_write(output_dir / "voice_quality_summary.csv", quality_summary, summary_fields)

    gender_fields = ["perceived_gender", "voices"]
    for metric in METRIC_FIELDS:
        gender_fields.extend([f"{metric}_group_median", f"{metric}_group_p25", f"{metric}_group_p75"])
    gender_fields.extend(["user_rating_median", "naturalness_percentile_median"])
    csv_write(output_dir / "voice_quality_gender_summary.csv", gender_summary, gender_fields)

    total_seconds = time.perf_counter() - started_total
    total_audio_seconds = sum(float(row.get("duration_seconds") or 0) for row in quality_rows)
    utmos_scored = sum(1 for row in quality_rows if _is_finite(row.get("utmosv2_mos")))
    asr_scored = sum(1 for row in quality_rows if _is_finite(row.get("asr_wer")))
    run_metadata = {
        "script_version": 3,
        "benchmark_dir": str(benchmark_dir),
        "rows_csv": str(rows_csv),
        "manifest": str(manifest_path),
        "wav_root": str(wav_root),
        "book_csv": str(args.book_csv.resolve()) if args.book_csv and args.book_csv.is_file() else None,
        "current_book_voice_count": len(book_voice_ids) if book_voice_ids else None,
        "input_rows": len(source_rows),
        "usable_wavs_analysed": len(quality_rows),
        "excluded_rows": len(skipped),
        "speed_grades_written": len(speed_rows),
        "audiobook_reference_wpm": AUDIOBOOK_REFERENCE_WPM,
        "speed_formula": "mean of eight within-text percentile ranks, then ranked across the final voice cohort; A-E are cohort quintiles",
        "naturalness_formula": "mean of complete UTMOSv2/NISQA-TTS per-voice percentile ranks, then ranked across the final voice cohort",
        "utmosv2_status": utmos_status,
        "utmosv2_domain": args.utmos_domain,
        "utmosv2_device": "cpu",
        "utmosv2_batch_size": args.utmos_batch_size,
        "utmosv2_run": utmos_info,
        "utmosv2_load_seconds": round(utmos_load_seconds, 3),
        "utmosv2_inference_seconds": round(utmos_seconds, 3),
        "utmosv2_scored_clips": utmos_scored,
        "utmosv2_clips_per_minute": round(utmos_scored / utmos_seconds * 60, 2) if utmos_seconds else None,
        "utmosv2_real_time_factor": round(total_audio_seconds / utmos_seconds, 3) if utmos_seconds else None,
        "nisqa_tts": nisqa_info,
        "asr_model": args.asr_model or "not_run",
        "asr_load_seconds": round(asr_load_seconds, 3),
        "asr_inference_seconds": round(asr_seconds, 3),
        "asr_scored_clips": asr_scored,
        "asr_clips_per_minute": round(asr_scored / asr_seconds * 60, 2) if asr_seconds else None,
        "asr_real_time_factor": round(total_audio_seconds / asr_seconds, 3) if asr_seconds else None,
        "acoustic_seconds": round(acoustic_seconds, 3),
        "acoustic_clips_per_minute": round(len(quality_rows) / acoustic_seconds * 60, 2) if acoustic_seconds else None,
        "total_analysis_seconds": round(total_seconds, 3),
        "total_analysis_seconds_scope": "Full main() processing time, including input validation, UTMOS model loading/inference, acoustic metrics, optional NISQA/ASR, and output aggregation.",
        "overall_clips_per_minute": round(len(quality_rows) / total_seconds * 60, 2) if total_seconds else None,
        "overall_audio_real_time_factor": round(total_audio_seconds / total_seconds, 3) if total_seconds else None,
        "nisqa_checkpoint_license_note": "NISQA-TTS model weights are CC BY-NC-SA 4.0; non-commercial use only under those terms.",
        "metric_notes": {
            "utmosv2_mos": f"Predicted synthetic-speech naturalness/MOS under UTMOSv2 domain {args.utmos_domain}; higher is better; not human MOS.",
            "nisqa_tts_naturalness": "NISQA-TTS predicted naturalness for synthetic speech; higher is better.",
            "asr_wer": "Word error rate against fixture text after normalizing only expected British spellings recognized->recognised and realized->realised; no other words are altered.",
            "hnr_mean_db": "Praat cross-correlation HNR; -200 dB unvoiced/undefined frames excluded; periodicity descriptor, not aesthetic quality.",
            "cpps_mean_db": "Praat CPPS with fixed settings; cepstral prominence descriptor, not aesthetic quality.",
            "spectral_tilt_db_per_octave": "Linear slope of long-term Welch PSD in dB/octave, 100-5000 Hz; exploratory timbre descriptor, not AVQI.",
            "f0_median_hz": "Median voiced-frame F0 with fixed 50-600 Hz pitch bounds; report F0 range separately from quality.",
        },
        "files": [
            "voice_speed_grades.csv", "voice_quality_rows.csv", "voice_quality_summary.csv",
            "voice_quality_gender_summary.csv", "analysis_run.json",
        ],
    }
    (output_dir / "analysis_run.json").write_text(json.dumps(run_metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("\nAnalysis finished.")
    print(f"  Speed grades: {output_dir / 'voice_speed_grades.csv'}")
    print(f"  Quality rows: {output_dir / 'voice_quality_rows.csv'}")
    print(f"  Voice summary: {output_dir / 'voice_quality_summary.csv'}")
    print(f"  Gender summary: {output_dir / 'voice_quality_gender_summary.csv'}")
    print(f"  Total analysis time: {total_seconds / 60:.1f} minutes")
    if utmos_model is None and not args.no_utmosv2:
        print("  NOTE: UTMOSv2 scores are blank because the model could not be loaded.")
    if nisqa_info.get("status") != "complete" and args.nisqa_repo:
        print("  NOTE: NISQA-TTS scores were not completed; inspect nisqa_console.log if present.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
