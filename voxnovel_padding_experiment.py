#!/usr/bin/env python3
"""Generate local A/B listening samples for XTTS short-utterance padding.

This is an experiment runner. It does not alter the production incremental
renderer, its manifest, or its generated clips.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

CURRENT_PADDING_TEXT = "I am continuing to speak clearly for the rest of this recording."
DEFAULT_ALTERNATE_PADDING_TEXT = "I continued speaking."
WORD_RE = re.compile(r"[A-Za-z0-9]+(?:['’][A-Za-z0-9]+)*(?:-[A-Za-z0-9]+(?:['’][A-Za-z0-9]+)*)*")
QUESTION_END_RE = re.compile(r"\?([\"'”’»)\]}]*)\s*$")


def count_words(text: str) -> int:
    return len(WORD_RE.findall(str(text or "")))


def is_question(text: str) -> bool:
    return QUESTION_END_RE.search(str(text or "").rstrip()) is not None


def classify_fragment(text: str, min_pad_words: int) -> str:
    short = count_words(text) < min_pad_words
    return ("short_" if short else "long_") + ("question" if is_question(text) else "statement")


def insert_padding_before_question_mark(source_text: str, padding_text: str) -> str:
    """Insert padding before a terminal ? while keeping closing quote/bracket marks last."""
    source = str(source_text or "").rstrip()
    match = QUESTION_END_RE.search(source)
    if not match:
        raise ValueError(f"Question-final padding requires terminal question punctuation: {source_text!r}")
    question_mark_index = match.start()
    prefix = source[:question_mark_index].rstrip()
    suffix = source[question_mark_index:]
    if not prefix:
        raise ValueError("Cannot insert padding before a question mark without source text")
    # The source question mark must be the final punctuation in this prompt.
    # Remove the alternate padding sentence terminator before appending it.
    padding = re.sub(r"[.!?…]+$", "", str(padding_text or "").strip()).rstrip()
    if not padding:
        raise ValueError("Padding text must contain words")
    return f"{prefix} {padding}{suffix}"


def build_padding_variants(
    source_text: str,
    current_padding: str = CURRENT_PADDING_TEXT,
    alternate_padding: str = DEFAULT_ALTERNATE_PADDING_TEXT,
) -> dict[str, str]:
    """Return synthesis prompts for the padding variants applicable to this fragment."""
    source = str(source_text or "").rstrip()
    if not source:
        raise ValueError("Source text must not be empty")
    current = str(current_padding or "").strip()
    alternate = str(alternate_padding or "").strip()
    if not current or not alternate:
        raise ValueError("Both current and alternate padding text must be non-empty")
    variants = {
        "current_after": f"{source} {current}",
        "alternate_after": f"{source} {alternate}",
    }
    if is_question(source):
        variants["question_final"] = insert_padding_before_question_mark(source, alternate)
    return variants


def select_samples(
    candidates: list[dict[str, Any]],
    samples_per_category: int,
    only_audio_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Select deterministically in book order, stratified across four text categories."""
    if only_audio_ids:
        return [item for item in candidates if str(item["audio_id"]) in only_audio_ids]
    selected: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    for item in candidates:
        category = str(item["category"])
        if counts.get(category, 0) >= samples_per_category:
            continue
        selected.append(item)
        counts[category] = counts.get(category, 0) + 1
    return selected


CSV_FIELDS = [
    "audio_id", "csv_row_number", "fragment_number", "category", "source_text",
    "voice_actor", "language", "model", "device", "reference_files_json",
    "variant", "synthesis_text", "xtts_tokens", "max_chunk_tokens", "max_chunk_chars",
    "status", "skip_reason", "raw_wav", "raw_duration_seconds", "processed_wav",
    "processed_duration_seconds", "alignment_crop_seconds", "alignment_mean_char_posterior",
    "aligned_source_chars", "source_chars", "padding_after_source_seconds",
    "quality_score", "quality_comments",
]


def _write_record(path: Path, record: dict[str, Any]) -> None:
    new_file = not path.exists()
    with path.open("a", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, extrasaction="ignore")
        if new_file:
            writer.writeheader()
        writer.writerow(record)
        handle.flush()
        os.fsync(handle.fileno())


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _safe_name(value: str) -> str:
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("._")
    return name or "sample"


def _device_from_args(torch: Any, requested: str):
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested, but torch.cuda.is_available() is false")
        return torch.device("cuda")
    mps = getattr(getattr(torch, "backends", None), "mps", None)
    if mps is None or not mps.is_available():
        raise RuntimeError("--device mps requested, but torch.backends.mps.is_available() is false")
    return torch.device("mps")


def _base_record(sample: dict[str, Any], variant: str, synthesis_text: str, **extra: Any) -> dict[str, Any]:
    record = {
        "audio_id": sample["audio_id"],
        "csv_row_number": sample["csv_row_number"],
        "fragment_number": sample["fragment_number"],
        "category": sample["category"],
        "source_text": sample["source_text"],
        "voice_actor": sample["voice_actor"],
        "language": sample["language"],
        "model": sample["model"],
        "device": sample["device"],
        "reference_files_json": json.dumps(sample["reference_files"], ensure_ascii=False),
        "variant": variant,
        "synthesis_text": synthesis_text,
        "xtts_tokens": "",
        "max_chunk_tokens": sample["max_chunk_tokens"],
        "max_chunk_chars": sample["max_chunk_chars"],
        "status": "",
        "skip_reason": "",
        "raw_wav": "",
        "raw_duration_seconds": "",
        "processed_wav": "",
        "processed_duration_seconds": "",
        "alignment_crop_seconds": "",
        "alignment_mean_char_posterior": "",
        "aligned_source_chars": "",
        "source_chars": "",
        "padding_after_source_seconds": "",
        "quality_score": "",
        "quality_comments": "",
    }
    record.update(extra)
    return record


def _main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--book-csv", type=Path, default=Path("Working_files/Book/book.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("Working_files/xtts_padding_experiment"))
    parser.add_argument("--model", default=os.environ.get(
        "VOXNOVEL_TTS_MODEL", "tts_models/multilingual/multi-dataset/xtts_v2"
    ))
    parser.add_argument("--language", default="", help="Fallback language if book.csv language is empty (default: en)")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--min-pad-words", type=int, default=10)
    parser.add_argument("--max-chunk-tokens", type=int, default=350)
    parser.add_argument("--samples-per-category", type=int, default=5,
                        help="Maximum automatic samples in each short/long question/statement category")
    parser.add_argument("--only-audio-ids", default="",
                        help="Optional comma-separated book.csv audio_id allowlist; bypasses category sample limit")
    parser.add_argument("--current-padding-text", default=CURRENT_PADDING_TEXT)
    parser.add_argument("--alternate-padding-text", default=DEFAULT_ALTERNATE_PADDING_TEXT)
    parser.add_argument("--book-output-name", default="experiment_manifest.csv")
    args = parser.parse_args()

    if args.min_pad_words < 1 or args.max_chunk_tokens < 1 or args.samples_per_category < 1:
        raise ValueError("--min-pad-words, --max-chunk-tokens, and --samples-per-category must be positive")
    if "xtts" not in args.model.lower():
        raise ValueError("This listening experiment currently supports XTTS models only")
    if not args.current_padding_text.strip() or not args.alternate_padding_text.strip():
        raise ValueError("Padding text options must not be empty")

    import pandas as pd
    import torch
    import torchaudio

    from voxnovel_chunking import greedy_token_chunks, trim_trailing_silence
    from voxnovel_fragment_utils import merge_punctuation_fragments
    from voxnovel_xtts_backend import (
        VoxNovelTTSBackend, configure_cpu_threads, ensure_nltk_punkt, sent_tokenize,
    )
    from voxnovel_incremental import (
        CROP_TAIL_SECONDS, EnglishCTCAligner, clean_text, valid_wav, wav_duration,
    )

    book_csv = args.book_csv.resolve()
    if not book_csv.is_file():
        raise FileNotFoundError(f"book.csv not found: {book_csv}")
    df = pd.read_csv(book_csv, keep_default_na=False)
    required = {"Text", "audio_id", "voice_actor", "language"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"book.csv missing required columns: {missing}")
    if df.empty:
        raise ValueError("book.csv contains no rows")
    if df.audio_id.astype(str).duplicated().any():
        raise ValueError("book.csv contains duplicate audio_id values")

    wanted_ids = {v.strip() for v in args.only_audio_ids.split(",") if v.strip()}
    if wanted_ids:
        found = set(df.audio_id.astype(str)) & wanted_ids
        missing_ids = sorted(wanted_ids - found)
        if missing_ids:
            raise ValueError("Unknown --only-audio-ids: " + ", ".join(missing_ids))

    configure_cpu_threads()
    ensure_nltk_punkt()
    device = _device_from_args(torch, args.device)
    project_root = Path.cwd().resolve()

    source_df = df[df.audio_id.astype(str).isin(wanted_ids)].copy() if wanted_ids else df
    actors = sorted({str(v).strip() for v in source_df.voice_actor if str(v).strip()})
    if not actors:
        raise ValueError("No voice_actor values in book.csv")
    backend = VoxNovelTTSBackend(args.model, device, project_root)
    reference_info: dict[str, list[dict[str, str]]] = {}
    for actor in actors:
        refs = backend.reference_files(actor)
        if not refs:
            raise FileNotFoundError(f"No .wav/.mp3 reference audio found for voice_actor={actor!r}")
        reference_info[actor] = [
            {"path": Path(ref).relative_to(project_root).as_posix(), "sha256": _sha256(Path(ref))}
            for ref in refs
        ]

    candidates: list[dict[str, Any]] = []
    for row_index, row in source_df.iterrows():
        audio_id = str(row.audio_id).strip()
        source_row = clean_text(row.Text)
        if not source_row:
            continue
        actor = str(row.voice_actor).strip()
        if not actor:
            raise ValueError(f"Missing voice_actor for audio_id={audio_id!r}")
        language = str(row.language).strip() or args.language or "en"
        token_counter = lambda value, _actor=actor, _language=language: backend.count_xtts_tokens(
            value, _actor, _language
        )[0]
        _, hard_limit = backend.count_xtts_tokens(source_row, actor, language)
        effective_cap = min(args.max_chunk_tokens, hard_limit - 1)
        char_limit = backend.xtts_char_limit(actor, language)
        sentences = merge_punctuation_fragments(sent_tokenize(source_row))
        fragments = greedy_token_chunks(sentences, token_counter, effective_cap, max_chars=char_limit)
        for fragment_number, fragment in enumerate(fragments, start=1):
            candidates.append({
                "audio_id": audio_id,
                "csv_row_number": int(row_index) + 2,
                "fragment_number": fragment_number,
                "source_text": fragment,
                "voice_actor": actor,
                "language": language,
                "category": classify_fragment(fragment, args.min_pad_words),
                "model": args.model,
                "device": str(device),
                "reference_files": reference_info[actor],
                "max_chunk_tokens": effective_cap,
                "max_chunk_chars": char_limit,
                "_token_counter": token_counter,
            })

    selected = select_samples(candidates, args.samples_per_category, wanted_ids or None)
    if not selected:
        raise ValueError("No matching text fragments found for the requested sample selection")

    run_stamp = time.strftime("%Y%m%d_%H%M%S") + f"_{time.time_ns() % 1_000_000_000:09d}"
    run_dir = args.output_dir.resolve() / f"run_{run_stamp}"
    samples_dir = run_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=False)
    manifest_path = run_dir / args.book_output_name
    metadata_path = run_dir / "run_metadata.json"
    metadata = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "book_csv": str(book_csv),
        "model": args.model,
        "device": str(device),
        "min_pad_words": args.min_pad_words,
        "max_chunk_tokens_cli": args.max_chunk_tokens,
        "current_padding_text": args.current_padding_text,
        "alternate_padding_text": args.alternate_padding_text,
        "crop_tail_seconds": CROP_TAIL_SECONDS,
        "samples_per_category": args.samples_per_category,
        "only_audio_ids": sorted(wanted_ids),
        "sample_count": len(selected),
        "sampling": "book.csv order; up to N per short/long question/statement category",
        "voice_references": reference_info,
        "note": "XTTS sampling is not assumed deterministic; this metadata records the shared inference setup.",
    }
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    needs_aligner = any(count_words(item["source_text"]) < args.min_pad_words for item in selected)
    aligner = None
    if needs_aligner:
        print(f"Loading wav2vec2 CTC aligner on {device}; first run may download model weights.", flush=True)
        aligner = EnglishCTCAligner(device)

    print(f"Selected {len(selected)} fragments: {run_dir}", flush=True)
    generated = 0
    failed = 0
    for sample_index, sample in enumerate(selected, start=1):
        fragment = sample["source_text"]
        token_counter = sample["_token_counter"]
        sample_dir = samples_dir / f"{_safe_name(sample['audio_id'])}__fragment_{sample['fragment_number']:03d}"
        sample_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"[{sample_index}/{len(selected)}] {sample['audio_id']} fragment {sample['fragment_number']} "
            f"({sample['category']}): {fragment}",
            flush=True,
        )

        base_variant = "no_padding"
        raw_path = sample_dir / f"{base_variant}.raw.wav"
        trimmed_path = sample_dir / f"{base_variant}.trimmed.wav"
        record = _base_record(sample, base_variant, fragment)
        try:
            backend.generate_fragment(fragment, raw_path, sample["voice_actor"], sample["language"],
                                      split_sentences=False)
            if not valid_wav(raw_path):
                raise RuntimeError(f"Invalid raw XTTS output: {raw_path}")
            waveform, sample_rate = torchaudio.load(str(raw_path))
            trimmed = trim_trailing_silence(waveform, int(sample_rate), keep_ms=80)
            torchaudio.save(str(trimmed_path), trimmed, int(sample_rate))
            record.update({
                "status": "generated",
                "xtts_tokens": token_counter(fragment),
                "raw_wav": str(raw_path.relative_to(run_dir)),
                "raw_duration_seconds": f"{wav_duration(raw_path):.3f}",
                "processed_wav": str(trimmed_path.relative_to(run_dir)),
                "processed_duration_seconds": f"{wav_duration(trimmed_path):.3f}",
            })
            generated += 1
        except Exception as exc:
            record.update({
                "status": "synthesis_failed", "skip_reason": repr(exc),
                "raw_wav": str(raw_path.relative_to(run_dir)) if raw_path.exists() else "",
                "raw_duration_seconds": f"{wav_duration(raw_path):.3f}" if valid_wav(raw_path) else "",
            })
            failed += 1
        _write_record(manifest_path, record)

        if count_words(fragment) >= args.min_pad_words:
            continue

        prompts = build_padding_variants(
            fragment, args.current_padding_text, args.alternate_padding_text
        )
        for variant, synthesis_text in prompts.items():
            variant_raw = sample_dir / f"{variant}.raw.wav"
            variant_crop = sample_dir / f"{variant}.cropped.wav"
            variant_record = _base_record(sample, variant, synthesis_text)
            token_count, _hard_limit = backend.count_xtts_tokens(
                synthesis_text, sample["voice_actor"], sample["language"]
            )
            reasons = []
            if token_count > sample["max_chunk_tokens"]:
                reasons.append(
                    f"{token_count} XTTS tokens exceeds effective cap {sample['max_chunk_tokens']}"
                )
            if len(synthesis_text.strip()) > sample["max_chunk_chars"]:
                reasons.append(
                    f"{len(synthesis_text.strip())} characters exceeds tokenizer limit {sample['max_chunk_chars']}"
                )
            variant_record["xtts_tokens"] = token_count
            if reasons:
                variant_record.update({"status": "skipped_budget", "skip_reason": "; ".join(reasons)})
                _write_record(manifest_path, variant_record)
                continue

            try:
                backend.generate_fragment(synthesis_text, variant_raw, sample["voice_actor"],
                                          sample["language"], split_sentences=False)
                if not valid_wav(variant_raw):
                    raise RuntimeError(f"Invalid raw XTTS output: {variant_raw}")
                if aligner is None:
                    raise RuntimeError("Internal error: padding alignment model was not initialized")
                alignment = aligner.align_source_end(variant_raw, fragment, synthesis_text)
                raw_audio, sample_rate = torchaudio.load(str(variant_raw))
                keep_frames = max(1, min(raw_audio.shape[1], round(alignment.crop_seconds * sample_rate)))
                torchaudio.save(str(variant_crop), raw_audio[:, :keep_frames], sample_rate)
                if not valid_wav(variant_crop):
                    raise RuntimeError(f"Invalid aligned/cropped output: {variant_crop}")
                variant_record.update({
                    "status": "generated",
                    "raw_wav": str(variant_raw.relative_to(run_dir)),
                    "raw_duration_seconds": f"{alignment.audio_seconds:.3f}",
                    "processed_wav": str(variant_crop.relative_to(run_dir)),
                    "processed_duration_seconds": f"{wav_duration(variant_crop):.3f}",
                    "alignment_crop_seconds": f"{alignment.crop_seconds:.3f}",
                    "alignment_mean_char_posterior": f"{alignment.mean_char_posterior:.4f}",
                    "aligned_source_chars": alignment.aligned_source_chars,
                    "source_chars": alignment.source_chars,
                    "padding_after_source_seconds": f"{alignment.padding_end_seconds:.3f}",
                })
                generated += 1
            except Exception as exc:
                variant_record.update({
                    "status": "alignment_or_synthesis_failed",
                    "skip_reason": repr(exc),
                    "raw_wav": str(variant_raw.relative_to(run_dir)) if variant_raw.exists() else "",
                    "raw_duration_seconds": f"{wav_duration(variant_raw):.3f}" if valid_wav(variant_raw) else "",
                })
                failed += 1
            _write_record(manifest_path, variant_record)

    print(f"Experiment complete. Generated variants: {generated}; failed: {failed}.", flush=True)
    print(f"Listening manifest: {manifest_path}", flush=True)
    print(f"Audio samples: {samples_dir}", flush=True)
    print("Fill in quality_score and quality_comments in the CSV; leave filenames and source fields unchanged.", flush=True)
    return 2 if failed else 0


def main() -> int:
    try:
        return _main()
    except KeyboardInterrupt:
        print("\nInterrupted. Completed raw/cropped samples and manifest rows remain on disk.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
