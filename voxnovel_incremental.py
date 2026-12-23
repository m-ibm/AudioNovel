#!/usr/bin/env python3
"""Incremental XTTS audiobook renderer for a prepared VoxNovel book.csv.

- Deterministic per-row Speaker/voice_actor assignment comes from book.csv.
- Existing clips are skipped only when a manifest fingerprint and WAV hash match.
- XTTS chunks satisfy both the loaded tokenizer's language-specific character
  limit and the exact token budget (350 tokens by default); internal splitting is off.
- Short chunks are padded only when the padded text satisfies both limits, then
  force-aligned/cropped.
- A failed alignment prevents the padded clip from becoming final output; its raw
  audio is preserved under OUTPUT/.work/ for inspection.
- Every completed row is committed immediately to manifest.json, so reruns resume.

Run from the VoxNovel project root. This does not import headless_voxnovel.py and
never clears the clip/output directories.
"""
from __future__ import annotations

import atexit
import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import re
import shutil
import sys
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import nltk
from nltk.tokenize import sent_tokenize
import torch
import torchaudio
from tqdm import tqdm

from voxnovel_audio_io import valid_wav, wav_duration, wav_info
from voxnovel_fragment_utils import merge_punctuation_fragments
from voxnovel_chunking import greedy_token_chunks, padded_text_if_fits, punctuation_pause_ms, trim_trailing_silence
from voxnovel_pause_config import DEFAULT_PAUSES, load_pause_config
from voxnovel_fragment_audio import (
    find_resumable_fragment_work_dir,
    read_wav_channels_first,
    write_fragment_work_metadata,
    write_silent_wav,
    write_wav_channels_first,
)
from scripts.voice_library.runtime import (
    load_profiles as load_voice_profiles,
    rejected_profiles_for_engine,
    voice_assignment_issues,
    invalidate_rejected_voice_audio,
)

from voxnovel_tts_engine import (
    ENGINE_ADAPTER_VERSION,
    JsonlTTSWorker,
    assign_kokoro_voices,
    collect_reference_hashes,
    prepare_reference_assets,
    inspect_worker_environment,
    sha256_file as engine_sha256_file,
)


def ensure_nltk_punkt() -> None:
    """Load the sentence tokenizer without importing the XTTS backend."""
    try:
        sent_tokenize("A short test sentence.")
    except LookupError:
        nltk.download("punkt", quiet=True)
        nltk.download("punkt_tab", quiet=True)
        sent_tokenize("A short test sentence.")


def configure_cpu_threads() -> None:
    count = max(1, int(os.environ.get("TORCH_NUM_THREADS", "4")))
    torch.set_num_threads(count)
    try:
        torch.set_num_interop_threads(max(1, min(2, count)))
    except RuntimeError:
        pass


def choose_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def split_long_sentence(sentence: str, max_length: int = 230, max_pauses: int = 8) -> list[str]:
    """Keep the existing conservative VoxNovel sentence-fragment policy."""
    parts: list[str] = []
    while len(sentence) > max_length or sum(sentence.count(c) for c in ",;.") > max_pauses:
        possible = [i for i, ch in enumerate(sentence) if ch in ",;." and i < max_length]
        split_at = possible[-1] + 1 if possible else max_length
        parts.append(sentence[:split_at].strip())
        sentence = sentence[split_at:].strip()
    if sentence:
        parts.append(sentence)
    return parts


PADDING_TEXT = "I am continuing to speak clearly for the rest of this recording."
CROP_TAIL_SECONDS = 0.22
WORD_RE = re.compile(r"[A-Za-z0-9]+(?:['’][A-Za-z0-9]+)*(?:-[A-Za-z0-9]+(?:['’][A-Za-z0-9]+)*)*")
CHAPTER_MARKERS = ("NEWCHAPTERABC",)
MANIFEST_VERSION = 3

# Audio-only assembly/resume changes must not invalidate prior generation
# fingerprints. Keep the pre-change renderer digest in the fingerprint; any
# future change to synthesis semantics must explicitly bump ENGINE_ADAPTER_VERSION.
LEGACY_INCREMENTAL_RENDERER_SHA256 = "f0a579b72745281042225b9ea2627e92fd69cbf0028b7e80938e28bce9b53007"

@dataclass
class AlignmentResult:
    crop_seconds: float
    audio_seconds: float
    mean_char_posterior: float
    aligned_source_chars: int
    source_chars: int
    padding_end_seconds: float


class EnglishCTCAligner:
    """Forced-align known English text with torchaudio's wav2vec2 CTC model."""

    def __init__(self, device: torch.device) -> None:
        pipelines = getattr(torchaudio, "pipelines", None)
        bundle = getattr(pipelines, "WAV2VEC2_ASR_BASE_960H", None) if pipelines else None
        if bundle is None:
            raise RuntimeError(
                "This torchaudio build does not expose WAV2VEC2_ASR_BASE_960H. "
                "The padding variants require this English CTC alignment model. "
                "Do not install WhisperX into the TTS environment as a substitute; "
                "that may change its torch/torchaudio dependencies."
            )
        self.device = device
        print("Loading torchaudio WAV2VEC2_ASR_BASE_960H forced-alignment model...", flush=True)
        self.model = bundle.get_model().to(device).eval()
        self.labels = list(bundle.get_labels())
        self.label_to_id = {label: i for i, label in enumerate(self.labels)}
        self.blank_id = self.label_to_id.get("-")
        if self.blank_id is None:
            raise RuntimeError(f"Could not identify CTC blank label in labels: {self.labels!r}")
        if "|" not in self.label_to_id:
            raise RuntimeError(f"Could not identify CTC word-boundary label in labels: {self.labels!r}")
        self.sample_rate = int(bundle.sample_rate)

    def _normalize(self, text: str) -> list[str]:
        text = unicodedata.normalize("NFKD", text)
        text = "".join(ch for ch in text if not unicodedata.combining(ch))
        text = text.replace("’", "'").replace("‘", "'").replace("–", "-").replace("—", "-")
        text = text.upper()
        # Apostrophes are phonetic only inside words (don't, I'm). Leading or
        # trailing quotation/apostrophe marks are punctuation, not spoken.
        text = re.sub(r"(?<![A-Z0-9])'(?![A-Z0-9])", " ", text)
        result: list[str] = []
        for ch in text:
            if ch in self.label_to_id and ch != "-":
                result.append(ch)
            elif ch.isspace() or ch in "-‐‑–—.,!?;:()[]{}\"“”/\\&%$£€":
                if result and result[-1] != "|":
                    result.append("|")
            elif ch.isalpha() or ch.isdigit():
                # Never silently delete a letter/number from the transcript: that
                # would make a forced-alignment crop unsafe.
                raise ValueError(f"CTC aligner cannot represent source character {ch!r} in {text!r}")
        while result and result[-1] == "|":
            result.pop()
        while result and result[0] == "|":
            result.pop(0)
        return result

    def _load_audio_16k(self, wav_path: Path) -> tuple[torch.Tensor, float]:
        samples, sr = read_wav_channels_first(wav_path)
        waveform = torch.from_numpy(samples)
        if waveform.ndim != 2 or waveform.shape[1] == 0:
            raise RuntimeError(f"Empty or invalid WAV: {wav_path}")
        waveform = waveform.mean(dim=0, keepdim=True)
        duration = waveform.shape[1] / float(sr)
        if sr != self.sample_rate:
            waveform = torchaudio.functional.resample(waveform, sr, self.sample_rate)
        return waveform.to(self.device), duration

    @staticmethod
    def _viterbi(log_probs: np.ndarray, token_ids: list[int], blank_id: int) -> np.ndarray:
        """Return the CTC best state path for an exact target token sequence."""
        frames = int(log_probs.shape[0])
        if not token_ids:
            raise ValueError("Target text contains no alignable English characters")
        states = np.full(2 * len(token_ids) + 1, blank_id, dtype=np.int64)
        states[1::2] = np.asarray(token_ids, dtype=np.int64)
        state_count = len(states)
        if frames < len(token_ids):
            raise ValueError(
                f"Audio has only {frames} CTC frames for {len(token_ids)} target characters"
            )

        neg_inf = -1.0e30
        prev = np.full(state_count, neg_inf, dtype=np.float32)
        back = np.zeros((frames, state_count), dtype=np.int8)
        prev[0] = log_probs[0, blank_id]
        if state_count > 1:
            prev[1] = log_probs[0, states[1]]

        for t in range(1, frames):
            cur = np.full(state_count, neg_inf, dtype=np.float32)
            for s in range(state_count):
                best_score = prev[s]
                best_step = 0
                if s >= 1 and prev[s - 1] > best_score:
                    best_score = prev[s - 1]
                    best_step = 1
                if (
                    s >= 2
                    and states[s] != blank_id
                    and states[s] != states[s - 2]
                    and prev[s - 2] > best_score
                ):
                    best_score = prev[s - 2]
                    best_step = 2
                cur[s] = best_score + log_probs[t, states[s]]
                back[t, s] = best_step
            prev = cur

        if state_count == 1:
            state = 0
        else:
            # A CTC sequence may finish on the final label or its following blank.
            state = state_count - 1 if prev[state_count - 1] >= prev[state_count - 2] else state_count - 2
        path = np.zeros(frames, dtype=np.int32)
        path[-1] = state
        for t in range(frames - 1, 0, -1):
            state -= int(back[t, state])
            path[t - 1] = state
        return path

    def align_source_end(self, wav_path: Path, source_text: str, full_text: str) -> AlignmentResult:
        source_chars = self._normalize(source_text)
        full_chars = self._normalize(full_text)
        source_last_char = max((i for i, ch in enumerate(source_chars) if ch != "|"), default=-1)
        if source_last_char < 0:
            raise ValueError(
                f"Source fragment has no alignable characters (punctuation-only): {source_text!r}"
            )

        # Preserve a word boundary between source and padding.
        if source_chars and full_chars[:len(source_chars)] == source_chars:
            combined_chars = list(full_chars)
        else:
            combined_chars = list(source_chars)
            if combined_chars and combined_chars[-1] != "|":
                combined_chars.append("|")
            pad_chars = self._normalize(PADDING_TEXT)
            if pad_chars and combined_chars and pad_chars[0] == "|":
                pad_chars = pad_chars[1:]
            combined_chars.extend(pad_chars)

        # The source prefix is exactly its normalized character sequence.
        if combined_chars[:len(source_chars)] != source_chars:
            raise RuntimeError("Internal error while constructing source+padding alignment transcript")

        unknown = [ch for ch in combined_chars if ch not in self.label_to_id]
        if unknown:
            raise ValueError(f"CTC aligner does not support character(s): {sorted(set(unknown))}")
        ids = [self.label_to_id[ch] for ch in combined_chars]

        waveform, audio_seconds = self._load_audio_16k(wav_path)
        with torch.inference_mode():
            emissions, lengths = self.model(waveform)
        frame_count = int(lengths[0].item()) if lengths is not None else int(emissions.shape[1])
        emission = emissions[0, :frame_count].float().log_softmax(dim=-1).cpu().numpy()
        path = self._viterbi(emission, ids, self.blank_id)

        # Each target character occupies state 1, 3, 5, ... in the expanded CTC path.
        source_frame_ends: list[int] = []
        source_scores: list[float] = []
        for char_index, ch in enumerate(source_chars):
            if ch == "|":
                continue
            state_index = 2 * char_index + 1
            frames = np.flatnonzero(path == state_index)
            if frames.size == 0:
                continue
            source_frame_ends.append(int(frames[-1]))
            source_scores.extend(emission[frames, self.label_to_id[ch]].tolist())

        aligned_count = len(source_frame_ends)
        source_char_count = sum(ch != "|" for ch in source_chars)
        if aligned_count != source_char_count:
            raise RuntimeError(
                f"Forced alignment placed {aligned_count}/{source_char_count} source characters; refusing to crop"
            )
        last_frame = max(source_frame_ends)
        frame_seconds = audio_seconds / float(frame_count)
        source_end = (last_frame + 1) * frame_seconds
        crop_seconds = min(audio_seconds, source_end + CROP_TAIL_SECONDS)
        if crop_seconds <= 0 or crop_seconds >= audio_seconds - 0.03:
            raise RuntimeError(
                f"Forced alignment did not leave a distinct padding tail (crop={crop_seconds:.3f}s, "
                f"audio={audio_seconds:.3f}s); refusing to crop"
            )
        mean_posterior = float(np.exp(np.mean(source_scores))) if source_scores else 0.0
        pad_end = audio_seconds - source_end
        return AlignmentResult(
            crop_seconds=crop_seconds,
            audio_seconds=audio_seconds,
            mean_char_posterior=mean_posterior,
            aligned_source_chars=aligned_count,
            source_chars=source_char_count,
            padding_end_seconds=pad_end,
        )

def count_words(text: str) -> int:
    return len(WORD_RE.findall(str(text or "")))


def clean_text(text: str) -> str:
    value = str(text or "")
    for marker in CHAPTER_MARKERS:
        value = value.replace(marker, "")
    return value.strip()


def safe_audio_filename(audio_id: str) -> str:
    if Path(audio_id).name != audio_id or audio_id in {"", ".", ".."}:
        raise ValueError(f"Unsafe audio_id: {audio_id!r}")
    return audio_id if audio_id.lower().endswith(".wav") else f"{audio_id}.wav"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def row_fragments(text: str) -> list[str]:
    fragments: list[str] = []
    for sentence in sent_tokenize(text):
        fragments.extend(split_long_sentence(sentence))
    # Sentence splitting can emit trailing quote/markup tokens as standalone
    # fragments. Keep punctuation with speech instead of padding/alignment on it.
    return merge_punctuation_fragments(fragments)


def hash_payload(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def atomic_write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def backfill_manifest_chapter_metadata(
    book_rows: list[dict[str, Any]],
    manifest_rows: dict[str, Any],
    clips_dir: Path,
) -> int:
    """Update chapter fields only after every generated WAV/hash is verified."""
    updates: list[tuple[dict[str, Any], int, str]] = []
    problems: list[str] = []
    for row in book_rows:
        audio_id = str(row.get("audio_id", "")).strip()
        if not audio_id:
            problems.append("book.csv contains an empty audio_id")
            continue
        state = manifest_rows.get(audio_id)
        if not isinstance(state, dict) or state.get("status") != "generated":
            problems.append(f"{audio_id}: no generated manifest entry")
            continue
        wav_path = clips_dir / safe_audio_filename(audio_id)
        if not wav_path.is_file():
            problems.append(f"{audio_id}: WAV not found ({wav_path})")
            continue
        expected_hash = str(state.get("wav_sha256", "")).strip()
        if not expected_hash or sha256_file(wav_path) != expected_hash:
            problems.append(f"{audio_id}: WAV hash does not match its existing manifest entry")
            continue
        try:
            chapter = int(row["chapter"])
        except (KeyError, TypeError, ValueError):
            problems.append(f"{audio_id}: invalid chapter value in book.csv")
            continue
        if chapter < 1:
            problems.append(f"{audio_id}: chapter must be a positive integer")
            continue
        title = str(row.get("chapter_title", "") or "").strip() or f"Chapter {chapter}"
        updates.append((state, chapter, title))

    if problems:
        raise ValueError(
            "Chapter metadata was not changed because the existing audiobook is not "
            "complete and hash-valid: " + "; ".join(problems[:20])
        )
    for state, chapter, title in updates:
        state["chapter"] = chapter
        state["chapter_title"] = title
    return len(updates)


def load_manifest(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"manifest_version": MANIFEST_VERSION, "rows": {}}
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("manifest_version") not in (2, MANIFEST_VERSION) or not isinstance(value.get("rows"), dict):
        raise ValueError(f"Unsupported or malformed generation manifest: {path}")
    # v2 manifests remain readable, but Method B's fingerprint invalidates legacy WAVs.
    value["manifest_version"] = MANIFEST_VERSION
    return value


def write_csv_record(path: Path, fields: list[str], record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists()
    with path.open("a", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        if new_file:
            writer.writeheader()
        writer.writerow(record)
        handle.flush()
        os.fsync(handle.fileno())


def combine_wavs(paths: list[Path], output_path: Path) -> None:
    if not paths:
        raise RuntimeError("No generated fragments for this row")
    tensors: list[torch.Tensor] = []
    sample_rate: int | None = None
    channels: int | None = None
    for path in paths:
        if not valid_wav(path):
            raise RuntimeError(f"Generated fragment is not a valid WAV: {path}")
        samples, rate = read_wav_channels_first(path)
        waveform = torch.from_numpy(samples)
        if sample_rate is None:
            sample_rate, channels = int(rate), int(waveform.shape[0])
        elif int(rate) != sample_rate or int(waveform.shape[0]) != channels:
            raise RuntimeError(f"Inconsistent fragment audio format: {path}")
        tensors.append(waveform)
    joined = torch.cat(tensors, dim=1)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    partial = output_path.with_name(output_path.name + ".partial.wav")
    partial.unlink(missing_ok=True)
    try:
        write_wav_channels_first(partial, joined, int(sample_rate))
        if not valid_wav(partial):
            raise RuntimeError(f"Combined clip failed WAV validation: {partial}")
        os.replace(partial, output_path)
    except Exception:
        partial.unlink(missing_ok=True)
        raise


def combine_chunk_wavs(paths: list[Path], chunk_texts: list[str], output_path: Path, pause_durations: dict[str, int] | None = None) -> None:
    """Join Method B chunks with punctuation-aware pauses, subtracting existing tail silence."""
    if len(paths) != len(chunk_texts):
        raise ValueError("Each generated chunk must have a matching text boundary")
    if len(paths) <= 1:
        combine_wavs(paths, output_path)
        return

    tensors: list[torch.Tensor] = []
    sample_rate: int | None = None
    channels: int | None = None
    for index, path in enumerate(paths):
        if not valid_wav(path):
            raise RuntimeError(f"Generated chunk is not a valid WAV: {path}")
        samples, rate = read_wav_channels_first(path)
        waveform = torch.from_numpy(samples)
        if sample_rate is None:
            sample_rate, channels = int(rate), int(waveform.shape[0])
        elif int(rate) != sample_rate or int(waveform.shape[0]) != channels:
            raise RuntimeError(f"Inconsistent chunk audio format: {path}")
        if index < len(paths) - 1:
            target_ms = punctuation_pause_ms(chunk_texts[index], pause_durations)
            waveform = trim_trailing_silence(waveform, int(rate), keep_ms=80)
            extra_ms = max(0, target_ms - 80)
            if extra_ms:
                silence = torch.zeros(
                    (waveform.shape[0], round(int(rate) * extra_ms / 1000)),
                    dtype=waveform.dtype,
                    device=waveform.device,
                )
                waveform = torch.cat((waveform, silence), dim=1)
        tensors.append(waveform)

    joined = torch.cat(tensors, dim=1)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    partial = output_path.with_name(output_path.name + ".partial.wav")
    partial.unlink(missing_ok=True)
    try:
        write_wav_channels_first(partial, joined, int(sample_rate))
        if not valid_wav(partial):
            raise RuntimeError(f"Combined chunk clip failed WAV validation: {partial}")
        os.replace(partial, output_path)
    except Exception:
        partial.unlink(missing_ok=True)
        raise


def align_and_crop(
    backend: VoxNovelTTSBackend,
    aligner: EnglishCTCAligner,
    source_text: str,
    actor: str,
    language: str,
    raw_path: Path,
    cropped_path: Path,
    audio_id: str,
    fragment_number: int,
    audit_path: Path,
) -> bool:
    # A few short source fragments contain numerals (e.g. "1926" or "P38").
    # The English CTC label set has no digit tokens, so do not drop those
    # characters or fail the full row: synthesize that fragment normally and
    # record that padding/alignment was bypassed for this specific fragment.
    try:
        aligner._normalize(source_text)
    except ValueError as exc:
        backend.generate_fragment(source_text, cropped_path, actor, language, split_sentences=False)
        if not valid_wav(cropped_path):
            raise RuntimeError(f"Normal-synthesis fallback returned an invalid fragment: {cropped_path}")
        write_csv_record(
            audit_path,
            ["audio_id", "fragment_number", "source_fragment", "synthesis_text", "alignment_status",
             "raw_duration_seconds", "crop_duration_seconds", "mean_char_posterior", "aligned_source_chars",
             "source_chars", "padding_after_source_seconds", "raw_audio_path", "raw_audio_retained", "error"],
            {"audio_id": audio_id, "fragment_number": fragment_number, "source_fragment": source_text,
             "synthesis_text": source_text, "alignment_status": "NORMAL_FALLBACK_UNSUPPORTED_SOURCE_CHAR",
             "raw_duration_seconds": "", "crop_duration_seconds": f"{wav_duration(cropped_path):.3f}",
             "mean_char_posterior": "", "aligned_source_chars": "", "source_chars": "",
             "padding_after_source_seconds": "", "raw_audio_path": "", "raw_audio_retained": "no",
             "error": str(exc)},
        )
        return False

    synthesis_text = source_text.rstrip() + " " + PADDING_TEXT
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    # split_sentences=False is essential: the model must synthesize source+padding
    # in one continuous call for the source/padding boundary to be alignable.
    backend.generate_fragment(
        synthesis_text, raw_path, actor, language, split_sentences=False
    )
    aligned = aligner.align_source_end(raw_path, source_text, synthesis_text)
    samples, sample_rate = read_wav_channels_first(raw_path)
    waveform = torch.from_numpy(samples)
    keep_frames = max(1, min(waveform.shape[1], round(aligned.crop_seconds * sample_rate)))
    write_wav_channels_first(cropped_path, waveform[:, :keep_frames], sample_rate)
    if not valid_wav(cropped_path):
        raise RuntimeError(f"Cropped fragment failed WAV validation: {cropped_path}")
    write_csv_record(
        audit_path,
        ["audio_id", "fragment_number", "source_fragment", "synthesis_text", "alignment_status",
         "raw_duration_seconds", "crop_duration_seconds", "mean_char_posterior", "aligned_source_chars",
         "source_chars", "padding_after_source_seconds", "raw_audio_path", "raw_audio_retained", "error"],
        {"audio_id": audio_id, "fragment_number": fragment_number, "source_fragment": source_text,
         "synthesis_text": synthesis_text, "alignment_status": "OK",
         "raw_duration_seconds": f"{aligned.audio_seconds:.3f}",
         "crop_duration_seconds": f"{keep_frames / sample_rate:.3f}",
         "mean_char_posterior": f"{aligned.mean_char_posterior:.4f}",
         "aligned_source_chars": aligned.aligned_source_chars, "source_chars": aligned.source_chars,
         "padding_after_source_seconds": f"{aligned.padding_end_seconds:.3f}",
         "raw_audio_path": "", "raw_audio_retained": "no (deleted after successful crop)", "error": ""},
    )
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--book-csv", type=Path, default=Path("Working_files/Book/book.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("Working_files/generated_audio_clips_incremental"))
    parser.add_argument("--model", default=os.environ.get("VOXNOVEL_TTS_MODEL", "tts_models/multilingual/multi-dataset/xtts_v2"),
                        help="Coqui model identifier when --tts-engine xtts is selected")
    parser.add_argument("--tts-engine", choices=["xtts", "pocket", "kokoro", "openvoice"], default="xtts",
                        help="TTS engine; XTTS remains the default for backwards compatibility")
    parser.add_argument("--tts-python", type=Path, default=None,
                        help="Optional worker interpreter override for Pocket/Kokoro/OpenVoice")
    parser.add_argument("--kokoro-accent", choices=["american", "british", "best"], default="american")
    parser.add_argument("--kokoro-main-per-gender", type=int, default=2)
    parser.add_argument("--kokoro-speed", type=float, default=1.0)
    parser.add_argument("--openvoice-melo-speed", type=float, default=1.0)
    parser.add_argument("--openvoice-melo-speaker", default="EN-US",
                        help="MeloTTS source accent, e.g. EN-US or EN-BR")
    parser.add_argument("--pocket-max-tokens", type=int, default=None,
                        help="Pocket internal chunk size; None uses the pinned model default")
    parser.add_argument("--pocket-teacher-force-previous-chunk", action="store_true",
                        help="Ask Pocket to continue each long-text chunk from the preceding chunk")
    parser.add_argument("--pocket-frames-after-eos", type=int, default=None,
                        help="Optional Pocket frames to render after EOS; default uses model setting")
    parser.add_argument("--language", default="", help="Fallback language if book.csv language is empty (default: en)")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto",
                        help="Use MPS only from native macOS Python; Docker/Colima does not expose Apple MPS.")
    parser.add_argument("--min-pad-words", type=int, default=10,
                        help="Pad each final synthesis chunk with fewer than this many words (default: 10)")
    parser.add_argument("--pause-config", type=Path, default=None, help="Optional JSON file with partial pause-duration overrides")
    parser.add_argument("--max-chunk-tokens", type=int, default=350,
                        help="Maximum exact XTTS tokenizer tokens per chunk (default: 350)")
    parser.add_argument("--no-padding", action="store_true", help="Disable the short-fragment padding/cropping repair")
    parser.add_argument("--max-rows", type=int, default=0, help="Test only the first N rows that need generation")
    parser.add_argument("--only-audio-ids", default="", help="Optional comma-separated audio_id allowlist for a targeted smoke test")
    parser.add_argument(
        "--backfill-chapters-only",
        action="store_true",
        help="Update chapter fields in an existing manifest after verifying every WAV hash; do not load a TTS model or regenerate audio",
    )
    parser.add_argument("--preload-aligner-only", action="store_true", help="Download/load the CTC aligner model, then exit")
    args = parser.parse_args()
    pause_config = load_pause_config(args.pause_config)
    chunk_pauses_ms = pause_config["chunk_pauses_ms"]
    print("Effective pause configuration: " + json.dumps(pause_config, sort_keys=True), flush=True)

    args.book_csv = args.book_csv.resolve()
    args.output_dir = args.output_dir.resolve()
    project_root = Path.cwd().resolve()
    if not args.book_csv.is_file():
        raise FileNotFoundError(f"book.csv not found: {args.book_csv}")
    if args.min_pad_words < 1:
        raise ValueError("--min-pad-words must be at least 1")
    if args.max_chunk_tokens < 1:
        raise ValueError("--max-chunk-tokens must be at least 1")
    if args.kokoro_main_per_gender < 0 or args.kokoro_speed <= 0:
        raise ValueError("--kokoro-main-per-gender must be >=0 and --kokoro-speed must be >0")
    if args.openvoice_melo_speed <= 0:
        raise ValueError("--openvoice-melo-speed must be >0")
    if args.pocket_max_tokens is not None and args.pocket_max_tokens < 1:
        raise ValueError("--pocket-max-tokens must be positive")
    if args.pocket_frames_after_eos is not None and args.pocket_frames_after_eos < 0:
        raise ValueError("--pocket-frames-after-eos must be non-negative")

    df = pd.read_csv(args.book_csv, keep_default_na=False)
    full_book_rows = df.to_dict(orient="records")
    required = {"Text", "Speaker", "audio_id", "voice_actor", "language", "chapter", "chapter_title"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"book.csv missing required columns: {missing}")
    if df.empty:
        raise ValueError("book.csv contains no rows")
    try:
        df["chapter"] = df["chapter"].astype(int)
    except (TypeError, ValueError) as exc:
        raise ValueError("book.csv chapter values must be integers") from exc
    if (df["chapter"] < 1).any():
        raise ValueError("book.csv chapter values must be positive integers")
    df["chapter_title"] = [str(title).strip() or f"Chapter {chapter}" for chapter, title in zip(df["chapter"], df["chapter_title"])]
    if df.audio_id.astype(str).duplicated().any():
        raise ValueError("book.csv contains duplicate audio_id values")
    if args.backfill_chapters_only:
        if args.max_rows or args.only_audio_ids.strip():
            raise ValueError("--backfill-chapters-only applies to the complete book; do not combine it with partial-run options")
        args.output_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = args.output_dir / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"Cannot backfill chapter metadata without an existing manifest: {manifest_path}"
            )
        manifest = load_manifest(manifest_path)
        updated = backfill_manifest_chapter_metadata(
            df.to_dict(orient="records"), manifest["rows"], args.output_dir
        )
        atomic_write_json(manifest_path, manifest)
        print(
            f"Backfilled chapter/chapter_title metadata for {updated} hash-verified WAVs. "
            "No TTS model was loaded and no audio was regenerated.",
            flush=True,
        )
        return 0
    if args.tts_engine in {"pocket", "openvoice", "xtts"} and "voice_assignment_engine" in df.columns:
        assigned_engines = {
            str(value).strip()
            for value in df["voice_assignment_engine"].tolist()
            if str(value).strip()
        }
        if assigned_engines and assigned_engines != {args.tts_engine}:
            raise ValueError(
                "book.csv voice assignments were prepared for "
                f"{', '.join(sorted(assigned_engines))}, not {args.tts_engine}. "
                "Run assign_voices.py --tts-engine "
                f"{args.tts_engine} before audio generation."
            )
        if assigned_engines and any(
            not str(value).strip() for value in df["voice_assignment_engine"].tolist()
        ):
            raise ValueError(
                "book.csv has incomplete voice_assignment_engine metadata. "
                "Run assign_voices.py again to assign every row."
            )
    if args.only_audio_ids.strip():
        wanted = {value.strip() for value in args.only_audio_ids.split(",") if value.strip()}
        found = set(df.audio_id.astype(str)) & wanted
        missing_ids = sorted(wanted - found)
        if missing_ids:
            raise ValueError("Unknown --only-audio-ids: " + ", ".join(missing_ids))
        df = df[df.audio_id.astype(str).isin(wanted)].copy()
    is_xtts_engine = args.tts_engine == "xtts"
    if is_xtts_engine:
        # Import Coqui only for the XTTS route. Other engines run in isolated workers.
        from voxnovel_xtts_backend import VoxNovelTTSBackend
    is_xtts_model = is_xtts_engine and "xtts" in args.model.lower()
    if is_xtts_engine and not args.no_padding and not is_xtts_model:
        raise ValueError("Short-clip padding/cropping is implemented only for XTTS models")
    if args.tts_engine in {"pocket", "openvoice"} and args.device in {"mps", "cuda"}:
        raise ValueError(f"{args.tts_engine} currently runs on CPU; select --device auto or cpu")
    if args.tts_engine == "kokoro" and args.device == "cuda":
        raise ValueError("The configured Kokoro environment supports CPU/MPS, not CUDA")

    if args.device == "auto" and args.tts_engine == "kokoro":
        mps_backend = getattr(getattr(torch, "backends", None), "mps", None)
        device = torch.device("mps" if mps_backend is not None and mps_backend.is_available() else "cpu")
    elif args.device == "auto" and args.tts_engine in {"pocket", "openvoice"}:
        device = torch.device("cpu")
    elif args.device == "auto":
        device = choose_device()
    elif args.device == "cpu":
        device = torch.device("cpu")
    elif args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested, but torch.cuda.is_available() is false")
        device = torch.device("cuda")
    elif args.device == "mps":
        mps_backend = getattr(getattr(torch, "backends", None), "mps", None)
        if mps_backend is None or not mps_backend.is_available():
            raise RuntimeError("--device mps requested, but torch.backends.mps.is_available() is false")
        device = torch.device("mps")

    configure_cpu_threads()
    ensure_nltk_punkt()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / "manifest.json"
    manifest = load_manifest(manifest_path)
    manifest_rows: dict[str, Any] = manifest["rows"]
    work_root = args.output_dir / ".work"
    stale_root = args.output_dir / ".stale"
    audit_path = args.output_dir / "padding_alignment.csv"
    errors_path = args.output_dir / "generation_errors.csv"

    if args.preload_aligner_only:
        if not is_xtts_model:
            raise ValueError("--preload-aligner-only is only available for XTTS models")
        if args.no_padding:
            raise ValueError("--preload-aligner-only cannot be combined with --no-padding")
        print(f"Loading CTC aligner on {device}; first load may download its checkpoint.", flush=True)
        EnglishCTCAligner(device)
        print("CTC aligner loaded successfully.", flush=True)
        return 0

    # Validate actors before loading the expensive TTS model.
    actors = sorted(set(df.voice_actor.astype(str).str.strip()))
    actors = [a for a in actors if a]
    if not actors:
        raise ValueError("No voice_actor values in book.csv")

    # Honour explicit per-engine rejections before loading any TTS model.
    # This permits deliberate manual use of still-pending train* originals, but
    # blocks profiles the user has rejected or that failed a generation test.
    if args.tts_engine in {"pocket", "openvoice", "xtts"}:
        voice_profiles = load_voice_profiles(project_root)
        rejected = rejected_profiles_for_engine(voice_profiles, args.tts_engine)
        assignment_issues = voice_assignment_issues(
            voice_profiles, actors, args.tts_engine
        )
        if assignment_issues:
            detail = "; ".join(
                f"{actor}: {reason}" for actor, reason in sorted(assignment_issues.items())
            )
            raise ValueError(
                f"book.csv contains voice_actor values that are not usable for "
                f"{args.tts_engine}: {detail}. Replace them with engine-approved library "
                "profiles (for example, ears-p004) or a non-rejected explicit train* original."
            )

        # Delete old reference-cloned WAVs for rejected actors from this active
        # build, irrespective of which cloned engine produced them. The manifest
        # entries are invalidated before processing edited book.csv rows; Kokoro
        # outputs and files belonging to other actors are left untouched.
        invalidated = invalidate_rejected_voice_audio(
            args.output_dir, manifest_rows, args.tts_engine, rejected
        )
        if invalidated:
            atomic_write_json(manifest_path, manifest)
            deleted = sum(item["deleted"] == "yes" for item in invalidated)
            print(
                f"Removed {deleted} existing WAV(s) generated with rejected voices "
                f"before the {args.tts_engine} rerender; invalidated {len(invalidated)} manifest row(s).",
                flush=True,
            )

    ref_hashes: dict[str, list[dict[str, str]]] = {}
    kokoro_assignments: dict[str, dict[str, str]] = {}
    if is_xtts_engine:
        probe = VoxNovelTTSBackend(args.model, device, project_root)
        missing_voices: list[str] = []
        for actor in actors:
            try:
                refs = probe.reference_files(actor)
                if not refs:
                    missing_voices.append(actor)
                    continue
                ref_hashes[actor] = [{"path": Path(r).name, "sha256": sha256_file(Path(r))} for r in refs]
            except Exception:
                missing_voices.append(actor)
        if missing_voices:
            raise FileNotFoundError(
                "Missing voice sample(s) for: " + ", ".join(missing_voices) +
                ". Each voice_actor must have at least one .wav/.mp3 under tortoise/voices/<voice_actor>/."
            )
        del probe
        backend = VoxNovelTTSBackend(args.model, device, project_root)
    else:
        backend = None
        if args.tts_engine in {"pocket", "openvoice"}:
            ref_hashes = collect_reference_hashes(project_root, actors)
        if args.tts_engine == "kokoro":
            kokoro_assignments = assign_kokoro_voices(
                full_book_rows, accent=args.kokoro_accent,
                main_per_gender=args.kokoro_main_per_gender,
            )
            missing_assignments = sorted(set(actors) - set(kokoro_assignments))
            if missing_assignments:
                raise ValueError("Missing gender-safe Kokoro voice assignment(s): " + ", ".join(missing_assignments))
    model_label = args.model if is_xtts_engine else args.tts_engine
    if is_xtts_engine:
        engine_versions = {
            "TTS": importlib.metadata.version("TTS"),
            "torch": torch.__version__,
            "torchaudio": torchaudio.__version__,
            "transformers": importlib.metadata.version("transformers"),
            "numpy": np.__version__,
            "soundfile": importlib.metadata.version("soundfile"),
        }
        engine_script_hash = hash_payload({
            "incremental": LEGACY_INCREMENTAL_RENDERER_SHA256,
            "audio_io": engine_sha256_file(project_root / "voxnovel_audio_io.py"),
            "xtts_backend": engine_sha256_file(project_root / "voxnovel_xtts_backend.py"),
        })
    else:
        engine_versions = inspect_worker_environment(project_root, args.tts_engine, args.tts_python)
        engine_script_hash = hash_payload({
            "adapter": engine_sha256_file(project_root / "voxnovel_tts_engine.py"),
            "worker": engine_sha256_file(project_root / "voxnovel_tts_worker.py"),
            "incremental": LEGACY_INCREMENTAL_RENDERER_SHA256,
            "audio_io": engine_sha256_file(project_root / "voxnovel_audio_io.py"),
        })
    aligner: EnglishCTCAligner | None = None
    is_xtts = is_xtts_model
    queue: list[tuple[int, pd.Series, Path, str, str, list[str], list[int], list[bool]]] = []
    valid_skipped = 0
    stale_clips = 0
    for index, row in df.iterrows():
        audio_id = str(row.audio_id).strip()
        chapter = int(row.chapter)
        chapter_title = str(row.chapter_title).strip() or f"Chapter {chapter}"
        filename = safe_audio_filename(audio_id)
        output_path = args.output_dir / filename
        text = clean_text(row.Text)
        actor = str(row.voice_actor).strip()
        language = str(row.language).strip() or args.language or "en"
        # Rows containing only punctuation/formatting (or blank text) have no
        # speech to synthesize. They still receive a short silent WAV below so
        # every book.csv audio_id retains a corresponding output file.
        if is_xtts:
            token_counter = lambda value, _actor=actor, _language=language: backend.count_xtts_tokens(
                value, _actor, _language
            )[0]
            if text:
                _, hard_limit = backend.count_xtts_tokens(text, actor, language)
            else:
                hard_limit = 402
            effective_cap = min(args.max_chunk_tokens, hard_limit - 1)
            if effective_cap < 1:
                raise RuntimeError(f"Invalid XTTS hard token limit: {hard_limit}")
            char_limit = backend.xtts_char_limit(actor, language)
            sentences = merge_punctuation_fragments(sent_tokenize(text))
            fragments = greedy_token_chunks(
                sentences, token_counter, effective_cap, max_chars=char_limit
            )
            chunk_token_counts = [token_counter(fragment) for fragment in fragments]
            chunk_char_counts = [len(fragment.strip()) for fragment in fragments]
            if any(count >= hard_limit for count in chunk_token_counts):
                raise RuntimeError(f"XTTS chunk reached hard token limit {hard_limit} for {audio_id}")
            if any(count > char_limit for count in chunk_char_counts):
                raise RuntimeError(f"XTTS chunk exceeded character limit {char_limit} for {audio_id}")
            padding_decisions = [
                padded_text_if_fits(fragment, PADDING_TEXT, token_counter, effective_cap, max_chars=char_limit)
                for fragment in fragments
            ]
            padding_token_counts = [decision[2] for decision in padding_decisions]
            padding_fits = [decision[1] for decision in padding_decisions]
            padding_char_counts = [
                len((f"{fragment.rstrip()} {PADDING_TEXT.strip()}").strip()) if fits else len(fragment.strip())
                for fragment, fits in zip(fragments, padding_fits)
            ]
        else:
            fragments = row_fragments(text)
            chunk_token_counts = []
            chunk_char_counts = []
            padding_token_counts = []
            padding_char_counts = []
            padding_fits = [True] * len(fragments)
            hard_limit = 0
            effective_cap = 0
            char_limit = 0
        payload = {
            "audio_id": audio_id, "text": text, "voice_actor": actor, "language": language,
            "tts_engine": args.tts_engine, "model": model_label, "device": str(device),
            "engine_adapter_version": ENGINE_ADAPTER_VERSION,
            "engine_worker_sha256": engine_script_hash,
            "engine_runtime_versions": engine_versions,
            "engine_parameters": {
                "kokoro_accent": args.kokoro_accent if args.tts_engine == "kokoro" else None,
                "kokoro_main_per_gender": args.kokoro_main_per_gender if args.tts_engine == "kokoro" else None,
                "kokoro_speed": args.kokoro_speed if args.tts_engine == "kokoro" else None,
                "openvoice_melo_speed": args.openvoice_melo_speed if args.tts_engine == "openvoice" else None,
                "kokoro_voice": kokoro_assignments.get(actor, {}).get("voice_id"),
                "openvoice_melo_speaker": args.openvoice_melo_speaker if args.tts_engine == "openvoice" else None,
                "pocket_max_tokens": args.pocket_max_tokens if args.tts_engine == "pocket" else None,
                "pocket_teacher_force_previous_chunk": args.pocket_teacher_force_previous_chunk if args.tts_engine == "pocket" else None,
                "pocket_frames_after_eos": args.pocket_frames_after_eos if args.tts_engine == "pocket" else None,
            },
            "padding_enabled": is_xtts and not args.no_padding,
            "min_pad_words": args.min_pad_words if is_xtts else None,
            "padding_text": PADDING_TEXT if is_xtts and not args.no_padding else "",
            "crop_tail_seconds": CROP_TAIL_SECONDS if is_xtts and not args.no_padding else None,
            "chunking_strategy": "method_b_xtts" if is_xtts else "sentence_fragments_with_engine_internal_chunking",
            "max_chunk_tokens": effective_cap if is_xtts else None,
            "hard_token_limit": hard_limit if is_xtts else None,
            "max_chunk_chars": char_limit if is_xtts else None,
            "chunk_token_counts": chunk_token_counts,
            "chunk_char_counts": chunk_char_counts,
            "padding_token_counts": padding_token_counts,
            "padding_char_counts": padding_char_counts,
            "pause_policy": "punctuation_aware_v1" if is_xtts else "punctuation_aware_external_v1",
            **({"chunk_pauses_ms": chunk_pauses_ms} if (not is_xtts or chunk_pauses_ms != DEFAULT_PAUSES["chunk_pauses_ms"]) else {}),
            "reference_files": ref_hashes.get(actor, []),
            "kokoro_assignment": kokoro_assignments.get(actor, {}),
        }
        fingerprint = hash_payload(payload)
        old = manifest_rows.get(audio_id, {})
        if (old.get("status") == "generated" and old.get("fingerprint") == fingerprint
                and output_path.is_file() and valid_wav(output_path)
                and old.get("wav_sha256") == sha256_file(output_path)):
            # Backfill chapter metadata into manifests created before this
            # column contract, without rerendering otherwise valid WAVs.
            metadata_changed = (
                old.get("chapter") != chapter
                or old.get("chapter_title") != chapter_title
            )
            old["chapter"] = chapter
            old["chapter_title"] = chapter_title
            if metadata_changed:
                atomic_write_json(manifest_path, manifest)
            valid_skipped += 1
            continue
        if output_path.exists():
            stale_clips += 1
            stale_root.mkdir(parents=True, exist_ok=True)
            archive = stale_root / f"{int(time.time())}_{filename}"
            os.replace(output_path, archive)
        queue.append((index, row, output_path, fingerprint, language, fragments, chunk_token_counts, padding_fits))

    print(f"Rows in book.csv: {len(df)}")
    print(f"Valid manifest-matched WAVs skipped: {valid_skipped}")
    print(f"Existing untracked/stale WAVs moved aside: {stale_clips}")
    print(f"Rows queued for generation: {len(queue)}")
    print(f"TTS engine: {args.tts_engine}; model: {model_label}; device: {device}; "
          f"padding: {'off' if (args.no_padding or not is_xtts) else f'<{args.min_pad_words} words'}")
    if is_xtts:
        print(f"XTTS Method B: greedy sentence grouping; cap {args.max_chunk_tokens} tokens / {char_limit} characters; split_sentences=False")
    if args.max_rows > 0:
        queue = queue[:args.max_rows]
        print(f"Test limit enabled: generating at most {len(queue)} rows")
    if not queue:
        print("Nothing to generate.")
        return 0

    # Load CTC alignment only if at least one queued fragment actually needs padding.
    needs_aligner = is_xtts and not args.no_padding and any(
        count_words(fragment) < args.min_pad_words and padding_fits[position]
        for _, _, _, _, _, fragments, _, padding_fits in queue
        for position, fragment in enumerate(fragments)
    )
    if needs_aligner:
        print("Loading English wav2vec2 CTC aligner for padded fragments...", flush=True)
        aligner = EnglishCTCAligner(device)
    if backend is not None:
        backend.prepare_special_voice_lists(set(actors))

    external_worker: JsonlTTSWorker | None = None
    if queue and not is_xtts_engine:
        queued_actors = sorted({str(item[1].voice_actor).strip() for item in queue})
        voice_assets = prepare_reference_assets(
            project_root, queued_actors,
            work_root / "tts_engine_references" / args.tts_engine,
            args.tts_engine,
        )
        external_worker = JsonlTTSWorker(
            project_root, args.tts_engine, str(device), voice_assets,
            kokoro_assignments=kokoro_assignments,
            python=args.tts_python,
            kokoro_speed=args.kokoro_speed,
            melo_speaker=args.openvoice_melo_speaker,
            openvoice_speed=args.openvoice_melo_speed,
            pocket_max_tokens=args.pocket_max_tokens,
            pocket_teacher_force_previous_chunk=args.pocket_teacher_force_previous_chunk,
            pocket_frames_after_eos=args.pocket_frames_after_eos,
        )
        atexit.register(external_worker.close, True)
        print(f"External worker ready: {external_worker.info}", flush=True)

    errors = 0
    reused_fragments_total = 0
    generated_fragments_total = 0
    started = time.time()
    for index, row, output_path, fingerprint, language, fragments, chunk_token_counts, padding_fits in tqdm(queue, desc="Rendering clips"):
        audio_id = str(row.audio_id).strip()
        actor = str(row.voice_actor).strip()
        # The render queue is processed after the row-preparation loop. Re-read
        # chapter metadata from this queued row rather than retaining the last
        # chapter/chapter_title values from the earlier loop.
        chapter = int(row.chapter)
        chapter_title = str(row.chapter_title).strip() or f"Chapter {chapter}"
        work_identity = {
            "audio_id": audio_id,
            "fingerprint": fingerprint,
            "fragments": list(fragments),
        }
        previous_entry = manifest_rows.get(audio_id, {})
        row_work = find_resumable_fragment_work_dir(
            work_root, audio_id, previous_entry, work_identity
        )
        if row_work is None:
            row_work = work_root / audio_id
            if row_work.exists():
                # Preserve a non-matching prior attempt; never delete it.
                row_work = work_root / f"{audio_id}_{int(time.time() * 1000)}"
            row_work.mkdir(parents=True, exist_ok=True)
            write_fragment_work_metadata(row_work, work_identity)

        fragment_paths: list[Path] = []
        padded_count = 0
        unpadded_fallback_count = 0
        try:
            for number, fragment in enumerate(fragments, start=1):
                fragment_path = row_work / f"part_{number:03d}.wav"
                if fragment_path.is_file() and valid_wav(fragment_path):
                    # Reuse completed fragments from an identity-matched prior attempt.
                    fragment_paths.append(fragment_path)
                    reused_fragments_total += 1
                    continue

                if is_xtts and not args.no_padding and count_words(fragment) < args.min_pad_words and padding_fits[number - 1]:
                    assert aligner is not None
                    raw_path = row_work / "untrimmed" / f"part_{number:03d}_padded.wav"
                    was_padded = align_and_crop(backend, aligner, fragment, actor, language, raw_path,
                                                 fragment_path, audio_id, number, audit_path)
                    if was_padded:
                        padded_count += 1
                    else:
                        unpadded_fallback_count += 1
                else:
                    if is_xtts_engine:
                        assert backend is not None
                        backend.generate_fragment(
                            fragment, fragment_path, actor, language,
                            split_sentences=False if is_xtts else True,
                        )
                    else:
                        assert external_worker is not None
                        external_worker.synthesize(
                            fragment, actor, language, fragment_path,
                            kokoro_voice=kokoro_assignments.get(actor, {}).get("voice_id"),
                        )
                    if not valid_wav(fragment_path):
                        raise RuntimeError(f"TTS returned an invalid fragment: {fragment_path}")
                fragment_paths.append(fragment_path)
                generated_fragments_total += 1
            if fragment_paths:
                combine_chunk_wavs(fragment_paths, fragments, output_path, chunk_pauses_ms)
            else:
                # Preserve the one-WAV-per-row contract without asking XTTS to
                # pronounce formatting markers or an empty transcript.
                write_silent_wav(output_path)
            if not valid_wav(output_path):
                raise RuntimeError(f"Generated row WAV failed validation: {output_path}")
            clip_hash = sha256_file(output_path)
            entry = {
                "status": "generated", "fingerprint": fingerprint, "wav_sha256": clip_hash,
                "file": output_path.name, "duration_seconds": round(wav_duration(output_path), 3),
                "voice_actor": actor, "language": language, "text": clean_text(row.Text),
                "chapter": chapter, "chapter_title": chapter_title,
                "fragments": len(fragments), "chunk_token_counts": chunk_token_counts,
                "chunk_char_counts": chunk_char_counts,
                "chunking_strategy": "method_b_xtts" if is_xtts else "sentence_fragments_with_engine_internal_chunking",
                "padded_fragments": padded_count,
                "unpadded_fallback_fragments": unpadded_fallback_count,
                "silent_placeholder": not bool(fragments),
                "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "tts_engine": args.tts_engine, "model": model_label, "device": str(device),
                "engine_runtime_versions": engine_versions,
                "engine_worker": external_worker.info if external_worker is not None else {},
            }
            manifest_rows[audio_id] = entry
            atomic_write_json(manifest_path, manifest)
            shutil.rmtree(row_work, ignore_errors=True)
        except Exception as exc:
            errors += 1
            manifest_rows[audio_id] = {
                "status": "failed", "fingerprint": fingerprint, "voice_actor": actor,
                "language": language, "text": clean_text(row.Text),
                "chapter": chapter, "chapter_title": chapter_title, "error": str(exc),
                "failed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "work_directory": str(row_work),
                "tts_engine": args.tts_engine, "model": model_label, "device": str(device),
            }
            atomic_write_json(manifest_path, manifest)
            write_csv_record(errors_path, ["audio_id", "csv_row", "voice_actor", "error", "work_directory"],
                             {"audio_id": audio_id, "csv_row": index, "voice_actor": actor,
                              "error": repr(exc), "work_directory": str(row_work)})
            print(f"\nFAILED {audio_id} ({actor}): {exc}", file=sys.stderr, flush=True)
            # Continue to later rows. Rerunning the command retries every failed row.

    if external_worker is not None:
        external_worker.close()
        external_worker = None

    elapsed = time.time() - started
    generated_now = sum(1 for item in manifest_rows.values() if item.get("status") == "generated")
    failed_total = sum(1 for item in manifest_rows.values() if item.get("status") == "failed")
    print(f"\nRun complete in {elapsed:.1f}s. Newly failed rows: {errors}; failed rows in manifest: {failed_total}.")
    print(f"Fragments reused: {reused_fragments_total}; fragments newly generated: {generated_fragments_total}.")
    print(f"Generated/manifest-complete clips: {generated_now}; skipped valid clips this run: {valid_skipped}.")
    print(f"Clips: {args.output_dir}")
    print(f"Manifest: {manifest_path}")
    if errors:
        print("Rerun the same command to retry failed rows; completed rows remain skipped.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrupted. Each completed clip and manifest entry is already saved; rerun to continue.", file=sys.stderr)
        raise SystemExit(130)
