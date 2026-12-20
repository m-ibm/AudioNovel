#!/usr/bin/env python3
"""Run the complete EPUB-to-M4B VoxNovel pipeline in explicit, resumable phases.

The orchestrator delegates each phase to its standalone script. It does not
reimplement extraction, ModernBookNLP, CSV export, voice assignment, synthesis
or assembly.
"""
from __future__ import annotations

import argparse
import csv
import shlex
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parent


def epub_metadata(path: Path) -> tuple[str | None, str | None]:
    """Read EPUB title/creator metadata without depending on Calibre or EbookLib."""
    try:
        with zipfile.ZipFile(path) as archive:
            container = ET.fromstring(archive.read("META-INF/container.xml"))
            rootfile = next(
                node for node in container.iter()
                if node.tag.rsplit("}", 1)[-1].lower() == "rootfile"
                and node.attrib.get("full-path")
            )
            package_path = rootfile.attrib["full-path"]
            package = ET.fromstring(archive.read(package_path))
    except (OSError, zipfile.BadZipFile, KeyError, StopIteration, ET.ParseError):
        return None, None

    values: dict[str, list[str]] = {"title": [], "creator": []}
    for node in package.iter():
        local = node.tag.rsplit("}", 1)[-1].lower()
        if local in values and node.text and node.text.strip():
            values[local].append(" ".join(node.text.split()))
    return (
        values["title"][0] if values["title"] else None,
        values["creator"][0] if values["creator"] else None,
    )


def resolve_interpreter(value: str, root: Path, label: str) -> str:
    candidate = Path(value).expanduser()
    if candidate.is_file():
        return str(candidate.resolve())
    root_candidate = root / candidate
    if root_candidate.is_file():
        return str(root_candidate.resolve())
    found = shutil.which(value)
    if found:
        return found
    raise FileNotFoundError(f"Could not find {label} Python interpreter: {value}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("epub", type=Path, help="Source EPUB")

    parser.add_argument("--chapter-text", type=Path, default=Path("Working_files/Book/Chapter_Book.txt"))
    parser.add_argument("--modernbooknlp-dir", type=Path, default=Path("Working_files/ModernBookNLP"))
    parser.add_argument("--book-id", default="Book")
    parser.add_argument("--book-csv", type=Path, default=Path("Working_files/Book/book.csv"))
    parser.add_argument("--clips-dir", type=Path, default=Path("Working_files/generated_audio_clips_incremental"))
    parser.add_argument("--audiobook-dir", type=Path, default=Path("output_audiobook"))

    parser.add_argument("--phase1-python", default=sys.executable,
                        help="Python interpreter for EPUB extraction and CSV export (default: this interpreter)")
    parser.add_argument("--modernbooknlp-python", default=sys.executable,
                        help="Python interpreter with ModernBookNLP installed (default: this interpreter)")
    parser.add_argument("--tts-python", default=None,
                        help="Python interpreter for assignment, rendering and assembly; defaults to the repository XTTS venv when present")
    parser.add_argument("--ebook-convert", default="ebook-convert", help="Calibre ebook-convert executable")
    parser.add_argument("--model-path", type=Path, default=None,
                        help="Optional ModernBookNLP model cache path; otherwise the ModernBookNLP script default is used")
    parser.add_argument("--pipeline", default="entity,quote,supersense,event,coref")
    parser.add_argument("--booknlp-model", choices=("big", "small"), default="big")
    parser.add_argument("--model-params-json", default="{}",
                        help="Additional ModernBookNLP constructor parameters as a JSON object")

    parser.add_argument("--language", default="en", help="Language written to book.csv and used as the renderer fallback")
    parser.add_argument("--gender-override", action="append", default=[], metavar="SPEAKER=GENDER",
                        help="Override inferred gender while exporting book.csv; repeatable")
    parser.add_argument("--voice-override", action="append", default=[], metavar="SPEAKER=PROFILE_ID",
                        help="Manual voice assignment; repeatable")
    parser.add_argument("--speaker-alias", action="append", default=[], metavar="ALIAS=CANONICAL",
                        help="Merge Speaker labels for voice assignment; repeatable")
    parser.add_argument("--unresolved-voice-profile", default=None,
                        help="Optional approved profile ID assigned to every UNKNOWN_* speaker label")
    parser.add_argument("--force-voice-assignment", action="store_true",
                        help="Rebuild all speaker mappings, ignoring existing voice_actor values")
    parser.add_argument("--tts-engine", choices=("xtts", "pocket", "kokoro", "openvoice"), default="pocket")
    parser.add_argument("--pocket-priority", choices=("user_rating", "machine_quality"), default="user_rating")
    parser.add_argument("--pocket-machine-quality-csv", type=Path, default=Path("voice_library/pocket_machine_quality.csv"))

    parser.add_argument("--model", default="tts_models/multilingual/multi-dataset/xtts_v2",
                        help="XTTS model identifier (used when --tts-engine xtts)")
    parser.add_argument("--kokoro-accent", choices=("american", "british", "best"), default="american")
    parser.add_argument("--kokoro-main-per-gender", type=int, default=2)
    parser.add_argument("--kokoro-speed", type=float, default=1.0)
    parser.add_argument("--openvoice-melo-speaker", default="EN-US")
    parser.add_argument("--openvoice-melo-speed", type=float, default=1.0)
    parser.add_argument("--pocket-max-tokens", type=int, default=None)
    parser.add_argument("--pocket-frames-after-eos", type=int, default=None)
    parser.add_argument("--pocket-teacher-force-previous-chunk", action="store_true")
    parser.add_argument("--worker-python", type=Path, default=None,
                        help="Optional worker interpreter passed through to voxnovel_incremental.py")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--min-pad-words", type=int, default=10)
    parser.add_argument("--max-chunk-tokens", type=int, default=350)
    parser.add_argument("--pause-config", type=Path, default=None)
    parser.add_argument("--no-padding", action="store_true")
    parser.add_argument("--max-rows", type=int, default=0,
                        help="Render only the first N rows needing generation; partial runs must skip assembly")
    parser.add_argument("--only-audio-ids", default="",
                        help="Optional comma-separated allowlist passed to the incremental renderer")

    parser.add_argument("--title", default=None, help="Audiobook title; defaults to the EPUB title metadata")
    parser.add_argument("--author", default=None, help="Audiobook author; defaults to the EPUB creator metadata")
    cover_group = parser.add_mutually_exclusive_group()
    cover_group.add_argument("--cover-image", type=Path, help="Cover image to embed instead of extracting it from the EPUB")
    cover_group.add_argument("--no-cover", action="store_true", help="Do not extract or embed a cover image")
    parser.add_argument("--allow-missing-manifest", action="store_true",
                        help="Pass through to the assembler; skips manifest state/hash checks")

    parser.add_argument("--typo-correction-command", default=None,
                        help="Optional Phase 1 command containing {input} and {output} placeholders")
    parser.add_argument("--verify-against", type=Path, default=None,
                        help="Optional byte-for-byte Phase 1 reference; cannot be combined with typo correction")
    parser.add_argument("--keep-intermediates", action="store_true")

    parser.add_argument("--skip-text-extraction", action="store_true", help="Reuse an existing Chapter_Book.txt")
    parser.add_argument("--skip-modernbooknlp", action="store_true", help="Reuse existing ModernBookNLP artifacts")
    parser.add_argument("--skip-csv-export", action="store_true", help="Reuse an existing book.csv")
    parser.add_argument("--skip-voice-assignment", action="store_true", help="Use the existing book.csv voice_actor values")
    parser.add_argument("--skip-audio-generation", action="store_true", help="Reuse existing WAVs and manifest")
    parser.add_argument("--skip-assembly", action="store_true", help="Stop after generation or validation")
    parser.add_argument("--dry-run", action="store_true", help="Print the complete command sequence without running it")
    return parser.parse_args()


def absolute(root: Path, path: Path) -> Path:
    return path.expanduser().resolve() if path.is_absolute() else (root / path).resolve()


def run_stage(label: str, command: Sequence[str], root: Path, dry_run: bool) -> None:
    print(f"\n=== {label} ===", flush=True)
    print(shlex.join([str(part) for part in command]), flush=True)
    if not dry_run:
        subprocess.run([str(part) for part in command], cwd=root, check=True)


def read_unknown_speakers(book_csv: Path) -> list[str]:
    with book_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "Speaker" not in reader.fieldnames:
            raise RuntimeError(f"Prepared CSV has no Speaker column: {book_csv}")
        speakers = {
            str(row.get("Speaker", "") or "").strip()
            for row in reader
            if str(row.get("Speaker", "") or "").strip().startswith("UNKNOWN_")
        }
    return sorted(speakers)


def main() -> int:
    args = parse_args()
    root = ROOT
    epub = absolute(root, args.epub)
    if not epub.is_file():
        raise FileNotFoundError(f"Source EPUB does not exist: {epub}")
    if not args.book_id or any(char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-" for char in args.book_id):
        raise ValueError("--book-id may contain only letters, digits, underscore, period and hyphen")
    if epub.suffix.casefold() != ".epub":
        raise ValueError(f"Expected an .epub input, got: {epub.name}")
    if args.verify_against and args.typo_correction_command:
        raise ValueError("--verify-against cannot be combined with --typo-correction-command")
    if args.max_rows < 0:
        raise ValueError("--max-rows must be zero (unlimited) or a positive integer")
    if args.max_rows and not args.skip_assembly:
        raise ValueError("A --max-rows partial generation must use --skip-assembly")
    if args.only_audio_ids and not args.skip_assembly:
        raise ValueError("A targeted --only-audio-ids run must use --skip-assembly")
    if args.skip_voice_assignment and not args.skip_audio_generation:
        raise ValueError("--skip-voice-assignment requires --skip-audio-generation; synthesis needs voice_actor assignments")
    if args.skip_audio_generation and not args.skip_voice_assignment:
        raise ValueError("--skip-audio-generation requires --skip-voice-assignment so existing voice mappings are preserved")
    if args.skip_audio_generation and not args.skip_csv_export and not args.skip_assembly:
        raise ValueError("To assemble existing clips, also pass --skip-csv-export so book.csv remains the version used to generate them")
    if args.pocket_priority == "machine_quality" and args.tts_engine != "pocket":
        raise ValueError("--pocket-priority machine_quality is valid only with --tts-engine pocket")
    if args.tts_engine == "kokoro" and (args.voice_override or args.unresolved_voice_profile):
        raise ValueError("Kokoro uses preset voices, not voice-library profile overrides; use --gender-override instead")
    if args.skip_assembly and args.allow_missing_manifest:
        print("Note: --allow-missing-manifest has no effect because assembly is skipped.")

    phase1_python = resolve_interpreter(args.phase1_python, root, "Phase 1")
    modern_python = resolve_interpreter(args.modernbooknlp_python, root, "ModernBookNLP")
    default_tts_python = root / "tts_comparison/.venvs/xtts/bin/python"
    tts_value = args.tts_python or (str(default_tts_python) if default_tts_python.is_file() else sys.executable)
    tts_python = resolve_interpreter(tts_value, root, "TTS")

    chapter_text = absolute(root, args.chapter_text)
    modern_dir = absolute(root, args.modernbooknlp_dir)
    book_csv = absolute(root, args.book_csv)
    clips_dir = absolute(root, args.clips_dir)
    audiobook_dir = absolute(root, args.audiobook_dir)
    model_path = absolute(root, args.model_path) if args.model_path else None
    pause_config = absolute(root, args.pause_config) if args.pause_config else None
    pocket_quality_csv = absolute(root, args.pocket_machine_quality_csv)
    worker_python = absolute(root, args.worker_python) if args.worker_python else None

    epub_title, epub_author = epub_metadata(epub)
    title = args.title or epub_title or epub.stem
    author = args.author or epub_author or "Unknown Author"

    phase1 = root / "epub_to_txt.py"
    phase2 = root / "modernbooknlp_process.py"
    phase3 = root / "modernbooknlp_to_csv.py"
    assign = root / "assign_voices.py"
    assign_kokoro = root / "assign_kokoro_voices.py"
    renderer = root / "voxnovel_incremental.py"
    assembler = root / "assemble_voxnovel_incremental.py"
    chapter_generator = root / "generate_chapters.py"
    for script in (phase1, phase2, phase3, chapter_generator, assign, assign_kokoro, renderer, assembler):
        if not script.is_file():
            raise FileNotFoundError(f"Pipeline script not found: {script}")

    if not args.skip_text_extraction:
        command = [phase1_python, str(phase1), str(epub), "--output", str(chapter_text),
                   "--ebook-convert", args.ebook_convert]
        if args.typo_correction_command:
            command += ["--typo-correction-command", args.typo_correction_command]
        if args.verify_against:
            command += ["--verify-against", str(absolute(root, args.verify_against))]
        if args.keep_intermediates:
            command.append("--keep-intermediates")
        run_stage("Phase 1: EPUB -> Chapter_Book.txt", command, root, args.dry_run)
    elif not args.dry_run and not chapter_text.is_file():
        raise FileNotFoundError(f"--skip-text-extraction requested but file is missing: {chapter_text}")

    if not args.skip_modernbooknlp:
        command = [modern_python, str(phase2), "--input", str(chapter_text),
                   "--epub", str(epub),
                   "--output", str(modern_dir), "--book-id", args.book_id,
                   "--pipeline", args.pipeline, "--model", args.booknlp_model,
                   "--model-params-json", args.model_params_json]
        if model_path:
            command += ["--model-path", str(model_path)]
        run_stage("Phase 2: ModernBookNLP analysis", command, root, args.dry_run)
    elif not args.dry_run:
        required = [
            modern_dir / f"{args.book_id}.{suffix}"
            for suffix in ("tokens", "entities", "quotes")
        ]
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            raise FileNotFoundError("--skip-modernbooknlp requested but output files are missing: " + ", ".join(missing))

    if not args.skip_csv_export:
        command = [phase1_python, str(phase3),
                   "--modernbooknlp-dir", str(modern_dir), "--book-id", args.book_id,
                   "--input-text", str(chapter_text),
                   "--output", str(book_csv), "--language", args.language]
        for value in args.gender_override:
            command += ["--gender-override", value]
        run_stage("Phase 3: ModernBookNLP artifacts -> book.csv", command, root, args.dry_run)
    elif not args.dry_run and not book_csv.is_file():
        raise FileNotFoundError(f"--skip-csv-export requested but CSV is missing: {book_csv}")

    if not args.skip_voice_assignment:
        if args.tts_engine == "kokoro":
            command = [tts_python, str(assign_kokoro), "--book-csv", str(book_csv)]
            for value in args.speaker_alias:
                command += ["--alias", value]
            run_stage("Phase 4: Prepare Kokoro preset actor identities", command, root, args.dry_run)
        else:
            command = [tts_python, str(assign), "--tts-engine", args.tts_engine, "--book-csv", str(book_csv)]
            if args.tts_engine == "pocket":
                command += ["--pocket-priority", args.pocket_priority]
                if args.pocket_priority == "machine_quality":
                    command += ["--pocket-machine-quality-csv", str(pocket_quality_csv)]
            if args.force_voice_assignment:
                command.append("--force")
            for value in args.voice_override:
                command += ["--override", value]
            for value in args.speaker_alias:
                command += ["--alias", value]
            if args.unresolved_voice_profile:
                if not args.dry_run:
                    for speaker in read_unknown_speakers(book_csv):
                        if not any(item.partition("=")[0].strip() == speaker for item in args.voice_override):
                            command += ["--override", f"{speaker}={args.unresolved_voice_profile}"]
                else:
                    print("After Phase 3, --unresolved-voice-profile will expand to one explicit override for each UNKNOWN_* speaker label.")
            run_stage("Phase 4: Assign character voices", command, root, args.dry_run)
    elif not args.dry_run:
        with book_csv.open("r", encoding="utf-8-sig", newline="") as handle:
            fields = set(csv.DictReader(handle).fieldnames or [])
        if "voice_actor" not in fields:
            raise RuntimeError(f"--skip-voice-assignment requested but {book_csv} has no voice_actor column")

    if not args.skip_audio_generation:
        command = [tts_python, str(renderer), "--book-csv", str(book_csv),
                   "--output-dir", str(clips_dir), "--tts-engine", args.tts_engine,
                   "--model", args.model, "--language", args.language, "--device", args.device,
                   "--min-pad-words", str(args.min_pad_words), "--max-chunk-tokens", str(args.max_chunk_tokens),
                   "--kokoro-accent", args.kokoro_accent,
                   "--kokoro-main-per-gender", str(args.kokoro_main_per_gender),
                   "--kokoro-speed", str(args.kokoro_speed),
                   "--openvoice-melo-speaker", args.openvoice_melo_speaker,
                   "--openvoice-melo-speed", str(args.openvoice_melo_speed)]
        if args.pocket_max_tokens is not None:
            command += ["--pocket-max-tokens", str(args.pocket_max_tokens)]
        if args.pocket_frames_after_eos is not None:
            command += ["--pocket-frames-after-eos", str(args.pocket_frames_after_eos)]
        if args.pocket_teacher_force_previous_chunk:
            command.append("--pocket-teacher-force-previous-chunk")
        if worker_python:
            command += ["--tts-python", str(worker_python)]
        if pause_config:
            command += ["--pause-config", str(pause_config)]
        if args.no_padding:
            command.append("--no-padding")
        if args.max_rows:
            command += ["--max-rows", str(args.max_rows)]
        if args.only_audio_ids:
            command += ["--only-audio-ids", args.only_audio_ids]
        run_stage("Phase 5: Incremental audio generation", command, root, args.dry_run)
    elif not args.dry_run and not (clips_dir / "manifest.json").is_file() and not args.allow_missing_manifest:
        raise FileNotFoundError(f"--skip-audio-generation requested but manifest is missing: {clips_dir / 'manifest.json'}")

    if not args.skip_assembly:
        command = [tts_python, str(assembler), "--book-csv", str(book_csv),
                   "--clips-dir", str(clips_dir), "--output-dir", str(audiobook_dir),
                   "--title", title, "--author", author]
        if args.cover_image:
            command += ["--cover-image", str(absolute(root, args.cover_image))]
        elif not args.no_cover:
            command += ["--epub-file", str(epub)]
        if pause_config:
            command += ["--pause-config", str(pause_config)]
        if args.allow_missing_manifest:
            command.append("--allow-missing-manifest")
        run_stage("Phase 6: Assemble M4B audiobook", command, root, args.dry_run)

    if args.dry_run:
        print("\nDry run complete; no phase was executed.")
    else:
        print("\nPipeline completed successfully.")
        print(f"Prepared CSV: {book_csv}")
        print(f"Audio clips:  {clips_dir}")
        if not args.skip_assembly:
            import re
            safe_title = re.sub(r"[^A-Za-z0-9._-]+", "_", title).strip("._") or "Audiobook"
            print(f"M4B output: {audiobook_dir / (safe_title + '.m4b')}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        raise SystemExit(130)
    except subprocess.CalledProcessError as exc:
        print(f"ERROR: stage command exited with status {exc.returncode}: {shlex.join([str(x) for x in exc.cmd])}", file=sys.stderr)
        raise SystemExit(exc.returncode or 1)
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
