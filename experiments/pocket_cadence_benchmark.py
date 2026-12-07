#!/usr/bin/env python3
"""
Controlled Pocket TTS cadence benchmark.

Renders eight fixed English texts twice with:
  * every Pocket profile marked generation-passed and user-approved in
    voice_library/voice_registry.json; and
  * legacy voices currently assigned in the Pocket book.csv (kept as
    production/reference controls, unless explicitly rejected).

The script uses VoxNovel's existing Pocket worker and reference preparation.
It writes only to the dedicated benchmark directory; it never changes book.csv,
the production WAV directory, or its manifest.

Run from the AudioNovel/VoxNovel project root:
    $PY pocket_cadence_benchmark.py --dry-run
    $PY pocket_cadence_benchmark.py

The Pocket worker uses VOXNOVEL_COMMON_TTS_PYTHON or
tts_comparison/.venvs/common/bin/python, matching voxnovel_incremental.py.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
import time
import wave
from pathlib import Path
from typing import Any

SCRIPT_VERSION = 1

# Fixed fixture text: do not edit between voices/runs. The text is identical
# for every voice and repeat.
SAMPLES: list[dict[str, str]] = [
    {
        "id": "B01",
        "category": "neutral_narration_paragraph",
        "expected_cadence": "Continuous neutral narration; medium-length sentences and natural clause transitions.",
        "text": (
            "The street was quiet when the rain finally stopped. Water ran along "
            "the edges of the pavement, gathering in shallow pools beneath the "
            "parked cars. Somewhere behind the buildings, a delivery lorry "
            "reversed slowly, its warning tone echoing between the walls."
        ),
    },
    {
        "id": "B02",
        "category": "descriptive_paragraph_with_commas",
        "expected_cadence": "Descriptive prose with varied clause lengths, commas, and a longer sentence; tests phrasing and internal pauses.",
        "text": (
            "At the end of the narrow passage, a rusted gate stood half open, its "
            "hinges complaining whenever the wind moved it. Beyond the gate, "
            "weeds had grown through the broken paving, and a pale light from an "
            "upstairs window fell across the empty yard, catching the rain still "
            "shining on the stones."
        ),
    },
    {
        "id": "B03",
        "category": "brisk_short_statements",
        "expected_cadence": "Several short declarative sentences; tests crisp, brisk delivery and sentence-to-sentence transitions.",
        "text": (
            "Wait here. Keep the door closed. Call me the moment you hear "
            "anything. Do not move until I come back."
        ),
    },
    {
        "id": "B04",
        "category": "short_questions_sequence",
        "expected_cadence": "A sequence of short questions; tests question contours and the pauses between questions.",
        "text": (
            "Who called? When did they arrive? And why did nobody tell me? "
            "Did anyone see where they went?"
        ),
    },
    {
        "id": "B05",
        "category": "long_multi_clause_question",
        "expected_cadence": "One longer multi-clause question; tests sustained phrasing and question intonation.",
        "text": (
            "If the message was sent before midnight, why did it take until "
            "morning to reach us, and who else had access to the room where it "
            "was found?"
        ),
    },
    {
        "id": "B06",
        "category": "hesitation_and_self_correction",
        "expected_cadence": "Hesitation, dash interruption, self-correction and a return to the thought; tests timing around punctuation.",
        "text": (
            "I thought I recognised the voice—well, almost recognised it. Then "
            "the line went quiet, and I realised I had been listening to the "
            "wrong call."
        ),
    },
    {
        "id": "B07",
        "category": "emphatic_urgent_exclamations",
        "expected_cadence": "Urgent emphasis and exclamation without sustained shouting; tests contrast between emphatic and neutral clauses.",
        "text": (
            "Stop! Do not open that door. We have no idea who is on the other "
            "side, and we are not taking another chance tonight!"
        ),
    },
    {
        "id": "B08",
        "category": "reflective_dialogue_paragraph",
        "expected_cadence": "Reflective dialogue with longer syntactic pauses and a measured ending; tests expressive slower cadence.",
        "text": (
            "I suppose I knew it was coming. There had been signs for weeks, "
            "small things I had chosen not to notice. It is easier to explain "
            "them away when you still believe tomorrow will be different."
        ),
    },
]

WORD_RE = re.compile(
    r"[A-Za-z0-9]+(?:['’][A-Za-z0-9]+)*(?:-[A-Za-z0-9]+(?:['’][A-Za-z0-9]+)*)*"
)
BASELINE_LEGACY_VOICES = ("train_dotrice.M", "train_kennard.F")


def word_count(text: str) -> int:
    return len(WORD_RE.findall(text))


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def safe_component(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._")
    if not cleaned or cleaned in {".", ".."}:
        raise ValueError(f"Unsafe output path component: {value!r}")
    return cleaned


def load_registry(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Voice registry not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    profiles = data.get("profiles")
    if not isinstance(profiles, dict):
        raise ValueError(f"Invalid profiles mapping in {path}")
    return profiles


def approved_pocket_ids(profiles: dict[str, Any]) -> set[str]:
    approved: set[str] = set()
    for profile_id, profile in profiles.items():
        pocket = profile.get("engines", {}).get("pocket", {})
        source = profile.get("source", {})
        if (
            pocket.get("assignment_ready") is True
            and pocket.get("generation_test") == "passed"
            and pocket.get("user_review") == "approved"
            and source.get("assignment_permitted", True) is not False
        ):
            approved.add(profile_id)
    return approved


def load_book_pocket_actors(path: Path) -> set[str]:
    if not path.is_file():
        raise FileNotFoundError(f"book.csv not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"book.csv has no header: {path}")
        required = {"voice_actor", "voice_assignment_engine"}
        missing = required - set(reader.fieldnames)
        if missing:
            raise ValueError(
                "book.csv needs columns voice_actor and voice_assignment_engine "
                f"to identify its Pocket assignments; missing: {sorted(missing)}"
            )
        engines = {
            (row.get("voice_assignment_engine") or "").strip().lower()
            for row in reader
        }
    if not engines or engines != {"pocket"}:
        raise ValueError(
            "Expected every book.csv row to have voice_assignment_engine=pocket; "
            f"found: {sorted(engines)}. Refusing to benchmark the wrong cast."
        )

    actors: set[str] = set()
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            actor = (row.get("voice_actor") or "").strip()
            if actor:
                actors.add(actor)
    if not actors:
        raise ValueError("No voice_actor assignments found in book.csv")
    return actors


def build_roster(
    profiles: dict[str, Any],
    book_actors: set[str],
) -> list[dict[str, str]]:
    approved = approved_pocket_ids(profiles)
    roster: dict[str, str] = {
        actor: "registry_approved_pocket"
        for actor in approved
    }

    # Include legacy train voices actually assigned in the current Pocket book.
    # The repository's runtime policy allows legacy assignments while pending,
    # but never if explicitly rejected or generation-failed.
    for actor in sorted(book_actors - approved):
        profile = profiles.get(actor)
        if profile is None:
            raise ValueError(
                f"book.csv assigns {actor!r}, but it is absent from voice_registry.json"
            )
        if profile.get("profile_type") != "legacy":
            pocket = profile.get("engines", {}).get("pocket", {})
            raise ValueError(
                f"book.csv assigns non-legacy voice {actor!r}, but it is not "
                "generation-passed and user-approved for Pocket: "
                f"generation_test={pocket.get('generation_test')!r}, "
                f"user_review={pocket.get('user_review')!r}"
            )
        pocket = profile.get("engines", {}).get("pocket", {})
        if (
            pocket.get("user_review") == "rejected"
            or pocket.get("generation_test") == "failed"
        ):
            raise ValueError(
                f"Refusing to benchmark explicitly rejected/failed legacy voice {actor!r}"
            )
        roster[actor] = "legacy_voice_assigned_in_current_book"

    # Retain the two user-identified good voices as explicit cadence controls,
    # even if a future book no longer assigns them.
    for actor in BASELINE_LEGACY_VOICES:
        profile = profiles.get(actor)
        if profile is None:
            raise ValueError(
                f"Reference control {actor!r} is missing from voice_registry.json"
            )
        if actor not in roster:
            pocket = profile.get("engines", {}).get("pocket", {})
            if (
                pocket.get("user_review") == "rejected"
                or pocket.get("generation_test") == "failed"
            ):
                raise ValueError(f"Reference control {actor!r} is rejected/failed")
            roster[actor] = "known_good_reference_control"

    ordered = []
    # Put the two known-good controls first for convenient listening/smoke tests.
    for actor in BASELINE_LEGACY_VOICES:
        if actor in roster:
            ordered.append({"voice_actor": actor, "selection_reason": roster.pop(actor)})
    ordered.extend(
        {"voice_actor": actor, "selection_reason": roster[actor]}
        for actor in sorted(roster)
    )
    return ordered


def wav_duration(path: Path) -> tuple[float, int]:
    # VoxNovel's Pocket worker writes mono PCM_16 WAV, which the stdlib reader
    # handles reliably. We only inspect files created by that worker here.
    with wave.open(str(path), "rb") as wav:
        frames = wav.getnframes()
        rate = wav.getframerate()
        channels = wav.getnchannels()
        width = wav.getsampwidth()
    if frames <= 0 or rate <= 0 or channels != 1 or width != 2:
        raise ValueError(
            f"Unexpected benchmark WAV format: frames={frames}, rate={rate}, "
            f"channels={channels}, sample_width={width}: {path}"
        )
    return frames / float(rate), rate


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def summarize(
    entries: list[dict[str, Any]],
    roster: list[dict[str, str]],
    repeats: int,
) -> dict[str, Any]:
    successful = [row for row in entries if row.get("status") == "generated"]
    failed = [row for row in entries if row.get("status") == "failed"]
    by_voice: dict[str, list[dict[str, Any]]] = {}
    by_category: dict[str, list[dict[str, Any]]] = {}
    for row in successful:
        by_voice.setdefault(row["voice_actor"], []).append(row)
        by_category.setdefault(row["category"], []).append(row)

    voice_summary: list[dict[str, Any]] = []
    for actor in sorted(by_voice):
        rows = by_voice[actor]
        rates = sorted(float(row["gross_wpm"]) for row in rows)
        total_words = sum(int(row["word_count"]) for row in rows)
        total_seconds = sum(float(row["duration_seconds"]) for row in rows)
        voice_summary.append({
            "voice_actor": actor,
            "renders": len(rows),
            "samples": len({row["sample_id"] for row in rows}),
            "total_words": total_words,
            "total_duration_seconds": round(total_seconds, 3),
            "weighted_gross_wpm": round(total_words * 60 / total_seconds, 2)
                if total_seconds else "",
            "median_render_gross_wpm": round(
                rates[len(rates) // 2] if len(rates) % 2 else
                (rates[len(rates) // 2 - 1] + rates[len(rates) // 2]) / 2, 2
            ),
            "min_render_gross_wpm": round(rates[0], 2),
            "max_render_gross_wpm": round(rates[-1], 2),
        })

    category_summary: list[dict[str, Any]] = []
    for category in sorted(by_category):
        rows = by_category[category]
        words = sum(int(row["word_count"]) for row in rows)
        seconds = sum(float(row["duration_seconds"]) for row in rows)
        category_summary.append({
            "category": category,
            "renders": len(rows),
            "voices": len({row["voice_actor"] for row in rows}),
            "weighted_gross_wpm": round(words * 60 / seconds, 2) if seconds else "",
        })

    total_words = sum(int(row["word_count"]) for row in successful)
    total_seconds = sum(float(row["duration_seconds"]) for row in successful)
    return {
        "script_version": SCRIPT_VERSION,
        "benchmark": "Pocket TTS common-text cadence benchmark",
        "voice_count": len(roster),
        "planned_renders": len(roster) * len(SAMPLES) * repeats,
        "successful_renders": len(successful),
        "failed_renders": len(failed),
        "total_words": total_words,
        "total_audio_seconds": round(total_seconds, 3),
        "overall_weighted_gross_wpm": round(total_words * 60 / total_seconds, 2)
            if total_seconds else None,
        "metric_note": (
            "Gross clip WPM includes pauses. It is for controlled relative comparison, "
            "not articulation-only speaking rate."
        ),
        "failures": [
            {
                "voice_actor": row.get("voice_actor"),
                "sample_id": row.get("sample_id"),
                "repeat": row.get("repeat"),
                "error": row.get("error"),
            }
            for row in failed
        ],
        "voices": voice_summary,
        "categories": category_summary,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--book-csv", type=Path,
        default=Path("Working_files/Book/book.csv"),
        help="Current Pocket book.csv; used to include its legacy train* voices.",
    )
    parser.add_argument(
        "--voice-registry", type=Path,
        default=Path("voice_library/voice_registry.json"),
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("Working_files/pocket_cadence_benchmark"),
    )
    parser.add_argument("--tts-python", type=Path, default=None,
                        help="Optional Pocket worker Python override.")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--max-voices", type=int, default=0,
                        help="Smoke test only the first N voices (0 means all).")
    parser.add_argument("--max-renders", type=int, default=0,
                        help="Smoke test only the first N voice/sample/repeat combinations.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Show the voice roster and render count without loading Pocket.")
    parser.add_argument("--force", action="store_true",
                        help="Regenerate existing successful outputs instead of resuming.")
    args = parser.parse_args()

    if args.repeats < 1:
        parser.error("--repeats must be at least 1")
    if args.max_voices < 0 or args.max_renders < 0:
        parser.error("--max-voices and --max-renders cannot be negative")

    project_root = Path.cwd().resolve()
    book_csv = (project_root / args.book_csv).resolve() if not args.book_csv.is_absolute() else args.book_csv
    registry_path = (project_root / args.voice_registry).resolve() if not args.voice_registry.is_absolute() else args.voice_registry
    output_dir = (project_root / args.output_dir).resolve() if not args.output_dir.is_absolute() else args.output_dir

    profiles = load_registry(registry_path)
    book_actors = load_book_pocket_actors(book_csv)
    roster = build_roster(profiles, book_actors)
    if args.max_voices:
        roster = roster[:args.max_voices]

    planned = [
        (voice["voice_actor"], sample, repeat)
        for voice in roster
        for sample in SAMPLES
        for repeat in range(1, args.repeats + 1)
    ]
    if args.max_renders:
        planned = planned[:args.max_renders]

    print(f"Approved Pocket registry voices: {len(approved_pocket_ids(profiles))}")
    print(f"Distinct Pocket voices assigned in book.csv: {len(book_actors)}")
    print(f"Legacy book voices/reference controls added: "
          f"{sum(v['selection_reason'] != 'registry_approved_pocket' for v in roster)}")
    print(f"Benchmark voice count: {len(roster)}")
    print(f"Fixed texts: {len(SAMPLES)}; repeats per text: {args.repeats}")
    print(f"Planned renders this run: {len(planned)}")
    print(f"Output directory: {output_dir}")
    print("Voice roster:")
    for item in roster:
        print(f"  {item['voice_actor']} [{item['selection_reason']}]")
    if args.dry_run:
        return 0

    # Import VoxNovel's exact existing Pocket setup only for a real run.
    sys.path.insert(0, str(project_root))
    from voxnovel_tts_engine import JsonlTTSWorker, prepare_reference_assets

    output_dir.mkdir(parents=True, exist_ok=True)
    voice_ids = list(dict.fromkeys(actor for actor, _sample, _repeat in planned))
    asset_dir = output_dir / ".voice_assets"
    print("\nPreparing verified Pocket reference assets...", flush=True)
    voice_assets = prepare_reference_assets(
        project_root, voice_ids, asset_dir, "pocket"
    )

    worker = JsonlTTSWorker(
        project_root,
        "pocket",
        "cpu",
        voice_assets,
        python=args.tts_python,
    )
    print(f"Pocket worker ready: {worker.info}", flush=True)

    manifest_path = output_dir / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("script_version") != SCRIPT_VERSION:
            worker.close()
            raise ValueError(
                f"Existing benchmark manifest uses script_version "
                f"{manifest.get('script_version')!r}; use a new --output-dir."
            )
    else:
        manifest = {
            "script_version": SCRIPT_VERSION,
            "engine": "pocket",
            "worker_info": worker.info,
            "entries": {},
        }

    entries: dict[str, dict[str, Any]] = manifest.setdefault("entries", {})
    errors = 0
    started = time.perf_counter()

    try:
        for index, (actor, sample, repeat) in enumerate(planned, start=1):
            sample_id = sample["id"]
            key = f"{actor}::{sample_id}::r{repeat}"
            output_path = (
                output_dir / safe_component(actor) / sample_id / f"repeat_{repeat:02d}.wav"
            )
            output_path.parent.mkdir(parents=True, exist_ok=True)
            text = sample["text"]
            words = word_count(text)
            fingerprint_payload = {
                "script_version": SCRIPT_VERSION,
                "engine": "pocket",
                "worker_versions": worker.info.get("versions", {}),
                "voice_actor": actor,
                "voice_reference_hashes": voice_assets[actor].get("reference_hashes", []),
                "sample_id": sample_id,
                "text": text,
                "repeat": repeat,
            }
            fingerprint = sha256_bytes(
                json.dumps(
                    fingerprint_payload, ensure_ascii=False, sort_keys=True
                ).encode("utf-8")
            )

            previous = entries.get(key, {})
            if (
                not args.force
                and previous.get("status") == "generated"
                and previous.get("fingerprint") == fingerprint
                and output_path.is_file()
            ):
                try:
                    duration, rate = wav_duration(output_path)
                    if previous.get("sha256") == sha256_file(output_path):
                        print(
                            f"[{index}/{len(planned)}] SKIP {actor} {sample_id} "
                            f"repeat {repeat} (verified existing WAV)",
                            flush=True,
                        )
                        continue
                except Exception:
                    pass

            print(
                f"[{index}/{len(planned)}] {actor} / {sample_id} / repeat {repeat}",
                flush=True,
            )
            try:
                response = worker.synthesize(
                    text, actor, "en", output_path
                )
                duration, sample_rate = wav_duration(output_path)
                digest = sha256_file(output_path)
                gross_wpm = words * 60.0 / duration if duration else 0.0
                entries[key] = {
                    "status": "generated",
                    "voice_actor": actor,
                    "selection_reason": next(
                        v["selection_reason"] for v in roster
                        if v["voice_actor"] == actor
                    ),
                    "sample_id": sample_id,
                    "category": sample["category"],
                    "expected_cadence": sample["expected_cadence"],
                    "repeat": repeat,
                    "text": text,
                    "word_count": words,
                    "output_file": str(output_path.relative_to(output_dir)),
                    "duration_seconds": round(duration, 4),
                    "sample_rate": sample_rate,
                    "gross_wpm": round(gross_wpm, 2),
                    "sha256": digest,
                    "fingerprint": fingerprint,
                    "generation_seconds": round(
                        float(response.get("generation_seconds", 0.0)), 3
                    ),
                    "model": response.get("model", "Pocket TTS"),
                }
            except Exception as exc:
                errors += 1
                entries[key] = {
                    "status": "failed",
                    "voice_actor": actor,
                    "sample_id": sample_id,
                    "category": sample["category"],
                    "repeat": repeat,
                    "text": text,
                    "word_count": words,
                    "output_file": str(output_path.relative_to(output_dir)),
                    "fingerprint": fingerprint,
                    "error": f"{type(exc).__name__}: {exc}",
                }
                print(f"  ERROR: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            atomic_json(manifest_path, manifest)
    finally:
        worker.close()

    all_entries = list(entries.values())
    successful = [row for row in all_entries if row.get("status") == "generated"]
    failed = [row for row in all_entries if row.get("status") == "failed"]

    # Write flat analysis tables from all successful manifest entries, including
    # successful outputs from earlier interrupted/resumed runs.
    rows_for_csv = sorted(
        successful,
        key=lambda row: (row["voice_actor"], row["sample_id"], int(row["repeat"])),
    )
    row_fields = [
        "voice_actor", "selection_reason", "sample_id", "category", "repeat",
        "word_count", "duration_seconds", "gross_wpm", "sample_rate",
        "generation_seconds", "output_file", "sha256",
    ]
    write_csv(output_dir / "cadence_rows.csv", rows_for_csv, row_fields)

    summary = summarize(all_entries, roster, args.repeats)
    summary["worker_info"] = worker.info
    summary["elapsed_seconds_this_run"] = round(time.perf_counter() - started, 2)
    atomic_json(output_dir / "summary.json", summary)

    roster_fields = ["voice_actor", "selection_reason"]
    write_csv(output_dir / "voice_roster.csv", roster, roster_fields)

    print("\nBenchmark complete.")
    print(f"Successful renders in manifest: {len(successful)}")
    print(f"Failed renders in manifest: {len(failed)}")
    print(f"Overall weighted gross WPM: {summary['overall_weighted_gross_wpm']}")
    print(f"Reports: {output_dir}")
    if failed or errors:
        print("Some renders failed. Fix the reported errors and rerun; successful files will be resumed.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
