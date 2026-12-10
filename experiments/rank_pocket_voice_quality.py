#!/usr/bin/env python3
"""Maintain the cumulative Pocket machine-quality ranking from analysis summaries.

The CSV is keyed by voice_actor. New voices are appended; existing voice IDs are
never deleted. New observations refresh available raw metrics, then all cohort
percentiles and ranks are recalculated from the accumulated raw scores.
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_OUTPUT = Path("voice_library/pocket_machine_quality.csv")
METRIC_COLUMNS = (
    ("utmosv2_mos_median", "utmosv2_percentile"),
    ("nisqa_tts_naturalness_median", "nisqa_tts_percentile"),
)
FIELDNAMES = [
    "machine_quality_rank",
    "voice_actor",
    "machine_quality_percentile",
    "machine_quality_component_score",
    "quality_status",
    "utmosv2_mos_median",
    "utmosv2_percentile",
    "nisqa_tts_naturalness_median",
    "nisqa_tts_percentile",
    "asr_wer_median",
    "user_rating",
    "book_voice_status",
    "renders_with_wav",
    "source_summary_csv",
    "last_updated_utc",
]


def finite(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def rank_percentiles(values: dict[str, float]) -> dict[str, float]:
    """Same average-tie percentile convention as analyze_pocket_voice_metrics.py."""
    usable = [(key, float(value)) for key, value in values.items() if finite(value)]
    if not usable:
        return {}
    usable.sort(key=lambda item: item[1], reverse=True)
    if len(usable) == 1:
        return {usable[0][0]: 0.5}
    result: dict[str, float] = {}
    index = 0
    while index < len(usable):
        end = index + 1
        while end < len(usable) and usable[end][1] == usable[index][1]:
            end += 1
        average_position = (index + end - 1) / 2.0
        score = 1.0 - average_position / (len(usable) - 1)
        for tied_index in range(index, end):
            result[usable[tied_index][0]] = score
        index = end
    return result


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "voice_actor" not in reader.fieldnames:
            raise ValueError(f"{path} must contain a voice_actor column")
        return list(reader)


def merge_summaries(
    existing: list[dict[str, str]],
    summary_paths: list[Path],
    timestamp: str,
) -> list[dict[str, str]]:
    records: dict[str, dict[str, str]] = {}
    for row in existing:
        voice = str(row.get("voice_actor", "") or "").strip()
        if not voice:
            continue
        if voice in records:
            raise ValueError(f"Existing ranking CSV contains duplicate voice_actor {voice!r}")
        records[voice] = {field: str(row.get(field, "") or "") for field in FIELDNAMES}

    for summary_path in summary_paths:
        incoming = read_csv(summary_path)
        seen: set[str] = set()
        for source in incoming:
            voice = str(source.get("voice_actor", "") or "").strip()
            if not voice:
                raise ValueError(f"{summary_path} contains a row without voice_actor")
            if voice in seen:
                raise ValueError(f"{summary_path} contains duplicate voice_actor {voice!r}")
            seen.add(voice)
            row = records.setdefault(voice, {field: "" for field in FIELDNAMES})
            row["voice_actor"] = voice

            # Preserve previously collected values when a newer summary omits a
            # metric. This keeps incomplete reruns from erasing good observations.
            for column, _ in METRIC_COLUMNS:
                if finite(source.get(column)):
                    row[column] = str(source[column]).strip()
            if finite(source.get("asr_wer_median")):
                row["asr_wer_median"] = str(source["asr_wer_median"]).strip()
            for column in ("user_rating", "book_voice_status", "renders_with_wav"):
                value = str(source.get(column, "") or "").strip()
                if value:
                    row[column] = value
            row["source_summary_csv"] = str(summary_path)
            row["last_updated_utc"] = timestamp

    return list(records.values())


def rerank(records: list[dict[str, str]]) -> list[dict[str, str]]:
    """Use equal-weight UTMOSv2/NISQA within-cohort percentile ranks."""
    utmos_values = {
        row["voice_actor"]: float(row["utmosv2_mos_median"])
        for row in records if finite(row.get("utmosv2_mos_median"))
    }
    nisqa_values = {
        row["voice_actor"]: float(row["nisqa_tts_naturalness_median"])
        for row in records if finite(row.get("nisqa_tts_naturalness_median"))
    }

    # A comparable machine-quality rank requires both predictors. A voice with
    # only one predictor stays in the cumulative file but is not ranked yet.
    comparable = set(utmos_values) & set(nisqa_values)
    utmos_ranks = rank_percentiles({key: utmos_values[key] for key in comparable})
    nisqa_ranks = rank_percentiles({key: nisqa_values[key] for key in comparable})
    composite = {
        key: (utmos_ranks[key] + nisqa_ranks[key]) / 2.0
        for key in comparable
    }
    final_percentiles = rank_percentiles(composite)
    ordered = sorted(
        comparable,
        key=lambda key: (-composite[key], key.casefold(), key),
    )
    ordinal = {voice: index for index, voice in enumerate(ordered, start=1)}

    for row in records:
        voice = row["voice_actor"]
        row["utmosv2_percentile"] = (
            f"{utmos_ranks[voice]:.6f}" if voice in utmos_ranks else ""
        )
        row["nisqa_tts_percentile"] = (
            f"{nisqa_ranks[voice]:.6f}" if voice in nisqa_ranks else ""
        )
        row["machine_quality_component_score"] = (
            f"{composite[voice]:.6f}" if voice in composite else ""
        )
        row["machine_quality_percentile"] = (
            f"{final_percentiles[voice]:.6f}" if voice in final_percentiles else ""
        )
        row["machine_quality_rank"] = str(ordinal[voice]) if voice in ordinal else ""
        row["quality_status"] = "complete" if voice in comparable else "incomplete"

    return sorted(
        records,
        key=lambda row: (
            0 if row["machine_quality_rank"] else 1,
            int(row["machine_quality_rank"]) if row["machine_quality_rank"] else math.inf,
            row["voice_actor"].casefold(),
            row["voice_actor"],
        ),
    )


def write_csv(path: Path, records: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDNAMES, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(records)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    finally:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass


def update_ranking(summary_paths: list[Path], output_path: Path) -> list[dict[str, str]]:
    for path in summary_paths:
        if not path.is_file():
            raise FileNotFoundError(f"Quality summary not found: {path}")
    existing = read_csv(output_path) if output_path.is_file() else []
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    records = merge_summaries(existing, summary_paths, timestamp)
    ranked = rerank(records)
    write_csv(output_path, ranked)
    return ranked


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--summary-csv", action="append", required=True, type=Path,
        help="Pocket voice_quality_summary.csv to merge; may be specified more than once.",
    )
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    try:
        rows = update_ranking(args.summary_csv, args.output_csv)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    ranked = [row for row in rows if row["machine_quality_rank"]]
    print(
        f"Updated {args.output_csv}: {len(rows)} voices retained, "
        f"{len(ranked)} ranked, {len(rows) - len(ranked)} awaiting both UTMOSv2 and NISQA-TTS."
    )
    if ranked:
        print("Top five: " + ", ".join(
            f"{row['machine_quality_rank']}. {row['voice_actor']}"
            for row in ranked[:5]
        ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
