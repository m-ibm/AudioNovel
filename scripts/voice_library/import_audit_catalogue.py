#!/usr/bin/env python3
"""Import a completed Kyutai audit artifact into the tracked voice catalogue."""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

from scripts.voice_library.registry import refresh_engine_indexes

SOURCE_INFO = {
    "unmute": {
        "source_id": "kyutai_voice_donations",
        "attribution": "CC0; no attribution required. Academic citation suggested: Volhejn (2025), Unmute Voice Donation Project.",
        "usage_status": "allowed_personal_noncommercial_under_CC0; respect donor-project acceptable-use and privacy conditions",
    },
    "vctk": {
        "source_id": "kyutai_vctk",
        "attribution": "CC BY 4.0; attribute Veaux, Yamagishi & MacDonald (2017) and retain the licence notice.",
        "usage_status": "allowed_personal_noncommercial_with_CC_BY_4_0_attribution",
    },
    "ears": {
        "source_id": "kyutai_ears",
        "attribution": "CC BY-NC 4.0; attribute Richter et al. (2024), EARS / Interspeech, and retain the licence notice.",
        "usage_status": "allowed_personal_noncommercial_only_with_CC_BY_NC_4_0_attribution",
    },
}

AUDIT_COLUMNS = [
    "automatic_audit_status",
    "automatic_audit_model",
    "automatic_audit_timestamp_utc",
    "automatic_audit_language",
    "automatic_audit_language_probability",
    "automatic_audit_transcript_word_count",
    "automatic_audit_mean_no_speech_probability",
    "automatic_audit_duration_seconds",
    "automatic_audit_sample_rate_hz",
    "automatic_audit_channels",
    "automatic_audit_mean_volume_dbfs",
    "automatic_audit_peak_volume_dbfs",
    "automatic_audit_silence_percent",
    "reference_sha256",
    "reference_source_path",
    "reference_selected_variant",
    "source_revision",
]

def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def _write_csv(path: Path, fields: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def _audit_rows(audit_dir: Path) -> tuple[list[dict[str, str]], dict[str, Any]]:
    summary_path = audit_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("source_repository") != "kyutai/tts-voices":
        raise ValueError("Unexpected source repository in audit summary")
    if not summary.get("source_revision"):
        raise ValueError("Audit summary is missing its pinned source revision")

    rows: list[dict[str, str]] = []
    for pool in ("unmute", "vctk", "ears"):
        path = audit_dir / f"{pool}-audit-results.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Missing per-pool audit CSV: {path}")
        with path.open(encoding="utf-8-sig", newline="") as handle:
            pool_rows = list(csv.DictReader(handle))
        counts = Counter(row["automatic_status"] for row in pool_rows)
        expected = summary["pools"][pool]
        for key in ("discovered", "automatic_pass", "review", "fail"):
            if int(expected[key]) != (len(pool_rows) if key == "discovered" else counts.get(key.replace("automatic_", ""), 0)):
                # The summary uses automatic_pass but CSV rows use pass.
                if not (key == "automatic_pass" and int(expected[key]) == counts.get("pass", 0)):
                    raise ValueError(
                        f"{pool} summary/CSV mismatch for {key}: "
                        f"summary={expected[key]}, rows={counts}"
                    )
        rows.extend(pool_rows)
    return rows, summary


def _build_profile_row(profile: dict[str, Any], revision: str) -> dict[str, str]:
    source = profile["source"]
    ref = profile["reference"]
    audit = profile["automatic_audit"]
    language = audit["language"]
    metrics = audit["audio"]
    pool = source["pool"]
    info = SOURCE_INFO[pool]
    profile_id = profile["profile_id"]
    return {
        "profile_id": profile_id,
        "reference_root": "voice_library/references",
        "reference_files": f"{profile_id}.wav",
        "legacy_actor_suffix": "",
        "source_id": info["source_id"],
        "source_speaker_id": source["source_speaker_id"],
        "source_license": source["license"],
        "attribution": info["attribution"],
        "usage_status": info["usage_status"],
        "perceived_gender_presentation": {
            "female": "Female", "male": "Male", "unknown": "Unknown"
        }.get(
            str(profile.get("user_assessments", {}).get("pocket", {}).get("perceived_gender", "")).lower(), ""
        ),
        "perceived_age_range": "",
        "accent_language": "English (automatic language identification); accent not reviewed",
        "vocal_character": "",
        "source_metadata_age": "",
        "source_metadata_gender": "",
        "source_metadata_accent": "",
        "recording_quality_review": "not_assessed",
        "narration_suitability_review": "not_assessed",
        "identity_consistency_review": "not_assessed",
        "pocket_status": (
            "pass" if profile.get("engines", {}).get("pocket", {}).get("user_review") == "approved"
            and profile.get("engines", {}).get("pocket", {}).get("generation_test") == "passed"
            else "rejected" if profile.get("engines", {}).get("pocket", {}).get("user_review") == "rejected"
            else "not_tested"
        ),
        "pocket_rating": str(profile.get("user_assessments", {}).get("pocket", {}).get("rating", "")),
        "openvoice_status": "pass" if profile.get("engines", {}).get("openvoice", {}).get("generation_test") == "passed" and profile.get("engines", {}).get("openvoice", {}).get("user_review") == "approved" else "not_tested",
        "xtts_status": "pass" if profile.get("engines", {}).get("xtts", {}).get("generation_test") == "passed" and profile.get("engines", {}).get("xtts", {}).get("user_review") == "approved" else "not_tested",
        "kokoro_reference_mode": "not_reference_based",
        "audition_status": "auditioned" if any(state.get("generation_test") in {"passed", "failed"} for state in profile.get("engines", {}).values()) else "not_auditioned",
        "audition_notes": (
            f"Pocket rating: {profile['user_assessments']['pocket']['rating']}/9; "
            f"perceived gender: {profile['user_assessments']['pocket']['perceived_gender']}."
            if profile.get("user_assessments", {}).get("pocket", {}).get("rating") is not None
            else ""
        ),
        "automatic_audit_status": "pass",
        "automatic_audit_model": str(language.get("model", "")),
        "automatic_audit_timestamp_utc": str(audit.get("audited_at", "")),
        "automatic_audit_language": str(language.get("language", "")),
        "automatic_audit_language_probability": str(language.get("language_probability", "")),
        "automatic_audit_transcript_word_count": str(language.get("transcript_word_count", "")),
        "automatic_audit_mean_no_speech_probability": str(language.get("mean_no_speech_probability", "")),
        "automatic_audit_duration_seconds": str(metrics.get("duration_seconds", "")),
        "automatic_audit_sample_rate_hz": str(metrics.get("sample_rate_hz", "")),
        "automatic_audit_channels": str(metrics.get("channels", "")),
        "automatic_audit_mean_volume_dbfs": str(metrics.get("mean_volume_dbfs", "")),
        "automatic_audit_peak_volume_dbfs": str(metrics.get("peak_volume_dbfs", "")),
        "automatic_audit_silence_percent": str(metrics.get("silence_percent", "")),
        "reference_sha256": str(ref["sha256"]),
        "reference_source_path": str(source["source_file"]),
        "reference_selected_variant": str(ref.get("selected_variant", "original")),
        "source_revision": revision,
    }


def _reset_subjective_fields(row: dict[str, str]) -> None:
    for key in (
        "perceived_gender_presentation",
        "perceived_age_range",
        "vocal_character",
        "source_metadata_age",
        "source_metadata_gender",
        "source_metadata_accent",
    ):
        row[key] = ""
    for key in (
        "recording_quality_review",
        "narration_suitability_review",
        "identity_consistency_review",
    ):
        row[key] = "not_assessed"
    for key in ("pocket_status", "openvoice_status", "xtts_status"):
        row[key] = "not_tested"
    row["audition_status"] = "not_auditioned"
    row["audition_notes"] = ""


def import_artifact(
    artifact_root: Path,
    repository_root: Path,
    run_id: str,
    import_run_id: str = "",
) -> dict[str, int]:
    audit_dir = artifact_root / "Working_files" / "voice_library" / "audit"
    artifact_registry_path = artifact_root / "voice_library" / "voice_registry.json"
    if not artifact_registry_path.is_file():
        artifact_registry_path = audit_dir / "voice_registry.json"
    if not artifact_registry_path.is_file():
        raise FileNotFoundError("The artifact does not contain voice_registry.json")

    audit_rows, summary = _audit_rows(audit_dir)
    registry = json.loads(artifact_registry_path.read_text(encoding="utf-8"))
    revision = str(summary["source_revision"])
    if registry.get("source_revision") != revision:
        raise ValueError("Registry and audit summary use different source revisions")

    by_id: dict[str, dict[str, str]] = {}
    for row in audit_rows:
        profile_id = row["profile_id"]
        if profile_id in by_id:
            raise ValueError(f"Duplicate profile ID in audit rows: {profile_id}")
        by_id[profile_id] = row

    passing_rows = {profile_id: row for profile_id, row in by_id.items() if row["automatic_status"] == "pass"}
    profiles = registry.get("profiles", {})
    if set(passing_rows) != set(profiles):
        raise ValueError(
            "Passing CSV IDs do not exactly match registry profile IDs: "
            f"CSV-only={sorted(set(passing_rows) - set(profiles))[:10]}, "
            f"registry-only={sorted(set(profiles) - set(passing_rows))[:10]}"
        )

    for engine in ("pocket", "openvoice", "xtts"):
        index = registry["engines"][engine]["auto_candidate_profile_ids"]
        if set(index) != set(passing_rows):
            raise ValueError(f"{engine} automatic candidate index is not the complete pass set")
        for profile_id in passing_rows:
            state = profiles[profile_id]["engines"][engine]
            if state["generation_test"] != "not_run" or state["user_review"] != "pending":
                # Existing engine evidence is allowed only when it has been retained by
                # a repeat audit of the exact same source hash.
                if state.get("generation_test") not in {"passed", "failed"} or state.get("user_review") not in {"approved", "rejected", "pending"}:
                    raise ValueError(f"Unexpected engine state for {profile_id}/{engine}")

    # Preserve original profiles and human audition decisions on repeated audit imports.
    previous_registry_path = repository_root / "voice_library" / "voice_registry.json"
    if previous_registry_path.is_file():
        previous_registry = json.loads(previous_registry_path.read_text(encoding="utf-8"))
        previous_profiles = previous_registry.get("profiles", {})
        for profile_id, previous in previous_profiles.items():
            current = profiles.get(profile_id)
            if current is None:
                if previous.get("profile_type") == "legacy":
                    profiles[profile_id] = previous
                continue
            old_sha = previous.get("reference", {}).get("sha256")
            new_sha = current.get("reference", {}).get("sha256")
            if old_sha and old_sha == new_sha:
                current["engines"] = previous.get("engines", current.get("engines", {}))
                current["profile_type"] = previous.get("profile_type", "external")
                if "user_assessments" in previous:
                    current["user_assessments"] = previous["user_assessments"]
                for key in ("assignment_priority", "assignment_permitted"):
                    if key in previous.get("source", {}):
                        current.setdefault("source", {})[key] = previous["source"][key]
    # Keep every external source path in the canonical, Git-bundleable/cache directory.
    # Only files explicitly selected for version control need to be committed there.
    for profile_id, profile in profiles.items():
        if profile.get("profile_type") == "legacy":
            continue
        profile["profile_type"] = "external"
        profile.setdefault("reference", {})["local_path"] = (
            f"voice_library/references/{profile_id}.wav"
        )
        source = profile.setdefault("source", {})
        source.setdefault("assignment_priority", 1)
        source.setdefault("assignment_permitted", True)
    refresh_engine_indexes(registry)

    csv_path = repository_root / "voice_library" / "profiles.csv"
    existing_fields, existing_rows = _read_csv(csv_path)
    fields = list(existing_fields)
    for field in [*AUDIT_COLUMNS, "pocket_rating"]:
        if field not in fields:
            fields.append(field)

    catalogue = {row["profile_id"]: row for row in existing_rows}
    for profile_id, profile in profiles.items():
        # Legacy entries already have curated CSV rows and do not have Kyutai
        # automatic-audit fields. Preserve them as registry/catalogue records.
        if profile.get("profile_type") == "legacy":
            continue
        new_row = _build_profile_row(profile, revision)
        old = catalogue.get(profile_id)
        if old:
            old_sha = old.get("reference_sha256", "")
            if old_sha and old_sha == new_row["reference_sha256"]:
                # Preserve any prior human-entered review fields for the exact same
                # reference. Refresh only source and automatic-audit evidence.
                for key, value in new_row.items():
                    if key not in {
                        "perceived_gender_presentation", "perceived_age_range", "vocal_character",
                        "source_metadata_age", "source_metadata_gender", "source_metadata_accent",
                        "recording_quality_review", "narration_suitability_review",
                        "identity_consistency_review", "audition_notes",
                    }:
                        old[key] = value
            else:
                old.update(new_row)
                _reset_subjective_fields(old)
            catalogue[profile_id] = old
        else:
            catalogue[profile_id] = new_row

    ordered_rows = [catalogue[key] for key in sorted(catalogue)]
    _write_csv(csv_path, fields, ordered_rows)

    # Preserve merged legacy profiles and human decisions from the existing repository registry.
    target_registry = repository_root / "voice_library" / "voice_registry.json"
    target_registry.parent.mkdir(parents=True, exist_ok=True)
    target_registry.write_text(
        json.dumps(registry, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    # Keep the row-level audit evidence, including reviewed and failed entries,
    # alongside the curated pass list. It allows the pass decision to be audited.
    run_dir = repository_root / "voice_library" / "audit-results" / f"run-{run_id}"
    run_dir.mkdir(parents=True, exist_ok=True)
    for name in ("summary.json", "unmute-audit-results.csv", "vctk-audit-results.csv", "ears-audit-results.csv"):
        shutil.copy2(audit_dir / name, run_dir / name)
    manifest = {
        "source_audit_run_id": str(run_id),
        "catalogue_import_workflow_run_id": str(import_run_id or run_id),
        "source_repository": summary["source_repository"],
        "source_revision": revision,
        "audit_model": summary["audit_model"],
        "generated_at": summary["generated_at"],
        "discovered_total": sum(int(pool["discovered"]) for pool in summary["pools"].values()),
        "automatic_pass_total": len(passing_rows),
        "review_total": sum(int(pool["review"]) for pool in summary["pools"].values()),
        "fail_total": sum(int(pool["fail"]) for pool in summary["pools"].values()),
    }
    (run_dir / "import-manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )

    # A previous import may have used the import-workflow run ID as the
    # directory name. Remove only a duplicate record of this exact source
    # audit (same pinned revision and generated_at), never a different audit.
    audit_results_root = repository_root / "voice_library" / "audit-results"
    for previous_dir in audit_results_root.glob("run-*"):
        if previous_dir == run_dir or not previous_dir.is_dir():
            continue
        previous_manifest_path = previous_dir / "import-manifest.json"
        if not previous_manifest_path.is_file():
            continue
        try:
            previous_manifest = json.loads(previous_manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if (
            previous_manifest.get("source_revision") == revision
            and previous_manifest.get("generated_at") == summary["generated_at"]
        ):
            shutil.rmtree(previous_dir)

    # Extend the source register with the measured inventory at this exact revision.
    sources_path = repository_root / "voice_library" / "sources.csv"
    source_fields, source_rows = _read_csv(sources_path)
    new_source_columns = [
        "files_found_at_pinned_revision",
        "automatic_pass_count",
        "automatic_review_count",
        "automatic_fail_count",
        "audit_model",
        "audit_source_revision",
        "audit_run_url",
    ]
    for field in new_source_columns:
        if field not in source_fields:
            source_fields.append(field)
    source_id_by_pool = {pool: info["source_id"] for pool, info in SOURCE_INFO.items()}
    for source_row in source_rows:
        pool = next((key for key, value in source_id_by_pool.items() if value == source_row.get("source_id")), None)
        if pool is None:
            continue
        measured = summary["pools"][pool]
        source_row["files_found_at_pinned_revision"] = str(measured["discovered"])
        source_row["automatic_pass_count"] = str(measured["automatic_pass"])
        source_row["automatic_review_count"] = str(measured["review"])
        source_row["automatic_fail_count"] = str(measured["fail"])
        source_row["audit_model"] = summary["audit_model"]
        source_row["audit_source_revision"] = revision
        source_row["audit_run_url"] = f"https://github.com/m-ibm/AudioNovel/actions/runs/{run_id}"
        if pool == "vctk":
            note = (
                f"Audit at pinned revision {revision} found {measured['discovered']} files matching "
                "the configured pXXX_023.wav selection, while the source survey reports 110 speakers. "
                "The five-entry difference remains unresolved; do not infer or create missing profiles."
            )
            existing_note = source_row.get("notes", "").strip()
            if note not in existing_note:
                source_row["notes"] = (existing_note + " " + note).strip()
    _write_csv(sources_path, source_fields, source_rows)

    counts = Counter(row["automatic_status"] for row in audit_rows)
    return {
        "catalogue_profiles": len(ordered_rows),
        "new_automatic_profiles": sum(profile_id not in {row["profile_id"] for row in existing_rows} for profile_id in passing_rows),
        "automatic_pass": counts.get("pass", 0),
        "review": counts.get("review", 0),
        "fail": counts.get("fail", 0),
        "discovered": len(audit_rows),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--repository-root", type=Path, default=Path("."))
    parser.add_argument("--run-id", required=True, help="Workflow run ID that produced the source audit artifact")
    parser.add_argument("--import-run-id", default="", help="Workflow run ID performing this catalogue import")
    args = parser.parse_args()
    counts = import_artifact(
        args.artifact_root, args.repository_root, args.run_id, args.import_run_id
    )
    print(json.dumps(counts, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
