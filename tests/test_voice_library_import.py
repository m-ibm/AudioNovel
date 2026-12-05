"""Tests for importing automatic-pass profiles from an audit artifact."""
from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from scripts.voice_library.import_audit_catalogue import import_artifact


PROFILE_FIELDS = [
    "profile_id", "reference_root", "reference_files", "legacy_actor_suffix",
    "source_id", "source_speaker_id", "source_license", "attribution", "usage_status",
    "perceived_gender_presentation", "perceived_age_range", "accent_language", "vocal_character",
    "source_metadata_age", "source_metadata_gender", "source_metadata_accent",
    "recording_quality_review", "narration_suitability_review", "identity_consistency_review",
    "pocket_status", "openvoice_status", "xtts_status", "kokoro_reference_mode",
    "audition_status", "audition_notes", "pocket_rating",
]
SOURCE_FIELDS = [
    "source_id", "collection", "repository_path", "source_url", "speaker_count_reported",
    "license", "attribution_requirement", "personal_noncommercial_status",
    "initial_disposition", "notes",
]


def _profile(profile_id: str, pool: str, source_path: str, license_name: str):
    return {
        "profile_id": profile_id,
        "source": {
            "pool": pool,
            "source_speaker_id": profile_id.split("-", 1)[1],
            "source_file": source_path,
            "license": license_name,
        },
        "reference": {
            "sha256": "a" * 64,
            "selected_variant": "original",
            "local_path": f"Working_files/voice_library/references/{profile_id}.wav",
        },
        "automatic_audit": {
            "status": "pass",
            "audited_at": "2026-12-04T16:00:00+00:00",
            "language": {
                "model": "faster-whisper/tiny",
                "language": "en",
                "language_probability": 0.99,
                "transcript_word_count": 20,
                "mean_no_speech_probability": 0.02,
            },
            "audio": {
                "duration_seconds": 10.0,
                "sample_rate_hz": 24000,
                "channels": 1,
                "mean_volume_dbfs": -22.0,
                "peak_volume_dbfs": -3.0,
                "silence_percent": 4.0,
            },
        },
        "engines": {
            engine: {
                "reference_compatibility": "not_tested",
                "generation_test": "not_run",
                "user_review": "pending",
                "assignment_ready": False,
            }
            for engine in ("pocket", "openvoice", "xtts")
        },
    }


class ImportAuditCatalogueTests(unittest.TestCase):
    def _make_fixture(self, root: Path):
        artifact = root / "artifact"
        audit = artifact / "Working_files" / "voice_library" / "audit"
        audit.mkdir(parents=True)
        (artifact / "voice_library").mkdir(parents=True)

        profiles = {
            "unmute-0a67": _profile(
                "unmute-0a67", "unmute", "voice-donations/0a67.wav", "CC0"
            ),
            "vctk-p225": _profile(
                "vctk-p225", "vctk", "vctk/p225_023.wav", "CC BY 4.0"
            ),
            "ears-p001": _profile(
                "ears-p001", "ears", "ears/p001/freeform_speech_01.wav", "CC BY-NC 4.0"
            ),
        }
        registry = {
            "schema_version": 1,
            "source_repository": "kyutai/tts-voices",
            "source_revision": "revision-123",
            "profiles": profiles,
            "engines": {
                engine: {
                    "auto_candidate_profile_ids": sorted(profiles),
                    "generation_passed_profile_ids": [],
                    "assignment_ready_profile_ids": [],
                }
                for engine in ("pocket", "openvoice", "xtts")
            },
        }
        (artifact / "voice_library" / "voice_registry.json").write_text(
            json.dumps(registry), encoding="utf-8"
        )
        summary = {
            "source_repository": "kyutai/tts-voices",
            "source_revision": "revision-123",
            "audit_model": "faster-whisper/tiny",
            "generated_at": "2026-12-04T16:00:00+00:00",
            "pools": {
                "unmute": {"discovered": 2, "automatic_pass": 1, "review": 1, "fail": 0},
                "vctk": {"discovered": 1, "automatic_pass": 1, "review": 0, "fail": 0},
                "ears": {"discovered": 1, "automatic_pass": 1, "review": 0, "fail": 0},
            },
        }
        (audit / "summary.json").write_text(json.dumps(summary), encoding="utf-8")

        common = {
            "detected_language": "en",
            "language_probability": "0.99",
            "transcript_word_count": "20",
            "duration_seconds": "10.0",
            "sample_rate_hz": "24000",
            "channels": "1",
            "mean_volume_dbfs": "-22",
            "peak_volume_dbfs": "-3",
            "silence_percent": "4",
            "reason_codes": "",
        }
        pools = {
            "unmute": [
                {"profile_id": "unmute-0a67", "pool": "unmute",
                 "source_speaker_id": "0a67", "source_file": "voice-donations/0a67.wav",
                 "selected_variant": "original", "source_license": "CC0",
                 "automatic_status": "pass", **common},
                {"profile_id": "unmute-noise", "pool": "unmute",
                 "source_speaker_id": "noise", "source_file": "voice-donations/noise.wav",
                 "selected_variant": "original", "source_license": "CC0",
                 "automatic_status": "review", **common, "reason_codes": "low_mean_level"},
            ],
            "vctk": [
                {"profile_id": "vctk-p225", "pool": "vctk",
                 "source_speaker_id": "p225", "source_file": "vctk/p225_023.wav",
                 "selected_variant": "original", "source_license": "CC BY 4.0",
                 "automatic_status": "pass", **common},
            ],
            "ears": [
                {"profile_id": "ears-p001", "pool": "ears",
                 "source_speaker_id": "p001", "source_file": "ears/p001/freeform_speech_01.wav",
                 "selected_variant": "original", "source_license": "CC BY-NC 4.0",
                 "automatic_status": "pass", **common},
            ],
        }
        for pool, rows in pools.items():
            with (audit / f"{pool}-audit-results.csv").open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)

        repository = root / "repository"
        (repository / "voice_library").mkdir(parents=True)
        with (repository / "voice_library" / "profiles.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=PROFILE_FIELDS)
            writer.writeheader()
            writer.writerow({
                "profile_id": "legacy.M",
                "reference_root": "tortoise/voices/legacy.M",
                "reference_files": "1.wav",
                "source_id": "legacy_repository",
                "usage_status": "hold_pending_provenance_review",
            })
        with (repository / "voice_library" / "sources.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=SOURCE_FIELDS)
            writer.writeheader()
            for source_id, collection, license_name in (
                ("kyutai_voice_donations", "Unmute voice donations", "CC0"),
                ("kyutai_vctk", "VCTK", "CC BY 4.0"),
                ("kyutai_ears", "EARS", "CC BY-NC 4.0"),
            ):
                writer.writerow({
                    "source_id": source_id,
                    "collection": collection,
                    "license": license_name,
                    "notes": "Existing source note.",
                })
        return artifact, repository

    def test_imports_every_pass_but_not_review_or_fail_entries(self):
        with tempfile.TemporaryDirectory() as tmp:
            artifact, repository = self._make_fixture(Path(tmp))
            counts = import_artifact(artifact, repository, "42")
            rows = list(csv.DictReader(
                (repository / "voice_library" / "profiles.csv").open(encoding="utf-8")
            ))
            ids = {row["profile_id"] for row in rows}
            self.assertEqual(counts["new_automatic_profiles"], 3)
            self.assertEqual(counts["automatic_pass"], 3)
            self.assertEqual(counts["review"], 1)
            self.assertEqual(counts["discovered"], 4)
            self.assertEqual(ids, {"legacy.M", "unmute-0a67", "vctk-p225", "ears-p001"})
            imported = next(row for row in rows if row["profile_id"] == "ears-p001")
            self.assertEqual(imported["source_license"], "CC BY-NC 4.0")
            self.assertEqual(imported["automatic_audit_language"], "en")
            self.assertEqual(imported["pocket_status"], "not_tested")
            self.assertEqual(imported["audition_status"], "not_auditioned")
            self.assertEqual(imported["recording_quality_review"], "not_assessed")
            self.assertNotIn("unmute-noise", ids)

    def test_reimport_of_same_sha_preserves_human_review_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            artifact, repository = self._make_fixture(Path(tmp))
            import_artifact(artifact, repository, "42")
            path = repository / "voice_library" / "profiles.csv"
            rows = list(csv.DictReader(path.open(encoding="utf-8")))
            for row in rows:
                if row["profile_id"] == "unmute-0a67":
                    row["perceived_age_range"] = "reviewed by user"
                    row["pocket_status"] = "approved"
                    row["audition_status"] = "auditioned"
            with path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            import_artifact(artifact, repository, "43")
            rows = list(csv.DictReader(path.open(encoding="utf-8")))
            row = next(row for row in rows if row["profile_id"] == "unmute-0a67")
            self.assertEqual(row["perceived_age_range"], "reviewed by user")
            self.assertEqual(row["pocket_status"], "pass")
            self.assertEqual(row["audition_status"], "auditioned")

    def test_reimport_preserves_legacy_profiles_and_engine_approvals(self):
        with tempfile.TemporaryDirectory() as tmp:
            artifact, repository = self._make_fixture(Path(tmp))
            import_artifact(artifact, repository, "42")
            registry_path = repository / "voice_library" / "voice_registry.json"
            current = json.loads(registry_path.read_text(encoding="utf-8"))
            ears = current["profiles"]["ears-p001"]
            ears["engines"]["pocket"].update({
                "reference_compatibility": "confirmed",
                "generation_test": "passed",
                "user_review": "approved",
                "assignment_ready": True,
            })
            current["profiles"]["legacy.M"] = {
                "profile_id": "legacy.M",
                "profile_type": "legacy",
                "source": {"assignment_priority": 0, "assignment_permitted": False},
                "reference": {
                    "url": None, "sha256": None,
                    "local_path": "tortoise/voices/legacy.M",
                    "files": [{"path": "tortoise/voices/legacy.M/1.wav"}],
                },
                "automatic_audit": {
                    "status": "not_assessed", "audited_at": None,
                    "language": {}, "audio": {}, "checks": {},
                },
                "engines": {
                    engine: {
                        "reference_compatibility": "not_tested",
                        "generation_test": "not_run",
                        "user_review": "pending",
                        "assignment_ready": False,
                    } for engine in ("pocket", "openvoice", "xtts")
                },
            }
            registry_path.write_text(json.dumps(current), encoding="utf-8")

            import_artifact(artifact, repository, "43")
            merged = json.loads(registry_path.read_text(encoding="utf-8"))
            self.assertIn("legacy.M", merged["profiles"])
            self.assertEqual(
                merged["profiles"]["ears-p001"]["engines"]["pocket"]["user_review"],
                "approved",
            )
            self.assertEqual(
                merged["engines"]["pocket"]["assignment_ready_profile_ids"],
                ["ears-p001"],
            )
            rows = list(csv.DictReader(
                (repository / "voice_library" / "profiles.csv").open(encoding="utf-8")
            ))
            ears_row = next(row for row in rows if row["profile_id"] == "ears-p001")
            self.assertEqual(ears_row["pocket_status"], "pass")
            self.assertEqual(ears_row["audition_status"], "auditioned")


    def test_reimport_preserves_pocket_ratings_gender_and_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            artifact, repository = self._make_fixture(Path(tmp))
            import_artifact(artifact, repository, "42")
            registry_path = repository / "voice_library" / "voice_registry.json"
            current = json.loads(registry_path.read_text(encoding="utf-8"))
            profile = current["profiles"]["vctk-p225"]
            profile["user_assessments"] = {
                "pocket": {
                    "rating": 6,
                    "perceived_gender": "female",
                    "characteristics": ["not specified"],
                    "notes": [],
                }
            }
            profile["engines"]["pocket"].update({
                "reference_compatibility": "confirmed",
                "generation_test": "passed",
                "user_review": "rejected",
                "assignment_ready": False,
            })
            registry_path.write_text(json.dumps(current), encoding="utf-8")

            import_artifact(artifact, repository, "43")
            merged = json.loads(registry_path.read_text(encoding="utf-8"))
            assessment = merged["profiles"]["vctk-p225"]["user_assessments"]["pocket"]
            self.assertEqual(assessment["rating"], 6)
            self.assertEqual(assessment["perceived_gender"], "female")
            state = merged["profiles"]["vctk-p225"]["engines"]["pocket"]
            self.assertEqual(state["generation_test"], "passed")
            self.assertEqual(state["user_review"], "rejected")
            self.assertFalse(state["assignment_ready"])

            rows = list(csv.DictReader(
                (repository / "voice_library" / "profiles.csv").open(encoding="utf-8")
            ))
            row = next(row for row in rows if row["profile_id"] == "vctk-p225")
            self.assertEqual(row["pocket_rating"], "6")
            self.assertEqual(row["perceived_gender_presentation"], "Female")
            self.assertEqual(row["pocket_status"], "rejected")
            self.assertIn("Pocket rating: 6/9", row["audition_notes"])

    def test_registry_and_csv_pass_sets_must_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            artifact, repository = self._make_fixture(Path(tmp))
            registry_path = artifact / "voice_library" / "voice_registry.json"
            registry = json.loads(registry_path.read_text(encoding="utf-8"))
            registry["profiles"].pop("vctk-p225")
            registry_path.write_text(json.dumps(registry), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "do not exactly match"):
                import_artifact(artifact, repository, "42")


if __name__ == "__main__":
    unittest.main()
