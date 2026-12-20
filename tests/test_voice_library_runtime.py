from __future__ import annotations

import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.voice_library import runtime
from voxnovel_tts_engine import (
    actor_reference_files as engine_actor_reference_files,
    collect_reference_hashes,
)


class VoiceRuntimeTests(unittest.TestCase):
    def test_incremental_engine_adapter_resolves_registered_ears_voice(self):
        payload = b"ears-p004 source reference"
        digest = hashlib.sha256(payload).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reference = root / "voice_library" / "references" / "ears-p004.wav"
            reference.parent.mkdir(parents=True)
            reference.write_bytes(payload)
            registry_dir = root / "voice_library"
            (registry_dir / "voice_registry.json").write_text(
                json.dumps({
                    "profiles": {
                        "ears-p004": {
                            "profile_id": "ears-p004",
                            "reference": {
                                "local_path": "voice_library/references/ears-p004.wav",
                                "files": [{"path": "voice_library/references/ears-p004.wav"}],
                                "sha256": digest,
                                "url": "https://example.invalid/ears-p004.wav",
                            },
                        }
                    }
                }),
                encoding="utf-8",
            )
            self.assertEqual(engine_actor_reference_files(root, "ears-p004"), [reference])
            self.assertEqual(
                collect_reference_hashes(root, ["ears-p004"])["ears-p004"],
                [{"path": "ears-p004.wav", "sha256": digest}],
            )

    def test_original_folder_is_preferred_over_registry_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "tortoise" / "voices" / "original.M"
            folder.mkdir(parents=True)
            original = folder / "1.wav"
            original.write_bytes(b"original")
            registry_dir = root / "voice_library"
            registry_dir.mkdir()
            (registry_dir / "voice_registry.json").write_text(
                '{"profiles":{"original.M":{"profile_id":"original.M","reference":{}}}}',
                encoding="utf-8",
            )
            self.assertEqual(runtime.actor_reference_files(root, "original.M"), [original])

    def test_bundled_reference_is_used_when_hash_matches(self):
        payload = b"pinned reference audio"
        digest = hashlib.sha256(payload).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "voice_library" / "references" / "ears-p001.wav"
            target.parent.mkdir(parents=True)
            target.write_bytes(payload)
            profile = {"profile_id":"ears-p001","reference":{
                "local_path":"voice_library/references/ears-p001.wav",
                "sha256":digest,"url":"https://example.invalid/ears-p001.wav"
            }}
            self.assertEqual(runtime.resolve_profile_reference_files(root, profile), [target])

    def test_missing_reference_downloads_and_hash_verifies_atomically(self):
        payload = b"downloaded pinned audio"
        digest = hashlib.sha256(payload).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            profile = {"profile_id":"ears-p001","reference":{
                "local_path":"voice_library/references/ears-p001.wav",
                "sha256":digest,"url":"https://example.invalid/ears-p001.wav"
            }}
            with patch.object(runtime, "urlopen", return_value=io.BytesIO(payload)):
                paths = runtime.resolve_profile_reference_files(root, profile)
            self.assertEqual(paths[0].read_bytes(), payload)
            self.assertEqual(runtime.sha256_file(paths[0]), digest)
            self.assertFalse(paths[0].with_name(paths[0].name + ".part").exists())

    def test_reference_path_cannot_escape_project_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            profile = {"profile_id": "bad-path", "reference": {
                "local_path": "../../outside.wav",
                "sha256": "0" * 64,
                "url": "https://example.invalid/outside.wav",
            }}
            with self.assertRaisesRegex(ValueError, "escapes the project root"):
                runtime.resolve_profile_reference_files(root, profile)

    def test_assignment_requires_approved_external_but_allows_pending_train_manual_choice(self):
        profiles = {
            "ears-p004": {
                "profile_type": "external",
                "source": {"assignment_permitted": True},
                "engines": {
                    "pocket": {"generation_test": "passed", "user_review": "approved"}
                },
            },
            "unmute-0001": {
                "profile_type": "external",
                "source": {"assignment_permitted": True},
                "engines": {
                    "pocket": {"generation_test": "not_run", "user_review": "pending"}
                },
            },
            "train_atkins.F": {
                "profile_type": "legacy",
                "source": {"assignment_permitted": False},
                "engines": {
                    "pocket": {"generation_test": "not_run", "user_review": "pending"}
                },
            },
            "william.M": {
                "profile_type": "legacy",
                "source": {"assignment_permitted": False},
                "engines": {
                    "pocket": {"generation_test": "not_run", "user_review": "rejected"}
                },
            },
        }
        self.assertEqual(
            runtime.voice_assignment_issues(
                profiles, ["ears-p004", "train_atkins.F"], "pocket"
            ),
            {},
        )
        issues = runtime.voice_assignment_issues(
            profiles, ["unmute-0001", "william.M"], "pocket"
        )
        self.assertEqual(set(issues), {"unmute-0001", "william.M"})

    def test_rejected_profiles_are_engine_specific(self):
        profiles = {
            "william.M": {
                "engines": {
                    "pocket": {"user_review": "rejected", "generation_test": "not_run"},
                    "xtts": {"user_review": "pending", "generation_test": "passed"},
                }
            },
            "train_atkins.F": {
                "engines": {
                    "pocket": {"user_review": "pending", "generation_test": "not_run"}
                }
            },
            "ears-p004": {
                "engines": {
                    "pocket": {"user_review": "approved", "generation_test": "passed"}
                }
            },
        }
        self.assertEqual(
            runtime.rejected_profiles_for_engine(profiles, "pocket"),
            {"william.M"},
        )
        self.assertEqual(
            runtime.rejected_profiles_for_engine(profiles, "xtts"),
            set(),
        )

    def test_invalidation_deletes_only_rows_whose_voice_actor_changed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for filename in ("pocket.wav", "xtts.wav", "kokoro.wav", "train.wav", "unselected.wav"):
                (root / filename).write_bytes(filename.encode("utf-8"))
            rows = {
                "pocket-row": {
                    "status": "generated", "tts_engine": "pocket",
                    "voice_actor": "william.M", "file": "pocket.wav",
                },
                "xtts-row": {
                    "status": "generated", "tts_engine": "xtts",
                    "voice_actor": "william.M", "file": "xtts.wav",
                },
                "kokoro-row": {
                    "status": "generated", "tts_engine": "kokoro",
                    "voice_actor": "william.M", "file": "kokoro.wav",
                },
                "train-row": {
                    "status": "generated", "tts_engine": "pocket",
                    "voice_actor": "train_atkins.F", "file": "train.wav",
                },
                "unselected-row": {
                    "status": "generated", "tts_engine": "pocket",
                    "voice_actor": "william.M", "file": "unselected.wav",
                },
            }
            # Two rows changed actor. Unchanged rows and rows omitted from the
            # current selection must retain their existing WAVs and manifest state.
            invalidated = runtime.invalidate_changed_voice_audio(
                root,
                rows,
                {
                    "pocket-row": "ears-p004",
                    "xtts-row": "ears-p005",
                    "kokoro-row": "william.M",
                    "train-row": "train_atkins.F",
                },
            )
            self.assertEqual(
                {item["audio_id"] for item in invalidated},
                {"pocket-row", "xtts-row"},
            )
            self.assertFalse((root / "pocket.wav").exists())
            self.assertFalse((root / "xtts.wav").exists())
            self.assertTrue((root / "kokoro.wav").is_file())
            self.assertTrue((root / "train.wav").is_file())
            self.assertTrue((root / "unselected.wav").is_file())
            self.assertEqual(rows["pocket-row"]["status"], "invalidated")
            self.assertEqual(rows["pocket-row"]["invalidated_reason"], "voice_actor_changed")
            self.assertEqual(rows["pocket-row"]["invalidated_previous_voice_actor"], "william.M")
            self.assertEqual(rows["pocket-row"]["invalidated_new_voice_actor"], "ears-p004")
            self.assertEqual(rows["xtts-row"]["status"], "invalidated")
            self.assertEqual(rows["kokoro-row"]["status"], "generated")
            self.assertEqual(rows["unselected-row"]["status"], "generated")

    def test_invalidation_refuses_paths_outside_output_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = {
                "unsafe": {
                    "status": "generated", "tts_engine": "pocket",
                    "voice_actor": "william.M", "file": "../outside.wav",
                }
            }
            with self.assertRaisesRegex(ValueError, "unsafe manifest file"):
                runtime.invalidate_changed_voice_audio(
                    root, rows, {"unsafe": "ears-p004"}
                )

    def test_bad_local_hash_is_replaced_only_after_verified_download(self):
        payload = b"correct audio"
        digest = hashlib.sha256(payload).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "voice_library" / "references" / "ears-p001.wav"
            target.parent.mkdir(parents=True)
            target.write_bytes(b"bad local copy")
            profile = {"profile_id":"ears-p001","reference":{
                "local_path":"voice_library/references/ears-p001.wav",
                "sha256":digest,"url":"https://example.invalid/ears-p001.wav"
            }}
            with patch.object(runtime, "urlopen", return_value=io.BytesIO(payload)):
                paths = runtime.resolve_profile_reference_files(root, profile)
            self.assertEqual(paths[0].read_bytes(), payload)


if __name__ == "__main__":
    unittest.main()
