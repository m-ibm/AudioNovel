from __future__ import annotations

import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.voice_library import runtime


class VoiceRuntimeTests(unittest.TestCase):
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
