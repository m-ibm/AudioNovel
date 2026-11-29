"""Tests for default pause configuration and strict partial JSON overrides."""
import json
import tempfile
import unittest
from pathlib import Path

from voxnovel_pause_config import DEFAULT_PAUSES, load_pause_config


class PauseConfigTests(unittest.TestCase):
    def override(self, value):
        handle = tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".json", delete=False)
        with handle:
            json.dump(value, handle)
        self.addCleanup(Path(handle.name).unlink, missing_ok=True)
        return Path(handle.name)

    def test_defaults_match_existing_pause_durations(self):
        self.assertEqual(load_pause_config(), DEFAULT_PAUSES)

    def test_nested_partial_override_preserves_every_omitted_default(self):
        actual = load_pause_config(self.override({"chunk_pauses_ms": {"question": 123}}))
        self.assertEqual(actual["chunk_pauses_ms"]["question"], 123)
        self.assertEqual(actual["chunk_pauses_ms"]["period"], 320)
        self.assertEqual(actual["inter_row_pause_ms"], 750)

    def test_multiple_overrides_merge(self):
        actual = load_pause_config(self.override({
            "chunk_pauses_ms": {"question": 123, "comma": 99},
            "inter_row_pause_ms": 900,
        }))
        self.assertEqual(actual["chunk_pauses_ms"]["question"], 123)
        self.assertEqual(actual["chunk_pauses_ms"]["comma"], 99)
        self.assertEqual(actual["inter_row_pause_ms"], 900)

    def test_unknown_keys_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "unknown key"):
            load_pause_config(self.override({"chunk_pauses_ms": {"queston": 123}}))

    def test_negative_boolean_float_and_string_values_are_rejected(self):
        for value in (-1, True, 1.5, "123"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "non-negative integer"):
                    load_pause_config(self.override({"inter_row_pause_ms": value}))

    def test_wrong_json_shapes_are_rejected(self):
        for value in ([], {"chunk_pauses_ms": 100}):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    load_pause_config(self.override(value))

    def test_malformed_json_fails_clearly(self):
        handle = tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".json", delete=False)
        with handle:
            handle.write("{invalid")
        path = Path(handle.name)
        self.addCleanup(path.unlink, missing_ok=True)
        with self.assertRaisesRegex(ValueError, "Cannot load pause override"):
            load_pause_config(path)


if __name__ == "__main__":
    unittest.main()
