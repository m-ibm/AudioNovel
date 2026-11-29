"""Tests that the backend counts text with XTTS's exact loaded tokenizer."""
from __future__ import annotations

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from voxnovel_xtts_backend import VoxNovelTTSBackend


class RecordingTokenizer:
    def __init__(self):
        self.calls = []

    def encode(self, text, lang):
        self.calls.append((text, lang))
        print("Coqui advisory character warning")
        return [11, 12, 13, 14]


class XttsTokenCountTests(unittest.TestCase):
    def test_uses_loaded_tokenizer_and_model_limit(self):
        tokenizer = RecordingTokenizer()
        model = SimpleNamespace(
            tokenizer=tokenizer,
            args=SimpleNamespace(gpt_max_text_tokens=402),
        )
        tts = SimpleNamespace(synthesizer=SimpleNamespace(tts_model=model))

        backend = object.__new__(VoxNovelTTSBackend)
        with tempfile.TemporaryDirectory() as temp_dir:
            backend.voice_dir = Path(temp_dir)
            backend.selected_model = "tts_models/multilingual/multi-dataset/xtts_v2"
            backend.device = "cpu"
            backend._token_count_cache = {}
            backend.get_api_tts = lambda model_name, device: tts

            captured = io.StringIO()
            with contextlib.redirect_stdout(captured):
                count, hard_limit = backend.count_xtts_tokens(
                    "  HELLO, WORLD  ", "speaker_a", "en-US"
                )
                cached_count, cached_limit = backend.count_xtts_tokens(
                    "  HELLO, WORLD  ", "speaker_a", "en-US"
                )

        self.assertEqual((count, hard_limit), (4, 402))
        self.assertEqual((cached_count, cached_limit), (4, 402))
        self.assertEqual(tokenizer.calls, [("hello, world", "en")])
        # The repetitive warning is suppressed during token-count probes.
        self.assertEqual(captured.getvalue(), "")


if __name__ == "__main__":
    unittest.main()
