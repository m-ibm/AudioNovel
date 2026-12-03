"""Unit tests for the multi-engine TTS adapter helpers."""
from __future__ import annotations

import ast
import os
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import voxnovel_tts_engine as engine
from voxnovel_tts_worker import pocket_generation_kwargs



class IncrementalImportIsolationTests(unittest.TestCase):
    def test_xtts_backend_is_imported_only_inside_xtts_selection(self):
        source_path = Path(__file__).resolve().parents[1] / "voxnovel_incremental.py"
        tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
        top_level_xtts_imports = [
            node for node in tree.body
            if isinstance(node, ast.ImportFrom) and node.module == "voxnovel_xtts_backend"
        ]
        self.assertEqual(top_level_xtts_imports, [], "XTTS backend must not load during module import")

        main_function = next(
            node for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "main"
        )
        guarded_imports = []
        for node in ast.walk(main_function):
            if not isinstance(node, ast.If):
                continue
            condition = ast.dump(node.test)
            if "is_xtts_engine" not in condition:
                continue
            guarded_imports.extend(
                child for child in ast.walk(node)
                if isinstance(child, ast.ImportFrom) and child.module == "voxnovel_xtts_backend"
            )
        self.assertEqual(len(guarded_imports), 1, "XTTS backend import must be guarded by XTTS engine selection")


class KokoroAssignmentTests(unittest.TestCase):
    def test_assignments_use_full_book_word_counts_and_gender(self):
        rows = [
            {"voice_actor": "narrator.F", "Text": "one two three four five"},
            {"voice_actor": "support.F", "Text": "one two"},
            {"voice_actor": "detective.M", "Text": "one two three"},
        ]
        assigned = engine.assign_kokoro_voices(rows, accent="american", main_per_gender=1)
        self.assertEqual(assigned["narrator.F"]["voice_id"], "af_heart")
        self.assertEqual(assigned["support.F"]["voice_id"], "af_bella")
        self.assertEqual(assigned["detective.M"]["voice_id"], "am_fenrir")
        self.assertEqual(assigned["narrator.F"]["role"], "main")
        self.assertEqual(assigned["support.F"]["role"], "supporting")
        self.assertEqual(assigned["narrator.F"]["full_book_word_count"], "5")
        self.assertEqual(assigned["detective.M"]["gender"], "M")

    def test_best_pool_still_matches_actor_gender(self):
        assigned = engine.assign_kokoro_voices(
            [{"voice_actor": "woman.F", "Text": "a b"}, {"voice_actor": "man.M", "Text": "a b"}],
            accent="best",
        )
        self.assertTrue(assigned["woman.F"]["voice_id"].startswith(("af_", "bf_")))
        self.assertTrue(assigned["man.M"]["voice_id"].startswith(("am_", "bm_")))

    def test_unknown_gender_suffix_is_ignored_during_cast_ranking(self):
        assigned = engine.assign_kokoro_voices([
            {"voice_actor": "unknown", "Text": "ignored"},
            {"voice_actor": "woman.F", "Text": "hello"},
        ])
        self.assertNotIn("unknown", assigned)
        self.assertEqual(assigned["woman.F"]["voice_id"], "af_heart")

    def test_invalid_accent_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unsupported Kokoro"):
            engine.assign_kokoro_voices([], accent="Australian")


class ReferenceAssetTests(unittest.TestCase):
    def _fake_ffmpeg(self, command, check):
        target = Path(command[-1])
        target.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(target), "wb") as output:
            output.setnchannels(1)
            output.setsampwidth(2)
            output.setframerate(24000)
            output.writeframes(b"\x01\x00" * 2400)

    def test_pocket_assets_combine_references_with_pause(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            actor = root / "tortoise" / "voices" / "test.F"
            actor.mkdir(parents=True)
            (actor / "1.wav").write_bytes(b"source-one")
            (actor / "2.mp3").write_bytes(b"source-two")
            with patch.object(engine, "_ffmpeg_path", return_value="/fake/ffmpeg"), \
                 patch.object(engine.subprocess, "run", side_effect=self._fake_ffmpeg):
                assets = engine.prepare_reference_assets(
                    root, ["test.F"], root / "Working_files" / ".work" / "refs", "pocket"
                )
            self.assertEqual(len(assets["test.F"]["reference_files"]), 2)
            self.assertTrue(Path(assets["test.F"]["pocket_prompt"]).is_file())
            with wave.open(assets["test.F"]["pocket_prompt"], "rb") as prompt:
                self.assertEqual(prompt.getnframes(), 2400 + 8400 + 2400)
            self.assertEqual(len(assets["test.F"]["reference_hashes"]), 2)

    def test_missing_actor_reference_fails_fast(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                engine.actor_reference_files(Path(tmp), "missing.M")


class PocketAPICompatibilityTests(unittest.TestCase):
    def test_pocket_401_default_does_not_pass_unsupported_false_option(self):
        def pocket_401(model_state, text_to_generate, max_tokens=50,
                       frames_after_eos=None, copy_state=True):
            return None

        options = {
            "max_tokens": None,
            "teacher_force_previous_chunk": False,
            "frames_after_eos": None,
        }
        self.assertEqual(pocket_generation_kwargs(pocket_401, options), {})

    def test_pocket_401_rejects_teacher_forcing_with_actionable_error(self):
        def pocket_401(model_state, text_to_generate, max_tokens=50,
                       frames_after_eos=None, copy_state=True):
            return None

        with self.assertRaisesRegex(RuntimeError, "Pocket TTS 4.0.1 does not expose"):
            pocket_generation_kwargs(
                pocket_401,
                {"teacher_force_previous_chunk": True},
            )

    def test_pocket_generation_options_are_passed_when_supported(self):
        def pocket_with_teacher_forcing(
            model_state, text_to_generate, max_tokens=None, frames_after_eos=None,
            copy_state=True, teacher_force_previous_chunk=False,
        ):
            return None

        self.assertEqual(
            pocket_generation_kwargs(
                pocket_with_teacher_forcing,
                {
                    "max_tokens": 120,
                    "frames_after_eos": 3,
                    "teacher_force_previous_chunk": True,
                },
            ),
            {
                "max_tokens": 120,
                "frames_after_eos": 3,
                "teacher_force_previous_chunk": True,
            },
        )


class WorkerDistributionNameTests(unittest.TestCase):
    def _preflight_and_capture_names(self, engine_name: str) -> set[str]:
        with tempfile.TemporaryDirectory() as tmp:
            interpreter = Path(tmp) / "python"
            interpreter.write_text("#!/bin/sh\\nexit 0\\n", encoding="utf-8")
            captured: set[str] = set()

            def fake_run(command, check, capture_output, text):
                code = command[2]
                names_line = next(line for line in code.splitlines() if line.startswith("names = "))
                names = set(ast.literal_eval(names_line.split("=", 1)[1].strip()))
                captured.update(names)
                metadata = {"python": str(interpreter), **{name: "1.0" for name in names}}
                if "importlib.metadata" in code:
                    return engine.subprocess.CompletedProcess(
                        command, 0, __import__("json").dumps(metadata) + "\\n", ""
                    )
                return engine.subprocess.CompletedProcess(command, 0, "", "")

            with patch.object(engine, "resolve_worker_python", return_value=interpreter), \\
                 patch.object(engine.subprocess, "run", side_effect=fake_run):
                engine.inspect_worker_environment(Path(tmp), engine_name)
            return captured

    def test_kokoro_checks_attrs_distribution_not_attr_import_module(self):
        names = self._preflight_and_capture_names("kokoro")
        self.assertIn("attrs", names)
        self.assertNotIn("attr", names)

    def test_openvoice_checks_melotts_distribution_not_import_package_name(self):
        names = self._preflight_and_capture_names("openvoice")
        self.assertIn("melotts", names)
        self.assertNotIn("melo", names)


class WorkerEnvironmentPreflightTests(unittest.TestCase):
    def test_missing_worker_distribution_fails_before_model_startup(self):
        with tempfile.TemporaryDirectory() as tmp:
            interpreter = Path(tmp) / "python"
            interpreter.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            completed = engine.subprocess.CompletedProcess(
                args=[str(interpreter), "-c", "metadata-check"],
                returncode=0,
                stdout='{"python": "/fake/worker/python", "numpy": "not-installed"}\n',
                stderr="",
            )
            with patch.object(engine, "resolve_worker_python", return_value=interpreter), \
                 patch.object(engine.subprocess, "run", return_value=completed):
                with self.assertRaisesRegex(RuntimeError, "missing distributions: numpy"):
                    engine.inspect_worker_environment(Path(tmp), "pocket")

    def test_runtime_import_failure_is_reported_with_selected_interpreter(self):
        with tempfile.TemporaryDirectory() as tmp:
            interpreter = Path(tmp) / "python"
            interpreter.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            packages = [
                "pocket-tts", "torch", "numpy", "scipy", "soundfile",
                "transformers", "misaki", "spacy", "phonemizer-fork",
                "espeakng-loader", "sentencepiece", "safetensors", "tokenizers",
            ]
            versions = {"python": str(interpreter), **{name: "1.0" for name in packages}}
            metadata = engine.subprocess.CompletedProcess(
                args=[], returncode=0, stdout=__import__("json").dumps(versions) + "\n", stderr=""
            )
            import_failure = engine.subprocess.CalledProcessError(
                1, [str(interpreter), "-c", "import-check"],
                output="", stderr="ModuleNotFoundError: No module named 'numpy'",
            )
            with patch.object(engine, "resolve_worker_python", return_value=interpreter), \
                 patch.object(engine.subprocess, "run", side_effect=[metadata, import_failure]):
                with self.assertRaisesRegex(RuntimeError, str(interpreter)):
                    engine.inspect_worker_environment(Path(tmp), "pocket")


class WorkerProtocolTests(unittest.TestCase):
    def test_persistent_jsonl_worker_init_synthesis_and_shutdown(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            script = root / "voxnovel_tts_worker.py"
            script.write_text(
                "import json,sys\n"
                "for line in sys.stdin:\n"
                " d=json.loads(line)\n"
                " if d['op']=='init': print(json.dumps({'ok':True,'event':'ready','versions':{'fake':'1'}}),flush=True)\n"
                " elif d['op']=='synthesize': print(json.dumps({'ok':True,'sample_rate':24000}),flush=True)\n"
                " elif d['op']=='shutdown': print(json.dumps({'ok':True,'event':'shutdown'}),flush=True); break\n",
                encoding="utf-8",
            )
            worker = engine.JsonlTTSWorker(root, "pocket", "cpu", {}, python=sys.executable)
            try:
                self.assertEqual(worker.info["versions"]["fake"], "1")
                output = worker.synthesize("hello", "speaker.M", "en", root / "out.wav")
                self.assertEqual(output["sample_rate"], 24000)
            finally:
                worker.close()
            self.assertIsNone(worker.process)


class InterpreterResolutionTests(unittest.TestCase):
    def test_explicit_worker_python_is_resolved(self):
        with tempfile.TemporaryDirectory() as tmp:
            executable = Path(tmp) / "python"
            executable.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            self.assertEqual(
                engine.resolve_worker_python(Path(tmp), "pocket", executable),
                executable.resolve(),
            )

    def test_default_venv_interpreters_preserve_uv_python_symlinks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_python = root / ".uv" / "python3.11"
            base_python.parent.mkdir(parents=True)
            base_python.write_text("#!/bin/sh\\nexit 0\\n", encoding="utf-8")

            for engine_name, env_name in (("pocket", "common"), ("kokoro", "common"),
                                          ("openvoice", "openvoice")):
                with self.subTest(engine=engine_name):
                    venv_python = (
                        root / "tts_comparison" / ".venvs" / env_name / "bin" / "python"
                    )
                    venv_python.parent.mkdir(parents=True, exist_ok=True)
                    if not venv_python.exists():
                        venv_python.symlink_to(base_python)
                    selected = engine.resolve_worker_python(root, engine_name)
                    self.assertEqual(selected, Path(os.path.abspath(venv_python)))
                    self.assertTrue(selected.is_symlink())
                    self.assertNotEqual(selected, base_python.resolve())

    def test_explicit_worker_python_preserves_symlink(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_python = root / "uv-python"
            base_python.write_text("#!/bin/sh\\nexit 0\\n", encoding="utf-8")
            venv_python = root / "venv" / "bin" / "python"
            venv_python.parent.mkdir(parents=True)
            venv_python.symlink_to(base_python)

            selected = engine.resolve_worker_python(root, "pocket", venv_python)
            self.assertEqual(selected, Path(os.path.abspath(venv_python)))
            self.assertTrue(selected.is_symlink())

    def test_launching_symlinked_worker_keeps_virtual_environment_active(self):
        with tempfile.TemporaryDirectory() as tmp:
            project_root = Path(tmp)
            env_dir = project_root / "tts_comparison" / ".venvs" / "common"
            python_path = env_dir / "bin" / "python"
            python_path.parent.mkdir(parents=True)
            (env_dir / "pyvenv.cfg").write_text(
                f"home = {Path(sys.executable).parent}\n"
                "include-system-site-packages = false\n",
                encoding="utf-8",
            )
            python_path.symlink_to(Path(sys.executable))

            selected = engine.resolve_worker_python(project_root, "pocket")
            completed = engine.subprocess.run(
                [
                    str(selected),
                    "-c",
                    "import json, sys; print(json.dumps({'prefix': sys.prefix, 'base_prefix': sys.base_prefix}))",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            info = __import__("json").loads(completed.stdout)
            self.assertEqual(Path(info["prefix"]), env_dir)
            self.assertNotEqual(info["prefix"], info["base_prefix"])

    def test_missing_common_environment_has_actionable_error(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"VOXNOVEL_COMMON_TTS_PYTHON": ""}):
            with self.assertRaisesRegex(FileNotFoundError, "VOXNOVEL_COMMON_TTS_PYTHON"):
                engine.resolve_worker_python(Path(tmp), "kokoro")


if __name__ == "__main__":
    unittest.main()
