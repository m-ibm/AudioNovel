#!/usr/bin/env python3
"""Shared orchestration helpers for isolated VoxNovel TTS engine workers.

No model package is imported here. The incremental renderer runs in its XTTS
environment and launches Pocket/Kokoro or OpenVoice in their own interpreters.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import wave
from pathlib import Path
from typing import Any

from scripts.voice_library.runtime import actor_reference_files as resolve_actor_reference_files


ENGINE_ADAPTER_VERSION = "1"
KOKORO_VOICES = {
    "american": {
        "F": [("af_heart", "A"), ("af_bella", "A-"), ("af_nicole", "B-"),
              ("af_aoede", "C+"), ("af_kore", "C+"), ("af_sarah", "C+"),
              ("af_alloy", "C"), ("af_nova", "C"), ("af_sky", "C-"),
              ("af_jessica", "D"), ("af_river", "D")],
        "M": [("am_fenrir", "C+"), ("am_michael", "C+"), ("am_puck", "C+"),
              ("am_echo", "D"), ("am_eric", "D"), ("am_liam", "D"),
              ("am_onyx", "D"), ("am_santa", "D-"), ("am_adam", "F+")],
    },
    "british": {
        "F": [("bf_emma", "B-"), ("bf_isabella", "C"), ("bf_alice", "D"), ("bf_lily", "D")],
        "M": [("bm_fable", "C"), ("bm_george", "C"), ("bm_lewis", "D+"), ("bm_daniel", "D")],
    },
}
GRADE_RANK = {"A+": 0, "A": 1, "A-": 2, "B+": 3, "B": 4, "B-": 5,
              "C+": 6, "C": 7, "C-": 8, "D+": 9, "D": 10, "D-": 11,
              "F+": 12, "F": 13}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def actor_reference_files(project_root: Path, actor: str) -> list[Path]:
    """Resolve original folders first, then verified/downloaded library profiles."""
    return resolve_actor_reference_files(project_root, actor)


def collect_reference_hashes(project_root: Path, actors: list[str]) -> dict[str, list[dict[str, str]]]:
    result: dict[str, list[dict[str, str]]] = {}
    for actor in actors:
        result[actor] = [{"path": p.name, "sha256": sha256_file(p)}
                         for p in actor_reference_files(project_root, actor)]
    return result


def assign_kokoro_voices(rows: list[dict[str, Any]], accent: str = "american",
                         main_per_gender: int = 2) -> dict[str, dict[str, str]]:
    """Reproduce the comparison's full-book, gender-correct cast ranking."""
    if accent not in {"american", "british", "best"}:
        raise ValueError(f"Unsupported Kokoro accent pool: {accent!r}")
    if main_per_gender < 0:
        raise ValueError("main_per_gender must be non-negative")

    actor_words: dict[str, int] = {}
    genders: dict[str, str] = {}
    for row in rows:
        actor = str(row.get("voice_actor", "")).strip()
        if not actor:
            continue
        suffix = actor.rsplit(".", 1)[-1].upper()
        # Match the comparison assignment: ignore non-gender-labelled actors
        # during cast ranking, then let the caller fail if one of the selected
        # actors actually needs a Kokoro voice. Never infer gender from names.
        if suffix not in {"M", "F"}:
            continue
        genders[actor] = suffix
        actor_words[actor] = actor_words.get(actor, 0) + len(str(row.get("Text", "") or "").split())

    accents = ["american", "british"] if accent == "best" else [accent]
    assignments: dict[str, dict[str, str]] = {}
    for gender in ("F", "M"):
        pool = [
            (voice, grade, accent_name)
            for accent_name in accents
            for voice, grade in KOKORO_VOICES[accent_name][gender]
        ]
        pool.sort(key=lambda item: (GRADE_RANK[item[1]], item[2], item[0]))
        if not pool and any(value == gender for value in genders.values()):
            raise ValueError(f"No Kokoro voices configured for gender {gender}")
        actors_for_gender = [actor for actor in actor_words if genders[actor] == gender]
        actors_for_gender.sort(key=lambda actor: (-actor_words[actor], actor.casefold()))
        for rank, actor in enumerate(actors_for_gender, start=1):
            voice_id, grade, accent_name = pool[(rank - 1) % len(pool)]
            assignments[actor] = {
                "voice_id": voice_id, "gender": gender, "grade": grade, "accent": accent_name,
                "rank_within_gender": str(rank),
                "role": "main" if rank <= main_per_gender else "supporting",
                "full_book_word_count": str(actor_words[actor]),
                "ranking_source": "book.csv (all rows)",
                "assignment_basis": "ranked by full-book spoken-word count; highest official Kokoro data grade first",
                "voice_reused": "yes" if rank > len(pool) else "no",
            }
    return assignments


def _ffmpeg_path() -> str:
    import shutil
    value = shutil.which("ffmpeg")
    if not value:
        raise RuntimeError("ffmpeg is required to decode MP3/WAV voice references; install it with Homebrew.")
    return value


def prepare_reference_assets(
    project_root: Path,
    actors: list[str],
    output_root: Path,
    engine: str,
    cache: dict[str, Any] | None = None,
    cache_stats: dict[str, int] | None = None,
) -> dict[str, dict[str, Any]]:
    """Normalize voice references, reusing verified outputs for unchanged sources.

    The optional cache is caller-owned. The audition tool places this metadata
    inside its existing clip-cache manifest, so no additional cache file is used.
    """
    if engine not in {"pocket", "openvoice"}:
        return {}
    ffmpeg = _ffmpeg_path()
    output_root.mkdir(parents=True, exist_ok=True)
    assets: dict[str, dict[str, Any]] = {}
    if cache_stats is not None:
        cache_stats.update({
            "normalized_refs_reused": 0,
            "normalized_refs_created": 0,
            "prompts_reused": 0,
            "prompts_created": 0,
        })

    def valid_normalized_wav(path: Path) -> bool:
        try:
            with wave.open(str(path), "rb") as wav:
                return (
                    wav.getnchannels() == 1
                    and wav.getsampwidth() == 2
                    and wav.getframerate() == 24000
                    and wav.getnframes() > 0
                )
        except (OSError, wave.Error):
            return False

    for actor in actors:
        source_files = actor_reference_files(project_root, actor)
        actor_dir = output_root / actor
        actor_dir.mkdir(parents=True, exist_ok=True)
        previous = cache.get(actor, {}) if isinstance(cache, dict) else {}
        if not isinstance(previous, dict):
            previous = {}

        prior_sources = previous.get("reference_hashes")
        source_hashes: list[dict[str, Any]] = []
        for index, source in enumerate(source_files):
            stat = source.stat()
            prior = (
                prior_sources[index]
                if isinstance(prior_sources, list) and len(prior_sources) > index
                and isinstance(prior_sources[index], dict)
                else {}
            )
            unchanged = (
                prior.get("path") == str(source.resolve())
                and prior.get("size_bytes") == stat.st_size
                and prior.get("mtime_ns") == stat.st_mtime_ns
                and prior.get("sha256")
            )
            source_hashes.append({
                "path": str(source.resolve()),
                "sha256": str(prior["sha256"]) if unchanged else sha256_file(source),
                "size_bytes": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
            })
        same_sources = prior_sources == source_hashes

        prior_normalized = previous.get("normalized_hashes")
        normalized: list[Path] = []
        normalized_hashes: list[dict[str, Any]] = []
        all_reused = True
        for index, source in enumerate(source_files, start=1):
            target = actor_dir / f"ref_{index:02d}.wav"
            prior = (
                prior_normalized[index - 1]
                if isinstance(prior_normalized, list) and len(prior_normalized) >= index
                and isinstance(prior_normalized[index - 1], dict)
                else {}
            )
            target_stat = target.stat() if target.is_file() else None
            stat_matches = (
                target_stat is not None
                and prior.get("size_bytes") == target_stat.st_size
                and prior.get("mtime_ns") == target_stat.st_mtime_ns
            )
            hash_matches = (
                target_stat is not None
                and (stat_matches or sha256_file(target) == prior.get("sha256"))
            )
            can_reuse_from_manifest = (
                same_sources
                and prior.get("path") == target.name
                and hash_matches
                and valid_normalized_wav(target)
            )
            # One-time migration for outputs created before the asset metadata:
            # their normalized WAVs must be newer than the source audio.
            can_reuse_legacy = (
                not prior_sources
                and target_stat is not None
                and valid_normalized_wav(target)
                and target_stat.st_mtime_ns >= source.stat().st_mtime_ns
            )

            if can_reuse_from_manifest or can_reuse_legacy:
                normalized_hash = (
                    str(prior["sha256"]) if can_reuse_from_manifest and stat_matches
                    else sha256_file(target)
                )
                if cache_stats is not None:
                    cache_stats["normalized_refs_reused"] += 1
            else:
                all_reused = False
                subprocess.run(
                    [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                     "-i", str(source), "-ac", "1", "-ar", "24000", "-c:a", "pcm_s16le", str(target)],
                    check=True,
                )
                if not valid_normalized_wav(target):
                    raise RuntimeError(f"FFmpeg produced an invalid normalized reference: {target}")
                normalized_hash = sha256_file(target)
                target_stat = target.stat()
                if cache_stats is not None:
                    cache_stats["normalized_refs_created"] += 1

            target_stat = target.stat()
            normalized.append(target)
            normalized_hashes.append({
                "path": target.name,
                "sha256": normalized_hash,
                "size_bytes": target_stat.st_size,
                "mtime_ns": target_stat.st_mtime_ns,
            })

        actor_asset: dict[str, Any] = {
            "reference_files": [str(path.resolve()) for path in normalized],
            "reference_hashes": source_hashes,
        }
        next_cache_entry: dict[str, Any] = {
            "reference_hashes": source_hashes,
            "normalized_hashes": normalized_hashes,
        }
        if engine == "pocket":
            composite = actor_dir / "pocket_prompt.wav"
            prior_prompt_sha = previous.get("pocket_prompt_sha256")
            composite_stat = composite.stat() if composite.is_file() else None
            prompt_stat_matches = (
                composite_stat is not None
                and previous.get("pocket_prompt_size_bytes") == composite_stat.st_size
                and previous.get("pocket_prompt_mtime_ns") == composite_stat.st_mtime_ns
            )
            can_reuse_prompt = (
                all_reused
                and composite_stat is not None
                and valid_normalized_wav(composite)
                and (
                    (same_sources and prior_prompt_sha and (
                        prompt_stat_matches or sha256_file(composite) == prior_prompt_sha
                    ))
                    or (
                        not prior_sources
                        and composite_stat.st_mtime_ns >= max(
                            (path.stat().st_mtime_ns for path in normalized),
                            default=0,
                        )
                    )
                )
            )
            if can_reuse_prompt:
                prompt_sha = (
                    str(prior_prompt_sha) if same_sources and prompt_stat_matches
                    else sha256_file(composite)
                )
                if cache_stats is not None:
                    cache_stats["prompts_reused"] += 1
            else:
                with wave.open(str(composite), "wb") as output:
                    output.setnchannels(1)
                    output.setsampwidth(2)
                    output.setframerate(24000)
                    for index, path in enumerate(normalized):
                        if index:
                            output.writeframes(b"\\x00\\x00" * int(24000 * 0.35))
                        with wave.open(str(path), "rb") as source:
                            if (source.getnchannels(), source.getsampwidth(), source.getframerate()) != (1, 2, 24000):
                                raise RuntimeError(f"Normalized voice reference has unexpected format: {path}")
                            output.writeframes(source.readframes(source.getnframes()))
                prompt_sha = sha256_file(composite)
                if cache_stats is not None:
                    cache_stats["prompts_created"] += 1
            composite_stat = composite.stat()
            actor_asset["pocket_prompt"] = str(composite.resolve())
            next_cache_entry["pocket_prompt_sha256"] = prompt_sha
            next_cache_entry["pocket_prompt_size_bytes"] = composite_stat.st_size
            next_cache_entry["pocket_prompt_mtime_ns"] = composite_stat.st_mtime_ns

        assets[actor] = actor_asset
        if isinstance(cache, dict):
            cache[actor] = next_cache_entry

    return assets


def resolve_worker_python(project_root: Path, engine: str,
                          explicit: str | Path | None = None) -> Path:
    # Preserve the venv's bin/python path. On macOS, uv commonly creates this
    # as a symlink to its managed base interpreter. Path.resolve() follows that
    # symlink and makes Python run outside the venv, so imports then see the
    # bare managed interpreter instead of the packages installed in the venv.
    if explicit:
        path = Path(os.path.abspath(Path(explicit).expanduser()))
    elif engine in {"pocket", "kokoro"}:
        env_value = os.environ.get("VOXNOVEL_COMMON_TTS_PYTHON", "")
        default = project_root / "tts_comparison" / ".venvs" / "common" / "bin" / "python"
        path = Path(os.path.abspath(Path(env_value).expanduser())) if env_value else Path(os.path.abspath(default))
    elif engine == "openvoice":
        env_value = os.environ.get("VOXNOVEL_OPENVOICE_TTS_PYTHON", "")
        default = project_root / "tts_comparison" / ".venvs" / "openvoice" / "bin" / "python"
        path = Path(os.path.abspath(Path(env_value).expanduser())) if env_value else Path(os.path.abspath(default))
    else:
        raise ValueError(f"No external worker interpreter for engine {engine!r}")
    if not path.is_file():
        env_name = "VOXNOVEL_COMMON_TTS_PYTHON" if engine in {"pocket", "kokoro"} else "VOXNOVEL_OPENVOICE_TTS_PYTHON"
        raise FileNotFoundError(
            f"{engine} Python environment not found: {path}. Run the native TTS installer "
            f"or set {env_name} to its Python executable."
        )
    return path


def inspect_worker_environment(
    project_root: Path,
    engine: str,
    explicit_python: str | Path | None = None,
    verify_imports: bool = True,
) -> dict[str, str]:
    """Read installed package versions; optionally run the full import check."""
    interpreter = resolve_worker_python(project_root, engine, explicit_python)
    packages = {
        "pocket": [
            "pocket-tts", "torch", "numpy", "scipy", "soundfile", "transformers",
            "misaki", "spacy", "phonemizer-fork", "espeakng-loader",
            "sentencepiece", "safetensors", "tokenizers", "einops", "fastapi",
            "huggingface-hub", "pydantic", "python-multipart", "requests",
            "typer", "typing-extensions", "uvicorn",
        ],
        "kokoro": [
            "kokoro", "torch", "numpy", "transformers", "misaki", "spacy",
            "spacy-curated-transformers", "phonemizer-fork", "espeakng-loader",
            "huggingface-hub", "loguru", "pip", "num2words",
            "addict", "attrs", "regex",
        ],
        # MeloTTS setup.py declares its distribution name as "melotts".
        "openvoice": [
            "myshell-openvoice", "melotts", "torch", "torchaudio", "numpy", "scipy",
            "soundfile", "librosa", "transformers", "cached-path", "nltk",
            "setuptools", "pydub", "g2p-en", "unidic-lite", "unidic", "gradio",
            "txtsplit",
            "botocore", "huggingface-hub", "filelock", "num2words", "mecab-python3",
            "pykakasi", "fugashi", "anyascii", "jamo", "gruut", "g2pkk",
            "eng-to-ipa", "inflect", "unidecode", "pypinyin", "cn2an", "jieba",
            "langid", "tqdm", "tensorboard", "loguru",
        ],
    }[engine]
    if not verify_imports:
        # A cache-only audition needs only the TTS fingerprint versions.
        # Avoid importing Torch, Transformers, spaCy, or Pocket for cache hits.
        packages = {
            "pocket": ["pocket-tts", "torch"],
            "kokoro": ["kokoro", "torch"],
            "openvoice": ["myshell-openvoice", "melotts", "torch", "torchaudio"],
        }[engine]
    code = (
        "import importlib.metadata as m, json, sys\n"
        + "names = " + repr(packages) + "\n"
        + "result = {'python': sys.executable}\n"
        + "for name in names:\n"
        + "    try:\n"
        + "        result[name] = m.version(name)\n"
        + "    except m.PackageNotFoundError:\n"
        + "        result[name] = 'not-installed'\n"
        + "print(json.dumps(result, sort_keys=True))\n"
    )
    completed = subprocess.run(
        [str(interpreter), "-c", code], check=True, capture_output=True, text=True,
    )
    versions = json.loads(completed.stdout.strip().splitlines()[-1])
    missing = [name for name, version in versions.items()
               if name != "python" and version == "not-installed"]
    if missing:
        raise RuntimeError(
            f"{engine} worker environment is incomplete ({interpreter}); "
            f"missing distributions: {', '.join(missing)}. "
            "Run install_native_tts_envs_macos.sh again."
        )

    if not verify_imports:
        return versions

    # Check the actual imports used at model initialization, not just package
    # metadata. Several ML packages defer importing torch/NumPy until runtime.
    import_checks = {
        "pocket": (
            "import numpy, scipy, soundfile, torch, transformers, spacy; "
            "from misaki import en; from pocket_tts import TTSModel"
        ),
        "kokoro": (
            "import numpy, torch, transformers, spacy; "
            "from misaki import en; from kokoro import KPipeline"
        ),
        "openvoice": (
            "import numpy, scipy, soundfile, librosa, torch, torchaudio, transformers, nltk; "
            "from melo.api import TTS; "
            "from openvoice.api import OpenVoiceBaseClass, ToneColorConverter"
        ),
    }
    try:
        import_check_code = import_checks[engine]
        if engine == "pocket":
            import_check_code += (
                "; import json; print(json.dumps({'torch': torch.__version__}))"
            )
        import_check = subprocess.run(
            [str(interpreter), "-c", import_check_code],
            check=True, capture_output=True, text=True,
        )
        if engine == "pocket":
            runtime_versions = json.loads(import_check.stdout.strip().splitlines()[-1])
            versions["torch"] = runtime_versions["torch"]
    except (subprocess.CalledProcessError, IndexError, json.JSONDecodeError) as exc:
        detail = (
            (exc.stderr or exc.stdout or str(exc)).strip()
            if isinstance(exc, subprocess.CalledProcessError) else str(exc)
        )
        raise RuntimeError(
            f"{engine} worker dependencies failed their import check using "
            f"{interpreter}:\n{detail}\n"
            "Run install_native_tts_envs_macos.sh again."
        ) from exc
    if engine == "openvoice":
        for name, folder in (
            ("openvoice_source", project_root / "tts_comparison" / "vendor" / "OpenVoice"),
            ("melotts_source", project_root / "tts_comparison" / "vendor" / "MeloTTS"),
        ):
            if (folder / ".git").exists():
                try:
                    versions[name] = subprocess.check_output(
                        ["git", "-C", str(folder), "rev-parse", "HEAD"], text=True,
                    ).strip()
                except (OSError, subprocess.CalledProcessError):
                    versions[name] = "unavailable"
    return versions


class JsonlTTSWorker:
    """Persistent isolated Python worker using a request/response JSON-lines protocol."""

    def __init__(self, project_root: Path, engine: str, device: str,
                 voice_assets: dict[str, dict[str, Any]],
                 kokoro_assignments: dict[str, dict[str, str]] | None = None,
                 python: str | Path | None = None,
                 kokoro_speed: float = 1.0,
                 openvoice_speed: float = 1.0,
                 melo_speaker: str = "EN-US",
                 pocket_max_tokens: int | None = None,
                 pocket_teacher_force_previous_chunk: bool = False,
                 pocket_frames_after_eos: int | None = None) -> None:
        self.engine = engine
        self.process: subprocess.Popen[str] | None = None
        interpreter = resolve_worker_python(project_root, engine, python)
        worker_script = project_root / "voxnovel_tts_worker.py"
        if not worker_script.is_file():
            raise FileNotFoundError(f"TTS worker script not found: {worker_script}")
        worker_device = device if engine == "kokoro" else "cpu"
        command = [
            str(interpreter), str(worker_script), "--engine", engine,
            "--project-root", str(project_root),
            "--device", worker_device,
            "--openvoice-dir", str(project_root / "tts_comparison" / "vendor" / "OpenVoice"),
            "--speed", str(kokoro_speed if engine == "kokoro" else openvoice_speed),
            "--melo-speaker", melo_speaker,
        ]
        environment = os.environ.copy()
        environment["PYTHONUNBUFFERED"] = "1"
        if engine == "kokoro" and worker_device == "mps":
            environment.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        self.process = subprocess.Popen(
            command, cwd=str(project_root), env=environment, text=True,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=None, bufsize=1,
        )
        config = {
            "op": "init", "voice_assets": voice_assets,
            "kokoro_assignments": kokoro_assignments or {},
            "pocket_max_tokens": pocket_max_tokens,
            "pocket_teacher_force_previous_chunk": pocket_teacher_force_previous_chunk,
            "pocket_frames_after_eos": pocket_frames_after_eos,
        }
        ready = self._exchange(config)
        if not ready.get("ok") or ready.get("event") != "ready":
            self.close(force=True)
            raise RuntimeError(f"{engine} worker failed to initialize: {ready.get('error', ready)}")
        self.info = ready

    def _exchange(self, value: dict[str, Any]) -> dict[str, Any]:
        if self.process is None or self.process.stdin is None or self.process.stdout is None:
            raise RuntimeError("TTS worker is not running")
        if self.process.poll() is not None:
            raise RuntimeError(f"{self.engine} worker exited unexpectedly with status {self.process.returncode}")
        self.process.stdin.write(json.dumps(value, ensure_ascii=False) + "\n")
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError(
                f"{self.engine} worker closed its response stream; exit status={self.process.poll()}"
            )
        try:
            return json.loads(line)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"{self.engine} worker returned invalid protocol output: {line[:500]!r}") from exc

    def synthesize(self, text: str, voice_actor: str, language: str, output_path: Path,
                   kokoro_voice: str | None = None) -> dict[str, Any]:
        response = self._exchange({
            "op": "synthesize", "text": text, "voice_actor": voice_actor,
            "language": language, "output_path": str(output_path),
            "kokoro_voice": kokoro_voice,
        })
        if not response.get("ok"):
            raise RuntimeError(response.get("error", f"{self.engine} synthesis failed"))
        return response

    def close(self, force: bool = False) -> None:
        process = self.process
        self.process = None
        if process is None:
            return
        try:
            if not force and process.poll() is None and process.stdin and process.stdout:
                process.stdin.write('{"op":"shutdown"}\n')
                process.stdin.flush()
                process.stdout.readline()
                process.wait(timeout=15)
            elif process.poll() is None:
                process.terminate()
                process.wait(timeout=5)
        except Exception:
            try:
                process.kill()
            except Exception:
                pass

    def __enter__(self) -> "JsonlTTSWorker":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close(force=exc is not None)
