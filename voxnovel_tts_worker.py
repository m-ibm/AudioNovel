#!/usr/bin/env python3
"""Long-lived subprocess worker for Pocket TTS, Kokoro and OpenVoice V2.

The parent process owns book.csv, row IDs, fingerprints, retries and manifests.
This worker owns one model stack and responds to JSON-lines synthesis requests.
"""
from __future__ import annotations

import argparse
import contextlib
import importlib.metadata
import inspect
import json
import sys
import traceback
import time
from pathlib import Path
from typing import Any


def package_version(distribution: str) -> str:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def pocket_generation_kwargs(generate_audio: Any, options: dict[str, Any]) -> dict[str, Any]:
    """Build only keyword arguments supported by the installed Pocket TTS API."""
    try:
        parameters = inspect.signature(generate_audio).parameters
    except (TypeError, ValueError) as exc:
        raise RuntimeError(
            "Cannot inspect the installed Pocket TTS generate_audio() API; "
            "refusing to guess which generation options it accepts."
        ) from exc

    accepts_extra = any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in parameters.values()
    )
    supports = lambda name: name in parameters or accepts_extra

    if options.get("teacher_force_previous_chunk", False) and not supports(
        "teacher_force_previous_chunk"
    ):
        raise RuntimeError(
            "The installed Pocket TTS generate_audio() does not support "
            "teacher_force_previous_chunk. Pocket TTS 4.0.1 does not expose "
            "this parameter; leave the option disabled until a compatible "
            "Pocket TTS release is installed."
        )

    kwargs: dict[str, Any] = {}
    for name in ("max_tokens", "frames_after_eos"):
        value = options.get(name)
        if value is not None:
            if not supports(name):
                raise RuntimeError(
                    f"The installed Pocket TTS generate_audio() does not support {name}."
                )
            kwargs[name] = value

    if options.get("teacher_force_previous_chunk", False):
        kwargs["teacher_force_previous_chunk"] = True
    return kwargs


class Runtime:
    def __init__(self, args: argparse.Namespace, config: dict[str, Any]) -> None:
        self.engine = args.engine
        self.device = args.device
        self.project_root = args.project_root.resolve()
        self.voice_assets = config.get("voice_assets", {})
        self.assignments = config.get("kokoro_assignments", {})
        self.speed = args.speed
        self.melo_speaker = args.melo_speaker
        self.pocket_options = {
            "max_tokens": config.get("pocket_max_tokens"),
            "teacher_force_previous_chunk": bool(config.get("pocket_teacher_force_previous_chunk", False)),
            "frames_after_eos": config.get("pocket_frames_after_eos"),
        }
        self.model: Any = None
        self.states: dict[str, Any] = {}
        self.pipelines: dict[str, Any] = {}
        self.target_embeddings: dict[str, Any] = {}
        self.load_seconds = 0.0
        self.versions: dict[str, str] = {}
        self._load(args)

    def _load(self, args: argparse.Namespace) -> None:
        import_started = time.perf_counter()
        if self.engine == "pocket":
            import numpy as np
            import torch
            from pocket_tts import TTSModel
            self.np = np
            self.torch = torch
            self.model = TTSModel.load_model()
            if getattr(self.model, "has_voice_cloning", True) is False:
                raise RuntimeError(
                    "Pocket TTS loaded its catalog-voice fallback, not the gated voice-cloning weights. "
                    "Accept access at https://huggingface.co/kyutai/pocket-tts, then run "
                    "uvx hf auth login and verify with uvx hf download kyutai/pocket-tts "
                    "languages/english/model.safetensors --revision "
                    "db04f0e653473e5c7333c69686ac92b7460b0c1d."
                )
            self.versions = {"pocket-tts": package_version("pocket-tts"), "torch": torch.__version__}
        elif self.engine == "kokoro":
            import torch
            from kokoro import KPipeline
            self.torch = torch
            if self.device == "mps" and not torch.backends.mps.is_available():
                raise RuntimeError("Kokoro was asked to use MPS, but this worker's PyTorch has no available MPS backend.")
            self.KPipeline = KPipeline
            self.versions = {"kokoro": package_version("kokoro"), "torch": torch.__version__}
        elif self.engine == "openvoice":
            import numpy as np
            import soundfile as sf
            import torch
            from melo.api import TTS
            from openvoice.api import OpenVoiceBaseClass, ToneColorConverter
            self.np = np
            self.sf = sf
            self.torch = torch
            torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
            root = args.openvoice_dir.resolve()
            self.config_path = root / "checkpoints_v2" / "converter" / "config.json"
            self.checkpoint_path = root / "checkpoints_v2" / "converter" / "checkpoint.pth"
            self.base_embedding_path = root / "checkpoints_v2" / "base_speakers" / "ses" / "en-us.pth"
            for path in (self.config_path, self.checkpoint_path, self.base_embedding_path):
                if not path.is_file():
                    raise FileNotFoundError(f"OpenVoice V2 checkpoint file not found: {path}")
            self.melo = TTS(language="EN", device="cpu")
            speaker_ids = self.melo.hps.data.spk2id
            if self.melo_speaker not in speaker_ids:
                raise ValueError(
                    f"MeloTTS speaker {self.melo_speaker!r} not found; available: {sorted(speaker_ids)}"
                )
            self.melo_speaker_id = speaker_ids[self.melo_speaker]
            # Upstream ToneColorConverter forwards enable_watermark to a base
            # constructor that does not accept it. Initialize the base directly.
            converter = ToneColorConverter.__new__(ToneColorConverter)
            OpenVoiceBaseClass.__init__(converter, str(self.config_path), device="cpu")
            converter.watermark_model = None
            converter.version = getattr(converter.hps, "_version_", "v1")
            converter.load_ckpt(str(self.checkpoint_path))
            self.converter = converter
            self.source_embedding = torch.load(
                str(self.base_embedding_path), map_location="cpu", weights_only=False
            )
            self.versions = {"melotts": package_version("melotts"), "openvoice": package_version("MyShell-OpenVoice"), "torch": torch.__version__, "torchaudio": package_version("torchaudio"), "numpy": package_version("numpy"), "transformers": package_version("transformers")}
        else:
            raise ValueError(f"Unsupported TTS engine: {self.engine!r}")
        self.load_seconds = time.perf_counter() - import_started

    def _pocket_state(self, actor: str) -> Any:
        if actor not in self.states:
            asset = self.voice_assets.get(actor, {})
            prompt = asset.get("pocket_prompt")
            if not prompt or not Path(prompt).is_file():
                raise FileNotFoundError(f"Pocket prompt WAV is missing for actor {actor!r}: {prompt!r}")
            self.states[actor] = self.model.get_state_for_audio_prompt(str(prompt), truncate=False)
        return self.states[actor]

    def _kokoro_pipeline(self, voice_id: str) -> Any:
        lang_code = voice_id[0]
        if lang_code not in self.pipelines:
            self.pipelines[lang_code] = self.KPipeline(lang_code=lang_code, device=self.device)
        pipeline = self.pipelines[lang_code]
        cache_key = f"{lang_code}:{voice_id}"
        if cache_key not in self.states:
            pipeline.load_voice(voice_id)
            self.states[cache_key] = True
        return pipeline

    def _openvoice_target(self, actor: str) -> Any:
        if actor not in self.target_embeddings:
            refs = self.voice_assets.get(actor, {}).get("reference_files", [])
            if not refs:
                raise FileNotFoundError(f"No normalized OpenVoice reference WAVs supplied for {actor!r}")
            embedding_dir = self.project_root / "Working_files" / ".tts_voice_embeddings" / actor
            embedding_dir.mkdir(parents=True, exist_ok=True)
            self.target_embeddings[actor] = self.converter.extract_se(
                [str(path) for path in refs],
                se_save_path=str(embedding_dir / "target_se.pth"),
            )
        return self.target_embeddings[actor]

    def synthesize(self, request: dict[str, Any]) -> dict[str, Any]:
        text = str(request.get("text", "")).strip()
        actor = str(request.get("voice_actor", "")).strip()
        output_path = Path(str(request.get("output_path", ""))).resolve()
        if not text:
            raise ValueError("Worker received empty text; blank rows should be handled by the parent.")
        if not actor:
            raise ValueError("Worker received an empty voice_actor.")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()

        if self.engine == "pocket":
            import soundfile as sf
            state = self._pocket_state(actor)
            options = pocket_generation_kwargs(self.model.generate_audio, self.pocket_options)
            audio = self.model.generate_audio(state, text, copy_state=True, **options)
            if hasattr(audio, "detach"):
                audio = audio.detach().cpu().numpy()
            waveform = self.np.asarray(audio, dtype=self.np.float32).squeeze()
            if waveform.ndim != 1 or not waveform.size:
                raise ValueError(f"Pocket returned invalid audio shape {waveform.shape}")
            sample_rate = int(self.model.sample_rate)
            sf.write(str(output_path), waveform, sample_rate, subtype="PCM_16")
            return {"ok": True, "sample_rate": sample_rate, "generation_seconds": time.perf_counter() - started,
                    "device": "cpu", "model": "Pocket TTS"}

        if self.engine == "kokoro":
            import numpy as np
            voice_id = str(request.get("kokoro_voice") or self.assignments.get(actor, {}).get("voice_id") or "")
            if not voice_id:
                raise ValueError(f"No gender-correct Kokoro voice assignment for {actor!r}")
            pipeline = self._kokoro_pipeline(voice_id)
            chunks = []
            for _graphemes, _phonemes, audio in pipeline(text, voice=voice_id, speed=self.speed):
                if audio is not None:
                    if hasattr(audio, "detach"):
                        audio = audio.detach().cpu().numpy()
                    chunk = np.asarray(audio, dtype=np.float32).squeeze()
                    if chunk.ndim != 1 or not chunk.size:
                        raise ValueError(f"Kokoro returned invalid audio chunk shape {chunk.shape}")
                    chunks.append(chunk)
            if not chunks:
                raise RuntimeError(f"Kokoro returned no speech chunks for actor={actor}, text={text!r}")
            waveform = np.concatenate(chunks)
            sample_rate = 24000
            import soundfile as sf
            sf.write(str(output_path), waveform, sample_rate, subtype="PCM_16")
            return {"ok": True, "sample_rate": sample_rate, "generation_seconds": time.perf_counter() - started,
                    "device": self.device, "model": "Kokoro 82M", "assigned_voice": voice_id}

        if self.engine == "openvoice":
            target = self._openvoice_target(actor)
            source_wav = output_path.with_name(output_path.stem + ".melo-source.wav")
            try:
                self.melo.tts_to_file(
                    text, self.melo_speaker_id, str(source_wav), speed=self.speed, quiet=True,
                )
                self.converter.convert(
                    audio_src_path=str(source_wav), src_se=self.source_embedding,
                    tgt_se=target, output_path=str(output_path), message="AudioNovel",
                )
            finally:
                source_wav.unlink(missing_ok=True)
            audio, sample_rate = self.sf.read(str(output_path), dtype="float32", always_2d=True)
            waveform = self.np.mean(audio, axis=1) if audio.shape[1] > 1 else audio[:, 0]
            if not waveform.size:
                raise RuntimeError(f"OpenVoice returned empty audio for {actor!r}")
            self.sf.write(str(output_path), waveform, int(sample_rate), subtype="PCM_16")
            return {"ok": True, "sample_rate": int(sample_rate),
                    "generation_seconds": time.perf_counter() - started,
                    "device": "cpu", "model": "OpenVoice V2 / MeloTTS",
                    "assigned_voice": actor + " (XTTS reference embedding)"}

        raise AssertionError(self.engine)


def send(value: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(value, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=["pocket", "kokoro", "openvoice"], required=True)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--openvoice-dir", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--melo-speaker", default="EN-US")
    args = parser.parse_args()

    first = sys.stdin.readline()
    if not first:
        return 2
    try:
        init = json.loads(first)
        if init.get("op") != "init":
            raise ValueError("First worker message must be an init request")
        with contextlib.redirect_stdout(sys.stderr):
            runtime = Runtime(args, init)
        send({
            "ok": True, "event": "ready", "engine": args.engine,
            "model_load_seconds": runtime.load_seconds, "versions": runtime.versions,
            "device": runtime.device,
        })
    except Exception as exc:
        send({"ok": False, "event": "error", "error": f"{exc}\n{traceback.format_exc()}"})
        return 1

    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            request = json.loads(line)
            if request.get("op") == "shutdown":
                send({"ok": True, "event": "shutdown"})
                break
            if request.get("op") != "synthesize":
                raise ValueError(f"Unsupported worker operation: {request.get('op')!r}")
            with contextlib.redirect_stdout(sys.stderr):
                response = runtime.synthesize(request)
            send(response)
        except Exception as exc:
            send({"ok": False, "error": f"{exc}\n{traceback.format_exc()}"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
