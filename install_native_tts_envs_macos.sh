#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
TTS_ROOT="$ROOT/tts_comparison"
ENV_ROOT="$TTS_ROOT/.venvs"
VENDOR_ROOT="$TTS_ROOT/vendor"
COMMON_ENV="$ENV_ROOT/common"
OPENVOICE_ENV="$ENV_ROOT/openvoice"
XTTS_ENV="$ENV_ROOT/xtts"
OPENVOICE_DIR="$VENDOR_ROOT/OpenVoice"
MELO_DIR="$VENDOR_ROOT/MeloTTS"
CHECKPOINT_ZIP="$VENDOR_ROOT/checkpoints_v2_0417.zip"
OPENVOICE_CHECKPOINT_URL="https://huggingface.co/kevinwang676/OpenVoice-v2/resolve/ef47cb9/checkpoints_v2_0417.zip"
OPENVOICE_CHECKPOINT_SHA256="41c2c54052cd2a55dc613a65ed41d01b8b5557b9166afde874241e7627dbe0f0"

if [[ "$(uname -s)" != "Darwin" || "$(uname -m)" != "arm64" ]]; then
  echo "Run this from native Apple-Silicon macOS Terminal, not Docker/Colima." >&2
  exit 1
fi
if ! command -v brew >/dev/null 2>&1; then
  echo "Homebrew is required: https://brew.sh" >&2
  exit 1
fi
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
fi
for package in ffmpeg espeak-ng; do
  if ! brew list --versions "$package" >/dev/null 2>&1; then brew install "$package"; fi
done
mkdir -p "$ENV_ROOT" "$VENDOR_ROOT"

ensure_env() {
  local version="$1"
  local destination="$2"
  uv python install "$version"
  if [[ ! -x "$destination/bin/python" ]]; then uv venv --python "$version" "$destination"; fi
}

echo "1/3: Pocket TTS + Kokoro (Python 3.11 / NumPy 2)"
ensure_env 3.11 "$COMMON_ENV"
uv pip install --python "$COMMON_ENV/bin/python" --upgrade pip
# Pocket TTS 4.x requires NumPy 2 and PyTorch 2.5+.
# Kokoro's English G2P path requires Misaki's English extra, not just the base package.
uv pip install --python "$COMMON_ENV/bin/python" "numpy>=2" "torch>=2.5" "pocket-tts[audio]==4.0.1" "kokoro==0.9.4" "misaki[en]==0.9.4" "transformers>=4.50,<5" "soundfile>=0.12"
# Misaki's English G2P loads this spaCy model at runtime.
"$COMMON_ENV/bin/python" -m spacy download en_core_web_sm

echo "2/3: OpenVoice V2 + MeloTTS (Python 3.10 / NumPy 1.22)"
ensure_env 3.10 "$OPENVOICE_ENV"
if [[ ! -d "$OPENVOICE_DIR/.git" ]]; then git clone --depth 1 https://github.com/myshell-ai/OpenVoice.git "$OPENVOICE_DIR"; fi
if [[ ! -d "$MELO_DIR/.git" ]]; then git clone --depth 1 https://github.com/myshell-ai/MeloTTS.git "$MELO_DIR"; fi
uv pip install --python "$OPENVOICE_ENV/bin/python" --upgrade pip wheel
# librosa 0.9.1 imports pkg_resources; setuptools 81 removed it.
uv pip install --python "$OPENVOICE_ENV/bin/python" "setuptools==80.9.0"
uv pip install --python "$OPENVOICE_ENV/bin/python" "torch==2.5.1" "torchaudio==2.5.1"
uv pip install --python "$OPENVOICE_ENV/bin/python" "numpy==1.22.0" "scipy==1.10.1" "librosa==0.9.1" "soundfile" "pydub==0.25.1" # AudioNovel extracts speaker embeddings directly and disables watermarking; the upstream optional\n# Whisper segmentation and watermark packages are therefore not runtime dependencies. "txtsplit" "transformers==4.27.4" "cached_path==1.6.2" "botocore==1.34.88" "huggingface_hub==0.21.4" "filelock==3.13.1" "num2words==0.5.12" "unidic_lite==1.0.8" "unidic==1.1.0" "mecab-python3==1.0.9" "pykakasi==2.2.1" "fugashi==1.3.0" "g2p_en==2.1.0" "anyascii==0.3.2" "jamo==0.4.1" "gruut[de,es,fr]==2.2.3" "g2pkk>=0.1.1" "eng_to_ipa==0.0.2" "inflect==7.0.0" "unidecode==1.3.7" "pypinyin==0.50.0" "cn2an==0.5.22" "jieba==0.42.1" "langid==1.1.6" "gradio==3.48.0" "tqdm" "tensorboard==2.16.2" "loguru==0.7.2"
uv pip install --python "$OPENVOICE_ENV/bin/python" --no-deps -e "$OPENVOICE_DIR"
uv pip install --python "$OPENVOICE_ENV/bin/python" --no-deps -e "$MELO_DIR"
# MeloTTS upstream installation downloads the UniDic dictionary used by its multilingual cleaners.
"$OPENVOICE_ENV/bin/python" -m unidic download

if [[ ! -f "$OPENVOICE_DIR/checkpoints_v2/converter/config.json" || ! -f "$OPENVOICE_DIR/checkpoints_v2/converter/checkpoint.pth" || ! -f "$OPENVOICE_DIR/checkpoints_v2/base_speakers/ses/en-us.pth" ]]; then
  echo "Downloading pinned OpenVoice V2 checkpoint mirror..."
  temp_zip="$CHECKPOINT_ZIP.partial"
  rm -f "$temp_zip"
  curl --fail --location --retry 3 --retry-all-errors --connect-timeout 30 "$OPENVOICE_CHECKPOINT_URL" -o "$temp_zip"
  actual="$(shasum -a 256 "$temp_zip" | awk '{print $1}')"
  if [[ "$actual" != "$OPENVOICE_CHECKPOINT_SHA256" ]]; then
    echo "OpenVoice checkpoint SHA-256 mismatch: expected $OPENVOICE_CHECKPOINT_SHA256, got $actual" >&2
    rm -f "$temp_zip"
    exit 1
  fi
  mv "$temp_zip" "$CHECKPOINT_ZIP"
  unzip -tq "$CHECKPOINT_ZIP" >/dev/null
  stage="$(mktemp -d "$VENDOR_ROOT/openvoice-checkpoints.XXXXXX")"
  unzip -q "$CHECKPOINT_ZIP" -d "$stage"
  config="$(find "$stage" -type f -path '*/converter/config.json' -print -quit)"
  if [[ -z "$config" ]]; then
    echo "Verified archive does not contain converter/config.json." >&2
    rm -rf "$stage"
    exit 1
  fi
  checkpoint_root="$(dirname "$(dirname "$config")")"
  if [[ ! -f "$checkpoint_root/converter/checkpoint.pth" || ! -f "$checkpoint_root/base_speakers/ses/en-us.pth" ]]; then
    echo "Verified OpenVoice archive is missing required checkpoints." >&2
    rm -rf "$stage"
    exit 1
  fi
  rm -rf "$OPENVOICE_DIR/checkpoints_v2"
  mkdir -p "$OPENVOICE_DIR/checkpoints_v2"
  cp -R "$checkpoint_root/." "$OPENVOICE_DIR/checkpoints_v2/"
  rm -rf "$stage"
fi

echo "3/3: Native XTTS + shared orchestrator (Python 3.10 / NumPy 1.22)"
ensure_env 3.10 "$XTTS_ENV"
uv pip install --python "$XTTS_ENV/bin/python" --upgrade pip wheel "setuptools==80.9.0"
# Coqui TTS 0.22.0 pins numpy==1.22.0 for Python <3.11.
# librosa imports pkg_resources, so keep Setuptools below 81 in this legacy stack.
# Keep this environment isolated from Pocket/Kokoro, which use NumPy 2.
# Torch and torchaudio must match.
# Coqui TTS 0.22.0 imports BeamSearchScorer; Transformers 4.57+ removed its top-level export.
# 4.44.2 remains compatible with the pinned PyTorch 2.1.0 stack.
uv pip install --python "$XTTS_ENV/bin/python" "numpy==1.22.0" "torch==2.1.0" "torchaudio==2.1.0" "TTS==0.22.0" "transformers==4.44.2" "pandas==1.5.3" "tqdm>=4.66" "nltk==3.8.1" "soundfile>=0.12"

echo "Checking dependency consistency and actual runtime imports..."
for env_python in "$COMMON_ENV/bin/python" "$OPENVOICE_ENV/bin/python" "$XTTS_ENV/bin/python"; do
  echo "Checking: $env_python"
  uv pip check --python "$env_python"
done

# Import every direct runtime dependency used by the workers. Earlier checks only
# imported the model entry points; some of those defer importing torch/NumPy until
# inference, which allowed incomplete environments to pass installation.
"$COMMON_ENV/bin/python" - <<'PY'
import sys
import numpy, scipy, soundfile, torch, transformers, spacy, en_core_web_sm
from misaki import en
from pocket_tts import TTSModel
from kokoro import KPipeline
print("Pocket/Kokoro environment:", sys.executable)
print("  numpy", numpy.__version__, "scipy", scipy.__version__)
print("  torch", torch.__version__, "transformers", transformers.__version__)
print("  soundfile", soundfile.__version__, "spaCy", spacy.__version__)
print("  Pocket TTS and Kokoro/Misaki English imports OK")
PY

"$OPENVOICE_ENV/bin/python" - <<'PY'
import sys
import pkg_resources, numpy, scipy, soundfile, librosa, torch, torchaudio, transformers, nltk
from melo.api import TTS
from openvoice.api import OpenVoiceBaseClass, ToneColorConverter
print("OpenVoice/MeloTTS environment:", sys.executable)
print("  numpy", numpy.__version__, "scipy", scipy.__version__)
print("  torch", torch.__version__, "torchaudio", torchaudio.__version__)
print("  librosa", librosa.__version__, "transformers", transformers.__version__)
print("  OpenVoice and MeloTTS runtime imports OK")
PY

"$XTTS_ENV/bin/python" - <<'PY'
import sys
import numpy, pandas, scipy, soundfile, torch, torchaudio, nltk, transformers, librosa
from transformers import BeamSearchScorer
from TTS.api import TTS
print("XTTS environment:", sys.executable)
print("  numpy", numpy.__version__, "pandas", pandas.__version__, "scipy", scipy.__version__)
print("  torch", torch.__version__, "torchaudio", torchaudio.__version__)
print("  librosa", librosa.__version__, "transformers", transformers.__version__)
print("  Coqui XTTS runtime imports OK; MPS:", torch.backends.mps.is_available())
PY

echo
echo "Three isolated environments are ready:"
echo "  $COMMON_ENV/bin/python     Pocket TTS + Kokoro"
echo "  $OPENVOICE_ENV/bin/python  OpenVoice V2 + MeloTTS"
echo "  $XTTS_ENV/bin/python       incremental orchestrator + Coqui XTTS"
echo
echo "Run an engine smoke test from the repository root:"
echo "  $XTTS_ENV/bin/python voxnovel_incremental.py --tts-engine pocket --max-rows 2"
echo "  $XTTS_ENV/bin/python voxnovel_incremental.py --tts-engine kokoro --max-rows 2"
echo "  $XTTS_ENV/bin/python voxnovel_incremental.py --tts-engine openvoice --max-rows 2"
echo "  $XTTS_ENV/bin/python voxnovel_incremental.py --tts-engine xtts --max-rows 2"
