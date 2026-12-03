#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
ENV_ROOT="$ROOT/tts_comparison/.venvs"
XTTS_ENV="$ENV_ROOT/xtts"

if [[ "$(uname -s)" != "Darwin" || "$(uname -m)" != "arm64" ]]; then
  echo "Run this installer from native Apple-Silicon macOS Terminal, not Docker/Colima." >&2
  exit 1
fi
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
fi
mkdir -p "$ENV_ROOT"
uv python install 3.10
if [[ ! -x "$XTTS_ENV/bin/python" ]]; then
  uv venv --python 3.10 "$XTTS_ENV"
fi

# Coqui TTS 0.22.0 requires Python <3.11. Pin the torch/torchaudio pair to the
# versions already used by the native Mac requirements; keep this environment
# separate from Pocket/Kokoro (NumPy 2) and OpenVoice (NumPy 1.22).
uv pip install --python "$XTTS_ENV/bin/python" --upgrade pip setuptools wheel
uv pip install --python "$XTTS_ENV/bin/python" \
  "numpy==1.26.4" "torch==2.1.0" "torchaudio==2.1.0" \
  "TTS==0.22.0" "pandas==1.5.3" "tqdm>=4.66" "nltk==3.8.1" "soundfile>=0.12"

uv pip check --python "$XTTS_ENV/bin/python"
"$XTTS_ENV/bin/python" - <<'PY'
import numpy, pandas, torch, torchaudio, nltk
from TTS.api import TTS
print("Native XTTS environment OK")
print("torch:", torch.__version__, "torchaudio:", torchaudio.__version__)
print("numpy:", numpy.__version__, "pandas:", pandas.__version__)
print("MPS available:", bool(torch.backends.mps.is_available()))
PY

echo "Run the incremental generator with:"
echo "  $XTTS_ENV/bin/python voxnovel_incremental.py --tts-engine xtts"
