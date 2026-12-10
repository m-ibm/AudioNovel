# Native ModernBookNLP environment diagnostics

Run from the repository root using the existing common environment. This command is read-only and does not install or modify packages:

```bash
PY=tts_comparison/.venvs/common/bin/python
$PY experiments/check_modernbooknlp_env.py | tee experiments/results/modernbooknlp_local_environment.json
```

Review the report before installing ModernBookNLP. In particular, compare the installed torch/transformers/spaCy versions with the ModernBookNLP requirements and verify Pocket TTS remains importable. Do not run `pip install -r` blindly in the common environment: resolve conflicts first and preserve the working Pocket stack.

The wrapper now defaults to the interpreter running the AudioNovel process. Override only when needed:

```bash
VOXNOVEL_MODERNBOOKNLP_PYTHON=/absolute/path/to/python ...
```

The ModernBookNLP processor retains joint scoring. CPU inference guards the upstream CUDA-only autocast context in-process without modifying files under site-packages. This is a compatibility measure, not proof that all dependencies are compatible; run the diagnostic and a small local smoke test before processing a book.
