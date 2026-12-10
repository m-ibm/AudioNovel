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

## Run provenance manifest

Every successful `modernbooknlp_process.py` execution now writes
`OUTPUT/BOOK_ID.run_manifest.json` (or the path passed with `--run-manifest`).
It records:
- Original input path, byte size and SHA-256, plus the preprocessed-text SHA-256 after chapter-marker neutralization.
- Effective constructor parameters, including `modern_qa`, `direct_qa`, `pronominalCorefOnly`, pipeline and model.
- Python/platform and relevant package versions, CUDA/MPS availability.
- SHA-256 and byte size for each `.tokens`, `.entities`, `.quotes` and `.book` output.

For controlled runs, use separate output directories and explicitly set all non-default parameters. For example, after dependencies have been installed and verified:

```bash
PY=tts_comparison/.venvs/common/bin/python
$PY modernbooknlp_process.py \
  --input /path/to/chapter_one.txt \
  --output /tmp/modernbooknlp-pronominal-only   --book-id ChapterOne   --model big \
  --model-params-json '{"pronominalCorefOnly": true}'

$PY modernbooknlp_process.py \
  --input /path/to/chapter_one.txt \
  --output /tmp/modernbooknlp-full-coref   --book-id ChapterOne \
  --model big \
  --model-params-json '{"pronominalCorefOnly": false}'
```

Do not run these two conditions until the common-environment dependency check is resolved. These commands are a future controlled A/B, not a request to install or downgrade anything now.
