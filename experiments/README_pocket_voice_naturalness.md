# Pocket voice naturalness assessment

\`experiments/pocket_voice_naturalness.py\` evaluates Pocket TTS naturalness with
**NISQA-TTS only by default**. UTMOSv2 is optional and is not loaded or required
unless \`--with-utmosv2\` is explicitly passed. It reuses the project's Pocket
worker and existing metric inference functions. It does not run audiobook
auditions or change \`book.csv\`, voice assignments, production audio, or
production manifests.

## Selection

Run from the repository root with the common Pocket/TTS Python environment:

\`\`\`bash
PY=tts_comparison/.venvs/common/bin/python

# Inspect the approved Pocket voice roster and expected work; no models load.
"$PY" experiments/pocket_voice_naturalness.py --all --dry-run

# Select specific voices.
"$PY" experiments/pocket_voice_naturalness.py \\
  --voices vctk-p252 train_dotrice.M --dry-run

# Read voice IDs from a text file.
"$PY" experiments/pocket_voice_naturalness.py \\
  --voices-file Working_files/voices_to_assess.txt --dry-run
\`\`\`

\`--all\` means every voice currently marked assignment-ready,
generation-passed, and user-approved for Pocket in \`voice_registry.json\`.
Explicit \`--voices\` selections can include a pending-review legacy reference
for local/internal evaluation, but rejected or generation-failed profiles are
refused. A missing local reference is an error rather than a silent omission.

## Text and repeats

Without text options, the script uses the eight fixed English samples from
\`pocket_cadence_benchmark.py\` (the same fixture texts used by the existing
16-render-per-voice benchmark).

\`\`\`bash
# One or more custom utterances; repeat --text for separate samples.
"$PY" experiments/pocket_voice_naturalness.py \\
  --voices vctk-p252 train_dotrice.M \\
  --text "The street was quiet when the rain finally stopped." \\
  --text "Who called? When did they arrive, and why?"

# Or use blank-line-separated paragraphs from a UTF-8 text file.
"$PY" experiments/pocket_voice_naturalness.py \\
  --voices vctk-p252 train_dotrice.M \\
  --text-file Working_files/naturalness_samples.txt

# Number of renders per voice/text defaults to two.
"$PY" experiments/pocket_voice_naturalness.py --voices vctk-p252 --repeats 3 \\
  --text-file Working_files/naturalness_samples.txt
\`\`\`

For two voices and the default fixtures, the plan is 32 Pocket renders
(2 voices × 8 texts × 2 repeats). \`--all\` currently plans 1,504 renders
(94 voices × 8 texts × 2 repeats). Use \`--dry-run\` before a full cohort run.

## NISQA-TTS setup (default)

NISQA-TTS runs through the existing local checkout and its \`nisqa_tts.tar\`
checkpoint. On the AudioNovel Mac setup, use the existing \`common\` interpreter
for both Pocket rendering and NISQA; no separate NISQA virtual environment is
required:

\`\`\`bash
METRICS_PY="$PWD/tts_comparison/.venvs/common/bin/python"
NISQA_REPO="$PWD/third_party/NISQA"
NISQA_WEIGHTS="$NISQA_REPO/weights/nisqa_tts.tar"

"$METRICS_PY" experiments/pocket_voice_naturalness.py \\
  --voices vctk-p252 train_dotrice.M \\
  --nisqa-repo "$NISQA_REPO" \\
  --nisqa-weights "$NISQA_WEIGHTS" \\
  --nisqa-python "$METRICS_PY"
\`\`\`

The required checkpoint is \`nisqa_tts.tar\`, not the generic \`nisqa.tar\`
transmitted-speech model. The NISQA child process scopes
\`TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1\` to loading the trusted official checkpoint.

## Optional UTMOSv2

UTMOSv2 is not part of the default naturalness evaluation. To calculate both
predictors for a comparison, install UTMOSv2 in the active Python environment
and pass \`--with-utmosv2\`:

\`\`\`bash
"$METRICS_PY" experiments/pocket_voice_naturalness.py \\
  --voices vctk-p252 \\
  --nisqa-repo "$NISQA_REPO" \\
  --nisqa-weights "$NISQA_WEIGHTS" \\
  --nisqa-python "$METRICS_PY" \\
  --with-utmosv2
\`\`\`

UTMOSv2 uses the \`somos\` domain by default and runs on CPU on Apple Silicon.
Change its calibration domain with \`--utmos-domain\`.

## Outputs and reuse

Each distinct assessment has its own directory under
\`Working_files/pocket_voice_naturalness/<evaluation_id>/\`:

- \`audio/<voice>/<text-id>/repeat_NN.wav\`: Pocket audio for each clip.
- \`render_manifest.json\`: render metadata and WAV hashes.
- \`clip_scores.csv\`: per-clip NISQA-TTS scores and optional UTMOSv2 scores.
- \`voice_scores.csv\`: per-voice medians, quartiles, and completeness.
- \`run.json\`: text-set hash, metric versions/checkpoint hash, counts, timings and registry update result.

An existing WAV at the exact voice/text/repeat path is reused. An unreadable
existing WAV is not overwritten; the script reports the problem and requires
the explicit \`--force-render\` option to replace it. Previously calculated
predictor scores are reused only when the WAV hash matches. A different text
set, repeat count, UTMOS package version/domain, or NISQA checkpoint receives a
separate assessment ID.

The script stores raw model-score medians and 25th/75th percentiles. It does
**not** store cohort-relative percentiles in the registry: those depend on
which other voices were assessed.

## Registry update

The registry is read-only by default. Add \`--update-registry\` to save results
under each selected profile's \`engines.pocket.naturalness.latest\`. A new
assessment archives the prior latest record in \`history\` (up to 20 records).
Only voices with all expected WAVs and a NISQA-TTS score for every clip are
updated. UTMOSv2 is required only when `--with-utmosv2` is requested. Partial
results remain in the output CSVs but never replace the registry's last
complete result.

\`\`\`bash
"$PY" experiments/pocket_voice_naturalness.py \\
  --voices vctk-p252 train_dotrice.M \\
  --nisqa-repo /path/to/NISQA \\
  --nisqa-weights /path/to/NISQA/weights/nisqa_tts.tar \\
  --nisqa-python "$METRICS_PY" \\
  --update-registry
\`\`\`

The registry entry stores raw NISQA-TTS naturalness medians/quartiles,
clip counts, text-set hash/source, NISQA checkpoint SHA-256, Pocket runtime
versions, and evaluation timestamp. When `--with-utmosv2` is requested, the
record also stores its MOS statistics, calibration domain, and package version.
Scores are predictors' estimates, not human MOS ratings.

## Tests

\`\`\`bash
"$PY" -m unittest experiments.test_pocket_voice_naturalness
\`\`\`
