# Pocket voice naturalness assessment

\`experiments/pocket_voice_naturalness.py\` evaluates Pocket TTS naturalness with
both **UTMOSv2** and **NISQA-TTS**. It reuses the project's Pocket worker and the
existing metric inference functions. It does not run audiobook auditions or
change \`book.csv\`, voice assignments, production audio, or production manifests.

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

## Required metric environments

UTMOSv2 must be installed in the selected Python environment. NISQA-TTS runs
through a separate local NISQA checkout and its \`nisqa_tts.tar\` checkpoint.
Set these dependencies up locally before scoring.

\`\`\`bash
"$PY" experiments/pocket_voice_naturalness.py \\
  --voices vctk-p252 train_dotrice.M \\
  --nisqa-repo /path/to/NISQA \\
  --nisqa-weights /path/to/NISQA/weights/nisqa_tts.tar \\
  --nisqa-python "$METRICS_PY"
\`\`\`

UTMOSv2 uses the \`somos\` domain by default and runs on CPU for Apple Silicon
compatibility. Change the calibration domain with \`--utmos-domain\`. NISQA-TTS
uses the \`nisqa_tts.tar\` checkpoint, not the generic \`nisqa.tar\` model.

## Outputs and reuse

Each distinct assessment has its own directory under
\`Working_files/pocket_voice_naturalness/<evaluation_id>/\`:

- \`audio/<voice>/<text-id>/repeat_NN.wav\`: Pocket audio for each clip.
- \`render_manifest.json\`: render metadata and WAV hashes.
- \`clip_scores.csv\`: per-clip UTMOSv2 and NISQA-TTS scores.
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
