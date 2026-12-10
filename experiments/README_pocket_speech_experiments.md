# Pocket TTS natural-speech experiments (#10 and #22)

These are two independent, local experiments for the incremental audiobook pipeline. They do **not** modify `voxnovel_incremental.py`, production WAVs, the production manifest, `book.csv`, or the assembler.

The renderer is Pocket TTS only. It reuses the repository's existing Pocket worker/reference preparation and the existing `EnglishCTCAligner` in `voxnovel_incremental.py`. No new virtual environment or alignment stack is introduced.

## What each experiment tests

### Issue #10 — prosody across a narrator interruption

Selects a three-row pattern where the same `Speaker` and `voice_actor` appear before and after one short narrator/attribution row, in the same language and chapter.

For each eligible group:

1. `independent`: three independent Pocket calls, the baseline.
2. `grouped_keep_interruption`: one call for the character's first and last lines joined together, then one separate call for the intervening narrator row. The speech call is CTC-aligned and split back to the two original character `audio_id`s. The narrator WAV remains its original row.
3. `grouped_pause_nonverbal_beat`: available only for a small explicit whitelist of dash-wrapped nonverbal beats (for example `—shrug—`). It uses the same single character call and alignment, but represents the middle row with a configurable silence WAV (default 500 ms). This is an experiment, not a general rule for dropping narration.
4. `grouped_omit_safe_attribution`: available only for an exact, conservative first-person tag such as `I said.` or `I asked!`, when same-speaker/same-voice speech surrounds it. The character's two lines are joined; the attribution row receives a short 100 ms placeholder WAV so the original row/audio mapping remains intact. The omitted text is excluded from the ASR reference for this condition.

Meaningful narrator prose/actions are never offered as omission or pause-only candidates. They remain spoken in `grouped_keep_interruption`. A different speaking character between the two lines is not treated as a narrator interruption. The before/after lines must have the same speaker, voice, language, and chapter context.

By default, the two exact issue #10 text examples are also added as fixtures **only when** `book.csv` supplies both an Inspector Borlú voice assignment and a Narrator voice assignment in the same English language. The script never guesses or invents an actor. Disable them with `--no-include-issue10-demo-fixtures`.

### Issue #22 — batching adjacent short rows

Finds contiguous groups of two or more short rows (16 words maximum by default) with the same speaker, voice actor, language, chapter, and engine assignment. Narrator rows, empty rows, chapter markers, long rows, and any context change break a batch.

Each group compares four conditions:

1. `independent`: one call per row, then the configured post-generation pause (750 ms by default).
2. `batched_native_punctuation`: one call for all row texts separated by spaces; the model receives the original punctuation. CTC alignment splits the result back to row clips, with no additional silence inserted by the assembler.
3. `batched_ellipsis_marker`: one call with an explicit ` ... ` between rows; CTC alignment splits it, with no additional silence inserted by the assembler.
4. `batched_post_generation_pause`: one call for the batched text separated by spaces, then CTC splitting and a configurable 750 ms silence between recovered row clips.

A group never crosses a speaker, voice, language, chapter, or engine boundary. The comparison therefore separates the effect of longer synthesis context from the effect of where/how pauses are introduced.

## Automatic evaluation

The primary automatic score is `automatic_naturalness_score_0_100` in `scores.csv`:

- UTMOSv2 (SOMOS domain) is scored with the existing Pocket metrics implementation.
- NISQA-TTS is added when the existing local NISQA checkout and `nisqa_tts.tar` weights are present.
- Each available predictor is converted to an average-tie percentile **within the matched group**, where 100 is the highest-scoring condition and 0 is the lowest. The score is the mean of the complete predictor percentile(s). It is a within-group comparison, not an absolute MOS or a promise of perceived quality.
- A predictor is used only when it returned a score for every comparable condition in that group. Incomplete predictor sets are not silently treated as complete.
- Conditions that deliberately change spoken content (`grouped_pause_nonverbal_beat` and `grouped_omit_safe_attribution`) retain their raw predictor values but are excluded from the same-text percentile ranking. Their `automatic_score_basis` explains why the rank is blank.

ASR is separate from naturalness. Faster-whisper WER, its hypothesis, and an `asr_fidelity_flag` are reported; WER at or below 10% is flagged `ok`, otherwise `review`. ASR does not increase the naturalness score. Inspect WER/hypotheses before treating an apparent quality gain as valid.

Other recorded diagnostics:

- CTC character coverage and mean character posterior for every recovered row; segment boundaries and the naturally generated gap between adjacent row spans.
- One WAV per original `audio_id` in each successful condition, including a labeled silence WAV for pause-only/omission experiments.
- Synthesis call count and generation seconds.
- Optional F0 jump (semitones) and RMS jump (dB) around selected row seams. These are diagnostics only, not part of the naturalness score.
- Raw combined batch WAVs are retained. If CTC mapping/coverage/confidence fails, the condition is marked `alignment_rejected`, the raw combined WAV is retained, and the script does **not** fabricate row clips using fixed durations or character counts.

`scores.csv` includes blank `listener_verdict` and `listener_notes` columns. They are there only if you want to record the final listen-check alongside the automatic output.

## Requirements / environments

Use the existing orchestrator environment for the script and alignment stack, and the existing Pocket `common` worker environment. Do not create another virtual environment.

```bash
cd ~/VoxNovel
ORCHESTRATOR_PY="$PWD/tts_comparison/.venvs/xtts/bin/python"
POCKET_PY="$PWD/tts_comparison/.venvs/common/bin/python"
```

The orchestrator environment needs the packages already used by `voxnovel_incremental.py` (including `torch`, `torchaudio`, `numpy`, `pandas`, `nltk`, and `soundfile`). Pocket generation uses `common`, via `VOXNOVEL_COMMON_TTS_PYTHON` or `--pocket-python`. Automatic scoring uses the same `common` environment by default.

The scoring code reuses `experiments/analyze_pocket_voice_metrics.py`. For the full set of measures, `common` must already have UTMOSv2 and faster-whisper installed; NISQA additionally needs the existing local source checkout and the official `nisqa_tts.tar` checkpoint described in `README_pocket_voice_metrics_augmentation.md`. Missing scorer dependencies are reported in `scores.json`; unavailable metrics remain blank rather than being fabricated.

## Run

Start with a small deterministic sample:

```bash
export VOXNOVEL_COMMON_TTS_PYTHON="$POCKET_PY"

"$ORCHESTRATOR_PY" experiments/pocket_speech_experiments.py \
  --experiment issue10 \
  --groups-per-category 3

"$ORCHESTRATOR_PY" experiments/pocket_speech_experiments.py \
  --experiment issue22 \
  --groups-per-category 3
```

Run all eligible groups by choosing a sufficiently high `--groups-per-category`, or target specific IDs (the complete group containing each ID is selected):

```bash
"$ORCHESTRATOR_PY" experiments/pocket_speech_experiments.py \
  --experiment issue10 --only-audio-ids AUDIO_ID_1,AUDIO_ID_2

"$ORCHESTRATOR_PY" experiments/pocket_speech_experiments.py \
  --experiment issue22 --only-audio-ids AUDIO_ID_3,AUDIO_ID_4
```

To skip automatic ML scoring and generate only the WAVs/manifests, add `--no-ml-scores`. This is not recommended for the requested evaluation, because it leaves the automatic naturalness score blank.

Useful controls:

- #10: `--max-interruption-words`, `--pause-only-beat-ms`, `--omission-placeholder-ms`, `--inter-row-pause-ms`.
- #22: `--max-row-words`, `--batch-size`, `--post-generation-pause-ms`.
- Both: `--min-alignment-confidence`, `--pocket-max-tokens`, `--pocket-frames-after-eos`, `--pocket-teacher-force-previous-chunk`.
- Scoring: `--metrics-python`, `--asr-model` (empty disables ASR), `--nisqa-repo`, `--nisqa-weights`.

Every invocation creates a new timestamped subdirectory under `Working_files/pocket_speech_experiments/`. Pass `--run-id` to choose its name. A non-empty run directory is never overwritten.

## Output layout

```text
Working_files/pocket_speech_experiments/<run-id>/
  manifest.json       # settings, source hash, groups, condition summaries, alignment and seam diagnostics
  row_manifest.csv    # one row-level mapping for each successfully generated condition
  score_input.json    # exact assembled WAVs and references submitted to the scorers
  scores.json         # raw scorer status and results
  scores.csv          # comparison table, deltas vs independent baseline, ASR and listener columns
  groups/<group-id>/<condition>/
    assembled.wav
    row_clips/<original-audio_id>.wav
    character_continuous_raw.wav   # issue #10 grouped raw audio, or
    batch_raw.wav                  # issue #22 grouped raw audio
```

A failed alignment is represented in `manifest.json` with its reason and retained raw WAV. No row mapping is emitted for that rejected condition because its row splits are not trustworthy.

## Regression tests

Run without loading Pocket or downloading models:

```bash
"$ORCHESTRATOR_PY" -m unittest -v experiments/test_pocket_speech_experiments.py
"$ORCHESTRATOR_PY" -m py_compile \
  experiments/pocket_speech_experiments.py \
  experiments/test_pocket_speech_experiments.py
```

These test group eligibility, narrator/speaker and chapter boundaries, safe attribution and nonverbal-beat handling, source-row selection/mapping helpers, path safety, and percentile ranking. Actual audio generation, model scoring, and CTC alignment must be run locally with the configured model environments; they are not simulated by the unit tests.