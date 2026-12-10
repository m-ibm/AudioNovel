# Pocket cadence analysis: repair and augmentation

This is a continuation of the existing 1,648-WAV analysis. It does **not** rerender audio or rerun UTMOSv2.

## What `--augment-existing` does

1. Requires the existing `voice_quality_rows.csv` and `analysis_run.json`.
2. Creates one-time byte-for-byte backups of `voice_quality_rows.csv` and `analysis_run.json` before the first in-place change. Existing backups are never overwritten on resume.
3. Reconstructs the benchmark row keys and refuses to proceed if they differ from the existing result set.
4. Verifies that the source CSV SHA-256, saved result SHA-256, and each live WAV hash all agree.
5. Recomputes **only HNR**, excluding Praat's `-200 dB` unvoiced/undefined-frame sentinel. Existing UTMOSv2, CPPS, spectral tilt, F0, speed, and WAV provenance fields are preserved.
6. Runs NISQA-TTS and/or ASR only for rows whose corresponding result is still missing. The CSV is checkpointed during ASR.
7. Rebuilds per-voice and gender summaries from the detailed rows.

Repeated invocations are resumable. Completed per-WAV NISQA and ASR values are not rerun. The initial augmentation corrects HNR across all 1,648 rows once; after that successful pass, add `--skip-hnr` on subsequent runs to reuse the corrected values. Do not combine `--augment-existing` with `--max-renders` or `--no-acoustic`.

`--augment-limit 16` limits only newly scored NISQA and ASR rows. It does not limit the initial HNR correction. Since the HNR correction has now completed, use `--skip-hnr` for the smoke test and all subsequent runs.

## Percentile grades

Speed keeps the eight per-text percentile ranks as its component score, then ranks that final score across the voice cohort. Naturalness averages the available *complete* UTMOSv2 and NISQA-TTS per-voice percentile ranks, then ranks that composite across voices. If NISQA is only partially complete, it is excluded from the composite until every voice has a full set of NISQA scores.

A–E are assigned from the **final cohort percentile**: A = top 20%, B = next 20%, C = middle 20%, D = next 20%, E = bottom 20%. Exact ties at a boundary share their average rank, so a tie can make a band slightly larger or smaller than exactly 20%.

The separate component-score columns are retained so the grade calculation is auditable.

## Use the existing `common` environment

No new virtual environment is needed. Set the Python path to the existing environment used for UTMOSv2:

```bash
cd ~/VoxNovel
METRICS_PY="$PWD/tts_comparison/.venvs/common/bin/python"
```

Install faster-whisper in that same environment. To avoid changing the already-installed TTS/ML stack, constrain the resolver to the packages already present:

```bash
UV_BIN="$(command -v uv)"
CONSTRAINTS="$(mktemp)"
trap 'rm -f "$CONSTRAINTS"' EXIT
"$UV_BIN" pip freeze --python "$METRICS_PY" > "$CONSTRAINTS"
"$UV_BIN" pip install --python "$METRICS_PY" --constraints "$CONSTRAINTS" faster-whisper
```

CTranslate2 publishes macOS ARM64 wheels and supports CPU execution on ARM64. This is the backend used by faster-whisper on this Mac; the analyzer explicitly uses CPU/int8 rather than MPS.

Clone NISQA's code (this is a source checkout, **not** an environment):

```bash
mkdir -p third_party
git clone https://github.com/gabrielmittag/NISQA.git third_party/NISQA
```

Download the official NISQA-TTS checkpoint `nisqa_tts.tar` using the upstream NISQA README's model-weight instructions and put it at:

```
third_party/NISQA/weights/nisqa_tts.tar
```

**License warning:** NISQA's code is MIT, but the pretrained model weights, including `nisqa_tts.tar`, are licensed CC BY-NC-SA 4.0. That licence is restricted to non-commercial use. Do not use these weights for a commercial project unless you have confirmed that your intended use is permitted.

**PyTorch checkpoint-loading warning:** the current PyTorch default is `weights_only=True`, while the upstream NISQA loader calls `torch.load()` without specifying that argument. The analyzer therefore sets `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` **only in the NISQA child process**, allowing the official legacy NISQA-TTS checkpoint metadata to load. This invokes pickle-based checkpoint loading. Use it only with the authentic NISQA checkpoint obtained from the official NISQA project; never point it at an untrusted checkpoint or arbitrary file. This override does not change the parent analyzer process or the environment's PyTorch defaults.

The upstream NISQA environment file specifies a legacy Python/PyTorch/NumPy stack. This project intentionally does not create that environment. It attempts to run NISQA using the existing `common` interpreter, but compatibility with the current Torch 2.15 / NumPy 2.4 stack must be confirmed on the actual machine. Start with the smoke pass below; if NISQA fails, keep the HNR/ASR results and inspect the recorded error before changing any installed packages.

## Run: smoke test, then complete the outstanding rows

First score up to 16 missing rows with each model:

```bash
"$METRICS_PY" experiments/analyze_pocket_voice_metrics.py \
  --augment-existing \
  --skip-hnr \
  --augment-limit 16 \
  --benchmark-dir Working_files/pocket_cadence_benchmark \
  --voice-registry voice_library/voice_registry.json \
  --book-csv Working_files/Book/book.csv \
  --output-dir Working_files/pocket_cadence_analysis \
  --nisqa-repo third_party/NISQA \
  --nisqa-weights third_party/NISQA/weights/nisqa_tts.tar \
  --nisqa-python "$METRICS_PY" \
  --nisqa-batch-size 4 \
  --nisqa-workers 0 \
  --asr-model small.en \
  --asr-device cpu \
  --asr-compute-type int8
```

Inspect the console and `analysis_run.json`. If both model integrations work, rerun the **same command without** `--augment-limit 16`. The analyzer will skip the clips already scored and fill the rest. HNR is refreshed across all clips on each augmentation invocation, but it does not invoke UTMOSv2.

If one model fails to load, it is recorded as failed (not partial), and the other metric is still attempted. Fix the dependency/model issue and rerun with `--skip-hnr`; already completed metric values are retained.

## ASR spelling normalization

WER normalizes only the following recognized-text spelling variants, and only
when the expected fixture uses the listed British spelling:

| Recognizer output | Expected fixture spelling |
|---|---|
| recognized | recognised |
| realized | realised |

No other words, insertions, omissions, punctuation, or wording are changed.
The CSV retains the raw recognizer output in `asr_hypothesis_raw` and stores the
spelling-normalized transcript in `asr_hypothesis`. WER is recalculated from
the normalized transcript. Add a new spelling variant only when the expected
fixture establishes that spelling.

## Pocket machine-quality ranking

Generate or refresh the cumulative ranking CSV after each analysis:

```bash
"$METRICS_PY" experiments/rank_pocket_voice_quality.py \
  --summary-csv Working_files/pocket_cadence_analysis/voice_quality_summary.csv
```

The script upserts observations but never removes voice IDs from
`voice_library/pocket_machine_quality.csv`. It recalculates percentiles from
the stored raw UTMOSv2 and NISQA-TTS medians, averages those two percentile
ranks with equal weight, then ranks the composite. Rank 1 is best. Voices
without both measures remain in the CSV but are not ranked until both are
available. WER and speed remain diagnostics and are not hidden weights in this
naturalness score.

Use the machine ranking instead of the default Pocket user-rating tiers:

```bash
python assign_voices.py --tts-engine pocket --pocket-priority machine_quality --force --dry-run
```

Omit `--dry-run` to write assignments. Use `--force` when deliberately
replacing existing assignments. The existing `user_rating` ordering remains
the default and is unchanged.

## Validate the pure calculation logic

```bash
"$METRICS_PY" experiments/test_pocket_voice_metrics.py
python -m unittest tests.test_voice_assignment
python -m unittest experiments.test_pocket_voice_quality_ranking
```
