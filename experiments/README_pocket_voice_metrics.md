# Pocket voice benchmark analysis

`analyze_pocket_voice_metrics.py` analyses the WAVs produced by
`experiments/pocket_cadence_benchmark.py`. It does not generate audio and does
not modify the source benchmark files.

## 1. Install the basic acoustic-analysis dependencies

Run this in the Python environment you intend to use for the analysis:

```bash
python -m pip install --upgrade numpy scipy soundfile praat-parselmouth
```

This enables Praat HNR, CPPS and pitch measurements plus the long-term spectral
slope. The script can still produce speed grades without the WAVs' acoustic
metrics, but the WAVs themselves must be present for quality analysis.

## 2. Install the naturalness predictors

### UTMOSv2

Install the official implementation:

```bash
python -m pip install git+https://github.com/sarulab-speech/UTMOSv2.git
```

The first model creation downloads pretrained weights. This script explicitly
loads and runs the model on CPU, which is supported by the official API and is
the safe choice on an Apple M1. It uses the `somos` prediction domain by default,
a domain available in UTMOSv2 for synthetic-speech scoring. You can select
another documented domain with `--utmos-domain`.

The script scores the WAVs in one batched folder-inference pass (default batch
size 8), rather than creating a separate model call per WAV. The upstream
project does not publish a reliable Apple-Silicon CPU throughput figure. The
script therefore records the actual load time, inference time, clips/minute and
audio real-time factor on your machine.

### NISQA-TTS (optional; defer until after the first UTMOSv2 run)

The official project is here:

```bash
git clone https://github.com/gabrielmittag/NISQA.git /path/to/NISQA
```

Use the TTS-specific checkpoint at
`/path/to/NISQA/weights/nisqa_tts.tar`. Do not substitute `nisqa.tar`: that
checkpoint is for transmitted speech, whereas `nisqa_tts.tar` predicts
naturalness of synthesized speech.

**Apple Silicon setup caveat:** the upstream README points to `env.yml`, which
pins Python 3.9, PyTorch 1.10.1 and CUDA 10.2, and the repository does not ship a
`requirements.txt`. That environment file is not an appropriate M1 CPU setup to
copy unchanged. NISQA itself does select CPU when CUDA is unavailable, but
building a compatible modern CPU environment may require dependency adjustment.
I would first run UTMOSv2 plus the built-in Praat metrics; add NISQA as an
independent second opinion only after a working CPU environment is available.

The script invokes the official `run_predict.py` once over a CSV of benchmark
WAV paths, then records elapsed time, throughput and real-time factor. Supply
that environment's interpreter with `--nisqa-python`.

**Checkpoint licence:** the official NISQA model weights are licensed
CC BY-NC-SA 4.0. Use them only in accordance with that licence, including its
non-commercial restriction.

## 3. Optional intelligibility check (ASR WER)

Install `faster-whisper` if you also want a transcription-based word error rate:

```bash
python -m pip install faster-whisper
```

Then pass `--asr-model base.en`. The script uses CPU and INT8 by default. This
metric is optional because transcribing all benchmark audio adds processing
time, and ASR errors can reflect accent, proper nouns or the recognizer itself,
not just actual intelligibility. The raw transcript is retained per WAV.

## 4. Run

Run from the AudioNovel project root, where `Working_files/` and
`voice_library/` are present:

```bash
python /path/to/analyze_pocket_voice_metrics.py \
  --benchmark-dir Working_files/pocket_cadence_benchmark \
  --voice-registry voice_library/voice_registry.json \
  --book-csv Working_files/Book/book.csv \
  --output-dir Working_files/pocket_cadence_analysis
```

To include NISQA-TTS:

```bash
python /path/to/analyze_pocket_voice_metrics.py \
  --benchmark-dir Working_files/pocket_cadence_benchmark \
  --voice-registry voice_library/voice_registry.json \
  --book-csv Working_files/Book/book.csv \
  --output-dir Working_files/pocket_cadence_analysis \
  --nisqa-repo /path/to/NISQA \
  --nisqa-weights /path/to/NISQA/weights/nisqa_tts.tar \
  --nisqa-python /path/to/nisqa-venv/bin/python
```

Add `--asr-model base.en` only when you want the optional ASR/WER pass.

UTMOSv2 defaults to the `somos` scoring domain. To compare with the default
SaruLab calibration instead, use `--utmos-domain sarulab`. The raw domain choice
is retained in the outputs. A smaller `--utmos-batch-size 4` can reduce memory
use; a larger value may improve throughput if RAM permits.

For a small smoke test, use `--max-renders 16`. This still calculates speed
grades across the full `cadence_rows.csv`, but only computes WAV quality metrics
for the first 16 valid audio rows.

The SHA-256 recorded in `cadence_rows.csv` is checked against each local WAV by
default. Use `--skip-hash-check` only when you intentionally want to analyse WAVs
that differ from the original recorded benchmark outputs.

## 5. Outputs

- `voice_speed_grades.csv`: all voices ranked by the mean of their eight
  within-text speed percentiles. Each sample's two repeats are averaged first;
  each of the eight texts then contributes equally. Grades A–E are relative
  quintiles, not absolute audiobook-speed judgements.
- `voice_quality_rows.csv`: one row per render, preserving individual UTMOSv2,
  NISQA-TTS, ASR WER, HNR, CPPS, spectral-tilt and F0 measurements.
- `voice_quality_summary.csv`: per-voice medians, p25/p75 spreads, user rating,
  perceived gender, and a provisional naturalness grade.
- `voice_quality_gender_summary.csv`: descriptive summaries for male/female
  perceived-voice groups and unknown labels.
- `analysis_run.json`: model status, environment paths, formulas, elapsed time,
  measured inference throughput and metric definitions.

The naturalness grade is intentionally only a provisional comparison: it is
the average of the per-voice percentile ranks for UTMOSv2 and NISQA-TTS (or the
one available predictor). UTMOSv2 uses the `somos` domain by default because
these are synthesized clips; the selected domain is recorded in
`analysis_run.json` and beside each UTMOSv2 row score. Their raw scores and each
acoustic metric remain in the CSVs so that the weighting/formula can be changed
without rerunning audio analysis. HNR, CPPS, spectral tilt and F0 are not folded
into that grade because they describe acoustic properties, not a universally
preferred sound.
