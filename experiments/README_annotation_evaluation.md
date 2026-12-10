# Reference-driven book annotation evaluation

This tool measures agreement with an existing AudioNovel `book.csv`. That file is treated as a **frozen pseudo-gold reference**, not independently verified truth. All modes are read-only with respect to input files.

## Local execution

Use the existing common environment; no new environment or Docker is required:

```bash
PY=tts_comparison/.venvs/common/bin/python
$PY experiments/evaluate_book_annotations.py --help
```

## 1. Audit the reference

```bash
$PY experiments/evaluate_book_annotations.py \
  --mode audit \
  --reference Working_files/Book/book.csv \
  --source Working_files/Book/book.txt \
  --output-dir experiments/results/annotation_eval/reference_audit
```

Change `--source` to the exact extracted text file ModernBookNLP processed. Omit it if unavailable. The audit reports columns, row counts, quote rows, blank values, duplicate IDs, chapter distribution, offsets availability and SHA-256 hashes.

## 2. Detection-only evaluation

Prepare a prediction CSV with one row per predicted quotation. It should contain `Text`, `Start Location`, and `End Location` (or pass alternate column names). Then:

```bash
$PY experiments/evaluate_book_annotations.py \
  --mode detection \
  --reference Working_files/Book/book.csv \
  --predictions /path/to/predicted_quotes.csv \
  --output-dir experiments/results/annotation_eval/detection
```

Matching is one-to-one: exact offsets first, then unique whitespace-normalized exact text. It deliberately does not use fuzzy matching. Exact-span and overlap metrics are not inferred where offsets are unavailable; this initial version reports exact-match precision/recall/F1.

## 3. Attribution-only evaluation (oracle quote boundaries)

Prepare a prediction CSV aligned to reference quote rows. Prefer the same `audio_id` as the reference. Otherwise, exact offsets or unique exact text can align rows. Required prediction columns default to `audio_id` and `Speaker`.

```bash
$PY experiments/evaluate_book_annotations.py \
  --mode attribution \
  --reference Working_files/Book/book.csv \
  --predictions /path/to/attribution_predictions.csv \
  --output-dir experiments/results/annotation_eval/attribution
```

Optional aliases are explicit JSON only, e.g.:

```json
{"Inspector Borlu":"Narrator","Inspector Borlú":"Narrator"}
```

Pass with `--aliases path/to/aliases.json`. No aliases are inferred. Accuracy is calculated only over aligned predictions; unmatched predictions and unmatched reference quotations are reported separately.

## Current limitations / next iteration

- The exact ModernBookNLP `.quotes` / `.entities` / `.book` file adapters and source-offset conversion need to be added after examining a representative output from the user's local run. Do not guess their schemas.
- The reference CSV's `Is Quote` column defines the dialogue subset. If it marks every sentence as quote, provide a corrected reference flag column or an explicit quote-row list before interpreting quote metrics.
- Identity/coreference is reported as not evaluated unless a separate mention-level reference exists. Speaker labels alone do not constitute mention-level gold data.
- Oracle export validation will be added once the current production exporter and its row-splitting rules are inspected.
- All reported values measure agreement with the supplied reference annotation, not factual correctness independent of it.

## Outputs

Each run writes `summary.json` and `details.csv` to its output directory. Keep each experiment in a distinct directory; do not overwrite production files.
