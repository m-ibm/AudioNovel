# Compare ModernBookNLP runs against the frozen reference

Run from the repository root using the existing local Python environment:

```bash
PY=tts_comparison/.venvs/common/bin/python
$PY experiments/compare_modernbooknlp_runs.py \
  --reference Working_files/Book/book.csv \
  --v2 /path/to/Book.v2.zip \
  --v3 /path/to/Book.v3.zip \
  --output-dir experiments/results/annotation_eval/modernbooknlp_v2_vs_v3 \
  --min-dominant-identity-overlap 0.80
```

Each ZIP must contain `Book.tokens`, `Book.quotes`, `Book.entities`, and `Book.book`.

## Three separate evaluation views

The evaluator deliberately separates three questions that strict span matching used to conflate.

1. **Exact boundary agreement.** A prediction is a hit only when its UTF-8 source-byte start and end exactly match one reference dialogue row. Precision, recall and F1 remain available as the strict segmentation metric. Exact-span speaker clustering is reported only on these matches.

2. **Overlap-based dialogue coverage.** The evaluator unions predicted spans and reference dialogue spans, then measures their intersection in unique UTF-8 source bytes. It reports byte precision (fraction of predicted quote bytes inside reference dialogue), byte recall (fraction of reference dialogue bytes covered by predictions), F1, the number/rate of predictions that touch dialogue, and the number/rate of reference dialogue rows touched. Interval unions ensure overlapping predictions or reference rows do not count the same byte twice. This view is insensitive to whether one side splits a quotation into several spans.

3. **Overlap-aligned speaker clustering.** For each predicted span, the evaluator measures how much of the entire predicted span is covered by each reference `identity_key`. It assigns a reference identity only when one identity covers at least the configured threshold (default 80%). Predictions with no dialogue overlap, a tie between identities, a missing reference identity, or insufficient coverage are excluded rather than force-mapped. B-cubed speaker clustering is then reported both:
   - unweighted, giving each retained prediction equal influence;
   - weighted by the number of bytes assigned to its dominant reference identity, reducing the influence of short fragments created by segmentation differences.

   `char_id=0` remains an abstention and is treated as a separate singleton for each prediction. An optimistic same-sample majority-alignment diagnostic is also included, but it is not independent accuracy.

The overlap-aligned speaker measure is **reference-assisted diagnostic analysis**, not a deployable speaker resolver: it uses the reference spans and identities to decide which predictions are safe enough to score. The default threshold is adjustable with `--min-dominant-identity-overlap`; changing it changes the subset being evaluated, so always report the threshold with the result.

## Outputs

- `summary.json`: input hashes, structural comparison, all three evaluation views, B-cubed speaker-cluster metrics, and chapter breakdown.
- `quote_details_v2.csv` / `quote_details_v3.csv`: one row per predicted quote, with exact-span status and overlap bytes/ratios, dominant reference identity, alignment status, and reference fields where an exact match exists.
- `coref_clusters_v2.csv` / `coref_clusters_v3.csv`: ModernBookNLP character records, aliases, entity counts and quotation assignment counts.

B-cubed penalizes both merging different speakers and splitting one speaker across multiple IDs. The exact-span and overlap-aligned B-cubed metrics use different quote subsets and must not be compared as if they were calculated on identical observations.

The reference CSV is a frozen pseudo-gold agreement target, not independently verified truth. The archives do not preserve `model_params`, package commit, checkpoint hash or command line; exact historical settings cannot be recovered from output alone.

Keep detailed quote CSVs local if they contain substantial novel text. The aggregate summary is normally sufficient for review.
