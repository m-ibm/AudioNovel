# Compare ModernBookNLP runs against the frozen reference

Run from the repository root using the existing local Python environment:

```bash
PY=tts_comparison/.venvs/common/bin/python
$PY experiments/compare_modernbooknlp_runs.py \
  --reference Working_files/Book/book.csv \
  --v2 /path/to/Book.v2.zip \
  --v3 /path/to/Book.v3.zip \
  --output-dir experiments/results/annotation_eval/modernbooknlp_v2_vs_v3
```

Each ZIP must contain `Book.tokens`, `Book.quotes`, `Book.entities`, and `Book.book`.

Outputs:
- `summary.json`: input hashes, structural comparison, exact-span and token-level detection, B-cubed speaker-cluster metrics, chapter breakdown.
- `quote_details_v2.csv` / `quote_details_v3.csv`: predicted quotations matched by exact source offsets where possible.
- `coref_clusters_v2.csv` / `coref_clusters_v3.csv`: ModernBookNLP character records, aliases, entity counts and quotation assignment counts.

B-cubed metrics compare predicted `char_id` clusters with reference `identity_key` using exact-span-matched quotes. They penalize both merging different speakers and splitting one speaker across multiple IDs. `char_id=0` is treated as an abstention, with a singleton per row in the primary metric; assigned-only results are also supplied. The report also includes an explicitly optimistic majority-map diagnostic: each predicted `char_id` is mapped to its most frequent reference identity using the same evaluation sample. This is useful for estimating cluster purity, but it is not deployable and not independent test accuracy.

These are clustering metrics, not ordinary per-quote accuracy.

Chapter-level B-cubed uses the model's original IDs; there is no remapping of IDs separately for each chapter.

The ZIPs do not preserve `model_params`, package commit, checkpoint hash or command line. Exact historical settings cannot be determined from outputs alone. The reference CSV is a frozen pseudo-gold agreement target, not independently verified truth.

Keep the detailed quote CSVs local if they contain substantial novel text. The aggregate summary is normally sufficient for review.
