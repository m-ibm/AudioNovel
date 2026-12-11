# ModernBookNLP V2 vs V3 — reference-driven comparison

Date of analysis: 2026-12-10

The two archives were compared against the exact prepared reference CSV whose SHA-256 is
`70ec966fb7929658911e2b927e7274256e24fbd327b45fd28824e2f4ad7fc5a6`.
That file contains 5,561 rows, including 3,151 dialogue rows and 113 distinct `identity_key` values.
The reference is treated as a frozen pseudo-gold agreement target, not independently verified truth.

## Inputs

| Archive | SHA-256 | ZIP member timestamps |
|---|---|---|
| `Book.v2.zip` | `590b72e97a31f903813f0a189f21dc9c8729e6306fc4f4fa9402b965acb0542f` | 2026-11-20 |
| `Book.v3.zip` | `7ddb1d936f8e86cc4a9711d47762a212016efeacae3ddaf6d8e5dcaa2262a92f` | 2026-11-23 |

Both contain `Book.tokens`, `Book.quotes`, `Book.entities`, and `Book.book`.
Neither archive contains the model parameters, command line, repository commit, checkpoint hash or an experiment manifest. The exact settings difference is therefore **not recoverable with certainty**.

## 1. Quote detection is identical

The token files are byte-for-byte identical. All quotation structural fields (token boundaries, mention boundaries, mention phrase and quotation text) are identical. Only quote `char_id` changes.

| Measure | V2 | V3 |
|---|---:|---:|
| Tokens | 128,782 | 128,782 |
| Detected quotations | 3,196 | 3,196 |
| Reference dialogue rows | 3,151 | 3,151 |
| Exact-span matches | 2,584 | 2,584 |
| Exact-span precision | 80.85% | 80.85% |
| Exact-span recall | 82.01% | 82.01% |
| **Exact-span F1** | **81.42%** | **81.42%** |
| Predicted quotes without exact reference match | 612 | 612 |
| Reference quotes not exactly matched | 567 | 567 |

Token-level detection is also identical: precision 79.87%, recall 83.19%, F1 81.50%.

Chapter One differs from the whole-book average: 118 of 124 reference dialogue rows match exactly, giving 92.19% precision, 95.16% recall and 93.65% F1.

**Conclusion:** the difference between V2 and V3 is not quote detection, tokenization or quote segmentation. It is in character/coreference and speaker assignment.

## 2. V3 trades much higher coverage for worse speaker clustering

Of the 3,196 detected quotations, V2 has 440 with `char_id=0`; V3 has only 15. V3 therefore looks better if we measure only whether the system emits an ID.

However, IDs must be judged against the canonical `identity_key` labels, not merely against whether they are nonzero. For quotations with exact reference span matches, B-cubed measures both:
- **Precision:** whether a predicted speaker cluster contains quotations from one reference identity.
- **Recall:** whether quotations from the same reference identity stay together in one predicted cluster.

| Speaker-cluster measure on 2,584 exact-span matches | V2 | V3 |
|---|---:|---:|
| ID coverage | 87.46% | 99.42% |
| B-cubed precision | 62.52% | 40.92% |
| B-cubed recall | 33.59% | 41.53% |
| **B-cubed F1** (unknowns treated as singleton abstentions) | **43.70%** | **41.22%** |
| B-cubed F1 on assigned rows only | 47.30% | 41.23% |

V3 is more willing to assign IDs, but its assignments form less coherent speaker clusters. The small overall F1 difference should not obscure the considerable precision loss. The first chapter alone has similar B-cubed results (V2 54.48%, V3 55.29%); this is not evidence that the full-novel identity clustering improved.

A second, deliberately optimistic diagnostic maps each predicted `char_id` to its most frequent reference identity **using the same evaluation sample**. It achieves:
- Whole novel: V2 61.42% of all exact-span matches (70.22% of assigned rows); V3 55.07% (55.39% of assigned rows).
- Chapter One: V2 78.81%; V3 71.19%.

The Chapter One V2 result is close to the user's earlier approximately 80% figure. It may help explain that result if the original calculation used a per-cluster majority mapping, but the original metric is not documented, so this is not a confirmed match. This diagnostic is an optimistic upper bound, not a deployable prediction: it learns the mapping from the same reference answers being evaluated.

These B-cubed values are **not ordinary per-quote classification accuracy**, and the majority-mapping values are not independent test accuracy. They should not be conflated.

## 3. Concrete evidence of over-merging in V3

Inspecting the proper-person mentions in the model's own character records reveals problematic clusters:

| V3 `char_id` | Proper-person mentions in the cluster | Quote assignments |
|---|---|---:|
| 229 | Corwi (154), Besźel (76), Bowden (54), Borlú (34), Yaszek (13), Drodin (10), Sariska (8), and others | 735 |
| 261 | Dhatt (223), Ashil (130), and aliases | 715 |
| 539 | Khurusch (21), Naustin (12), Thacker (12), Nancy (9), and others | 202 |
| 221 | Mr. Geary (21), Gadlem (18), Dyegesztan (3), and others | 125 |

The first two are particularly strong evidence that V3 has merged distinct named characters. V2, by comparison, retains separate large clusters for Dhatt (ID 398), Corwi (ID 255), Bowden (ID 448) and Ashil (ID 494), although V2 is far from correct overall and still has errors.

V2 has 137 distinct nonzero quote IDs; V3 has 104. Coreference IDs changed on 17,880 of 21,321 entity rows, and quote character IDs changed on 2,799 of 3,196 quotations.

## 4. Likely settings explanation — hypothesis, not a recovered fact

The public ModernBookNLP implementation exposes `pronominalCorefOnly` in `EnglishBookNLP`. It defaults to `True`. In `bert_coref_quote_pronouns.py`, when this parameter is true, non-pronominal mentions that have not already been resolved by name coreference are assigned separate IDs instead of being passed through the broader neural coreference step.

When it is false, the model attempts broader coreference across non-pronominal mentions as well. That is consistent with V3's reduction in zero IDs and the observed merging of several distinct named people.

Relevant upstream code:
- https://github.com/gasmichel/ModernBookNLP_QA/blob/main/ModernBookNLP/booknlp/english/english_booknlp.py
- https://github.com/gasmichel/ModernBookNLP_QA/blob/main/ModernBookNLP/booknlp/english/bert_coref_quote_pronouns.py

**Working hypothesis:** V2 used the default `pronominalCorefOnly=True`, while V3 used `False`. The outputs do not prove this; a different code revision, checkpoint or another parameter could also explain the change.

## 5. Recommended controlled rerun

Do not spend time rerunning the whole book yet. Use the same local code revision, same checkpoint files, same input text and all other parameters fixed. Run a two-condition A/B on Chapter One:

1. `pronominalCorefOnly=True`
2. `pronominalCorefOnly=False`

Write a run manifest beside each output containing:
- exact input-text SHA-256;
- ModernBookNLP repository commit;
- Python and package versions;
- all `model_params` (serialized JSON);
- hashes of the entity, coreference and quotation-attribution checkpoints;
- start/end time and command line.

Then compare both runs with the same evaluator in this directory. If the result reproduces V2/V3, we have identified the setting difference. If not, investigate checkpoint/code version changes next.

The B-cubed result strongly argues against accepting V3 as an improvement merely because it assigns a speaker ID to almost every quotation. Neither run is close to the automatic high-90s target.

## 6. Follow-up measurement: overlap-aware evaluation

Strict exact-boundary F1 remains 81.42% for both runs, but it is not a sufficient measure of dialogue coverage when reference annotations and model output split spans differently. A second calculation was performed on the same ZIPs using unions of UTF-8 source-byte intervals, so duplicate or overlapping spans cannot inflate coverage.

| Segmentation-insensitive dialogue measure | V2 | V3 |
|---|---:|---:|
| Unique predicted quote bytes | 254,806 | 254,806 |
| Unique reference dialogue bytes | 235,273 | 235,273 |
| Bytes in the intersection | 192,828 | 192,828 |
| Byte precision | 75.68% | 75.68% |
| Byte recall | 81.96% | 81.96% |
| **Byte F1** | **78.69%** | **78.69%** |
| Predictions touching any reference dialogue | 3,179 / 3,196 | 3,179 / 3,196 |
| Reference dialogue rows touched by at least one prediction | 3,151 / 3,151 | 3,151 / 3,151 |

The 99.47% prediction touch-rate and 100% reference-row touch-rate are deliberately permissive: even a small overlap counts as a touch. The byte recall of 81.96% is the more informative measure of how much reference dialogue text was actually covered. The byte precision also reflects predicted spans that extend outside reference dialogue.

### Overlap-aligned speaker clustering

For a speaker-cluster cross-check, each prediction was aligned to the reference identity covering the largest number of bytes. A prediction was retained only if that identity covered at least 80% of the *entire predicted span*. Ties, predictions below that threshold, and predictions with no dialogue overlap were not scored.

Of 3,196 predicted spans, 2,642 passed the threshold; 327 were ambiguous ties, 210 were below threshold, and 17 had no dialogue overlap.

| Speaker clustering on 2,642 overlap-aligned predictions | V2 | V3 |
|---|---:|---:|
| Unweighted B-cubed precision | 62.68% | 40.93% |
| Unweighted B-cubed recall | 33.50% | 41.56% |
| **Unweighted B-cubed F1** | **43.66%** | **41.24%** |
| Byte-weighted B-cubed precision | 65.17% | 41.46% |
| Byte-weighted B-cubed recall | 37.69% | 44.04% |
| **Byte-weighted B-cubed F1** | **47.76%** | **42.71%** |

The byte-weighted score gives each retained prediction influence proportional to the bytes assigned to its dominant reference identity, reducing the effect of very short fragments. Unknown `char_id=0` values remain singleton abstentions. The ranking remains V2 over V3 under both overlap-aligned measures.

These overlap-aligned speaker results are **reference-assisted diagnostics**, not deployable prediction accuracy: the reference spans and identities are used to select and label the observations being scored. They exclude 554 predictions and should be interpreted alongside, not instead of, the exact-span speaker metrics. The frozen reference remains pseudo-gold rather than independently verified truth. The user has also confirmed that V2/V3 were the two `pronominalCorefOnly=True/False` settings. The original ZIPs do not encode which setting was used by each archive or the rest of the run provenance. The checked-in `summary.json` and quote-detail CSVs still reflect the earlier exact-span-only evaluator; rerun the updated script to regenerate them with the overlap fields and chapter breakdown. The aggregate overlap figures above were recalculated from the same uploaded ZIPs.
