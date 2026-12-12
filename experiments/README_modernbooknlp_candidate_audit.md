# ModernBookNLP candidate audit and external character linking

These tools are optional experiments for the prepared ModernBookNLP .tokens,
.entities, .quotes and .book outputs. They do not alter the production
files. Use a separate output directory for every experiment.

## 1. Export the top-10 quotation-speaker candidates

ModernBookNLP's graph scorer keeps the top candidate for each quotation from
the context window with the highest top-1 softmax probability. The candidate
ranking exists only inside GraphQuotationAttribution.tag(). An external
postprocessor cannot recover the runner-up scores from .quotes.

The file
experiments/patches/modernbooknlp_candidate_audit/modern_qa.py is a full,
opt-in replacement for the upstream file
ModernBookNLP/booknlp/english/modern_qa.py. It is based on upstream blob
33d4607094eed81838c007f4e3da6edc67f66730 (repository
gasmichel/ModernBookNLP_QA, branch main at patch preparation time).

Apply it in your own clone/fork of ModernBookNLP_QA:

~~~bash
cp /path/to/AudioNovel/experiments/patches/modernbooknlp_candidate_audit/modern_qa.py \
   /path/to/ModernBookNLP_QA/ModernBookNLP/booknlp/english/modern_qa.py
~~~

Commit this one-file change in your fork and install that fork into
the same Python environment that currently runs ModernBookNLP. Do not assume
the shared tts_comparison common environment is suitable: the earlier
diagnostic showed that it did not have booknlp or torch-geometric installed.

~~~bash
MBPY=/path/to/the/python-that-runs-ModernBookNLP
$MBPY -m pip install -e /path/to/ModernBookNLP_QA/ModernBookNLP --no-deps
$MBPY -c "import booknlp.english.modern_qa as m; print(m.__file__)"
~~~

The --no-deps flag avoids changing the shared environment's dependency versions.
If VoxNovel's proxy launches a separate interpreter, set
VOXNOVEL_MODERNBOOKNLP_PYTHON to this same MBPY path before starting VoxNovel.

The patch does nothing unless MODERNBOOKNLP_QA_AUDIT is set. Run the usual
VoxNovel/ModernBookNLP command with these environment variables:

~~~bash
export MODERNBOOKNLP_QA_AUDIT="$PWD/Working_files/Book_qa_audit/Book.candidates.jsonl"
export MODERNBOOKNLP_QA_AUDIT_TOP_K=10
~~~

The Python subprocess started by modernbooknlp_proxy.py inherits these
variables. Keep the audit run's prepared text, pipeline, model=big,
modern_qa=True, direct_qa=False, checkpoint files and
pronominalCorefOnly=True identical to the V2 run. Write the model outputs to
a separate directory; do not overwrite the production Working_files/Book
outputs.

The JSONL contains one record per quote/context-window occurrence. Each record
includes the top K mention candidates, entity-list index, token span, text,
entity category, probability and logit. It also includes the full list of
entity indices scored in that context graph (not just the top K), and
identifies the context window selected by ModernBookNLP's existing rule
(highest top-1 probability across the quote's context-window copies).

Then join the candidate indices to the final .entities and .quotes
outputs, because character/coreference IDs are assigned after quotation
attribution:

~~~bash
$PY experiments/analyze_modernbooknlp_candidate_audit.py \
  --audit Working_files/Book_qa_audit/Book.candidates.jsonl \
  --entities Working_files/Book_qa_audit/Book.entities \
  --quotes Working_files/Book_qa_audit/Book.quotes \
  --output-dir Working_files/Book_qa_audit/candidate_analysis
~~~

This writes candidate_rankings.csv and summary.json. The final .entities
writer preserves the in-memory entity list order, so the audit's entity_index
joins directly to the corresponding .entities row. The CSV also shows each
candidate's final COREF ID and whether it matches the quote's final char_id.

Interpretation:
- If the correct person's mention appears high in the list but another mention
  wins, investigate the ranking/scoring model.
- If the correct person's mention is in scored_entity_indices but absent
  from top K, the model considered it but ranked it lower. Increase
  MODERNBOOKNLP_QA_AUDIT_TOP_K (for example, 50 or 100) on a targeted run to
  inspect its exact rank.
- If the correct mention is absent from scored_entity_indices, it was not a
  mention candidate in that context graph; inspect entity extraction and
  context/candidate construction.
- If the selected mention text is correct but its final COREF ID is wrong or
  fragmented, the remaining problem is in character linking/coreference.
- The score is a softmax over the mentions scored in that context graph. It is
  not a calibrated probability of the speaker being correct.

The audit includes quote text. Keep the JSONL/CSV local; do not commit them to
a public repository.

## 2. Conservative proper-person linking without changing ModernBookNLP

experiments/link_modernbooknlp_characters.py is a VoxNovel-side
postprocessor. It reads final .entities and .quotes files, finds exact
normalized PROP/PER names assigned to multiple COREF IDs, and writes
link_suggestions.csv.

First run it in suggestion-only mode:

~~~bash
$PY experiments/link_modernbooknlp_characters.py \
  --entities Working_files/Book/Book.entities \
  --quotes Working_files/Book/Book.quotes \
  --book Working_files/Book/Book.book \
  --output-dir Working_files/Book_character_link_review
~~~

No merges are applied in this mode. Review each candidate pair. A repeated
surface name can refer to different people, especially surnames, titles, or
names used as dialogue subjects rather than speakers.

After reviewing the suggestions, create a JSON file mapping only the IDs you
have decided to merge to a canonical ID. For example, the shape is:

~~~json
{
  "SOURCE_ID": "CANONICAL_ID"
}
~~~

The exact-name overlap must support each requested pair; COREF ID 0 (unknown)
cannot be merged. Then apply the reviewed mapping:

~~~bash
$PY experiments/link_modernbooknlp_characters.py \
  --entities Working_files/Book/Book.entities \
  --quotes Working_files/Book/Book.quotes \
  --book Working_files/Book/Book.book \
  --approved-merges Working_files/Book_character_link_review/approved_merges.json \
  --output-dir Working_files/Book_character_link_review/applied
~~~

The script writes new .linked.entities, .linked.quotes and .linked.book
files and the resolved approved_remap.json. It also merges character counts,
mention counts, gender evidence and token-indexed agent/patient/modifier lists
in .book. Original ModernBookNLP outputs are never overwritten.

This is a review-driven linking layer, not an automatic entity resolver. It
cannot correct a wrong quote candidate when the wrong character was selected;
it only consolidates IDs after inspection and explicit approval.

## 3. Tests

Run with the existing environment:

~~~bash
PY=tts_comparison/.venvs/common/bin/python
PYTHONPATH=. $PY tests/test_modernbooknlp_comparison.py
PYTHONPATH=. $PY tests/test_modernbooknlp_postprocessing.py
~~~

No GitHub Actions are needed.
