# OCR typo-correction experiments

Stage A is the production default. It checks lowercase, dictionary-unknown tokens of at least three characters; it applies a one-edit candidate only when a strong local grammatical cue identifies an expected POS and exactly one candidate receives that POS. Ambiguous or context-free cases stay unchanged. Optional protected vocabulary remains supported.

Dictionary-known real-word substitutions (such as "form" for "from") are deliberately out of scope. The preprocessing JSON records this limitation for future reconsideration.

## Shared fixture and metrics

The 20-case hand-labelled synthetic set contains 16 injected nonword errors, 4 clean controls, including 6 short (3–4 character) errors, same-POS ambiguities, and no-context cases. It is a reproducible logic fixture, not a representative sample of book OCR. Each runner reports correction precision/recall, false corrections, short-word coverage, clean-control preservation, exact case accuracy, and runtime.

## Stage A evaluation

Run from the repository root:

    python -m unittest discover -s tests -v
    python experiments/typo_correction/evaluate_stage_a_fixture.py
    python experiments/typo_correction/evaluate_stage_a.py

The fixture runner exercises production Stage A control flow with deterministic test doubles. The real runner uses the installed pyspellchecker dictionary and en_core_web_sm; it also reports whether the dictionary generated each gold candidate. Neither result is a book-level estimate.

### Evaluation against the corrected book CSV

The project Library includes a corrected book CSV with Start Location and End Location character offsets into the original Chapter_Book.txt. The book-reference evaluator uses those offsets row by row, ignoring punctuation and whitespace when aligning tokens:

    python experiments/typo_correction/evaluate_stage_a_book.py --source Working_files/Book/Chapter_Book.txt --reference 'Working_files/Book/book.csv'

It runs the production Stage A function and writes overall precision, recall and F1, separate 3–4 and 5+ character metrics, plus false-positive, false-negative, excluded-edit and complex-alignment CSVs. Only one-word, one-edit, lowercase corrections of at least three characters that the installed dictionary can generate are included in the recall gold set. Dictionary-known words, protected vocabulary, unavailable candidates and token-count changes are reported separately. The reference CSV and source text are user data and are not committed.

The original/corrected pair used to build this evaluator must come from the same processing run. The evaluator reports a live book-level F1 only when run with the project's real pyspellchecker package and spaCy model; fixture or alternative-dictionary scores must not be presented as production Stage A metrics.

The deterministic fixture run currently records 11 correct corrections from 11 applied (100% precision), 11/16 errors recovered (68.75% recall), 0 false corrections, 3/6 short errors recovered (50% coverage), 4/4 clean controls preserved (100%), and 75% exact case accuracy. These scores are for the labelled synthetic set and deterministic doubles only.

## Experiment 1: DistilRoBERTa masked-LM ranker

The runner scores each supplied candidate and KEEP in context using mean subword pseudo-log-likelihood. It supports multi-subword words and only corrects when the best candidate beats KEEP by --min-margin.

    python experiments/typo_correction/distilroberta_ranker.py --model distilroberta-base --device cpu --min-margin 0.35

Uses torch and transformers from an existing environment; it does not create an environment. Model weights must be cached locally or downloaded on first use.

## Experiment 2: Qwen3 through local Ollama

Qwen receives the sentence, marked token, candidate list, and KEEP. The JSON response parser rejects anything outside that allowlist; the model cannot rewrite the sentence.

    ollama pull qwen3:1.7b
    python experiments/typo_correction/qwen_ollama_ranker.py --model qwen3:1.7b
    python experiments/typo_correction/qwen_ollama_ranker.py --model qwen3:4b
python experiments/typo_correction/qwen_ollama_ranker.py --model qwen3:8b

Both rankers use the exact same JSONL cases and metric implementation. Keep result JSONs for every model/version/configuration.

## Interpretation

Do not promote a ranker based only on this synthetic fixture. The current BookNLP audit files do not provide gold spelling-error labels. Actual book precision and recall need a manually checked OCR typo set. Valid-word substitution errors are deliberately not included.
