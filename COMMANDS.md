# VoxNovel commands

This is the command reference for the scripts currently present in this repository. Run commands from the repository root unless a section says otherwise.

The repository contains two different audiobook paths:

1. **Legacy VoxNovel workflow** — GUI/headless scripts and the upstream README's CPU/GPU/Docker launch examples.
2. **Incremental audiobook workflow** — the resumable `voxnovel_incremental.py` renderer and `assemble_voxnovel_incremental.py` M4B assembler. This is the recommended path for the current *The City & The City* project when using the incremental WAV directory and its manifest.

Do not mix the legacy `Working_files/generated_audio_clips` output with the incremental assembler. The incremental assembler expects one WAV per `audio_id` in `Working_files/generated_audio_clips_incremental`, plus `manifest.json` unless explicitly bypassed. Chapter numbers and titles in `book.csv` determine M4B chapter start/end times; the manifest must carry matching chapter metadata for each clip.

## 1. Get the repository and enter its root

```bash
git clone https://github.com/m-ibm/AudioNovel.git
cd AudioNovel
```

If the repository is already present:

```bash
cd /path/to/AudioNovel
git pull
```

The README filename in this repository is lowercase: [readme.md](readme.md).

## 2. Prepare the book text (Phase 1: EPUB -> Chapter_Book.txt)

Run the standalone Phase 1 extractor from the repository root:

```bash
python epub_to_txt.py "/path/to/book.epub"
```

The default output is `Working_files/Book/Chapter_Book.txt`. This phase performs text extraction only: it does **not** run BookNLP/ModernBookNLP, assign speakers, or create `book.csv`.

### Requirements

- Calibre must be installed, and its `ebook-convert` command must be available on `PATH`. If it is installed elsewhere, pass its full path with `--ebook-convert`.
- Install the Python libraries used for EPUB parsing in the same Python environment that runs the script:

```bash
python -m pip install EbookLib beautifulsoup4
```

The orchestrator also runs Phase 3 (the CSV exporter) with the Phase 1 Python interpreter. That interpreter must therefore also have the project's existing `pandas`, `numpy`, and `nltk` dependencies. The legacy speaker-name/gender extraction calls `nltk.pos_tag`; with current NLTK releases, install its English tagger data if it is not already available:

```bash
python -m nltk.downloader averaged_perceptron_tagger_eng
```

### Options

Write to another destination:

```bash
python epub_to_txt.py "/path/to/book.epub" --output "/path/to/Chapter_Book.txt"
```

Verify the uncorrected extraction against a previously generated text file:

```bash
python epub_to_txt.py "/path/to/book.epub" \
  --verify-against Working_files/Book/Chapter_Book.txt
```

`--verify-against` compares the generated file byte-for-byte. If it differs, the command fails and does not replace the destination. This is an exact regression check, not a fuzzy text comparison. Do not combine it with typo correction: verification intentionally checks the uncorrected extraction.

Keep the intermediate Calibre TXT/EPUB files and extracted chapter text files for inspection:

```bash
python epub_to_txt.py "/path/to/book.epub" --keep-intermediates
```

### Optional typo correction

Typo correction is opt-in and is not built into the extractor. To run an external correction script after extraction, pass a command template containing both `{input}` and `{output}`:

```bash
python epub_to_txt.py "/path/to/book.epub" \
  --typo-correction-command 'python path/to/corrector.py --input {input} --output {output}'
```

The correction command must read the extracted UTF-8 text from `{input}` and write the corrected text to `{output}`. The extractor checks that the number of `NEWCHAPTERABC` markers is unchanged before publishing the corrected file. No correction is run unless this option is supplied.

### What Phase 1 does

The script follows the repository's legacy Calibre EPUB -> TXT -> EPUB -> HTML-text extraction sequence, including the legacy thousands-separator cleanup and short-document grouping rule. It joins the extracted text groups with `NEWCHAPTERABC` markers, restores standalone NBSP paragraph spacers, and inserts spaces around an em dash immediately before an opening quotation mark (for example, `And—“Look,”` becomes `And — “Look,”`). This is a narrow quote-boundary normalization, not a general em-dash rewrite. A leading Calibre title/author banner is removed only when the first non-empty line matches both the title and creator metadata read from the source EPUB. Phase 1 writes only `Chapter_Book.txt`; chapter navigation metadata is read in Phase 2, which has both the text and original EPUB available.

## 3. Run ModernBookNLP (Phase 2: text analysis)

After Phase 1, run the ModernBookNLP wrapper with a Python interpreter in which the `ModernBookNLP_QA` package and its dependencies are installed:

```bash
MODERN_BOOKNLP_PY=/path/to/python-with-ModernBookNLP-installed

"$MODERN_BOOKNLP_PY" modernbooknlp_process.py \
  --input Working_files/Book/Chapter_Book.txt \
  --epub books/example.epub \
  --output Working_files/BookNLP \
  --book-id Book
```

The defaults are:

- `--pipeline entity,quote,supersense,event,coref`
- `--model big` (the other supported value is `small`)
- `--model-path ~/booknlp_models`
- `--book-id Book`

Additional constructor settings can be supplied as a JSON object with `--model-params-json`. The wrapper enables ModernBookNLP quotation attribution and disables the older direct quotation-attribution path. It replaces each `NEWCHAPTERABC` marker with an equal-length run of spaces in a temporary input copy, preserving subsequent character positions; the original `Chapter_Book.txt` is not modified.

The command writes the standard ModernBookNLP artifacts `Book.tokens`, `Book.entities`, `Book.quotes`, and `Book.book`, plus VoxNovel's `Book.chapters.tsv` chapter map. **It does not create `Working_files/Book/book.csv`.**

The `NEWCHAPTERABC` marker is replaced with equal-length spaces in the text sent to ModernBookNLP, so the artificial string is not processed as a word/entity. Phase 2 uses `Chapter_Book.txt` and, when supplied with `--epub`, reads the EPUB navigation document (EPUB 3 nav or legacy NCX) directly. It writes the single `Book.chapters.tsv` file with `chapter`, `start_token_id`, `chapter_title`, and `heading_text`. Complete chapter labels from the TOC navigation level matching the source chapter count are retained; numeric-only labels receive a `Chapter N` fallback. A heading is excluded from narration only when `heading_text` exactly matches the first source line. No prose-based heading detection is performed. If the TOC count does not match the chapter groups, generic titles are used and source heading text is left untouched. `--epub` is optional for standalone Phase 2 runs; the orchestrator passes the original EPUB automatically. The `byte_onset` field emitted by the current spaCy adapter is a source-character index (`tok.idx`), not a UTF-8 byte index.

The chapter-map logic is also available separately for older ModernBookNLP runs, without rerunning the models:

```bash
python generate_chapters.py \
  --input-text Working_files/Book/Chapter_Book.txt \
  --tokens-file Working_files/BookNLP/Book.tokens \
  --epub books/example.epub
```

By default this writes `Book.chapters.tsv` beside `Book.tokens`. Pass `--output PATH` to choose another destination. For EPUB-derived chapter names/headings, also pass `--epub /path/to/book.epub`; no intermediate metadata file is needed. Without the EPUB, it uses generic `Chapter N` labels and never classifies headings from text. The generator reads existing token IDs/source positions and the optional EPUB navigation metadata; it does not run ModernBookNLP.

Run `modernbooknlp_to_csv.py` as the separate Phase 3 exporter described below. A current Phase 2 run already has `Book.chapters.tsv`. For an older run, Phase 3 can regenerate the map from `Chapter_Book.txt` and `.tokens`; without an existing map or the EPUB it uses generic `Chapter N` labels and does not infer headings. To restore EPUB-derived labels for an older run, first run `generate_chapters.py` with `--epub`.

For an existing container installation made with `DockerFiles/install_modernbooknlp_in_container.sh`, the interpreter inside the container is `/opt/modernbooknlp-env/bin/python`; the installer places the model cache at `/root/booknlp_models`. Run the command from the repository root inside the container, with the repository mounted there. For a native/local installation, set `MODERN_BOOKNLP_PY` to the Python executable where ModernBookNLP is actually installed; the TTS environments are not automatically ModernBookNLP environments.

### Legacy GUI/headless entry points

These older entry points remain available, but they are separate from the explicit Phase 1/Phase 2 commands above. The repository README does not document command-line flags for them; do not append guessed flags.

| Stage / mode | Command | Notes |
|---|---|---|
| GUI workflow | `python gui_run.py` | Interactive legacy entry point. |
| Headless workflow | `python headless_voxnovel.py` | Legacy headless script; its README references include Colab-oriented usage. |
| Automatic no-GUI workflow | `python auto_noGui_run.py` | Legacy automated no-GUI entry point. |
| Low-VRAM book processing stage | `python 1CPU_Book_processing.py` | Legacy GUI book-processing entry point. |
| Low-VRAM audio generation stage | `python 2GPU_Audio_generation.py` | Legacy paired audio-generation entry point; separate from the incremental CLI workflow. |

For the incremental renderer, the prepared CSV must contain at least:

- `Text`
- `Speaker`
- `audio_id`
- `language`
- `assigned_gender`
- `chapter`
- `chapter_title`

Do not select voices during book preparation. The voice-assignment stage adds `voice_actor` and assignment metadata. The assignment command uses `assigned_gender` as the authoritative speaker-gender field (including for `Narrator`); it does not infer gender from the speaker name. Only older CSVs without an `assigned_gender` column use the legacy `.M` / `.F` suffix fallback.

## 4. Export the incremental pipeline CSV (Phase 3)

The incremental TTS path consumes `Working_files/Book/book.csv`. Run the standalone exporter after Phase 2:

```bash
python modernbooknlp_to_csv.py \
  --modernbooknlp-dir Working_files/BookNLP \
  --book-id Book \
  --input-text Working_files/Book/Chapter_Book.txt \
  --output Working_files/Book/book.csv \
  --language en
```

Phase 3 consumes the matching `Book.quotes`, `Book.entities`, and `Book.tokens` files, plus the original `Chapter_Book.txt`. The source text is required: ModernBookNLP's `.tokens` file supplies source-character positions, while `Chapter_Book.txt` supplies the exact text that must be written into the CSV. The exporter regenerates `Book.chapters.tsv` from this source and the existing token positions; it does not rerun ModernBookNLP.

The exporter preserves the source structure rather than reconstructing prose from token words:

1. Read `.quotes` and `.entities` for the existing speaker-name and legacy gender heuristics.
2. Map each quote's start/end token IDs through `.tokens` to a half-open source-character span, then take the exact quotation text from `Chapter_Book.txt`.
3. Subtract those dialogue spans from the source chapters. Split the remaining narration at the original paragraph separators (including the standalone NBSP paragraph spacer), keeping each paragraph as its own narration row.
4. Exclude the artificial `NEWCHAPTERABC` markers and the conservatively detected title-page preamble before the first marker. A chapter heading is excluded only when `heading_text` from the EPUB metadata sidecar exactly matches the first source line. The exporter does not infer chapter or part headings from prose. Pass `--include-preamble` to retain a detected title-page preamble as chapter 1.
5. Merge by source-character position and add `chapter_title`, `language`, `assigned_gender`, and `audio_id`.

The exporter verifies that every `.tokens` word matches the same source-character slice in the supplied `Chapter_Book.txt`; this prevents accidentally combining outputs from different text revisions. It does not silently drop malformed token rows, strip quotation rows based on their text, or join words to recreate narration. It preserves the EPUB-derived chapter labels and heading metadata, and checks that every output `Text` value exactly equals `Chapter_Book.txt[Start Location:End Location]`, rejecting overlapping or invalid spans.

`Start Location` and `End Location` are **half-open source-character offsets** into the exact supplied `Chapter_Book.txt` (the end position is excluded). They are not ModernBookNLP token IDs or UTF-8 byte offsets. Chapter numbers start at 1 for the first content chapter after an excluded title-page preamble.

The exporter writes `quotes.csv`, `non_quotes.csv`, and `book.csv` into the selected output directory. `--output` may be a CSV filename or a directory; when it is a directory, `book.csv` is created inside it. The number of dialogue rows is the number of in-content rows in `.quotes`; if that count differs between two ModernBookNLP runs on the same source, investigate the upstream `.quotes` files rather than changing CSV export to force a count.

| Parameter | Default | Meaning |
|---|---|---|
| `--modernbooknlp-dir PATH` | required | Directory containing matching `.tokens`, `.entities`, and `.quotes` files. |
| `--book-id NAME` | `Book` | Prefix used by ModernBookNLP output filenames. |
| `--chapters-file PATH` | `<dir>/<book-id>.chapters.tsv` | Chapter-map output path; regenerated from the supplied source and matching `.tokens` file on every export. |
| `--input-text PATH` | required | Exact `Chapter_Book.txt` used for this ModernBookNLP run; required for source-faithful text and character offsets. |
| `--include-preamble` | off | Retain a short, title-like block before the first chapter marker as chapter 1. |
| `--output PATH` | `Working_files/Book/book.csv` | Destination CSV or directory. |
| `--language CODE` | `en` | Language value written to each row. |
| `--gender-override SPEAKER=GENDER` | none | Override the legacy inferred `Male`, `Female`, or `Unknown` gender; repeatable. |

For an older ModernBookNLP run, the exporter can still create the chapter map without rerunning inference, provided the matching `.tokens` file and the exact original `Chapter_Book.txt` are available. The same source is also required to reconstruct the correct narration text and source positions. Review the speaker labels and CSV before voice assignment; speaker attribution heuristics are intentionally unchanged by this structural correction.

## 5. Assign voices (stage 4)

Voice assignment is a separate, deterministic operation. Select the target engine before assigning voices, because external profiles must have passed generation and listening review for that engine.

From the repository root, using the XTTS/orchestrator Python environment:

```bash
PY=tts_comparison/.venvs/xtts/bin/python
$PY assign_voices.py --tts-engine pocket --force
```

Preview without changing the CSV:

```bash
$PY assign_voices.py --tts-engine pocket --force --dry-run
```

**Characters are ranked by importance before any voice is assigned.** The command counts whitespace-delimited words in every `Text` row for each `Speaker`, sums them across the complete book, then sorts characters by descending total spoken-word count. Ties are broken deterministically by the speaker ID, not by CSV order. The rank is calculated separately within each `assigned_gender` pool, following the existing full-book cast-ranking logic retained for [issue #24](https://github.com/m-ibm/AudioNovel/issues/24) and [issue #25](https://github.com/m-ibm/AudioNovel/issues/25).

The voice priority is then applied to characters in that importance order, separately within each gender pool:

1. VCTK voices with a listening score of **9**.
2. Original `train_*` voices.
3. VCTK voices with a listening score of **8**.
4. VCTK voices with a listening score of **7**.
5. Other approved external voices (for example, Unmute and EARS) only after the earlier pools are exhausted.

Thus the most important female character receives the highest-priority available female voice, and the most important male character receives the highest-priority available male voice. A voice is not reused for another character while an unused eligible voice of the matching gender remains. Reuse is reported only after that pool is exhausted. VCTK scores are the recorded Pocket listening ratings; each selected external voice must also be generation-passed and approved for the requested engine. Rejected, failed, pending external and permission-blocked external profiles are never auto-assigned.

The command prints the cast ranking and records `voice_assignment_importance_rank` (within gender) and `voice_assignment_word_count` (whole-book total) in `book.csv`, so the allocation can be audited.

The original `train_*` references remain marked in the registry as provenance/permission-hold and are included in this local assignment order only because this project explicitly requested them. Their current registry note limits them to local/internal testing pending provenance review; this does not clear commercial or redistribution rights.

The `assigned_gender` column is authoritative and accepts `Male` / `Female` (or `M` / `F`) values. A speaker with conflicting values across its rows is rejected. Blank or `Unknown` gender is not inferred from the `Speaker` label; use an explicit override instead. External voice gender comes from the recorded listening assessment; profiles without that assessment remain available for explicit overrides, not automatic gender matching. Original `train_*` gender matching follows their existing `.M` / `.F` suffix convention. For older CSVs without `assigned_gender`, speaker gender falls back to the `.M` / `.F` suffix. An unresolved speaker is not guessed: set an explicit actor with a repeatable override, for example:

```bash
$PY assign_voices.py --tts-engine pocket --override 'Narrator=train_atkins.F'
```

Existing valid assignments are preserved when rerunning for the same engine. When replacing a previous/legacy cast mapping and applying the new importance ranking, use `--force` (including on the first `--dry-run` preview) to rebuild every speaker mapping according to the full-book importance ranking and priority order. The command also accepts `--book-csv PATH`, `--registry PATH`, multiple `--override SPEAKER=PROFILE_ID` options, multiple `--alias ALIAS=CANONICAL` options, and `--dry-run`. An alias merges two `Speaker` labels into one character before word counting, gender ranking and voice allocation. For example, when the narrator and Inspector Borlú are the same person, use `--alias 'Inspector Borlú=Narrator'`; the command sums both labels' dialogue, assigns one voice to the identity, and writes that same `voice_actor`, combined importance rank and combined word count to rows under either label. Both names must occur in the CSV. Alias declarations can be repeated for additional labels. The aligned report shows the canonical name and aliases, character number, full-book word count, gender, assigned voice and tier. Reuse warnings include the corresponding character number, word count and gender. **The top 50% of eligible voices in each gender pool are protected from reuse** (rounded up for odd-sized pools); only voices in the lower-priority half may be reused. Reuse is spread across that lower half to avoid repeatedly using just one voice. If a gender pool contains only one eligible voice, it is protected and automatic assignment stops with a clear error rather than reusing it. It writes `voice_actor`, `voice_assignment_engine`, `voice_assignment_tier`, `voice_assignment_importance_rank` and `voice_assignment_word_count` to `book.csv`.

Pocket candidate ordering defaults to the existing user-rating tiers. For Pocket only, you can instead use the cumulative machine-quality ranking stored in `voice_library/pocket_machine_quality.csv`:

```bash
$PY assign_voices.py --tts-engine pocket --pocket-priority machine_quality --force
```

The alternative is selected with `--pocket-priority machine_quality`; it is valid only with `--tts-engine pocket`. Override the ranking file with `--pocket-machine-quality-csv PATH` when using a different CSV. The default is `--pocket-priority user_rating`.

### Pocket voice naturalness (informational)

The registry now records the raw UTMOSv2 and NISQA-TTS naturalness results under
`profiles.<voice_id>.engines.pocket.naturalness.latest`. Existing benchmark
results have been imported for 103 voices (94 approved Pocket profiles plus
nine legacy reference controls). The historical import preserves raw medians
and clip counts; model/version details absent from the original summary remain
unknown rather than inferred.

Use the standalone evaluator to score selected voices or the approved Pocket
roster. It uses the eight fixed cadence sentences by default, or accepts custom
utterances/text files. It reuses exact-path WAVs and predictor scores for WAVs
whose hashes have not changed. Registry updates are explicitly opt-in and
require complete results from both predictors for every clip.

```bash
# Preview the approved roster; --all currently means 94 approved profiles.
$PY experiments/pocket_voice_naturalness.py --all --dry-run

# Score selected voices using the default sentences.
$PY experiments/pocket_voice_naturalness.py \
  --voices vctk-p252 train_dotrice.M \
  --nisqa-repo /path/to/NISQA \
  --nisqa-weights /path/to/NISQA/weights/nisqa_tts.tar \
  --nisqa-python "$METRICS_PY" \
  --update-registry

# Use custom utterances instead of the default fixtures.
$PY experiments/pocket_voice_naturalness.py \
  --voices-file Working_files/voices_to_assess.txt \
  --text-file Working_files/naturalness_samples.txt \
  --nisqa-repo /path/to/NISQA \
  --nisqa-weights /path/to/NISQA/weights/nisqa_tts.tar \
  --nisqa-python "$METRICS_PY"
```

The assessment implementation and complete options are documented in
[experiments/README_pocket_voice_naturalness.md](experiments/README_pocket_voice_naturalness.md).
Naturalness is recorded for analysis only; **it is not currently used by
`assign_voices.py` to rank or assign characters**.

The cloned-reference assignment command supports Pocket, XTTS and OpenVoice. **Kokoro uses a separate preparation script**, because it assigns built-in preset voices rather than cloned-reference profiles. Run:

```bash
python assign_kokoro_voices.py --book-csv Working_files/Book/book.csv
```

This script ranks each canonical speaker by total word count across the full book, separately within the male and female pools, and writes a `voice_actor` key ending in `.M` or `.F`. The renderer then chooses the actual Kokoro preset voices according to those importance ranks. Use `--alias 'ALIAS=CANONICAL'` (repeatable) to combine labels before counting words, or `--dry-run` to preview the assignments without modifying the CSV. Kokoro requires an explicit `Male` or `Female` value in `assigned_gender`; it does not guess unknown gender. Set any required values during CSV export with `--gender-override SPEAKER=Male|Female`.


## Assign voices from Pocket auditions

The assignment command can run the standalone audition workflow and use one of its three independently computed casts. It runs Pocket synthesis and updates book.csv only after the selected cast has completed and passed validation.

    # Pace-only allocation
    $PY assign_voices.py --tts-engine pocket \
      --priority auditions_pace \
      --book-csv Working_files/Book/book.csv \
      --alias 'Inspector Borlú=Narrator' \
      --dry-run

    # Raw punctuation-acting score
    $PY assign_voices.py --tts-engine pocket \
      --priority auditions_acting \
      --book-csv Working_files/Book/book.csv \
      --alias 'Inspector Borlú=Narrator' \
      --force

    # Weighted pace + acting blend (default 50/50)
    $PY assign_voices.py --tts-engine pocket \
      --priority auditions_blend \
      --acting-weight 70 \
      --book-csv Working_files/Book/book.csv \
      --alias 'Inspector Borlú=Narrator'

The default persistent audition directory is Working_files/auditions; override it with --auditions-dir. The assignment command runs experiments/auditions.py with --render. It reserves valid existing assignments and every explicit --override before role-first casting. --force allows the audition cast to replace existing assignments but does not cancel explicit overrides. An override's voice is reserved and cannot be automatically assigned to another role.

The standalone audition script also supports --priority pace, acting, blend, or all (default). Separate cast_suggestions_pace.csv, cast_suggestions_acting.csv and cast_suggestions_blend.csv files are retained in the audition directory. Running one strategy does not erase the other cast files or shared audition evidence; WAVs, measurements and existing punctuation alignments are reused when another priority is run later.

Pocket candidate ordering defaults to the existing user-rating tiers. For Pocket only, you can instead use the cumulative machine-quality ranking stored in `voice_library/pocket_machine_quality.csv`:

```bash
$PY assign_voices.py --tts-engine pocket --priority machine_quality --force
```

The alternative is selected with `--priority machine_quality`; it is valid only with `--tts-engine pocket`. Override the ranking file with `--machine-quality-csv PATH` when using a different CSV. The default is `--priority user_rating`.

The cloned-reference assignment command supports Pocket, XTTS and OpenVoice. **Kokoro uses a separate preparation script**, because it assigns built-in preset voices rather than cloned-reference profiles. Run:

```bash
python assign_kokoro_voices.py --book-csv Working_files/Book/book.csv
```

This script ranks each canonical speaker by total word count across the full book, separately within the male and female pools, and writes a `voice_actor` key ending in `.M` or `.F`. The renderer then chooses the actual Kokoro preset voices according to those importance ranks. Use `--alias 'ALIAS=CANONICAL'` (repeatable) to combine labels before counting words, or `--dry-run` to preview the assignments without modifying the CSV. Kokoro requires an explicit `Male` or `Female` value in `assigned_gender`; it does not guess unknown gender. Set any required values during CSV export with `--gender-override SPEAKER=Male|Female`.

## 6. Generate audio (stage 5)

The incremental renderer does **not** infer speaker/voice assignments. It consumes the prepared CSV and validates that every `voice_actor` is usable for the selected engine. It also requires the `chapter` and `chapter_title` columns and records both on every generated/failed manifest row. When `voice_assignment_engine` is present, it refuses to render with a different engine; rerun the assignment command for the new engine first.

For a book whose WAVs were generated before chapter metadata was added to the manifest, backfill the manifest without loading a TTS model or regenerating audio:

```bash
python voxnovel_incremental.py \
  --book-csv Working_files/Book/book.csv \
  --output-dir Working_files/generated_audio_clips_incremental \
  --backfill-chapters-only
```

This metadata-only operation requires a complete set of generated clips and verifies every WAV against its existing manifest SHA-256 before changing anything. It updates only `chapter` and `chapter_title`; fingerprints, hashes, WAV files and audio are left unchanged. It refuses to perform a partial migration if any clip is missing, failed or hash-mismatched.

### Standard full-book generation

From the repository root:

```bash
python voxnovel_incremental.py \
  --book-csv Working_files/Book/book.csv \
  --output-dir Working_files/generated_audio_clips_incremental \
  --model tts_models/multilingual/multi-dataset/xtts_v2 \
  --language en \
  --device auto \
  --min-pad-words 10 \
  --pause-config pause_overrides.json
```

The defaults already select these paths/model/device/padding threshold, so the shortest equivalent command is:

```bash
python voxnovel_incremental.py
```

For XTTS, Method B greedily packs complete sentences from each CSV row into the fewest chunks under the exact loaded XTTS BPE-tokenizer budget. It uses `split_sentences=False` so Coqui's internal character-based sentence splitter does not override the application's boundaries. Padding is applied only to final chunks and only when the padded text remains within the hard token budget. When a row needs multiple chunks, the renderer adds punctuation-aware pauses after trimming excess trailing silence from the previous chunk. Rows remain voice boundaries.

The renderer writes per-row WAV files and `manifest.json` to the output directory. Pause durations come from the checked-in `pause_defaults.json`; `--pause-config PATH` optionally deep-merges partial JSON overrides. The effective merged configuration is printed at startup and chunk-pause values are included in each row fingerprint. A row is skipped on a later run only when its manifest fingerprint and WAV hash still match. Completed rows are committed to the manifest immediately; rerun the same command to retry failed rows while preserving completed clips.

### Targeted tests and reruns

Render at most the first 5 rows that still need generation:

```bash
python voxnovel_incremental.py --max-rows 5
```

Render selected IDs only:

```bash
python voxnovel_incremental.py --only-audio-ids audio_25_1,audio_47_1,audio_62_1
```

Combine an ID allowlist with a row limit if useful:

```bash
python voxnovel_incremental.py --only-audio-ids audio_25_1,audio_47_1,audio_62_1 --max-rows 2
```

Retry failures by rerunning the normal command; there is no separate retry flag:

```bash
python voxnovel_incremental.py
```

### Padding/alignment variations

Disable short-fragment padding/cropping:

```bash
python voxnovel_incremental.py --no-padding
```

Change the short-fragment threshold (fragments with fewer than 8 words are padded):

```bash
python voxnovel_incremental.py --min-pad-words 8
```

Preload the wav2vec2 CTC aligner and exit without generating audiobook clips:

```bash
python voxnovel_incremental.py --preload-aligner-only
```

The aligner preload option cannot be combined with `--no-padding`. Padding/cropping is implemented only for XTTS models.

### Device selection

Native macOS with Apple Silicon may use MPS when available:

```bash
python voxnovel_incremental.py --device mps
```

CPU:

```bash
python voxnovel_incremental.py --device cpu
```

CUDA:

```bash
python voxnovel_incremental.py --device cuda
```

Automatic device selection (default):

```bash
python voxnovel_incremental.py --device auto
```

**Docker/Colima note:** the script explicitly warns that Apple MPS is available only to native macOS Python; Docker/Colima does not expose Apple MPS. Use `--device cpu` or `--device auto` inside a container, depending on the container's PyTorch runtime. Do not use `--device mps` in Docker.

### Incremental renderer parameters

All parameters below are defined by the script's argument parser.

| Parameter | Default | Meaning |
|---|---|---|
| `--book-csv PATH` | `Working_files/Book/book.csv` | Prepared input CSV. |
| `--output-dir PATH` | `Working_files/generated_audio_clips_incremental` | Per-row WAVs, manifest and audit outputs. |
| `--model NAME` | `VOXNOVEL_TTS_MODEL` if set, otherwise `tts_models/multilingual/multi-dataset/xtts_v2` | Coqui TTS model identifier. |
| `--language CODE` | empty; fallback is `en` | Language used when a row's `language` cell is empty. |
| `--device auto\|cpu\|cuda\|mps` | `auto` | Compute device. MPS only in native macOS Python. |
| `--min-pad-words N` | `10` | Pad each final synthesis chunk shorter than this word count, only when padded text fits XTTS's hard token limit. Must be at least 1. |
| `--max-chunk-tokens N` | `350` | XTTS Method B maximum exact tokenizer tokens per chunk, always capped below the loaded model's hard limit. |
| `--pause-config PATH` | none | Optional JSON file with partial pause-duration overrides; omitted values retain `pause_defaults.json`. |
| `--no-padding` | off | Disable short-fragment padding and cropping. |
| `--max-rows N` | `0` | Generate at most the first N rows that need generation; 0 means no limit. |
| `--only-audio-ids ID,...` | empty | Restrict work to a comma-separated allowlist of `audio_id` values. Unknown IDs are errors. |
| `--preload-aligner-only` | off | Load the CTC aligner, then exit. Cannot be combined with `--no-padding`. |

The model can also be selected through the `VOXNOVEL_TTS_MODEL` environment variable; an explicit `--model` argument takes precedence.

### Select the TTS engine (native macOS)

The incremental renderer now supports four engines behind the same row/manifest/assembly contract:

- **xtts** — Coqui XTTS v2 (default, preserving existing command behavior).
- **pocket** — Pocket TTS with voice cloning from the selected actor's XTTS reference recordings.
- **kokoro** — Kokoro 82M with gender-matched preset voices. Assignments are calculated across the **full book** by spoken-word count, with the highest-ranked actors assigned main-cast voices first.
- **openvoice** — OpenVoice V2 + MeloTTS, using the same actor reference recordings to extract target speaker embeddings.

### Install the native environments

On Apple Silicon macOS, from the repository root:

    bash install_native_tts_envs_macos.sh

This installer requires native Apple-Silicon macOS and Homebrew. It installs `ffmpeg` and `espeak-ng` through Homebrew, bootstraps `uv` if needed, and creates three isolated environments under `tts_comparison/.venvs/`:

| Environment | Purpose |
|---|---|
| common | Pocket TTS + Kokoro; modern NumPy/PyTorch stack |
| openvoice | OpenVoice V2 + MeloTTS; isolated legacy NumPy/librosa stack |
| xtts | Shared incremental orchestrator + Coqui XTTS; Python 3.10 and matched Torch/TorchAudio |

Run the incremental renderer with the **xtts environment's Python for all four engines**. It owns the prepared-book input, row manifests, audio validation and assembly-compatible WAV generation. Pocket/Kokoro and OpenVoice are launched as persistent subprocesses using their own environments. This is native host execution; Docker/Colima is not required.

    tts_comparison/.venvs/xtts/bin/python voxnovel_incremental.py --tts-engine xtts
    tts_comparison/.venvs/xtts/bin/python voxnovel_incremental.py --tts-engine pocket
    tts_comparison/.venvs/xtts/bin/python voxnovel_incremental.py --tts-engine kokoro
    tts_comparison/.venvs/xtts/bin/python voxnovel_incremental.py --tts-engine openvoice

For an initial smoke test, use --max-rows 2 and/or --only-audio-ids before starting a full-book run. Each engine writes the same one-WAV-per-audio_id output directory and manifest consumed by the existing assembler.

### Engine-specific parameters

| Parameter | Applies to | Default | Purpose |
|---|---|---:|---|
| **--tts-engine** | All | xtts | Select the backend: xtts, pocket, kokoro or openvoice. |
| **--tts-python PATH** | Pocket/Kokoro/OpenVoice | automatic | Override the corresponding worker interpreter. |
| **--kokoro-accent** | Kokoro | american | Choose american, british or best English preset pool. |
| **--kokoro-main-per-gender N** | Kokoro | 2 | Number of highest-spoken-word-count actors per gender assigned main-cast presets. |
| **--kokoro-speed N** | Kokoro | 1.0 | Kokoro speech speed. |
| **--openvoice-melo-speaker ID** | OpenVoice | EN-US | MeloTTS source accent/speaker. |
| **--openvoice-melo-speed N** | OpenVoice | 1.0 | MeloTTS source generation speed. |
| **--pocket-max-tokens N** | Pocket | model default | Internal text chunk token budget. |
| **--pocket-teacher-force-previous-chunk** | Pocket | off | Use only with a Pocket TTS API whose `generate_audio()` exposes this parameter. The pinned 4.0.1 release does not; enabling it there fails explicitly. |
| **--pocket-frames-after-eos N** | Pocket | model default | Optional frames generated after EOS detection. |
| **--device** | Engine-dependent | auto | XTTS: CPU unless CUDA is available (MPS is explicit opt-in). Kokoro: MPS when available, otherwise CPU. Pocket/OpenVoice: CPU. |

The Pocket worker detects the installed `generate_audio()` signature and omits disabled optional flags. The `--pocket-teacher-force-previous-chunk` option is not supported by the pinned `pocket-tts==4.0.1` API; use it only after installing a release that exposes that parameter. Long-text continuation remains under issue #21.

Pocket requires access to the gated voice-cloning checkpoint in kyutai/pocket-tts. Accept the model conditions and authenticate with Hugging Face in the same macOS user account before running Pocket. The worker fails explicitly if Pocket loads its catalog-voice fallback rather than voice-cloning weights.

Kokoro cannot clone the selected XTTS references; it uses a gender-matched preset assignment. OpenVoice uses the actor references as the target identity, while the MeloTTS source speaker supplies accent/prosody rather than a separate male/female voice ID.

### Text and batching policy

The current integration retains conservative sentence splitting for the non-XTTS engines while their per-engine long-input/continuation behavior is validated. Do not infer that the same text length is ideal for every engine. The specific limits, truncation/completeness checks and Pocket continuation comparisons are tracked in issue #21.

Same-speaker batching of short rows is deliberately **not enabled** in this integration. It remains a separate experiment in issue #22 because generated speech must be reliably aligned back to original row boundaries before the one-WAV-per-row contract can be preserved.

### Shared output and assembly

All four engines keep the existing output contract: exactly one valid WAV per source audio_id, plus the same manifest.json, fingerprints, row-level retry behavior and error reporting. The final M4B assembler does not select or load a TTS model and remains shared across engines.

## 7. Assemble the audiobook (stage 6)

Run only after the required row WAVs have been generated:

```bash
python assemble_voxnovel_incremental.py \
  --book-csv Working_files/Book/book.csv \
  --clips-dir Working_files/generated_audio_clips_incremental \
  --output-dir output_audiobook \
  --title "The City & The City" \
  --author "China Miéville" \
  --epub-file input_book.epub \
  --pause-config pause_overrides.json
```

To use an already extracted image instead of an e-book, pass `--cover-image path/to/cover.jpg` (the two cover options are mutually exclusive). When `--epub-file` is supplied, the assembler extracts the embedded cover directly from the EPUB ZIP/package metadata using Python's standard library (no Calibre dependency). `--ebook-file` is also accepted as an alias for `--epub-file`. If neither option is supplied, or the EPUB has no extractable cover, assembly continues without artwork and prints a warning. An explicitly supplied but missing/empty cover image is an error.

When a cover is available, FFmpeg embeds it as an attached picture (`attached_pic`), not as a playable video stream. The audio and chapter streams continue to be mapped as before.

The assembler validates each WAV, checks manifest status and SHA-256 hashes, verifies consistent sample rate/channel count, inserts silence between clips, writes chapter metadata, and encodes an AAC M4B using FFmpeg. It requires both `ffmpeg` and `ffprobe` on `PATH`.

The input CSV must include `audio_id`, `chapter`, `chapter_title`, `Text`, and `voice_actor`. The assembler uses the same checked-in `pause_defaults.json` and accepts the same optional `--pause-config PATH` to override `inter_row_pause_ms`. If `Start Location` exists, it is used for stable within-chapter ordering.

Output filename is derived from `--title`: the assembler sanitizes the title for use as a filename and writes `<sanitized-title>.m4b` under `--output-dir`. With the defaults, this is `output_audiobook/Audiobook.m4b`. Set `--title` and `--author` for the correct embedded metadata and output filename for each book.

### Assembler parameters

| Parameter | Default | Meaning |
|---|---|---|
| `--book-csv PATH` | `Working_files/Book/book.csv` | Input CSV and chapter order. |
| `--clips-dir PATH` | `Working_files/generated_audio_clips_incremental` | Directory containing row WAVs and normally `manifest.json`. |
| `--output-dir PATH` | `output_audiobook` | Destination directory for the M4B. |
| `--title TEXT` | `Audiobook` | Embedded audiobook title metadata; also determines the sanitized output filename. |
| `--author TEXT` | `Unknown Author` | Embedded artist/author metadata. |
| `--pause-config PATH` | none | Optional JSON file with partial pause-duration overrides shared with incremental generation. |
| `--allow-missing-manifest` | off | Permit assembly without a manifest; WAV existence/audio-format checks still run, but manifest status/hash verification is skipped. |

Pass the actual title and author explicitly for each book; the generic defaults are placeholders.

### If the manifest is absent

Only use this for a directory whose WAVs you have independently verified:

```bash
python assemble_voxnovel_incremental.py \
  --book-csv Working_files/Book/book.csv \
  --clips-dir Working_files/generated_audio_clips_incremental \
  --output-dir output_audiobook \
  --title "The City & The City" \
  --author "China Miéville" \
  --allow-missing-manifest
```

This flag disables the manifest state and hash checks; it does not repair missing or invalid WAVs.

## 8. Run all six phases with the orchestrator

`run_book_pipeline.py` invokes the standalone scripts in order and stops if a phase exits unsuccessfully. It can run all six phases from one EPUB input:

```bash
python run_book_pipeline.py "/path/to/book.epub" \
  --phase1-python /path/to/python-with-EbookLib \
  --modernbooknlp-python /path/to/python-with-ModernBookNLP \
  --tts-engine pocket \
  --voice-override 'Narrator=approved_profile_id' \
  --unresolved-voice-profile approved_profile_id
```

The sequence is:

1. `epub_to_txt.py` — extract the EPUB to `Chapter_Book.txt` and apply quote/em-dash spacing.
2. `modernbooknlp_process.py` — generate the `.tokens`, `.entities`, `.quotes`, `.book`, and single `.chapters.tsv` output. It reads chapter labels directly from the original EPUB TOC.
3. `modernbooknlp_to_csv.py` — create `quotes.csv`, `non_quotes.csv`, and `book.csv`. It preserves the Phase 2 `.chapters.tsv` labels while refreshing token starts. If the map is missing, it recreates generic chapter labels from `Chapter_Book.txt` and `.tokens`; it never guesses titles from prose.
4. `assign_voices.py` for Pocket/XTTS/OpenVoice, or `assign_kokoro_voices.py` for Kokoro.
5. `voxnovel_incremental.py` — generate row-level audio and the manifest.
6. `assemble_voxnovel_incremental.py` — validate and assemble the M4B.

The EPUB title and creator are read for the assembler's metadata by default. Supply `--title TEXT` or `--author TEXT` to override them. Important interpreter and execution options:

| Option | Meaning |
|---|---|
| `--phase1-python PATH` | Python for EPUB extraction and CSV export. It needs the relevant Python dependencies; Phase 1 also needs Calibre's `ebook-convert` executable. |
| `--modernbooknlp-python PATH` | Python environment where ModernBookNLP and its dependencies/models are installed. |
| `--tts-python PATH` | Python for voice assignment, rendering and assembly. Defaults to `tts_comparison/.venvs/xtts/bin/python` if present, otherwise the active interpreter. |
| `--dry-run` | Print the phase commands without executing them. |
| `--skip-text-extraction`, `--skip-modernbooknlp`, `--skip-csv-export` | Reuse the corresponding existing intermediate output. |
| `--skip-voice-assignment` | Reuse an existing `voice_actor` column; must be paired with `--skip-audio-generation`. |
| `--skip-audio-generation` | Reuse existing clips/manifest; must be paired with `--skip-voice-assignment`. |
| `--skip-assembly` | Stop after earlier phases without making the M4B. |
| `--gender-override SPEAKER=GENDER` | Override a speaker's gender during CSV export; repeatable. |
| `--voice-override SPEAKER=PROFILE_ID` | Manually choose a cloned-reference voice; repeatable, for Pocket/XTTS/OpenVoice. |
| `--unresolved-voice-profile PROFILE_ID` | Apply one approved profile to every `UNKNOWN_*` speaker label for cloned-reference engines. It does not merge identities, and does not override the separately named `Narrator`. |
| `--speaker-alias ALIAS=CANONICAL` | Treat two speaker labels as one identity during voice assignment; repeatable. |
| `--max-rows N`, `--only-audio-ids IDS` | Targeted/partial generation; either option requires `--skip-assembly`. |

For Kokoro, select `--tts-engine kokoro`; the orchestrator uses `assign_kokoro_voices.py` rather than `assign_voices.py`. Supply gender overrides for speakers whose `assigned_gender` remains unknown. Cloned-profile options such as `--voice-override` and `--unresolved-voice-profile` are not used for Kokoro. The orchestrator also exposes engine-specific generation options; run `python run_book_pipeline.py --help` for the complete current list.

To reuse an older ModernBookNLP run that predates the chapter sidecar, keep CSV export enabled: the orchestrator passes the existing `Chapter_Book.txt` to Phase 3, which creates the missing `.chapters.tsv` without rerunning ModernBookNLP. Use `--skip-csv-export` only when reusing an already prepared `book.csv` that contains the chapter columns.

To reuse only some intermediate stages, use the relevant `--skip-*` flags and ensure the reused files correspond to one another. In particular, when assembling previously generated clips, keep the CSV used for those clips by passing `--skip-csv-export` as well as `--skip-voice-assignment` and `--skip-audio-generation`.

## 9. Legacy Docker launch examples from the upstream README

The following commands are documented in this repository's inherited `readme.md`. They are legacy upstream examples, not a guarantee that the current incremental scripts are installed in those images.

### M1 Mac headless image (upstream example)

```bash
cd ~
git clone https://github.com/DrewThomasson/VoxNovel.git
docker run -v "$HOME/VoxNovel:/VoxNovel/" -it athomasson2/voxnovel:headless_m1_v2
```

### CPU-only headless Docker (upstream example)

```bash
cd ~
git clone https://github.com/DrewThomasson/VoxNovel.git
docker run -v "$HOME/VoxNovel:/VoxNovel/" -it athomasson2/voxnovel:latest_headless
```

### NVIDIA GPU headless Docker (upstream example)

```bash
cd ~
git clone https://github.com/DrewThomasson/VoxNovel.git
docker run --gpus all -v "$HOME/VoxNovel:/VoxNovel/" -it athomasson2/voxnovel:latest_headless
```

### Windows PowerShell CPU-only headless Docker (upstream example)

```powershell
cd $env:USERPROFILE
git clone https://github.com/DrewThomasson/VoxNovel.git
docker run -v "${env:USERPROFILE}/VoxNovel/:/VoxNovel/" -it athomasson2/voxnovel:latest_headless
```

### Windows PowerShell NVIDIA GPU headless Docker (upstream example)

```powershell
cd $env:USERPROFILE
git clone https://github.com/DrewThomasson/VoxNovel.git
docker run --gpus all -v "${env:USERPROFILE}/VoxNovel/:/VoxNovel/" -it athomasson2/voxnovel:latest_headless
```

The README does not provide a current Colima-specific image build/run command for the incremental renderer. Colima deployments using a locally built image must use that image's actual name, mount, working directory and Python environment; those are deployment-specific and are deliberately not fabricated here.

## 10. Checks before assembly

From the repository root:

```bash
# Confirm the expected input and incremental output paths exist.
test -f Working_files/Book/book.csv
test -f Working_files/generated_audio_clips_incremental/manifest.json

# Count expected book rows and generated WAVs.
python -c 'import pandas as pd; print("book rows:", len(pd.read_csv("Working_files/Book/book.csv")))'
find Working_files/generated_audio_clips_incremental -maxdepth 1 -name 'audio_*.wav' | wc -l

# Confirm the required media tools are available.
ffmpeg -version
ffprobe -version
```

A matching manifest entry and SHA-256 hash are required by default. If assembly stops on a missing clip, failed manifest status, hash mismatch, or incompatible WAV format, fix or regenerate that clip rather than bypassing validation automatically.

## 11. Scope and non-goals

- `voxnovel_incremental.py` is the resumable row-level multi-engine renderer documented here (XTTS, Pocket, Kokoro and OpenVoice).
- `assemble_voxnovel_incremental.py` assembles that incremental output only.
- The legacy GUI/headless scripts are separate paths with their own assumptions and output folders.
- The standalone `assign_voices.py` command is the voice-assignment stage for the incremental path; the legacy GUI/headless paths remain separate.
- The inherited README contains additional historical setup/UI material; this file focuses on executable entry points and the current incremental workflow.
