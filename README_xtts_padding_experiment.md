# XTTS short-utterance padding listening experiment

This tool creates side-by-side XTTS samples for judging whether short fragments sound more natural with no padding, the current continuation padding, a shorter alternate padding, or (for questions) padding placed before the final question mark.

It is an isolated experiment. It does **not** change production generation, production clips, or the generation manifest.

## Run

From the AudioNovel project root, with the same Python environment and model dependencies used by the incremental XTTS generator:

    python voxnovel_padding_experiment.py \
      --book-csv Working_files/Book/book.csv \
      --output-dir Working_files/xtts_padding_experiment \
      --samples-per-category 5

The automatic selection takes up to five fragments from each available category, in book.csv order:

- short questions;
- short statements;
- longer questions (unpadded controls);
- longer statements (unpadded controls).

To target known problematic rows instead, use their comma-separated audio_id values. This processes every eligible fragment from those rows and bypasses the category sample limit:

    python voxnovel_padding_experiment.py \
      --only-audio-ids audio_25_1,audio_47_1,audio_62_1

Optional --device, --model, --min-pad-words, --max-chunk-tokens, --current-padding-text, and --alternate-padding-text options are available. The defaults match the active incremental XTTS pipeline's model, threshold, and chunk-token ceiling. All variants for a sample use the same model, voice reference files, language, device, and inference defaults. XTTS sampling is not assumed deterministic, so the runner records the actual setup rather than claiming bit-identical output.

The first run may download the wav2vec2 CTC alignment model. Padding variants are skipped with a reason if their prompt exceeds the tokenizer's effective token or character budget.

## Output and listening

Each invocation creates a new timestamped folder beneath the output directory:

    run_YYYYMMDD_HHMMSS_*/
      experiment_manifest.csv
      run_metadata.json
      samples/
        <audio_id>__fragment_001/
          no_padding.raw.wav
          no_padding.trimmed.wav
          current_after.raw.wav
          current_after.cropped.wav
          alternate_after.raw.wav
          alternate_after.cropped.wav
          question_final.raw.wav
          question_final.cropped.wav

Only variants applicable to that fragment will exist. Longer fragments are unpadded controls. The raw files are kept even when CTC alignment fails. Cropped outputs are separate files and never replace the raw audio.

For each fragment, listen to:

- no_padding.raw.wav and no_padding.trimmed.wav to judge whether trailing near-silence is the issue; trimming uses the existing near-silence amplitude threshold (0.003) and retains 80 ms after the last sample above that threshold. It is an energy-based heuristic, so compare it with the raw file, especially for very quiet final syllables or breaths.
- The *.raw.wav padded files to hear how XTTS delivers the continuation context and whether it runs on beyond the source text.
- The *.cropped.wav files to judge the final output after the current forced-alignment/crop process.

Listen for natural question intonation, pace (especially on very short utterances), sentence-final completeness, clipping of final consonants, prosody changes, and any audible continuation/padding leakage. Do not assume a low alignment posterior automatically means poor audio; use it as diagnostic metadata.

## Return your assessment

Open experiment_manifest.csv and fill in the quality_score and quality_comments columns for each generated variant. A simple score from 1 (bad) to 5 (excellent) is useful. In comments, note question intonation, pace, naturalness, ending completeness, clipping, and padding leakage. Keep the other columns and filenames intact, then send the completed CSV (and optionally the run folder if a particular audio sample needs deeper inspection).

The experiment deliberately does not select a winning strategy or change production behavior. We will make that decision after reviewing your listening notes.
