# Pocket voice auditions

`auditions.py` auditions Pocket voices against representative lines from a prepared book and builds one automatically scored whole-book cast. It is an experiment only: it does not modify `book.csv`, production voice assignments, production audio, or the production manifest.

## Inputs and identity handling

Run from the AudioNovel repository root. The input CSV must contain:

- `Speaker`
- `Text`

The optional `assigned_gender` column is used to determine the role's reviewed gender. A candidate is eligible for a role only when the candidate has a usable Pocket reference and its reviewed gender exactly matches the role's gender. Voices of another or unknown gender are not included in a known-gender role's auditions.

The existing `voice_actor` column is deliberately ignored. The script auditions from the voice registry, not from the current cast.

Aliases use the same syntax as the other AudioNovel speaker tools. For *The City and the City*, use:

```bash
--alias "Inspector Borlú=Narrator"
```

This merges the labels before calculating role sizes, selecting excerpts, and casting.

The audition roster includes approved Pocket profiles and locally available `train_*` reference controls that the Pocket engine can render. The output keeps each profile's provenance and assignment-permission status visible; auditionability does not imply that a voice's licensing status has been cleared.

## Per-role audition policy

Characters are processed in descending order of the number of dialogue/text rows in `book.csv`. The importance percentage is:

```
role line count / total dialogue-bearing rows in book.csv * 100
```

The default threshold is **1%**.

- **Important roles (at least 1%):** every still-unassigned, gender-matched candidate is screened at reference speed `1.00` using up to five excerpts: a short statement, long sentence, question, and up to two distinctive punctuation examples. The three best baseline scores receive the five-speed comparison.
- **Minor roles (below 1%):** every still-unassigned, gender-matched candidate is still screened at `1.00`, but with one representative excerpt by default (configurable to two). Only the highest-scoring baseline candidate receives the two-speed comparison.

The major-role speed grid is `1.00, 0.95, 0.90, 0.85, 0.80`. The minor-role grid is `1.00, 0.95`. A baseline WAV is reused; it is not generated twice.

The script tests **all currently unassigned voices** for the current role by default. `--max-voices-per-character` is a smoke-test limit only; leave it at the default `0` for a full run.

## Automatic score and cast selection

The default target is **155 gross WPM**. It can be overridden with `--target-wpm`.

Gross WPM is:

```
gross_wpm = total words in audition excerpts * 60 / total WAV duration in seconds
```

The denominator is the **full WAV duration**. Natural and punctuation pauses are included; the script does not subtract silence to calculate the target pace.

The audition score is:

```
score = max(0, 100 * (1 - abs(gross_wpm - target_wpm) / target_wpm))
```

A result at exactly 155 WPM scores 100. A result 10% away from the target scores 90. A result at least 100% away scores 0. The calculation is aggregated across all selected excerpts for that voice, rather than averaging the per-line WPM values.

For each candidate, the best score among its baseline and tested speed variants is retained. Ties prefer the speed closest to the original reference (`1.00`), then a stable actor-ID order. The cast assigns the highest-scoring available candidate to the current role, then removes that actor from the unused pool before processing the next role.

This is an automatic **pace-fit score**, not a subjective measure of timbre, expressiveness, or acting quality. Punctuation-location checks are retained as diagnostics but do not alter the score: word timestamps from speech recognition can be imperfect, so they should not silently change cast ranking. The gross-WPM calculation already includes the effect of pauses on total running time.

## Reusing voices for minor roles

Voice reuse is considered only after the unused exact-gender candidate pool is exhausted. Reuse is not restricted to a static “lower half” of the registry.

A candidate is reusable only when:

1. chapter metadata exists for the current role and every role already assigned to that actor; and
2. the current role shares **no chapter** with any of those existing roles.

Among safe candidates, the script first maximizes the minimum chapter distance between the new role and every role already assigned to that actor. If several actors have the same greatest separation, the existing audition score from the actor's first unique assignment breaks the tie; no additional WAV is generated for reuse. The reused cast row records that source role in `score_source_speaker`, and `auditioned_for_this_role` is false. Missing chapter metadata fails closed and prevents reuse. The default minimum chapter-index gap is one.

## Pause diagnostics

The script uses `pause_defaults.json` to identify expected internal breaks. For the speed-refined shortlist it runs local Faster-Whisper word timestamps to check whether measurable gaps occur at punctuation boundaries (for example, after a comma), and records unexpected long gaps.

This is a diagnostic rather than forced alignment: speech-recognition substitutions or timestamp errors can make individual boundaries unmatched. By default, the script loads Faster-Whisper `base.en` on CPU/int8. If the package/model is unavailable, it stops before Pocket generation and explains the issue. Use `--skip-pause-alignment` only when you intentionally want to omit punctuation-location checks.

## Outputs

- `speaker_delivery_profiles.csv`: per-character counts, sentence lengths, punctuation density, delivery-type breakdown, and role importance.
- `candidate_test_order.csv`: every candidate screened for each role, its baseline score, refinement status, and best measured score/speed.
- `auditions.csv`: per-excerpt/per-speed generation time, duration, gross and articulation WPM, score, and pause diagnostics.
- `cast_suggestions.csv`: the single suggested cast, including selected score, gross WPM, speed, and chapter-gap data for reuse.
- `results.json`: run settings, speaker profiles, representative excerpts, all auditions, and cast summary.
- `auditions/<speaker>/<voice_actor>/tempo_<factor>/<line>.wav`: generated WAVs.
- `.voice_assets/` and `.speed_refs/`: prepared references and speed-adjusted prompt copies.

There is no `candidate_rankings.csv`; candidate ranking is represented by the audition scores and the cast output.

## Commands

Set the project's common Python environment:

```bash
PY=tts_comparison/.venvs/common/bin/python
```

Run the unit tests:

```bash
"$PY" -m unittest experiments.test_auditions
```

Run a small render smoke test. This deliberately caps the role count and candidate count to keep it small; it is not a full audition:

```bash
"$PY" experiments/auditions.py \
  --book-csv Working_files/Book/book.csv \
  --alias "Inspector Borlú=Narrator" \
  --max-speakers 5 \
  --max-voices-per-character 3 \
  --major-refine-top 1 \
  --minor-refine-top 1 \
  --output-dir Working_files/auditions_smoke \
  --render
```

Run the full audition:

```bash
"$PY" experiments/auditions.py \
  --book-csv Working_files/Book/book.csv \
  --alias "Inspector Borlú=Narrator" \
  --target-wpm 155 \
  --important-role-percent 1.0 \
  --output-dir Working_files/auditions \
  --render
```

## Options

- `--target-wpm N`: target gross WPM, with pauses included (default 155).
- `--important-role-percent N`: full-screening threshold as a share of dialogue rows (default 1.0).
- `--major-refine-top N`: baseline-scoring major-role candidates to speed-refine (default 3).
- `--minor-refine-top N`: baseline-scoring minor-role candidates to speed-refine (default 1).
- `--major-speed-tries N`: total speeds including 1.00 for major roles (default 5).
- `--minor-speed-tries N`: total speeds including 1.00 for minor roles (default 2).
- `--max-speakers N`: smoke-test limit on roles; 0 means all (default).
- `--max-voices-per-character N`: smoke-test limit on still-unassigned candidates per role; 0 means all (default).
- `--max-punctuation-examples N`: additional distinctive-punctuation excerpts for important roles (default 2).
- `--minor-sample-lines 1|2`: sample excerpts per minor role (default 1).
- `--reuse-min-chapter-gap N`: minimum chapter-index separation for reuse (default 1).
- `--pause-asr-model NAME`: local Faster-Whisper model for punctuation-location checks (default `base.en`).
- `--skip-pause-alignment`: skip word-timestamp punctuation checks.
- `--tts-python PATH`: explicit Pocket worker interpreter.
- `--ffmpeg PATH`: FFmpeg binary.

The suggested cast is generated automatically from measured WAVs and the configured scoring rule. No listening or manual approval is required by the script.
