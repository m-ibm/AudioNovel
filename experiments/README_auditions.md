# Pocket voice auditions

`auditions.py` auditions Pocket voices against representative lines from a prepared book and builds three automatically scored whole-book casts (pace, acting, and blend). It remains standalone: it does not modify `book.csv`, production voice assignments, production audio, or the production manifest.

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

- **Important roles (at least 1%):** before auditioning, rank candidates by the saved `engines.pocket.naturalness.latest.nisqa_tts.naturalness_median` score (higher is better). Reserve valid existing assignments and overrides first. For each gender, consider at most **two voices per still-unassigned leading role**: the top (2n) scored, eligible, unreserved voices for (n) leading roles of that gender. Missing NISQA scores are excluded from this leading-role shortlist. Each remaining shortlisted candidate is screened at reference speed `1.00` using up to five excerpts: a short statement, long sentence, question, and up to two distinctive punctuation examples. The three best baseline audition scores receive the five-speed comparison.
- **Minor roles (below 1%):** use the full still-unassigned, gender-matched eligible candidate pool, including candidates outside the leading-role NISQA shortlist and candidates without a saved NISQA score. Each is screened at `1.00` with one representative excerpt by default (configurable to two). The selector prefers a line with internal punctuation when available, so the acting score has evidence to evaluate. Only the highest-scoring baseline candidate receives the two-speed comparison.

The major-role speed grid is `1.00, 0.95, 0.90, 0.85, 0.80`. The minor-role grid is `1.00, 0.95`. A baseline WAV is reused; it is not generated twice.

Leading roles use the NISQA-TTS shortlist described above; each gender-specific shortlist contains at most twice the number of unfilled leading roles of that gender. Minor roles use the full currently unassigned candidate pool. `--max-voices-per-character` is still available as a smoke-test limit; leave it at the default `0` for a full run.

## Automatic score and cast selection

The default acceptable pace band is **155-165 gross WPM**. Both boundaries are inclusive. Use --min-target-wpm and --max-target-wpm to change it; --target-wpm remains an alias for the minimum for compatibility. Set --max-target-wpm 0 to accept any speed at or above the minimum.

Gross WPM is:

```
gross_wpm = total words in audition excerpts * 60 / total WAV duration in seconds
```

The denominator is the **full WAV duration**. Natural and punctuation pauses are included; the script does not subtract silence to calculate the target pace. A voice scores 100 anywhere inside the acceptable band. Below the minimum or above the maximum, its score decreases linearly according to the relative distance from the nearest band edge.

The three casts use separate ranking scores:

- **Pace:** uses pace_score only.
- **Acting:** uses raw acting_score from punctuation-to-pause alignment only.
- **Blend:** combines pace and acting using the configured weights:

```
blend_score = (100 - acting_weight)% * pace_score + acting_weight% * acting_score
```

For each expected internal punctuation boundary, acting score combines 70% pause-detection strength and 30% pause-duration fit. Detection strength rises linearly with the measured gap up to max(80 ms, 50% of the expected pause). Duration fit is 100 at the configured expected pause and decreases linearly with absolute error, reaching zero when the error is at least the larger of 200 ms or the expected duration. Missing ASR-aligned boundaries reduce the score through an alignment-coverage multiplier. If the sample contains no internal punctuation, the acting score is neutral 50; if punctuation exists but none of its boundaries can be aligned, the acting score is zero. When alignment has not been run on a punctuation-bearing sample, the acting score is left unavailable rather than treated as neutral.

The blend defaults to **50% acting / 50% pace**. Change this with --acting-weight, a percentage from 0 to 100; for example, --acting-weight 70 makes acting 70% and pace 30%. The raw acting cast is not affected by this weight.

For each candidate, the best score among its baseline and tested speed variants is retained. Ties prefer the speed closest to the original reference (1.00), then a stable actor-ID order. Each cast independently assigns the highest-scoring available candidate to the current role, then removes that actor from that cast's unused pool. The three casts may assign the same voice to different roles.

An audition WAV is **never regenerated when the exact requested output path already exists**. It is reused before cache fingerprints, tempo-prompt preparation, or Pocket synthesis. A corrupt/unreadable existing file is reported as failed rather than overwritten. Only when the requested path is absent does the script consult the hidden cache manifest, then the legacy auditions.csv index. Scoring-only changes do not invalidate audio. Existing measurements and punctuation alignments are reused from auditions.csv when they refer to the same WAV path and excerpt. To intentionally regenerate a clip, delete that exact WAV first; there is no force-rerender option.

## Reusing voices for minor roles

Voice reuse is considered only after the unused exact-gender candidate pool is exhausted. Voices assigned to important roles (at least the configured 1% threshold) are **protected and never reused**. Reuse candidates must therefore have been assigned to minor roles. If no safe minor-role voice is available, the role stays unassigned and a warning is printed and stored in `results.json`; the script does not reuse a main character's voice just to fill the role.

A candidate is reusable only when:

1. chapter metadata exists for the current role and every role already assigned to that actor; and
2. the current role shares **no chapter** with any of those existing roles.

Among safe candidates, the script maximizes the minimum chapter distance between the new role and every role already assigned to that actor. If several actors have the same greatest separation, the existing audition score from the actor's first unique assignment breaks the tie; no additional WAV is generated for reuse. The reused cast row records that source role in `score_source_speaker`, and `auditioned_for_this_role` is false. Missing chapter metadata fails closed and prevents reuse. The default minimum chapter-index gap is one.

## Pause diagnostics

The script uses `pause_defaults.json` to identify expected internal breaks. For the acting cast, it runs local Faster-Whisper word timestamps on **every 1.00 baseline audition**, not just the speed-refined shortlist, so the configured acting component is available for every candidate. It also aligns the speed-refined variants for the acting cast. The pace cast does not need word-level alignment for ranking.

This is a diagnostic rather than forced alignment: speech-recognition substitutions or timestamp errors can make individual boundaries unmatched. By default, the script loads Faster-Whisper `base.en` on Apple MPS when the installed CTranslate2 runtime reports an MPS device, using its automatic compute type (FP16 on MPS). It falls back to CPU/int8 when MPS is unavailable or cannot initialize. On other systems, it uses CPU/int8. If the package/model is unavailable, it stops before Pocket generation and explains the issue. Alignment cannot be skipped because the acting cast depends on it.

## Outputs

- speaker_delivery_profiles.csv: per-character counts, sentence lengths, punctuation density, delivery-type breakdown, and role importance.
- candidate_test_order.csv: every candidate screened for each role and strategy, baseline/best scores, refinement status, and aggregate gross WPM at each tested reference speed.
- auditions.csv: merged per-excerpt/per-speed generation time, duration, gross and articulation WPM, score, cache status, and pause diagnostics across runs.
- cast_suggestions_pace.csv, cast_suggestions_acting.csv, and cast_suggestions_blend.csv: separate whole-book casts, including component scores, selected score, gross WPM, selected speed, and chapter-gap data for reuse.
- cast_suggestions.csv: compatibility report containing all available strategy casts.
- results.json: merged run settings, speaker profiles, representative excerpts, all audition evidence, all available casts, and per-strategy summaries.
- auditions/<speaker>/<voice_actor>/tempo_<factor>/<line>.wav: generated WAVs.
- .voice_assets/ and .speed_refs/: prepared references and speed-adjusted prompt copies.

The hidden .audition_clip_cache.json is updated after each successful synthesis, so interrupted runs can resume without recreating completed WAVs. There is no candidate_rankings.csv; candidate ranking is represented by the audition scores and the cast output.

## Commands

Set the project's common Python environment:

```bash
PY=tts_comparison/.venvs/common/bin/python
```

Run the unit tests:

```bash
"$PY" -m unittest experiments.test_auditions
```

Run or resume one strategy independently. The default is --priority all. Existing WAVs, measurements, alignments, and other cast files are reused/preserved when a different strategy is run later:

```bash
"$PY" experiments/auditions.py \
  --book-csv Working_files/Book/book.csv \
  --alias "Inspector Borlú=Narrator" \
  --priority pace \
  --output-dir Working_files/auditions \
  --render

"$PY" experiments/auditions.py \
  --book-csv Working_files/Book/book.csv \
  --alias "Inspector Borlú=Narrator" \
  --priority acting \
  --output-dir Working_files/auditions \
  --render

# Blend can now reuse the prior clips and punctuation alignments.
"$PY" experiments/auditions.py \
  --book-csv Working_files/Book/book.csv \
  --alias "Inspector Borlú=Narrator" \
  --priority blend \
  --acting-weight 50 \
  --output-dir Working_files/auditions \
  --render
```

To add the per-reference-speed WPM columns to an existing results folder, without rerendering any WAVs:

```bash
"$PY" experiments/auditions.py \
  --output-dir Working_files/auditions_smoke \
  --refresh-speed-wpm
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
  --min-target-wpm 155 \
  --max-target-wpm 165 \
  --acting-weight 50 \
  --important-role-percent 1.0 \
  --output-dir Working_files/auditions \
  --render
```

## Options

- `--min-target-wpm N` (alias: `--target-wpm N`): minimum acceptable gross WPM, with pauses included (default 155).
- `--max-target-wpm N`: maximum acceptable gross WPM (default 165); set to 0 for no upper limit.
- `--priority pace|acting|blend|all`: strategy to run (default all).
- `--acting-weight N`: acting percentage in the blend score; pace receives the remainder (default 50, so 50/50).
- Existing WAVs at exact requested paths are always reused; delete a specific WAV to request its regeneration.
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
- `--tts-python PATH`: explicit Pocket worker interpreter.
- `--ffmpeg PATH`: FFmpeg binary.

The three casts are generated automatically from measured WAVs and the configured scoring rules. No listening or manual approval is required by the script.
