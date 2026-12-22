# Pocket voice auditions

`auditions.py` auditions Pocket voices against representative lines from a prepared book and builds two automatically scored whole-book casts. It is an experiment only: it does not modify `book.csv`, production voice assignments, production audio, or the production manifest.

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
- **Minor roles (below 1%):** every still-unassigned, gender-matched candidate is still screened at `1.00`, but with one representative excerpt by default (configurable to two). The selector prefers a line with internal punctuation when available, so the acting score has evidence to evaluate. Only the highest-scoring baseline candidate receives the two-speed comparison.

The major-role speed grid is `1.00, 0.95, 0.90, 0.85, 0.80`. The minor-role grid is `1.00, 0.95`. A baseline WAV is reused; it is not generated twice.

The script tests **all currently unassigned voices** for the current role by default. `--max-voices-per-character` is a smoke-test limit only; leave it at the default `0` for a full run.

## Automatic score and cast selection

The default acceptable pace band is **155-165 gross WPM**. Both boundaries are inclusive. Use `--min-target-wpm` and `--max-target-wpm` to change it; `--target-wpm` remains an alias for the minimum for compatibility. Set `--max-target-wpm 0` to accept any speed at or above the minimum.

Gross WPM is:

```
gross_wpm = total words in audition excerpts * 60 / total WAV duration in seconds
```

The denominator is the **full WAV duration**. Natural and punctuation pauses are included; the script does not subtract silence to calculate the target pace. A voice scores 100 anywhere inside the acceptable band. Below the minimum or above the maximum, its score decreases linearly according to the relative distance from the nearest band edge. For example, 150 WPM is penalized relative to the 155 minimum; 170 WPM is penalized relative to the 165 maximum. The upper limit can be raised or disabled when faster delivery is acceptable.

The first cast uses the pace score. The second cast uses an acting score derived from punctuation-to-pause alignment. For each expected internal punctuation boundary, the boundary score is 70% pause-detection strength plus 30% pause-duration fit. Detection strength rises linearly with the measured gap up to max(80 ms, 50% of the expected pause). Duration fit is 100 at the configured expected pause and decreases linearly with absolute error, reaching zero when the error is at least the larger of 200 ms or the expected duration. Missing ASR-aligned boundaries reduce the score through an alignment-coverage multiplier. If the sample contains no internal punctuation, the acting score is neutral 50; if punctuation exists but none of its boundaries can be aligned, the acting score is zero. When alignment has not been run on a punctuation-bearing sample (as in a pace-only screening record), the acting score is left unavailable rather than treated as neutral.

```
acting_cast_score = (100 - acting_weight)% * pace_score + acting_weight% * acting_score
```

The acting cast defaults to **50% acting / 50% pace**. Change this with `--acting-weight`, a percentage from 0 to 100; for example, `--acting-weight 70` makes the acting score 70% and pace 30%. The pace cast remains pace-only, so the two alternative casts continue to provide a useful comparison.

For each candidate, the best score among its baseline and tested speed variants is retained. Ties prefer the speed closest to the original reference (`1.00`), then a stable actor-ID order. Each cast independently assigns the highest-scoring available candidate to the current role, then removes that actor from that cast's unused pool. The two casts may assign the same voice to different roles.

An audition WAV is reused first by its exact requested output path: if `auditions/<speaker>/<voice>/tempo_<speed>/Lxxx.wav` already exists, the script uses it without consulting cache fingerprints, preparing a tempo prompt, or starting Pocket synthesis. A corrupt/unreadable existing file is reported as a failed audition rather than silently overwritten. Only when the requested path is absent does the script consult the hidden `.audition_clip_cache.json` manifest and its fingerprint, then the legacy `auditions.csv` index, before synthesizing. The manifest remains useful for reuse when a clip exists at a different recorded path. WAV cache hits use file size/mtime for the fast path and verify the stored SHA-256 if those file metadata change. Changes to WPM limits or acting weights do not invalidate audio because they only change scoring. For an existing output directory, the script also reuses per-clip duration/WPM measurements and punctuation-alignment results from `auditions.csv` when they refer to the same WAV path and excerpt. A rerun with only a scoring change can therefore recalculate composite scores without re-running Faster-Whisper for already aligned clips. Faster-Whisper is loaded only when an alignment is missing; the Pocket worker is loaded only when an actually missing WAV needs synthesis. The reference WAV normalizations and composite voice prompts are also cached in the same manifest, so unchanged voice references are not decoded with FFmpeg again. Package-version preflight reads distribution metadata without importing the ML stack. A changed shortlist can introduce genuinely new output paths that need to be rendered and aligned. Use `--force-rerender` with `--render` to deliberately regenerate clips.

Both `candidate_test_order.csv` and `cast_suggestions.csv` include aggregate gross WPM columns `gross_wpm_1_00`, `gross_wpm_0_95`, etc. Each is computed from the existing per-excerpt text and duration measurements at that reference speed (total words divided by total seconds), not by averaging per-line WPM and not by generating additional WAVs. The `auditions.csv` file also retains per-excerpt WPM and reference-speed values. For an existing output directory, run `--refresh-speed-wpm` to fill these columns from the saved `auditions.csv` without rendering WAVs again. For a reused voice, the per-speed fields remain blank when that voice was not auditioned for the reused role.

These are automatic pace-and-pause-fit measures, not subjective measures of timbre or expressiveness. Punctuation alignment uses local Faster-Whisper word timestamps and can be imperfect; unmatched boundaries are penalized through coverage. Gross WPM includes all pauses in the total clip duration.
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

- `speaker_delivery_profiles.csv`: per-character counts, sentence lengths, punctuation density, delivery-type breakdown, and role importance.
- `candidate_test_order.csv`: every candidate screened for each role, its baseline and best scores, refinement status, and aggregate gross WPM at each tested reference speed.
- `auditions.csv`: per-excerpt/per-speed generation time, duration, gross and articulation WPM, score, and pause diagnostics.
- `cast_suggestions.csv`: two alternative casts (`pace` and `acting`), including component scores, selected score, gross WPM at every tested reference speed, selected speed, and chapter-gap data for reuse.
- `results.json`: run settings, speaker profiles, representative excerpts, all auditions, and cast summary.
- `auditions/<speaker>/<voice_actor>/tempo_<factor>/<line>.wav`: generated WAVs.
- `.voice_assets/` and `.speed_refs/`: prepared references and speed-adjusted prompt copies.

The hidden `.audition_clip_cache.json` is updated after each successful synthesis, so interrupted runs can resume without recreating completed WAVs. There is no `candidate_rankings.csv`; candidate ranking is represented by the audition scores and the cast output.

## Commands

Set the project's common Python environment:

```bash
PY=tts_comparison/.venvs/common/bin/python
```

Run the unit tests:

```bash
"$PY" -m unittest experiments.test_auditions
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
- `--acting-weight N`: acting percentage in the acting-cast composite; pace receives the remainder (default 50, so 50/50).
- `--force-rerender`: with `--render`, ignore cached clips and regenerate requested WAVs.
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

The two casts are generated automatically from measured WAVs and the configured scoring rules. No listening or manual approval is required by the script.
