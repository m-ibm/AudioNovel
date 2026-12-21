# Role-first Pocket book audition

This experiment auditions Pocket voice references against representative lines from a prepared book, then creates two alternative whole-book cast suggestions. It is isolated from production assignment: it never modifies `book.csv`, current voice assignments, the production render directory, or the production manifest.

The old single-score voice ranking has deliberately been removed. Gross WPM and detected pauses are retained as audition measurements, but they do not decide which actor is assigned to a role. Voice acting quality and character suitability still require listening.

## Input and identity handling

Run from the AudioNovel repository root. The input CSV must contain:

- `Speaker`
- `Text`

The optional `assigned_gender` column is used exactly as it is in `assign_voices.py`. Only an exact reviewed gender match is eligible: male roles receive male references, female roles receive female references, and unknown roles receive only unknown-gender references.

The CSV's existing `voice_actor` column is deliberately ignored. The experiment does not use or preserve existing assignments.

Aliases use the same syntax and resolver as `assign_voices.py`:

```bash
--alias "Inspector Borlú=Narrator"
```

This combines the two labels before calculating role importance, selecting lines, auditioning, and casting. The default City and the City audition should include that alias.

## Role and actor priority

Roles are processed in descending order of **number of book.csv rows containing dialogue/text for the character**, with word count as the tie-breaker. After aliasing, the City and the City roles begin:

| Order | Canonical character | Lines |
|---:|---|---:|
| 1 | Narrator (including Inspector Borlú) | 3,731 |
| 2 | Senior Detective Qussim Dhatt | 378 |
| 3 | Lizbyet Corwi | 247 |
| 4 | Ashil | 234 |
| 5 | David Bowden | 115 |

Every still-unused, gender-matched voice in the selected cast's candidate pool receives a baseline audition at **1.00 with its original reference**. This is the first-stage elimination/listening set. By default there is no per-character voice cap: all currently unused eligible references are tested. The `--max-voices-per-character` option is a smoke-test limit only.

The audition roster includes:

- Pocket profiles that are currently assignment-ready, generation-tested and listening-approved.
- Local legacy `train_*` references, matching the special `train_original` tier that `assign_voices.py` allows. These references remain marked `assignment_permitted=false` and `hold_pending_provenance_review`; they are for local/internal audition only, not a claim that their source licence has been cleared.

Unknown-gender references are not silently added to known-gender pools.

## Two suggested casts

The default run produces two independent role-by-role casts:

1. **user_rating**: follows the `assign_voices.py` Pocket tier order: VCTK rating 9, original `train_*`, VCTK rating 8, VCTK rating 7, then other approved references. Actor IDs provide stable order within a tier.
2. **machine_quality**: follows the existing `machine_quality_rank` in `pocket_machine_quality.csv`, best rank first, with unranked actors last.

Within each cast, once an actor is assigned to a role, that actor is removed from the audition pool for all later roles in that cast. Thus the first, most important roles get first choice of the static actor pool.

A second cast is a separate alternative: an actor used by one cast may appear in a different role in the other cast. Cached WAVs are reused when the same actor/role/tempo combination occurs in both casts.

### Reusing actors for minor roles

When no unused voice remains for a role, reuse is considered only from the **lower half** of that cast's gender-matched static candidate pool, matching the protection rule in `assign_voices.py`. A reused voice is allowed only when its closest existing role is more than `--reuse-separation-rows` book.csv rows away (default 5). The reuse allocator prefers the least-used safe actor, then static candidate order.

If every eligible lower-half voice is too close to another role, the cast suggestion leaves the minor role unassigned instead of risking two nearby characters sounding alike. Reused voices are not re-auditioned; their reference was already auditioned for the role that first received them.

## Speed comparison

After the 1.00 first-stage auditions for a role, the `--refine-top` highest static-priority *unused* actors for that role get the complete fixed speed grid:

`1.00, 0.95, 0.90, 0.85, 0.80`

The original 1.00 WAV is reused; four additional reference-tempo versions are generated for each refined actor. The default `--refine-top 10` and `--max-speed-tries 5` compare the same five speed settings for every refined actor. This is intentionally a fair comparison, not a speed predicted from the old benchmark.

All measurements are recorded per line and per speed: generation time, WAV duration, gross WPM, articulation WPM, approximate internal silence and (when available) word-timestamp pause alignment. These are evidence for listening and diagnosis, **not** a scalar ranking of voice suitability. No fixed target such as 145, 154 or 160 WPM is used to choose a cast.

## Punctuation-to-pause checks

The experiment uses the configured durations in `pause_defaults.json` to identify expected internal breaks in the source text. For every excerpt belonging to the `--refine-top` shortlist, the 1.00 baseline and each speed-refined version are checked with local `faster-whisper` word timestamps. The other 1.00 screening WAVs are retained for listening without this more expensive word-level analysis. The report checks whether a measurable gap follows the word before punctuation (for example, at a comma), compares actual and expected gap durations, and identifies long gaps that do not correspond to source punctuation.

This is a word-timing diagnostic, not perfect forced alignment: ASR word substitutions or timestamp errors can make individual boundaries unmatched. The full alignment detail is kept in `auditions.csv` as JSON and in `results.json`. Whole-clip silence detection is also retained as a separate approximate measurement.

By default, the experiment loads `faster-whisper` model `base.en` on CPU/int8. If the package or model is unavailable, the run stops before Pocket generation and reports how to resolve it; it does not silently claim the punctuation check was completed. Use `--skip-pause-alignment` only when you explicitly want a run with whole-clip silence metrics but no punctuation-location check.

## Outputs

An analysis-only run writes:

- `speaker_delivery_profiles.csv`: per-character line/word counts, sentence lengths, punctuation density and delivery-category summaries. It contains no inferred WPM target.
- `candidate_test_order.csv`: voice order for each cast/role, the static priority information, and planned baseline/speed tests.
- `cast_suggestions.csv`: the two role-by-role cast suggestions, including unique assignments, safe lower-half reuse, or roles for which no safe reuse was found.
- `auditions.csv`: header-only until `--render` is used.
- `results.json`: aliases, role order, gender pools, selected source lines, cast summaries, and run settings.

A rendering run additionally creates:

- `auditions/<speaker>/<voice_actor>/tempo_<factor>/<line>.wav`
- `.voice_assets/` normalized reference assets
- `.speed_refs/` reference-prompt tempo variants

There is no `candidate_rankings.csv`: the old 70% gross-WPM / 30% whole-clip-pause scalar ranked voices according to an assumed slow reading rate, which did not match the listening preferences. The experiment now gives the user consistent speed variants and punctuation-location evidence, then suggests casts according to the existing static actor-priority rules.

## Commands

Set the project's common Python environment:

```bash
PY=tts_comparison/.venvs/common/bin/python
```

Run the test suite:

```bash
"$PY" -m unittest experiments.test_character_voice_fit
```

Run a small render smoke test with the City and the City alias. This tests only the five most important roles, up to three currently-unused voices per role, and fully speed-refines the first two static candidates:

```bash
"$PY" experiments/character_voice_fit.py \
  --book-csv Working_files/Book/book.csv \
  --alias "Inspector Borlú=Narrator" \
  --max-speakers 5 \
  --max-voices-per-character 3 \
  --refine-top 2 \
  --max-speed-tries 5 \
  --output-dir Working_files/character_voice_fit_smoke \
  --render
```

Run the full book audition (all canonical characters, all still-unused exact-gender voices at 1.00, top 10 refined across all five speeds, both cast strategies):

```bash
"$PY" experiments/character_voice_fit.py \
  --book-csv Working_files/Book/book.csv \
  --alias "Inspector Borlú=Narrator" \
  --refine-top 10 \
  --max-speed-tries 5 \
  --output-dir Working_files/city_cast_audition \
  --render
```

## Options

- `--alias ALIAS=CANONICAL`: merge speaker labels; may be repeated.
- `--cast-priority user_rating` or `--cast-priority machine_quality`: produce only the specified cast. Repeat the flag to request both; both are the default.
- `--max-speakers N`: limit the number of roles to audition, choosing the highest line counts first; 0 means all (default).
- `--max-voices-per-character N`: smoke-test cap on currently-unused voices auditioned for each role; 0 means all (default).
- `--refine-top N`: number of top static-priority candidates receiving speed variants for each role (default 10).
- `--max-speed-tries N`: number of speed settings including 1.00, from 1 to 5 (default 5).
- `--reuse-separation-rows N`: minimum separation in source book.csv rows required for lower-half voice reuse (default 5).
- `--max-punctuation-examples N`: maximum additional distinctive-punctuation excerpts beyond the short statement, long sentence and question (default 2).
- `--pause-asr-model NAME`: local Faster-Whisper model used for word-timestamp pause checks (default `base.en`).
- `--skip-pause-alignment`: skip ASR word timestamps but retain whole-clip silence estimates.
- `--tts-python PATH`: explicit Pocket worker interpreter.
- `--ffmpeg PATH`: explicit FFmpeg binary.

The experiment never reads the existing `voice_actor` column and never writes the suggested cast back to the book. Review the WAVs and cast suggestions before using any voice assignment in production.
