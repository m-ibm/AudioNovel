# Curated audiobook voice library

This directory is the canonical catalogue for original and external voice profiles. Original reference sets remain under `tortoise/voices/`; selected external reference files can be bundled under `voice_library/references/`. When an external file is not bundled, the runtime downloads its pinned source and verifies its SHA-256 before use.

## Current baseline

The current `main` branch contains 26 legacy reference folders under `tortoise/voices/`. Their names contain legacy `.F`/`.M` suffixes, but those suffixes are not treated as verified voice-presentation metadata. For all 26 profiles:

- original source, attribution and reuse terms are currently unverified;
- perceived gender presentation, perceived age, accent and vocal character have not been reviewed;
- audio quality and audiobook suitability have not been reviewed per profile;
- per-profile Pocket, OpenVoice and XTTS results are not established.

The two known Pocket problems are retained as review flags, not hidden: `daniel.M` is reported too quiet and `william.M` produces screeching/noise. Neither is marked as a generation failure without a fresh controlled test. Both remain tracked in [issue #26](https://github.com/m-ibm/AudioNovel/issues/26).

`profiles.csv` is the human-reviewed profile register. `sources.csv` records source-level terms and the current import disposition. Empty fields mean unknown/not reviewed; they do not mean "none".

## Candidate source survey

The [Kyutai `tts-voices` repository](https://huggingface.co/kyutai/tts-voices) is a strong starting point. Its model card describes the collection as voices for Pocket TTS and Kyutai TTS 1.6B. That does **not** establish compatibility with this project's Pocket wrapper, OpenVoice V2/MeloTTS, or XTTS v2; each still needs a controlled render and listening review.

The three main pools provide a raw total of 445 speaker entries before deduplication (228 Unmute donor voices + 110 VCTK speakers + 107 EARS speakers). This is a pool-size calculation, **not** a claim that there are 445 unique people, 445 clean clips, or 445 suitable voices.

| Pool | Reported coverage | Terms | Why it is useful | Main caveat |
|---|---:|---|---|---|
| Unmute voice donations | 228 verified voices from 374 submissions | CC0 | Largest clearly licensed pool; original and enhanced versions are supplied | Speaker IDs are opaque; audition and annotate each voice. Treat enhanced audio as an alternative, not another person |
| VCTK | 110 speakers | CC BY 4.0 | Speaker metadata includes age, gender, accent and region; includes varied English accents | Kyutai's copy uses mic1 and sentence 23; inspect the actual clip and keep attribution |
| EARS | 107 speakers | CC BY-NC 4.0 | Clean 48 kHz anechoic recordings, wide age range and rich speaking-style material; source speaker statistics are available | Non-commercial only; Kyutai provides only the middle 10 seconds of one freeform recording per speaker |
| Expresso | Count not stated in the model card | CC BY-NC 4.0 | Conversational samples and varied speaking styles | A sample is selected per kind/channel; clips can be from the same speaker and must be deduplicated |
| CML-TTS (French) | Count not stated | CC BY 4.0 | Adds French-language candidates | Verify each engine's language support and audition quality |
| Voice-Zero subset | A few voices | CC0 as stated by Kyutai | Potential additional narrator candidates | Only Kyutai's included subset is in scope; verify distinct source speakers |
| Alba MacKenna | One voice artist, multiple delivery styles | CC BY 4.0 | Useful acting/style comparisons | Do not count style variants as distinct speakers |
| Unmute production website | Mixed, file-specific | Mixed | May contain additional recordings | Do not import the folder wholesale: the model card identifies CC0, Expresso, VCTK and at least one recording with uncertain rights |

The source-specific licenses and notes are normalized in `sources.csv`. In particular, **CC BY-NC 4.0 sources are in scope** for this personal, non-commercial project, but must never be presented as commercially reusable. The mixed Unmute production folder is held until each file's provenance is resolved. Existing AudioNovel references also remain held until their original source and permissions are found; the repository's MIT code license does not automatically license audio files.

Useful source references:

- [Kyutai TTS voices model card and file tree](https://huggingface.co/kyutai/tts-voices)
- [Unmute Voice Donation Project](https://unmute.sh/voice-donation)
- [VCTK corpus source](https://datashare.ed.ac.uk/handle/10283/3443)
- [EARS dataset and speaker statistics](https://sp-uhh.github.io/ears_dataset/)
- [Expresso dataset](https://speechbot.github.io/expresso/)
- [CML-TTS](https://openslr.org/146/)
- [Voice-Zero](https://github.com/OwenTyme/voice-zero)

## Measured baseline scan

The tracked reference audio has now been scanned by CI: 81 files across the 26 existing profiles, with no decode/probe errors. The measured durations, sample formats, short-clip flags and findings for the two known Pocket failures are recorded in [`legacy-reference-scan.md`](legacy-reference-scan.md). Download the row-level CSV from the linked [workflow run](https://github.com/m-ibm/AudioNovel/actions/runs/47361602210).

These measurements do not establish voice quality or engine compatibility. In particular, the two known Pocket failures are not explained by an obvious uniquely low or near-full-scale input level; issue #26 still requires controlled renderer-level reproduction.

## Metadata policy

Keep **source metadata** separate from **listening impressions**:

- Source age/gender/accent fields may be populated only from the source's own speaker metadata, and only when the field is actually supplied.
- `perceived_gender_presentation`, `perceived_age_range`, accent and vocal-character fields are listening-review fields. Do not infer them from a filename, picture, presumed identity or demographic proxy.
- The profile ID is a stable project key, not a speaker's real identity. Do not attempt to identify dataset contributors.
- Keep source path, source speaker ID, exact license, required attribution, access/consent conditions and a SHA-256 for each selected recording.
- Mark engine results as `not_tested`, `pass`, `conditional` or `fail`, with a reproducible note. The legacy profiles currently use `not_tested`, except the two reported Pocket failures.
- Kokoro is a preset-voice engine in this integration; it does not consume these cloned reference profiles. Record it separately as `not_reference_based`, rather than implying each recording was tested with Kokoro.

For the subjective selection, record perceived voice presentation and apparent age range from listening, accent/language, vocal character, intelligibility, naturalness, identity consistency across the sample, recording artifacts and suitability for sustained neutral narration. These are reviewer judgments, not objective facts about the speaker.


## Original voices and per-engine eligibility

The 26 original profiles already present in `tortoise/voices/` are first-class entries in `voice_registry.json` and `profiles.csv`. Their source permissions remain on provenance hold and their Pocket, OpenVoice and XTTS generation/listening states remain untested. They are not treated as automatically assignable merely because the files exist. The two reported Pocket problems (`daniel.M` too quiet and `william.M` producing noise) remain explicit review flags under [issue #26](https://github.com/m-ibm/AudioNovel/issues/26).

The first five EARS profiles (`ears-p001`–`ears-p005`) have passed generation and listening review on Pocket, OpenVoice and XTTS. They are engine-assignable and considered usable, but are not ranked.

## Bundled references and download fallback

External profile references use the registry's `reference.local_path` as their canonical location. Bundle selected files under `voice_library/references/`. The runtime follows this order:

1. Use an existing original reference directory under `tortoise/voices/<profile_id>/`.
2. For a curated external profile, use the bundled file only when its SHA-256 matches the registry.
3. If the file is missing or its hash does not match, download the pinned source URL to a temporary file, verify its SHA-256, and atomically replace the local copy. Source audio is never normalized or rewritten.

To fetch and verify the five selected EARS references before adding them to Git:

```bash
PY=tts_comparison/.venvs/xtts/bin/python
$PY scripts/voice_library/fetch_references.py --profile-id ears-p001 --profile-id ears-p002 --profile-id ears-p003 --profile-id ears-p004 --profile-id ears-p005
git add voice_library/references/
```

EARS is CC BY-NC 4.0: retain the Richter et al. (2024) attribution and licence notice. These references are for personal, non-commercial use only. Do not add generated samples or other `Working_files/` content to Git.

## Non-destructive audio audit

The inventory utility reports file hashes, codec, duration, sample rate, channels, average/peak volume and detected silence. It **does not alter the references** and does not try to denoise, EQ, normalize or otherwise improve them. A peak near 0 dBFS or a high silence fraction is a review flag, not an automatic rejection. Instrumental checks cannot establish naturalness or speaker identity; every selected voice still needs listening.

Run against the currently bundled profiles:

```bash
python scripts/voice_library/inventory.py \
  --voices-dir tortoise/voices \
  --output Working_files/voice_library/legacy-reference-inventory.csv
```

Run against a folder of downloaded source candidates:

```bash
python scripts/voice_library/inventory.py \
  --voices-dir Working_files/voice_library/candidates \
  --output Working_files/voice_library/candidate-reference-inventory.csv
```

Requires `ffprobe` and `ffmpeg` on `PATH`. The generated output is intentionally placed under `Working_files/` and is not committed. Add reviewed profiles to `profiles.csv` only after source terms and speaker distinctness have been checked.

## Consistent audition

Use the exact passage in [`audition_script.txt`](audition_script.txt), version `voice-library-audition-v1`, for Pocket, OpenVoice and XTTS. Keep text, language, playback level and post-processing consistent; record each renderer/model version and output hash. Do not choose a different sample passage for a weak-sounding engine. The passage is original project text and can be used for repeated comparative tests.

For Pocket and OpenVoice, the current adapter performs required decoding/resampling for model input; the original source must remain untouched and separately hashed. Do not mistake that format conversion for a quality repair. Any optional enhanced recording is a separate source candidate and must be evaluated against its original.

## Curation sequence

1. Resolve provenance and licensing, then download only candidate source clips needed for review. Keep original files unchanged.
2. Generate the technical inventory; reject only objective blockers (corrupt/unreadable audio, inadequate speech duration, or rights/consent restrictions). Keep borderline files for listening rather than applying aggressive processing.
3. Deduplicate by source speaker across multiple samples and across dataset collections. A style variant or enhanced copy is not a new speaker.
4. Select a balanced shortlist by listening: approximately 100 distinct profiles, a roughly balanced perceived-gender presentation, varied apparent age ranges, and broad English accents including non-native English where suitable. Preserve language as a separate dimension.
5. Run the same audition passage through Pocket, OpenVoice and XTTS with the same reference selection. Record pass/conditional/fail per engine; never infer compatibility from another engine's result or from the source dataset's intended model.
6. Curate the final set for sustained audiobook narration, not just a pleasing ten-second clip. Review longer continuous generated passages for intelligibility, fatigue, identity consistency and artifacts.

The first implementation slice establishes the source register, the existing-profile baseline, a non-destructive technical inventory, and a reproducible audition text. It does not claim that 100 voices have already been selected or that any external profile has passed engine testing.


## Incremental English-candidate audit

The pinned Kyutai source revision is `323332d33f997de8394f24a193e1a76df720e01a`. The scanner enumerates one source recording per speaker from each pool:

- Unmute donations: the original `voice-donations/<id>.wav` for each donor (228 expected). The matching `_enhanced.wav`, where present, is an alternate version of that same person, not a second candidate.
- VCTK: `vctk/pXXX_023.wav` (110 expected), the selected mic1 sentence 23 recording. The enhanced copy is an alternate for the same speaker.
- EARS: `ears/pXXX/freeform_speech_01.wav` (107 expected), the selected middle ten seconds. The enhanced copy is an alternate for the same speaker.

The scanner uses the source file list, not the count written in the README, to enumerate actual candidates. If the tree differs from the expected counts, it prints the discovered count rather than fabricating missing profiles. It does not include Expresso because the 445 pool refers specifically to Unmute + VCTK + EARS; we can add further source pools as a separate expansion.

### Automatic pass criteria

Each original recording is checked first; an available enhanced alternative is tested only as a fallback if the original does not pass. The selection is not an extra voice. The scanner then performs multilingual Whisper language identification and transcription.

A profile is added immediately to `voice_registry.json` only when all pass criteria are met:

- Detected language is English (`en`) with language probability at least 0.70.
- At least four words are transcribed and the mean Whisper no-speech probability is below 0.60.
- Duration is 5–30 seconds.
- Sample rate is at least 16 kHz and the file has one or two channels.
- Mean level is between -45 and -8 dBFS.
- Detected silence is at most 35%.
- FFprobe and FFmpeg can decode and measure the file.

Hard failures (such as a confidently non-English recording, duration below 3 seconds or above 60 seconds, an unsupported sample format, extreme level or more than 60% silence) are excluded. Borderline clips, uncertain language and near-full-scale peaks go to **review**, not the automatic-pass registry. These checks screen for language and basic file usability; they do not establish naturalness, accent quality, lack of background noise, speaker identity consistency or audiobook suitability. The thresholds are deliberately conservative and may be tuned based on the audit report.

Run the full scan locally (requires `ffmpeg`, `ffprobe`, `faster-whisper` and `huggingface_hub`):

```bash
python -m pip install "faster-whisper>=1.1,<2" "huggingface_hub>=0.27,<2"
python scripts/voice_library/audit_kyutai.py --pool all
```

The GitHub Actions workflow **Voice library audit** runs the complete scan after the pull-request unit tests pass. It also supports a manually triggered run for one pool or a limited sample. Results are uploaded as a workflow artifact; the JSON registry is written and flushed atomically after each passing profile, so a partial run preserves earlier passes.

The registry is append/update by stable profile ID and source SHA. Re-running the same source hash preserves per-engine generation results and your existing listening decisions. If the chosen source audio hash changes, prior engine results and approvals are reset.

## Machine-readable engine assignment registry

`voice_registry.json` is the source of truth for the assignment phase. `voice_registry.schema.json` describes its structure. There are three independent engine indexes:

- `engines.pocket.auto_candidate_profile_ids`
- `engines.openvoice.auto_candidate_profile_ids`
- `engines.xtts.auto_candidate_profile_ids`

An automatic pass puts the profile into the candidate index for each reference-cloning engine. It does **not** claim that engine compatibility has been tested. Each profile starts with `reference_compatibility: "not_tested"`, `generation_test: "not_run"` and `user_review: "pending"`.

After the audition runner generates every sentence successfully for one engine, its `generation_test` becomes `"passed"` and reference compatibility becomes `"confirmed"`. It is still not assignable until the human listening decision for that same engine is `"approved"`. The assignment phase must read `engines.<engine>.assignment_ready_profile_ids` (or call the helper below), not the automatic candidate index.

To list the approved references for a target engine:

```bash
python scripts/voice_library/list_assignable.py --engine pocket
python scripts/voice_library/list_assignable.py --engine openvoice --format ids
python scripts/voice_library/list_assignable.py --engine xtts
```

## Generate comparable audition samples

The test runner creates four separate English sentences for each selected profile and runs them through the **production incremental renderer**. It therefore exercises the same reference preparation and the same engine adapters as audiobook generation. It does not use Kokoro: Kokoro is preset-voice synthesis, not voice cloning from these references.

Run from the repository root, using the established XTTS/orchestrator environment:

```bash
PY=tts_comparison/.venvs/xtts/bin/python

# First five profiles present in all three engine candidate lists:
$PY scripts/voice_library/audition.py --engine all --limit 5

# Generate a set for one engine only:
$PY scripts/voice_library/audition.py --engine pocket --limit 5

# Test specific automatic-pass candidates:
$PY scripts/voice_library/audition.py --engine all \
  --profile-id unmute-0a67 --profile-id vctk-p225

# Run every automatic-pass candidate (potentially a large render):
$PY scripts/voice_library/audition.py --engine all --all
```

Each profile produces four individual WAVs per engine:

- `Working_files/voice_library/auditions/pocket/`
- `Working_files/voice_library/auditions/openvoice/`
- `Working_files/voice_library/auditions/xtts/`

The corresponding `audition-index-*.csv` records the sentence, profile, engine, output path and generation status. The four passages are stored in `audition_sentences.json`. The script saves an engine-specific generation result in `voice_registry.json`; a failed render for one engine does not invalidate another engine's result.

### Audition groups of profiles with glob patterns

Quote glob patterns so your shell passes them to the script unchanged. A wildcard selects registered profiles matching the pattern, and `--limit` caps the total number selected by that command:

```bash
# First 10 Unmute profiles
$PY scripts/voice_library/audition.py --engine all --profile-id 'unmute*' --limit 10

# First 10 VCTK profiles
$PY scripts/voice_library/audition.py --engine all --profile-id 'vctk-*' --limit 10

# First 10 EARS profiles
$PY scripts/voice_library/audition.py --engine all --profile-id 'ears-*' --limit 10

# Multiple sources in one run (limit is total across the patterns)
$PY scripts/voice_library/audition.py --engine all \
  --profile-id 'unmute*' --profile-id 'vctk-*' --profile-id 'ears-*' --limit 10
```

Patterns are expanded in argument order, with IDs sorted within each pattern. Exact profile IDs remain supported; an explicit list of exact IDs is not truncated by `--limit`. Profiles rejected for an engine are excluded from wildcard sampling.

### Record listening approval

After listening to a profile's samples, record your decision separately for each engine:

```bash
$PY scripts/voice_library/set_review.py \
  --profile-id unmute-0a67 --engine pocket --decision approved

$PY scripts/voice_library/set_review.py \
  --profile-id unmute-0a67 --engine openvoice --decision rejected
```

Approval is refused until that engine has generated all audition sentences successfully. A rejected voice remains in the catalog but is excluded from assignment. The engine-specific assignment index updates as soon as you record the review.

Reference audio is resolved from `voice_library/references/` and verified against its recorded SHA-256 before audition; missing or mismatched external references are downloaded from their pinned source URL. Temporary symlinks and the generated test book CSV are removed when the runner exits; generated WAVs and the audit index are retained.


## Default assignment policy

The library ranks original profiles ahead of external profiles **only after** the original profile's source/reuse permission has been cleared and it has passed generation plus listening review on the selected TTS engine. If no original profile is eligible for that engine, the selector should fall back to the engine's approved external profiles. Untested profiles, automatic-audit-only candidates and known-failing profiles must never be silently assigned. The current GUI/headless assignment integration is tracked in [issue #33](https://github.com/m-ibm/AudioNovel/issues/33); the registry API already exposes this original-first ordering via `assignable_profiles()`.

## Temporary exclusion of original profiles

On 2026-12-05, the user requested that every original profile whose ID does not start with `train` be temporarily rejected. The 17 affected profiles are marked `user_review=rejected` for Pocket, OpenVoice and XTTS; their generation results remain `not_run` and are not described as failed. The nine `train*` profiles remain unchanged and available for explicit audition. All 17 excluded profiles can be reconsidered later by changing their per-engine review state.

When `voxnovel_incremental.py --tts-engine pocket` starts, it checks the current `book.csv` against the Pocket registry. External profiles must have a successful Pocket generation test and listening approval; a pending/untested external candidate is refused. A legacy `train*` voice can remain as an explicit manual choice while pending, but a rejected legacy voice is refused. After the user replaces rejected `voice_actor` values (for example, `william.M` with `ears-p004`), the renderer removes prior Pocket/OpenVoice/XTTS WAVs listed in the active build manifest for rejected original voices, marks those entries invalidated, and renders the edited rows. It leaves Kokoro outputs and files belonging to other actors untouched. The five approved EARS source WAVs are bundled in this repository under `voice_library/references/`.

## Completed English-source audit (2026-12-04)

The completed audit used the pinned Kyutai revision `323332d33f997de8394f24a193e1a76df720e01a` and multilingual `faster-whisper/tiny` language identification. The [completed GitHub Actions run](https://github.com/m-ibm/AudioNovel/actions/runs/47369643151) produced the row-level results now retained under `voice_library/audit-results/`.

| Source pool | Files found at pinned revision | Automatic pass | Review only | Failed |
|---|---:|---:|---:|---:|
| Unmute donations | 228 | 143 | 63 | 22 |
| VCTK | 105 | 105 | 0 | 0 |
| EARS | 107 | 106 | 1 | 0 |
| **Total** | **440** | **354** | **64** | **22** |

The source survey reports 445 entries (228 + 110 + 107), but the pinned Kyutai tree contained only 105 files matching the selected VCTK `pXXX_023.wav` naming pattern. The five-entry difference is unresolved; no missing VCTK profiles were invented or added. The audit's 440 is the number of actual source records screened by this run, not a revised upstream dataset claim.

All **354 automatic passes** are now in `profiles.csv` and `voice_registry.json`, with source speaker ID, collection, licence, attribution, selected original/enhanced variant, SHA-256, language confidence, transcript word count and audio measurements. The catalogue has 380 records in total: the original 26 legacy profiles plus 354 newly screened source profiles. Fifty-three of the passing profiles use an enhanced source variant; those remain the same source speakers, not extra profiles.

The 64 review-only entries and 22 failures are retained in the per-pool audit CSVs under `audit-results/`; they are not included in the automatic candidate indexes. Review reasons include uncertain/low-confidence English detection, substantial silence, near-full-scale peaks and insufficient recognized speech. Confidently non-English examples are excluded.

**What this result means:** an automatic pass establishes that the selected source recording passed the stated language, transcript and technical-file gates. It does not establish that the voice sounds natural, is suitable for long-form narration, is distinct from another dataset contributor, or works with Pocket, OpenVoice or XTTS. The first five EARS profiles (`ears-p001`–`ears-p005`) have now passed generation and listening review on all three engines and are assignment-ready. The other 349 external profiles remain untested. All 26 original profiles are catalogued, but remain engine-unverified and on provenance/reuse hold.

The importer checks that every `automatic_status=pass` CSV profile appears exactly once in the artifact registry and in all three engine candidate indexes before updating the tracked files. It preserves any existing human review fields when the selected reference SHA-256 is unchanged.
