# Curated audiobook voice library

This directory tracks voice profiles independently of engine configuration. It is a catalog and repeatable audit workflow; the audio files themselves are not copied into Git.

## Current baseline

The current `main` branch contains 26 legacy reference folders under `tortoise/voices/`. Their names contain legacy `.F`/`.M` suffixes, but those suffixes are not treated as verified voice-presentation metadata. For all 26 profiles:

- original source, attribution and reuse terms are currently unverified;
- perceived gender presentation, perceived age, accent and vocal character have not been reviewed;
- audio quality and audiobook suitability have not been reviewed per profile;
- per-profile Pocket, OpenVoice and XTTS results are not established.

The two known Pocket problems are retained as failures, not hidden: `daniel.M` is reported too quiet and `william.M` produces screeching/noise. Both remain tracked in [issue #26](https://github.com/m-ibm/AudioNovel/issues/26).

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
