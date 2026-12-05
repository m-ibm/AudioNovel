# Baseline scan of bundled voice references

**Scan date:** 2026-12-04  
**Repository revision scanned:** `936e0521f347f7836359e830e8b38b3cbe205962`  
**Workflow:** [Voice library checks, run 47361602210](https://github.com/m-ibm/AudioNovel/actions/runs/47361602210)  
**Raw CSV:** `voice-library-legacy-inventory` workflow artifact (available for 30 days from the run).

## Coverage

| Measure | Result |
|---|---:|
| Profile folders | 26 |
| Audio files | 81 |
| Probe/decode errors | 0 |
| Combined source duration | 13.88 minutes |
| Per-file duration | 3.3–20.7 seconds; median 9.0 seconds |
| Sample rates | 73 at 22,050 Hz; 8 at 44,100 Hz |
| Channels | 76 mono; 5 stereo |
| Codecs | 54 PCM s16le; 22 MP3; 5 PCM f32le |

All five stereo references belong to `train_lescault.M`; they are 22,050 Hz PCM float files.

## Review flags

- **Short individual recordings:** 29 of 81 files are shorter than 8 seconds, spanning 15 profiles. Six profiles have every individual file shorter than 8 seconds: `emma.F`, `mol.F`, `train_empire.M`, `train_kennard.F`, `train_lescault.M` and `train_mouse.M`. Some profiles have multiple clips, so this is not by itself a reason to reject the combined reference set.
- **Detected silence:** no file exceeded 35% silence using FFmpeg `silencedetect=noise=-50dB:d=0.1`. This does not establish that the clips are free of room noise or other artifacts.
- **Near-full-scale peaks:** all four `pat.M` files are at approximately 0 to -0.1 dBFS peak. This is a headroom/clipping review flag; peak level alone does not prove that clipped samples are present.
- **Level spread:** FFmpeg `volumedetect` mean volume ranges from -35.7 to -16.3 dBFS (median -24.2 dBFS). This is a technical measurement, not a loudness-normalization target.

## The two known Pocket failures

The static input measurements do not explain either engine failure:

- `daniel.M`: the four source files measure between -30.6 and -29.1 dBFS mean volume, with peaks from -10.9 to -6.1 dBFS. This is not the lowest-level material in the existing library: `freeman.M` averages -32.0 dBFS and `geralt.M` -33.8 dBFS. The reported Pocket output being too quiet therefore cannot be attributed to an obvious uniquely low source level from these measurements alone.
- `william.M`: source files measure between -22.2 and -16.3 dBFS mean volume, with peaks from -3.1 to -2.7 dBFS. The reported Pocket screeching/noise is not explained by low input level or a near-full-scale peak in this scan.

Neither conclusion establishes a root cause. Reproduce both failures with the current Pocket worker, preserve raw outputs, and compare the selected reference combination and conditioning path before changing gain or preprocessing. This remains tracked in [issue #26](https://github.com/m-ibm/AudioNovel/issues/26).

## Interpretation and limitations

This scan covers only the 81 files committed under `tortoise/voices/`. It does not cover recordings outside the Git checkout, identify speakers, establish source licensing, assess perceived voice characteristics, measure clipped-sample counts, or establish compatibility with Pocket, OpenVoice or XTTS. All profiles still need provenance review, listening and per-engine audition.

The inventory is non-destructive: no audio was normalized, denoised, EQ'd, resampled or rewritten for this scan. The measurements are screening evidence only; they are not a curated 100-voice shortlist.
