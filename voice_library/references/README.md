# Bundled voice references

This directory holds selected, byte-for-byte source reference recordings used by the voice-library registry.

- Keep each WAV unchanged. Do not normalize, resample or trim the source reference in place.
- The registry records a pinned source URL and SHA-256. The runtime accepts a bundled file only when its SHA-256 matches.
- If a bundled file is absent or does not match, the runtime downloads the pinned source to a temporary file, checks the SHA-256, then replaces the local copy.
- Do not commit generated auditions or chapter outputs here; those belong under `Working_files/`.

The initial EARS files selected for bundling are `ears-p001.wav` through `ears-p005.wav`; run the fetch command below to populate the directory. EARS is licensed CC BY-NC 4.0 for these files: attribute Richter et al. (2024), EARS / Interspeech, and retain the licence notice. Personal, non-commercial use only.
