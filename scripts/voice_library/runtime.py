"""Resolve registered voice references for the renderer and audition tools."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

AUDIO_SUFFIXES = {".wav", ".mp3"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_profiles(project_root: Path) -> dict[str, Any]:
    path = project_root / "voice_library" / "voice_registry.json"
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Cannot read voice registry {path}: {exc}") from exc
    profiles = data.get("profiles", {})
    if not isinstance(profiles, dict):
        raise ValueError(f"Invalid profiles mapping in {path}")
    return profiles


def is_registry_profile(project_root: Path, profile_id: str) -> bool:
    return profile_id in load_profiles(project_root)


def _project_path(project_root: Path, relative_path: str) -> Path:
    root = Path(project_root).resolve()
    candidate = (root / relative_path).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"Voice reference path escapes the project root: {relative_path!r}") from exc
    return candidate


def _audio_files(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(
        (path for path in folder.iterdir()
         if path.is_file() and path.suffix.lower() in AUDIO_SUFFIXES),
        key=lambda path: path.name.casefold(),
    )


def _download_verified(profile: dict[str, Any], project_root: Path) -> Path:
    reference = profile.get("reference", {})
    relative_path = reference.get("local_path")
    url = reference.get("url")
    expected = reference.get("sha256")
    if not relative_path or not url or not expected:
        raise FileNotFoundError(
            f"Reference for {profile.get('profile_id', '<unknown>')} is missing locally "
            "and has no pinned URL/SHA-256 fallback"
        )
    destination = _project_path(project_root, str(relative_path))
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=destination.name + ".", suffix=".part", dir=str(destination.parent)
    )
    temporary = Path(temporary_name)
    request = Request(str(url), headers={"User-Agent": "AudioNovel-voice-library/1"})
    try:
        with os.fdopen(fd, "wb") as output:
            with urlopen(request, timeout=90) as response:
                shutil.copyfileobj(response, output)
        actual = sha256_file(temporary)
        if actual.lower() != str(expected).lower():
            raise RuntimeError(
                f"SHA-256 mismatch for {profile.get('profile_id')}: "
                f"expected {expected}, downloaded {actual}; existing local file was not replaced"
            )
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def resolve_profile_reference_files(
    project_root: Path,
    profile: dict[str, Any],
) -> list[Path]:
    """Return profile references; verify bundled files and download pinned assets on a miss."""
    reference = profile.get("reference", {})
    declared_files = reference.get("files")
    if isinstance(declared_files, list) and declared_files:
        paths: list[Path] = []
        for item in declared_files:
            relative = item.get("path") if isinstance(item, dict) else item
            if not relative:
                continue
            path = _project_path(project_root, str(relative))
            if not path.is_file():
                continue
            expected = item.get("sha256") if isinstance(item, dict) else None
            if expected and sha256_file(path).lower() != str(expected).lower():
                raise RuntimeError(f"Hash mismatch for bundled reference {path}")
            if path.suffix.lower() in AUDIO_SUFFIXES:
                paths.append(path)
        if paths:
            return paths

    relative_path = reference.get("local_path")
    if relative_path:
        local_path = _project_path(project_root, str(relative_path))
        if local_path.is_dir():
            files = _audio_files(local_path)
            if files:
                return files
        elif local_path.is_file():
            expected = reference.get("sha256")
            if not expected or sha256_file(local_path).lower() == str(expected).lower():
                return [local_path]

    # Only a pinned single-file external source can be fetched automatically.
    downloaded = _download_verified(profile, project_root)
    return [downloaded]


def rejected_profiles_for_engine(
    profiles: dict[str, Any],
    engine: str,
) -> set[str]:
    """Return profiles explicitly rejected or generation-failed for one engine."""
    rejected: set[str] = set()
    for profile_id, profile in profiles.items():
        state = profile.get("engines", {}).get(engine, {})
        if state.get("user_review") == "rejected" or state.get("generation_test") == "failed":
            rejected.add(profile_id)
    return rejected


def voice_assignment_issues(
    profiles: dict[str, Any],
    actors: list[str],
    engine: str,
) -> dict[str, str]:
    """Validate book.csv's explicit actors against per-engine voice status.

    External profiles must have a successful generation test and positive
    listening approval for this engine. Legacy train* profiles may remain as
    explicit book.csv choices while pending, but any legacy profile explicitly
    rejected by the user (or generation-failed) is blocked.
    """
    issues: dict[str, str] = {}
    for actor in sorted(set(actors)):
        profile = profiles.get(actor)
        if profile is None:
            continue
        state = profile.get("engines", {}).get(engine, {})
        generation = state.get("generation_test", "not_run")
        review = state.get("user_review", "pending")
        profile_type = profile.get("profile_type", "external")

        if review == "rejected" or generation == "failed":
            issues[actor] = "rejected or generation-failed for this engine"
        elif profile_type != "legacy":
            if profile.get("source", {}).get("assignment_permitted", True) is False:
                issues[actor] = "source usage permission is not cleared"
            elif generation != "passed" or review != "approved":
                issues[actor] = "not yet generation-passed and listening-approved for this engine"
    return issues


def invalidate_rejected_voice_audio(
    output_dir: Path,
    manifest_rows: dict[str, Any],
    engine: str,
    rejected_profile_ids: set[str],
) -> list[dict[str, str]]:
    """Delete current-build WAVs made with a rejected actor before a rerender.

    The build directory is a single active output set, so prior Pocket/OpenVoice/
    XTTS WAVs for rejected actors are removed regardless of which of those
    reference-cloning engines produced them. Kokoro outputs are untouched.
    Only direct child WAV files named by the manifest are eligible.
    Matching manifest rows are marked invalidated so a subsequent render cannot
    mistake the deleted WAV for a completed clip.
    """
    root = Path(output_dir).resolve()
    invalidated: list[dict[str, str]] = []
    for audio_id, entry in manifest_rows.items():
        if not isinstance(entry, dict) or entry.get("status") != "generated":
            continue
        source_engine = entry.get("tts_engine")
        if source_engine not in {"pocket", "openvoice", "xtts"}:
            continue
        actor = str(entry.get("voice_actor", "")).strip()
        if actor not in rejected_profile_ids:
            continue

        filename = entry.get("file")
        if not isinstance(filename, str) or not filename:
            continue
        relative = Path(filename)
        if relative.name != filename or relative.suffix.lower() != ".wav":
            raise ValueError(
                f"Refusing to invalidate unsafe manifest file for {audio_id}: {filename!r}"
            )
        candidate = root / relative
        if candidate.is_symlink():
            raise ValueError(
                f"Refusing to invalidate symlinked manifest WAV for {audio_id}: {candidate}"
            )
        resolved = candidate.resolve()
        if resolved.parent != root:
            raise ValueError(
                f"Refusing to invalidate WAV outside the output directory for {audio_id}: {candidate}"
            )

        existed = candidate.is_file()
        if existed:
            candidate.unlink()
        entry["status"] = "invalidated"
        entry["invalidated_file"] = filename
        entry["invalidated_reason"] = f"voice_profile_rejected_before_{engine}_rerender"
        entry["invalidated_source_engine"] = str(source_engine)
        entry["invalidated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        invalidated.append({
            "audio_id": str(audio_id),
            "voice_actor": actor,
            "file": filename,
            "source_engine": str(source_engine),
            "deleted": "yes" if existed else "already_missing",
        })
    return invalidated


def actor_reference_files(project_root: Path, actor: str) -> list[Path]:
    """Resolve an actor, preferring existing original folders over registry assets."""
    project_root = Path(project_root).resolve()
    legacy_folder = project_root / "tortoise" / "voices" / actor
    files = _audio_files(legacy_folder)
    if files:
        return files
    profile = load_profiles(project_root).get(actor)
    if profile is None:
        raise FileNotFoundError(
            f"No original voice folder or registered voice profile found for {actor!r}"
        )
    files = resolve_profile_reference_files(project_root, profile)
    if not files:
        raise FileNotFoundError(f"No usable audio references found for voice {actor!r}")
    return files
