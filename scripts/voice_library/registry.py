"""Shared, engine-aware voice-library registry operations."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

ENGINES = ("pocket", "openvoice", "xtts")


def empty_registry(source_revision: str | None = None) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "source_repository": "kyutai/tts-voices",
        "source_revision": source_revision,
        "profiles": {},
        "engines": {
            engine: {
                "auto_candidate_profile_ids": [],
                "generation_passed_profile_ids": [],
                "assignment_ready_profile_ids": [],
            }
            for engine in ENGINES
        },
    }


def load_registry(path: Path, source_revision: str | None = None) -> dict[str, Any]:
    if not path.is_file():
        return empty_registry(source_revision)
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Cannot read voice registry {path}: {exc}") from exc
    if value.get("schema_version") != 1 or not isinstance(value.get("profiles"), dict):
        raise ValueError(f"Unsupported or malformed voice registry: {path}")
    if not isinstance(value.get("engines"), dict):
        raise ValueError(f"Voice registry has no engine index: {path}")
    for engine in ENGINES:
        value["engines"].setdefault(
            engine,
            {
                "auto_candidate_profile_ids": [],
                "generation_passed_profile_ids": [],
                "assignment_ready_profile_ids": [],
            },
        )
        for key in (
            "auto_candidate_profile_ids",
            "generation_passed_profile_ids",
            "assignment_ready_profile_ids",
        ):
            value["engines"][engine].setdefault(key, [])
    if source_revision:
        value["source_revision"] = source_revision
    return value


def save_registry(registry: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(registry, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    finally:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass


def refresh_engine_indexes(registry: dict[str, Any]) -> None:
    """Rebuild automatic candidates and actual per-engine generation/assignment indexes.

    Legacy profiles are catalogued but are not automatic-audit candidates. They
    enter generation and assignment indexes only after their engine-specific test.
    """
    for engine in ENGINES:
        candidates: list[str] = []
        generated: list[str] = []
        assignment_ready: list[str] = []
        for profile_id, profile in registry["profiles"].items():
            automatic_status = profile.get("automatic_status")
            if automatic_status is None:
                automatic_status = profile.get("automatic_audit", {}).get("status")
            if automatic_status == "pass":
                candidates.append(profile_id)
            state = profile.get("engines", {}).get(engine, {})
            if state.get("generation_test") == "passed":
                generated.append(profile_id)
            if (
                state.get("generation_test") == "passed"
                and state.get("user_review") == "approved"
                and profile.get("source", {}).get("assignment_permitted", True) is not False
            ):
                state["assignment_ready"] = True
                assignment_ready.append(profile_id)
            else:
                state["assignment_ready"] = False
        registry["engines"][engine]["auto_candidate_profile_ids"] = sorted(candidates)
        registry["engines"][engine]["generation_passed_profile_ids"] = sorted(generated)
        registry["engines"][engine]["assignment_ready_profile_ids"] = sorted(
            assignment_ready,
            key=lambda profile_id: (
                registry["profiles"][profile_id].get("source", {}).get("assignment_priority", 1),
                profile_id.casefold(),
            ),
        )


def add_automatic_pass(registry: dict[str, Any], profile: dict[str, Any]) -> bool:
    """Append/update one passing profile without wiping existing listener decisions."""
    profile_id = str(profile["profile_id"])
    previous = registry["profiles"].get(profile_id)
    if previous and previous.get("reference", {}).get("sha256") == profile["reference"]["sha256"]:
        for engine in ENGINES:
            old_state = previous.get("engines", {}).get(engine, {})
            profile.setdefault("engines", {})[engine] = {
                "reference_compatibility": old_state.get("reference_compatibility", "not_tested"),
                "generation_test": old_state.get("generation_test", "not_run"),
                "user_review": old_state.get("user_review", "pending"),
                "assignment_ready": False,
            }
    else:
        profile["engines"] = {
            engine: {
                "reference_compatibility": "not_tested",
                "generation_test": "not_run",
                "user_review": "pending",
                "assignment_ready": False,
            }
            for engine in ENGINES
        }
    registry["profiles"][profile_id] = profile
    refresh_engine_indexes(registry)
    return previous is None


def update_engine_result(
    registry: dict[str, Any],
    profile_id: str,
    engine: str,
    *,
    generation_test: str | None = None,
    user_review: str | None = None,
) -> None:
    if engine not in ENGINES:
        raise ValueError(f"Unsupported cloned-reference engine: {engine}")
    if profile_id not in registry.get("profiles", {}):
        raise KeyError(f"Unknown voice profile: {profile_id}")
    state = registry["profiles"][profile_id].setdefault("engines", {}).setdefault(
        engine, {"generation_test": "not_run", "user_review": "pending"}
    )
    if generation_test is not None:
        if generation_test not in {"not_run", "passed", "failed"}:
            raise ValueError(f"Invalid generation test status: {generation_test}")
        state["generation_test"] = generation_test
        if generation_test == "passed":
            state["reference_compatibility"] = "confirmed"
        elif generation_test == "failed":
            state["reference_compatibility"] = "failed"
    if user_review is not None:
        if user_review not in {"pending", "approved", "rejected"}:
            raise ValueError(f"Invalid user review status: {user_review}")
        state["user_review"] = user_review
    state["assignment_ready"] = (
        state.get("generation_test") == "passed"
        and state.get("user_review") == "approved"
        and registry["profiles"][profile_id].get("source", {}).get("assignment_permitted", True) is not False
    )
    refresh_engine_indexes(registry)


def assignable_profiles(registry: dict[str, Any], engine: str) -> list[dict[str, Any]]:
    if engine not in ENGINES:
        raise ValueError(f"Unsupported engine {engine!r}; expected one of {', '.join(ENGINES)}")
    profile_ids = registry["engines"][engine]["assignment_ready_profile_ids"]
    profiles = [registry["profiles"][profile_id] for profile_id in profile_ids]
    return sorted(
        profiles,
        key=lambda profile: (
            profile.get("source", {}).get("assignment_priority", 1),
            str(profile.get("profile_id", "")).casefold(),
        ),
    )
