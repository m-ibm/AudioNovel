"""Deterministic, engine-aware speaker-to-voice assignment for prepared books."""
from __future__ import annotations

import csv
import re
from collections import OrderedDict
from pathlib import Path
from typing import Any, Iterable

from scripts.voice_library.registry import ENGINES

AUDIO_SUFFIXES = {".wav", ".mp3"}
TIER_ORDER = (
    "vctk_rating_9",
    "train_original",
    "vctk_rating_8",
    "vctk_rating_7",
    "other_approved",
)
TIER_LABELS = {
    "vctk_rating_9": "VCTK rating 9",
    "train_original": "original train_* voice",
    "vctk_rating_8": "VCTK rating 8",
    "vctk_rating_7": "VCTK rating 7",
    "other_approved": "other approved voice (fallback)",
    "pocket_machine_quality": "Pocket machine quality",
    "pocket_machine_quality_unranked": "Pocket machine quality not yet measured (fallback)",
}


class AssignmentError(ValueError):
    """Raised when a book cannot be assigned without guessing."""


def speaker_gender(speaker: str) -> str | None:
    """Fallback for older CSVs that predate the assigned_gender column."""
    value = str(speaker or "").strip()
    if re.search(r"\.M$", value, re.IGNORECASE):
        return "male"
    if re.search(r"\.F$", value, re.IGNORECASE):
        return "female"
    return None


def normalize_assigned_gender(value: object) -> str | None:
    """Normalize a value from book.csv's assigned_gender column."""
    normalized = str(value or "").strip().casefold()
    if normalized in {"m", "male", "man", "masculine"}:
        return "male"
    if normalized in {"f", "female", "woman", "feminine"}:
        return "female"
    if normalized in {"", "unknown", "unk", "unspecified", "not specified", "none", "null", "n/a", "na", "nan"}:
        return None
    raise AssignmentError(
        f"Unrecognized assigned_gender value {value!r}; expected Male/Female, M/F, or Unknown."
    )


def speaker_genders(rows: list[dict[str, Any]]) -> dict[str, str | None]:
    """Resolve one gender per speaker, preferring assigned_gender when that column exists.

    The explicit assigned_gender column is authoritative. In particular, an
    Unknown/blank value must not fall back to a possibly stale .M/.F suffix.
    Only older CSVs with no assigned_gender column use the legacy suffix rule.
    """
    speakers = _ordered_speakers(rows)
    has_assigned_gender = any("assigned_gender" in row for row in rows)
    if not has_assigned_gender:
        return {speaker: speaker_gender(speaker) for speaker in speakers}

    values_by_speaker: dict[str, set[str]] = {speaker: set() for speaker in speakers}
    for row_number, row in enumerate(rows, start=2):
        speaker = str(row.get("Speaker", "") or "").strip()
        value = row.get("assigned_gender", "")
        gender = normalize_assigned_gender(value)
        if gender:
            values_by_speaker[speaker].add(gender)

    result: dict[str, str | None] = {}
    for speaker, values in values_by_speaker.items():
        if len(values) > 1:
            raise AssignmentError(
                f"Speaker {speaker!r} has conflicting assigned_gender values: "
                f"{', '.join(sorted(values))}. Correct book.csv before assigning voices."
            )
        result[speaker] = next(iter(values), None)
    return result


def profile_gender(profile_id: str, profile: dict[str, Any], engine: str) -> str | None:
    """Use reviewed source-gender metadata; legacy train IDs retain their old suffix convention."""
    if profile.get("profile_type") == "legacy" and profile_id.startswith("train_"):
        if re.search(r"\.M$", profile_id, re.IGNORECASE):
            return "male"
        if re.search(r"\.F$", profile_id, re.IGNORECASE):
            return "female"
        return None

    assessments = profile.get("user_assessments", {})
    # Pocket listening reviews describe the source reference, so the reviewed
    # presentation remains relevant when cloning that same reference elsewhere.
    for key in (engine, "pocket"):
        assessment = assessments.get(key, {}) if isinstance(assessments, dict) else {}
        gender = assessment.get("perceived_gender") if isinstance(assessment, dict) else None
        if gender in {"male", "female"}:
            return gender
    return None


def _engine_state(profile: dict[str, Any], engine: str) -> dict[str, Any]:
    engines = profile.get("engines", {})
    state = engines.get(engine, {}) if isinstance(engines, dict) else {}
    return state if isinstance(state, dict) else {}


def is_engine_eligible(profile_id: str, profile: dict[str, Any], engine: str) -> bool:
    """Enforce engine review; permit pending train_* legacy voices as requested."""
    state = _engine_state(profile, engine)
    if state.get("user_review") == "rejected" or state.get("generation_test") == "failed":
        return False

    is_train_legacy = profile.get("profile_type") == "legacy" and profile_id.startswith("train_")
    if is_train_legacy:
        # The user explicitly requested the original train_* pool as tier two.
        # These profiles remain marked provenance-hold/local-internal in the registry.
        return True

    return (
        profile.get("source", {}).get("assignment_permitted", True) is not False
        and state.get("generation_test") == "passed"
        and state.get("user_review") == "approved"
    )


def _safe_project_path(project_root: Path, relative: str) -> Path:
    root = Path(project_root).resolve()
    candidate = (root / relative).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise AssignmentError(f"Voice reference path escapes the project root: {relative!r}") from exc
    return candidate


def _contains_audio(path: Path) -> bool:
    if path.is_file():
        return path.suffix.lower() in AUDIO_SUFFIXES
    if path.is_dir():
        return any(
            item.is_file() and item.suffix.lower() in AUDIO_SUFFIXES
            for item in path.iterdir()
        )
    return False


def has_usable_reference(project_root: Path, profile: dict[str, Any]) -> bool:
    """Check local legacy audio or a pinned external reference without downloading it."""
    reference = profile.get("reference", {})
    if not isinstance(reference, dict):
        return False

    declared_files = reference.get("files")
    if isinstance(declared_files, list):
        for item in declared_files:
            relative = item.get("path") if isinstance(item, dict) else item
            if relative and _contains_audio(_safe_project_path(project_root, str(relative))):
                return True

    relative_path = reference.get("local_path")
    if relative_path and _contains_audio(_safe_project_path(project_root, str(relative_path))):
        return True

    if profile.get("profile_type") != "legacy":
        return bool(reference.get("url") and reference.get("sha256") and relative_path)
    return False


def profile_tier(profile_id: str, profile: dict[str, Any]) -> str:
    """Return the user's requested priority tier for one candidate profile."""
    if profile.get("profile_type") == "legacy" and profile_id.startswith("train_"):
        return "train_original"

    pool = str(profile.get("source", {}).get("pool", "")).lower()
    if pool == "vctk" or profile_id.startswith("vctk-"):
        assessment = profile.get("user_assessments", {}).get("pocket", {})
        rating = assessment.get("rating") if isinstance(assessment, dict) else None
        if rating == 9:
            return "vctk_rating_9"
        if rating == 8:
            return "vctk_rating_8"
        if rating == 7:
            return "vctk_rating_7"
    return "other_approved"


def load_machine_quality_ranks(path: Path) -> dict[str, int]:
    """Load current Pocket machine-quality ranks; rank 1 is best."""
    if not path.is_file():
        raise AssignmentError(
            f"Pocket machine-quality CSV not found: {path}. "
            "Generate it with experiments/rank_pocket_voice_quality.py."
        )
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"voice_actor", "machine_quality_rank"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise AssignmentError(
                f"{path} must contain columns: voice_actor, machine_quality_rank"
            )
        ranks: dict[str, int] = {}
        for row_number, row in enumerate(reader, start=2):
            voice = str(row.get("voice_actor", "") or "").strip()
            raw_rank = str(row.get("machine_quality_rank", "") or "").strip()
            if not voice or not raw_rank:
                continue
            try:
                rank = int(raw_rank)
            except ValueError as exc:
                raise AssignmentError(
                    f"{path} row {row_number} has invalid machine_quality_rank {raw_rank!r}"
                ) from exc
            if rank < 1:
                raise AssignmentError(
                    f"{path} row {row_number} machine_quality_rank must be at least 1"
                )
            if voice in ranks:
                raise AssignmentError(f"{path} contains duplicate voice_actor {voice!r}")
            ranks[voice] = rank
    if not ranks:
        raise AssignmentError(f"{path} contains no ranked Pocket voices")
    return ranks


def build_candidate_tiers(
    profiles: dict[str, dict[str, Any]],
    engine: str,
    project_root: Path,
    *,
    pocket_priority: str = "user_rating",
    machine_quality_ranks: dict[str, int] | None = None,
) -> dict[str, list[str]]:
    if engine not in ENGINES:
        raise AssignmentError(
            f"Unsupported cloned-reference engine {engine!r}; choose one of {', '.join(ENGINES)}"
        )
    if pocket_priority not in {"user_rating", "machine_quality"}:
        raise AssignmentError(
            "pocket_priority must be 'user_rating' or 'machine_quality'"
        )
    if pocket_priority == "machine_quality" and engine != "pocket":
        raise AssignmentError("--priority machine_quality is only valid for Pocket")
    if pocket_priority == "machine_quality" and not machine_quality_ranks:
        raise AssignmentError(
            "Machine-quality priority requires a non-empty Pocket machine-quality rank CSV"
        )

    if engine == "pocket" and pocket_priority == "machine_quality":
        tiers = {
            "pocket_machine_quality": [],
            "pocket_machine_quality_unranked": [],
        }
        ranked: list[tuple[int, str]] = []
        for profile_id, profile in profiles.items():
            if not is_engine_eligible(profile_id, profile, engine):
                continue
            if not has_usable_reference(project_root, profile):
                continue
            rank = machine_quality_ranks.get(profile_id) if machine_quality_ranks else None
            if rank is None:
                tiers["pocket_machine_quality_unranked"].append(profile_id)
            else:
                ranked.append((rank, profile_id))
        ranked.sort(key=lambda item: (item[0], item[1].casefold(), item[1]))
        tiers["pocket_machine_quality"] = [profile_id for _, profile_id in ranked]
        tiers["pocket_machine_quality_unranked"].sort(key=str.casefold)
        return tiers

    tiers = {tier: [] for tier in TIER_ORDER}
    for profile_id, profile in profiles.items():
        if not is_engine_eligible(profile_id, profile, engine):
            continue
        if not has_usable_reference(project_root, profile):
            continue
        tiers[profile_tier(profile_id, profile)].append(profile_id)

    # Same-tier ordering is stable and does not pretend to rank equal scores.
    for tier in TIER_ORDER:
        tiers[tier].sort(key=str.casefold)
    return tiers


def _manual_actor_is_valid(
    actor: str,
    profiles: dict[str, dict[str, Any]],
    engine: str,
    project_root: Path,
) -> bool:
    profile = profiles.get(actor)
    if profile is not None:
        return is_engine_eligible(actor, profile, engine) and has_usable_reference(project_root, profile)
    # Preserve a user-created local reference directory as an explicit manual
    # choice, but never select it automatically from the candidate registry.
    return _contains_audio(_safe_project_path(project_root, f"tortoise/voices/{actor}"))


def _ordered_speakers(rows: list[dict[str, Any]]) -> list[str]:
    result: OrderedDict[str, None] = OrderedDict()
    for row_number, row in enumerate(rows, start=2):
        speaker = str(row.get("Speaker", "") or "").strip()
        if not speaker:
            raise AssignmentError(f"book.csv row {row_number} has an empty Speaker value")
        result.setdefault(speaker, None)
    return list(result)



def resolve_speaker_aliases(
    rows: list[dict[str, Any]],
    aliases: Iterable[str] | dict[str, str] = (),
) -> dict[str, str]:
    """Resolve ALIAS=CANONICAL declarations to one canonical ID per CSV speaker."""
    speakers = _ordered_speakers(rows)
    known = set(speakers)
    if isinstance(aliases, dict):
        declarations = [f"{key}={value}" for key, value in aliases.items()]
    else:
        declarations = list(aliases)

    direct: dict[str, str] = {}
    for declaration in declarations:
        alias, separator, canonical = str(declaration).partition("=")
        alias, canonical = alias.strip(), canonical.strip()
        if not separator or not alias or not canonical:
            raise AssignmentError(
                f"Invalid --alias {declaration!r}; expected ALIAS=CANONICAL"
            )
        if alias not in known:
            raise AssignmentError(
                f"Alias source {alias!r} is not present in the book.csv Speaker column"
            )
        if canonical not in known:
            raise AssignmentError(
                f"Alias target {canonical!r} is not present in the book.csv Speaker column"
            )
        if alias == canonical:
            raise AssignmentError(f"Alias {alias!r} cannot refer to itself")
        if alias in direct and direct[alias] != canonical:
            raise AssignmentError(
                f"Conflicting --alias declarations for {alias!r}: "
                f"{direct[alias]!r} and {canonical!r}"
            )
        direct[alias] = canonical

    resolved: dict[str, str] = {}
    for speaker in speakers:
        current = speaker
        visited: list[str] = []
        while current in direct:
            if current in visited:
                cycle_start = visited.index(current)
                cycle = " -> ".join([*visited[cycle_start:], current])
                raise AssignmentError(f"Speaker alias cycle detected: {cycle}")
            visited.append(current)
            current = direct[current]
        resolved[speaker] = current
    return resolved


def canonicalize_speaker_rows(
    rows: list[dict[str, Any]],
    aliases: dict[str, str],
) -> list[dict[str, Any]]:
    """Copy rows with Speaker replaced by the resolved identity for aggregation."""
    canonical_rows: list[dict[str, Any]] = []
    for row in rows:
        speaker = str(row.get("Speaker", "") or "").strip()
        canonical_rows.append({**row, "Speaker": aliases[speaker]})
    return canonical_rows

def speaker_importance(
    rows: list[dict[str, Any]],
    genders_by_speaker: dict[str, str | None] | None = None,
) -> tuple[list[str], dict[str, int], dict[str, int]]:
    """Rank characters by total spoken words across the complete book.

    Word counting deliberately matches the existing Kokoro cast ranking:
    whitespace-delimited tokens across every Text row for a Speaker.
    Ties are deterministic by speaker ID, never by CSV row order. The rank
    resets within each known gender pool because voice candidates are gendered.
    """
    speakers = _ordered_speakers(rows)
    genders = genders_by_speaker if genders_by_speaker is not None else speaker_genders(rows)
    word_counts = {speaker: 0 for speaker in speakers}
    for row in rows:
        speaker = str(row.get("Speaker", "") or "").strip()
        text = str(row.get("Text", "") or "")
        word_counts[speaker] += len(text.split())

    rank_by_gender: dict[str, int] = {}
    for gender in ("female", "male"):
        ranked = sorted(
            (
                speaker for speaker in speakers
                if genders.get(speaker) == gender
            ),
            key=lambda speaker: (-word_counts[speaker], speaker.casefold(), speaker),
        )
        for rank, speaker in enumerate(ranked, start=1):
            rank_by_gender[speaker] = rank

    # Assignment iteration is by overall importance, with stable speaker-ID
    # tie-breaking. Since candidate pools are gender-specific, this preserves
    # the same priority order independently for male and female speakers.
    ordered = sorted(
        speakers,
        key=lambda speaker: (-word_counts[speaker], speaker.casefold(), speaker),
    )
    return ordered, rank_by_gender, word_counts


def _existing_actor(rows: list[dict[str, Any]], speaker: str) -> str | None:
    actors = {
        str(row.get("voice_actor", "") or "").strip()
        for row in rows
        if str(row.get("Speaker", "") or "").strip() == speaker
        and str(row.get("voice_actor", "") or "").strip()
    }
    if len(actors) > 1:
        raise AssignmentError(
            f"Speaker {speaker!r} already has multiple voice_actor values: {', '.join(sorted(actors))}. "
            "Resolve the conflict or rerun with --force."
        )
    return next(iter(actors), None)


def _override_map(values: Iterable[str] | dict[str, str]) -> dict[str, str]:
    if isinstance(values, dict):
        return {str(key): str(value) for key, value in values.items()}
    result: dict[str, str] = {}
    for value in values:
        speaker, separator, actor = str(value).partition("=")
        if not separator or not speaker.strip() or not actor.strip():
            raise AssignmentError(f"Invalid --override {value!r}; expected SPEAKER=PROFILE_ID")
        speaker, actor = speaker.strip(), actor.strip()
        if speaker in result and result[speaker] != actor:
            raise AssignmentError(f"Multiple --override values were provided for speaker {speaker!r}")
        result[speaker] = actor
    return result


def resolve_fixed_assignments(
    rows: list[dict[str, Any]],
    profiles: dict[str, dict[str, Any]],
    engine: str,
    project_root: Path,
    *,
    force: bool = False,
    overrides: Iterable[str] | dict[str, str] = (),
    aliases: Iterable[str] | dict[str, str] = (),
) -> tuple[dict[str, str], list[str]]:
    """Resolve explicit overrides and preserved assignments that must be reserved.

    Unlike plan_assignments(), this deliberately does not allocate voices to
    unassigned speakers. It is used by audition-based casting so fixed voices
    can be removed from the audition candidate pool before role-first casting.
    Keys in the returned mapping are canonical speaker identities.
    """
    if engine not in ENGINES:
        raise AssignmentError(
            f"Unsupported cloned-reference engine {engine!r}; choose one of {', '.join(ENGINES)}"
        )

    original_speakers = _ordered_speakers(rows)
    alias_map = resolve_speaker_aliases(rows, aliases)
    canonical_rows = canonicalize_speaker_rows(rows, alias_map)
    speakers = _ordered_speakers(canonical_rows)
    requested_overrides = _override_map(overrides)
    unknown_overrides = sorted(set(requested_overrides) - set(original_speakers))
    if unknown_overrides:
        raise AssignmentError(
            "Overrides refer to speakers not present in book.csv: " + ", ".join(unknown_overrides)
        )

    override_map: dict[str, str] = {}
    for original, actor in requested_overrides.items():
        canonical = alias_map[original]
        if canonical in override_map and override_map[canonical] != actor:
            raise AssignmentError(
                f"Aliases for {canonical!r} have conflicting --override voices: "
                f"{override_map[canonical]!r} and {actor!r}"
            )
        override_map[canonical] = actor

    assignment_engine_values = {
        str(row.get("voice_assignment_engine", "") or "").strip()
        for row in rows
        if str(row.get("voice_assignment_engine", "") or "").strip()
    }
    if len(assignment_engine_values) > 1 and not force:
        raise AssignmentError(
            "book.csv contains mixed voice_assignment_engine values. Use --force to rebuild all assignments."
        )
    engine_changed = bool(assignment_engine_values and assignment_engine_values != {engine})
    preserve_existing = not force and not engine_changed

    fixed: dict[str, str] = {}
    warnings: list[str] = []
    for speaker in speakers:
        if speaker in override_map:
            actor = override_map[speaker]
            if not _manual_actor_is_valid(actor, profiles, engine, project_root):
                raise AssignmentError(
                    f"Override {speaker!r}={actor!r} is not usable for {engine}; "
                    "external profiles require generation pass and listening approval."
                )
            fixed[speaker] = actor
            continue

        if preserve_existing:
            existing = _existing_actor(canonical_rows, speaker)
            if existing:
                if _manual_actor_is_valid(existing, profiles, engine, project_root):
                    fixed[speaker] = existing
                else:
                    warnings.append(
                        f"Replacing invalid/rejected existing assignment {speaker!r}={existing!r}."
                    )
    return fixed, warnings


def plan_assignments(
    rows: list[dict[str, Any]],
    profiles: dict[str, dict[str, Any]],
    engine: str,
    project_root: Path,
    *,
    force: bool = False,
    overrides: Iterable[str] | dict[str, str] = (),
    aliases: Iterable[str] | dict[str, str] = (),
    pocket_priority: str = "user_rating",
    machine_quality_ranks: dict[str, int] | None = None,
) -> tuple[dict[str, tuple[str, str]], list[str]]:
    """Return {original_speaker: (profile_id, tier)} and warnings without mutating rows.

    Alias groups are ranked and assigned as one identity; the selected assignment
    is then returned for every original Speaker label in that group.
    """
    if engine not in ENGINES:
        raise AssignmentError(
            f"Unsupported cloned-reference engine {engine!r}; choose one of {', '.join(ENGINES)}"
        )
    original_speakers = _ordered_speakers(rows)
    alias_map = resolve_speaker_aliases(rows, aliases)
    canonical_rows = canonicalize_speaker_rows(rows, alias_map)
    speakers = _ordered_speakers(canonical_rows)
    genders_by_speaker = speaker_genders(canonical_rows)
    ranked_speakers, _gender_ranks, word_counts = speaker_importance(
        canonical_rows, genders_by_speaker
    )
    requested_overrides = _override_map(overrides)
    unknown_overrides = sorted(set(requested_overrides) - set(original_speakers))
    if unknown_overrides:
        raise AssignmentError(
            "Overrides refer to speakers not present in book.csv: " + ", ".join(unknown_overrides)
        )
    override_map: dict[str, str] = {}
    for original, actor in requested_overrides.items():
        canonical = alias_map[original]
        if canonical in override_map and override_map[canonical] != actor:
            raise AssignmentError(
                f"Aliases for {canonical!r} have conflicting --override voices: "
                f"{override_map[canonical]!r} and {actor!r}"
            )
        override_map[canonical] = actor
    members_by_canonical: dict[str, list[str]] = {speaker: [] for speaker in speakers}
    for original in original_speakers:
        members_by_canonical[alias_map[original]].append(original)

    assignment_engine_values = {
        str(row.get("voice_assignment_engine", "") or "").strip()
        for row in rows
        if str(row.get("voice_assignment_engine", "") or "").strip()
    }
    if len(assignment_engine_values) > 1 and not force:
        raise AssignmentError(
            "book.csv contains mixed voice_assignment_engine values. Use --force to rebuild all assignments."
        )
    engine_changed = bool(assignment_engine_values and assignment_engine_values != {engine})
    preserve_existing = not force and not engine_changed

    tiers = build_candidate_tiers(
        profiles, engine, project_root,
        pocket_priority=pocket_priority,
        machine_quality_ranks=machine_quality_ranks,
    )
    tier_order = tuple(tiers)
    used_profiles: set[str] = set()
    assignment_counts: dict[str, int] = {}
    assignments: dict[str, tuple[str, str]] = {}
    warnings: list[str] = []

    if engine_changed:
        warnings.append(
            f"Existing assignments target {', '.join(sorted(assignment_engine_values))}; "
            f"rebuilding them for {engine}."
        )

    # Preserve one valid mapping per identity unless forced or switching engines.
    for speaker in ranked_speakers:
        if speaker in override_map:
            actor = override_map[speaker]
            if not _manual_actor_is_valid(actor, profiles, engine, project_root):
                raise AssignmentError(
                    f"Override {speaker!r}={actor!r} is not usable for {engine}; "
                    "external profiles require generation pass and listening approval."
                )
            assignments[speaker] = (actor, "manual_override")
            used_profiles.add(actor)
            assignment_counts[actor] = assignment_counts.get(actor, 0) + 1
            continue

        if preserve_existing:
            existing = _existing_actor(canonical_rows, speaker)
            if existing:
                if _manual_actor_is_valid(existing, profiles, engine, project_root):
                    old_tier = next((
                        str(row.get("voice_assignment_tier", "") or "").strip()
                        for row in canonical_rows
                        if str(row.get("Speaker", "") or "").strip() == speaker
                        and str(row.get("voice_assignment_tier", "") or "").strip()
                    ), "")
                    assignments[speaker] = (existing, old_tier or "preserved_existing")
                    used_profiles.add(existing)
                    assignment_counts[existing] = assignment_counts.get(existing, 0) + 1
                    continue
                warnings.append(f"Replacing invalid/rejected existing assignment {speaker!r}={existing!r}.")

    for character_number, speaker in enumerate(ranked_speakers, start=1):
        if speaker in assignments:
            continue
        gender = genders_by_speaker.get(speaker)
        if gender is None:
            if any("assigned_gender" in row for row in rows):
                detail = "assigned_gender is blank or Unknown"
            else:
                detail = "the CSV has no assigned_gender column and the Speaker ID has no .M/.F suffix"
            raise AssignmentError(
                f"Cannot auto-assign speaker {speaker!r}: {detail}. "
                "Set assigned_gender in book.csv or provide --override 'SPEAKER=PROFILE_ID'."
            )

        chosen: tuple[str, str] | None = None
        for tier in tier_order:
            for profile_id in tiers[tier]:
                if profile_id in used_profiles:
                    continue
                if profile_gender(profile_id, profiles[profile_id], engine) == gender:
                    chosen = (profile_id, tier)
                    break
            if chosen:
                break

        if chosen is None:
            # Protect the highest-priority half of each gender-matched candidate
            # pool. Only the lower-priority half is eligible for reuse.
            gender_candidates = [
                profile_id
                for tier in tier_order
                for profile_id in tiers[tier]
                if profile_gender(profile_id, profiles[profile_id], engine) == gender
            ]
            protected_count = (len(gender_candidates) + 1) // 2
            reusable_candidates = gender_candidates[protected_count:]
            if not gender_candidates:
                reusable_candidates = []
            elif not reusable_candidates:
                raise AssignmentError(
                    f"No reusable {gender} voice is available for character #{character_number} "
                    f"{speaker!r} ({word_counts[speaker]:,} words): the {len(gender_candidates)} "
                    "eligible voice is in the protected top 50%. Add more eligible voices or "
                    "provide an explicit override; protected voices are never reused."
                )
            else:
                # Spread reuse across the lower half instead of repeatedly
                # assigning every occasional role to its first profile.
                profile_id = min(
                    reusable_candidates,
                    key=lambda candidate: (
                        assignment_counts.get(candidate, 0),
                        reusable_candidates.index(candidate),
                    ),
                )
                tier_by_profile = {
                    candidate: tier
                    for tier in tier_order
                    for candidate in tiers[tier]
                }
                chosen = (profile_id, f"reused_{tier_by_profile[profile_id]}")
                word_count = word_counts[speaker]
                word_label = "word" if word_count == 1 else "words"
                warnings.append(
                    f"No unused {gender} voice remained for character #{character_number} "
                    f"{speaker!r} ({word_count:,} {word_label}); reusing lower-half voice {profile_id!r}."
                )

        if chosen is None:
            counts = {
                tier: sum(
                    profile_gender(profile_id, profiles[profile_id], engine) == gender
                    for profile_id in tiers[tier]
                )
                for tier in tier_order
            }
            raise AssignmentError(
                f"No eligible {gender} voice is available for speaker {speaker!r}. "
                f"Available candidate counts by tier: {counts}. Add a reviewed voice or use --override."
            )

        assignments[speaker] = chosen
        used_profiles.add(chosen[0])
        assignment_counts[chosen[0]] = assignment_counts.get(chosen[0], 0) + 1

    # Expand each one-per-identity assignment back to all original CSV labels.
    canonical_assignments = assignments
    expanded_assignments: dict[str, tuple[str, str]] = {}
    for canonical in ranked_speakers:
        for original in members_by_canonical[canonical]:
            expanded_assignments[original] = canonical_assignments[canonical]
    return expanded_assignments, warnings
