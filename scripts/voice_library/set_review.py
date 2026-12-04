#!/usr/bin/env python3
"""Record a listening decision for one profile on one TTS engine."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.voice_library.registry import load_registry, save_registry, update_engine_result

ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile-id", required=True)
    parser.add_argument("--engine", choices=["pocket", "openvoice", "xtts"], required=True)
    parser.add_argument("--decision", choices=["approved", "rejected"], required=True)
    args = parser.parse_args()
    registry_path = ROOT / "voice_library" / "voice_registry.json"
    registry = load_registry(registry_path)
    profile = registry["profiles"].get(args.profile_id)
    if profile is None:
        raise SystemExit(f"Unknown profile {args.profile_id!r}; run the audit first.")
    generation = profile.get("engines", {}).get(args.engine, {}).get("generation_test", "not_run")
    if generation != "passed" and args.decision == "approved":
        raise SystemExit(
            f"Cannot approve {args.profile_id} for {args.engine}: "
            f"generation_test is {generation!r}, not 'passed'."
        )
    update_engine_result(
        registry, args.profile_id, args.engine, user_review=args.decision
    )
    save_registry(registry, registry_path)
    ready = registry["profiles"][args.profile_id]["engines"][args.engine]["assignment_ready"]
    print(
        f"{args.profile_id} / {args.engine}: {args.decision}; "
        f"assignment_ready={ready}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
