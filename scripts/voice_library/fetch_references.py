#!/usr/bin/env python3
"""Download and SHA-256 verify selected voice-library references for Git bundling."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.voice_library.registry import load_registry
from scripts.voice_library.runtime import resolve_profile_reference_files


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile-id", action="append", required=True,
                        help="Profile ID to fetch; repeat for multiple references.")
    args = parser.parse_args()
    registry = load_registry(ROOT / "voice_library" / "voice_registry.json")
    failed = False
    for profile_id in dict.fromkeys(args.profile_id):
        profile = registry.get("profiles", {}).get(profile_id)
        if profile is None:
            print(f"Unknown profile: {profile_id}", file=sys.stderr)
            failed = True
            continue
        try:
            paths = resolve_profile_reference_files(ROOT, profile)
            for path in paths:
                print(f"{profile_id}: {path.relative_to(ROOT)}")
        except Exception as exc:
            print(f"{profile_id}: ERROR: {exc}", file=sys.stderr)
            failed = True
    if not failed:
        print("References are present and hash-verified. Add selected files under voice_library/references/ to Git.")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
