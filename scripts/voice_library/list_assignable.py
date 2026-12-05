#!/usr/bin/env python3
"""Print voice profiles approved for assignment on a chosen TTS engine."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.voice_library.registry import assignable_profiles, load_registry

ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=["pocket", "openvoice", "xtts"], required=True)
    parser.add_argument("--format", choices=["json", "ids"], default="json")
    args = parser.parse_args()
    registry = load_registry(ROOT / "voice_library" / "voice_registry.json")
    profiles = assignable_profiles(registry, args.engine)
    if args.format == "ids":
        for profile in profiles:
            print(profile["profile_id"])
    else:
        print(json.dumps(profiles, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
