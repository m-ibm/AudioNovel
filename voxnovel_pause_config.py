"""Load and validate shared pause-duration defaults and JSON overrides."""
import json
from pathlib import Path
from typing import Any

DEFAULTS_PATH = Path(__file__).with_name("pause_defaults.json")
DEFAULT_PAUSES = {"chunk_pauses_ms": {"ellipsis": 480, "question": 400, "exclamation": 400, "period": 320, "semicolon": 240, "colon": 240, "comma": 180, "fallback": 160}, "inter_row_pause_ms": 750}


def _validate(value: Any, defaults: dict[str, Any], path: str) -> None:
    if not isinstance(value, dict):
        raise ValueError(f"{path} must be a JSON object")
    unknown = set(value) - set(defaults)
    if unknown:
        raise ValueError(f"{path} contains unknown key(s): {', '.join(sorted(unknown))}")
    for key, item in value.items():
        expected = defaults[key]
        current = f"{path}.{key}"
        if isinstance(expected, dict):
            _validate(item, expected, current)
        elif isinstance(item, bool) or not isinstance(item, int) or item < 0:
            raise ValueError(f"{current} must be a non-negative integer (milliseconds)")


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = dict(base)
    for key, value in override.items():
        result[key] = _merge(base[key], value) if isinstance(value, dict) else value
    return result


def load_pause_config(override_path: Path | None = None) -> dict[str, Any]:
    """Load checked-in defaults, then deep-merge a partial JSON override."""
    try:
        defaults = json.loads(DEFAULTS_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot load pause defaults {DEFAULTS_PATH}: {exc}") from exc
    _validate(defaults, DEFAULT_PAUSES, "pause defaults")
    effective = _merge(DEFAULT_PAUSES, defaults)
    if override_path is not None:
        path = override_path.expanduser().resolve()
        try:
            override = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Cannot load pause override {path}: {exc}") from exc
        _validate(override, DEFAULT_PAUSES, "pause override")
        effective = _merge(effective, override)
    return effective
