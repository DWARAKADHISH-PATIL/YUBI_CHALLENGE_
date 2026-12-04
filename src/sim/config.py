"""Configuration loader and sensitivity override manager for assumptions.yaml."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, cast

import yaml

DEFAULT_ASSUMPTIONS_PATH = Path(__file__).resolve().parents[2] / "assumptions.yaml"


def _unwrap_values(obj: Any) -> Any:
    """Recursively unwrap {value, unit, rationale} leaves when needed."""
    if isinstance(obj, dict):
        if set(obj.keys()) >= {"value", "unit", "rationale"} and len(obj) <= 4:
            return obj["value"]
        return {k: _unwrap_values(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_unwrap_values(v) for v in obj]
    return obj


def _set_nested(cfg: dict[str, Any], dotted_key: str, value: Any) -> None:
    """Set a nested key in raw assumptions dict, preserving {value, unit, rationale} shape."""
    parts = dotted_key.split(".")
    cur: Any = cfg
    for part in parts[:-1]:
        if part not in cur or not isinstance(cur[part], dict):
            raise KeyError(f"Unknown assumption path: {dotted_key}")
        cur = cur[part]
    leaf = parts[-1]
    if leaf not in cur:
        raise KeyError(f"Unknown assumption leaf: {dotted_key}")
    if isinstance(cur[leaf], dict) and "value" in cur[leaf]:
        cur[leaf]["value"] = value
    else:
        cur[leaf] = value


def load_raw_assumptions(path: Path | str | None = None) -> dict[str, Any]:
    """Load the full assumptions.yaml dictionary with metadata and rationales."""
    target = Path(path) if path is not None else DEFAULT_ASSUMPTIONS_PATH
    with target.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Invalid assumptions YAML at {target}")
    return data


def load_config(
    path: Path | str | None = None,
    sensitivity: str | None = None,
) -> dict[str, Any]:
    """Load unwrapped configuration dictionary, optionally applying a sensitivity set."""
    raw = load_raw_assumptions(path)
    if sensitivity:
        sens_sets = raw.get("sensitivity_sets", {})
        if sensitivity not in sens_sets:
            raise KeyError(
                f"Unknown sensitivity set '{sensitivity}'. Available: {sorted(sens_sets)}"
            )
        raw = copy.deepcopy(raw)
        overrides = sens_sets[sensitivity].get("overrides", {})
        for dotted_key, val in overrides.items():
            _set_nested(raw, dotted_key, val)
    return cast(dict[str, Any], _unwrap_values(raw))


def config_hash(cfg: dict[str, Any]) -> str:
    """Compute a deterministic short SHA-256 hash of a config dict."""
    canonical = json.dumps(cfg, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]
