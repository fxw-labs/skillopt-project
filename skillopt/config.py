"""YAML config loading with _base_ inheritance and CLI overrides."""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml


def load_config(config_path: str | Path, overrides: dict[str, Any] | None = None) -> dict:
    """Load a YAML config with _base_ inheritance and CLI overrides.

    Args:
        config_path: Path to the benchmark config YAML.
        overrides: Optional dict of dot-separated key=value overrides.

    Returns:
        Fully resolved, flattened config dict.
    """
    raw = _load_yaml_recursive(config_path)
    flat = flatten_config(raw)
    if overrides:
        flat = apply_overrides(flat, overrides)
    return flat


def _load_yaml_recursive(path: str | Path) -> dict:
    """Load YAML, resolving _base_ inheritance chains."""
    path = Path(path)
    with open(path) as f:
        data = yaml.safe_load(f) or {}

    base = data.pop("_base_", None)
    if base:
        base_path = path.parent / base
        base_data = _load_yaml_recursive(base_path)
        base_data.update(data)
        return base_data

    return data


def flatten_config(data: dict, prefix: str = "") -> dict:
    """Flatten nested YAML sections into dot-separated keys."""
    flat = {}
    for key, value in data.items():
        full_key = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict) and not _is_leaf_dict(value):
            flat.update(flatten_config(value, full_key))
        else:
            flat[full_key] = value
    return flat


def _is_leaf_dict(d: dict) -> bool:
    """Check if a dict is a leaf (contains non-dict values or is empty)."""
    return not d or not any(isinstance(v, dict) for v in d.values())


def apply_overrides(config: dict, overrides: dict[str, Any]) -> dict:
    """Apply dot-separated key overrides to a flat config dict."""
    result = copy.deepcopy(config)
    for key, value in overrides.items():
        result[key] = _cast_value(value)
    return result


def _cast_value(value: str) -> Any:
    """Cast a string override to the appropriate Python type."""
    if value.lower() in ("true", "yes"):
        return True
    if value.lower() in ("false", "no"):
        return False
    if value.lower() in ("none", "null"):
        return None
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        pass
    return value


def get_section(config: dict, section: str) -> dict:
    """Extract a section from a flat config dict."""
    prefix = f"{section}."
    return {k.removeprefix(prefix): v for k, v in config.items() if k.startswith(prefix)}


def env_or_config(config: dict, key: str, env_var: str, default: str = "") -> str:
    """Resolve a config value, falling back to environment variable."""
    val = config.get(key, default)
    if not val:
        val = os.environ.get(env_var, default)
    return val
