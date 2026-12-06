"""YAML config loading and validation."""

from pathlib import Path
from typing import Any, cast

import yaml

_REQUIRED_KEYS = ("name", "seed", "models")
_ALLOWED_KEYS = frozenset((*_REQUIRED_KEYS, "metrics", "description"))


class ConfigError(Exception):
    """Raised when a config file is missing, malformed, or invalid."""


def load_config(path: str | Path) -> dict[str, Any]:
    """Load and validate a YAML experiment config."""
    config_path = Path(path)
    try:
        text = config_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"cannot read config file '{config_path}': {exc}") from exc

    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML in '{config_path}': {exc}") from exc

    if not isinstance(data, dict):
        raise ConfigError(
            f"config root must be a mapping, got {type(data).__name__}"
        )

    _validate(data)
    return cast("dict[str, Any]", data)


def _validate(data: dict[Any, Any]) -> None:
    for key in _REQUIRED_KEYS:
        if key not in data:
            raise ConfigError(f"missing required key '{key}'")

    for key in data:
        if key not in _ALLOWED_KEYS:
            raise ConfigError(f"unknown key '{key}'")

    name = data["name"]
    if not isinstance(name, str) or not name.strip():
        raise ConfigError("key 'name' must be a non-empty string")

    seed = data["seed"]
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ConfigError("key 'seed' must be an integer")

    _validate_string_list(data, "models")
    if "metrics" in data:
        _validate_string_list(data, "metrics")
    if "description" in data:
        description = data["description"]
        if not isinstance(description, str) or not description.strip():
            raise ConfigError("key 'description' must be a non-empty string")


def _validate_string_list(data: dict[Any, Any], key: str) -> None:
    value = data[key]
    if not isinstance(value, list) or not value:
        raise ConfigError(f"key '{key}' must be a non-empty list of strings")
    if not all(isinstance(item, str) for item in value):
        raise ConfigError(f"key '{key}' must contain only strings")
