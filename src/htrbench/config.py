"""YAML config loading and validation."""

from pathlib import Path
from typing import Any


class ConfigError(Exception):
    """Raised when a config file is missing, malformed, or invalid."""


def load_config(path: str | Path) -> dict[str, Any]:
    """Load and validate a YAML experiment config."""
    raise NotImplementedError("config loading is not implemented yet")
