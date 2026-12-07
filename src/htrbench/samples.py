"""JSONL sample-file loading shared by the benchmark slices."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast


class SamplesError(Exception):
    """Raised when a sample file cannot be read or has no matching entries."""


def read_sample_file(path: str | Path, *, split: str, level: str) -> list[dict[str, Any]]:
    """Read a JSONL sample file and keep matching entries in file order."""
    sample_path = Path(path)
    try:
        is_file = sample_path.is_file()
    except OSError as exc:
        raise SamplesError(
            f"cannot read sample file '{sample_path}': {exc.strerror or exc}"
        ) from exc
    if not is_file:
        raise SamplesError(f"sample file not found: '{sample_path}'")

    entries: list[dict[str, Any]] = []
    try:
        with sample_path.open("r", encoding="utf-8") as handle:
            for line_number, raw in enumerate(handle, start=1):
                line = raw.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise SamplesError(
                        f"invalid JSON on line {line_number} of sample file '{sample_path}'"
                    ) from exc
                if not isinstance(entry, dict):
                    raise SamplesError(
                        f"line {line_number} of sample file '{sample_path}' is not an object"
                    )
                entries.append(cast("dict[str, Any]", entry))
    except OSError as exc:
        raise SamplesError(
            f"cannot read sample file '{sample_path}': {exc.strerror or exc}"
        ) from exc

    matching = [
        entry for entry in entries if entry.get("split") == split and entry.get("level") == level
    ]
    if not matching:
        raise SamplesError(
            f"sample file '{sample_path}' has no entries for split '{split}' and level '{level}'"
        )
    return matching


__all__ = ["SamplesError", "read_sample_file"]
