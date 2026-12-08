"""Parity smoke between the paddleocr ``paddle`` and ``transformers`` engines.

The smoke transcribes the same word and line crops with both engines and
compares the raw strings. Any difference is reported in ``parity.json``; a full
match is the contract that keeps the v1 PaddleOCR numbers comparable across the
engine switch.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

from htrbench.dataset import _write_text_atomic
from htrbench.paddle import (
    _DEFAULT_SAMPLES,
    _DEFAULT_SEED,
    _REC_CHECKPOINT,
    ALLOWED_ENGINES,
    DEFAULT_ENGINE,
    BenchmarkError,
    _read_index,
    _sample_id,
    _select_entries,
    build_engine,
    paddleocr_version,
)

_PARITY_LEVELS = ("words", "lines")
_PARITY_ENGINES = ("paddle", DEFAULT_ENGINE)
_DEFAULT_DEVICE = "auto"
_PARITY_COMMAND = "paddle-parity"


class ParityError(Exception):
    """Raised when a parity smoke cannot be performed or is invalid."""


class _Transcriber(Protocol):
    def transcribe(self, image_path: Path) -> str: ...


@dataclass(frozen=True)
class ParityEntry:
    """One crop compared across both engines."""

    sample_id: str
    level: str
    paddle: str
    transformers: str
    match: bool


@dataclass(frozen=True)
class ParityResult:
    """Outcome of a ``paddle-parity`` run."""

    total: int
    matched: int
    entries: tuple[ParityEntry, ...]
    levels: tuple[str, ...]
    output: Path


def run_parity(
    index_path: str | Path,
    root: str | Path,
    output_dir: str | Path,
    *,
    levels: Sequence[str] = _PARITY_LEVELS,
    samples: int = _DEFAULT_SAMPLES,
    seed: int = _DEFAULT_SEED,
    device: str = _DEFAULT_DEVICE,
    checkpoint: str = _REC_CHECKPOINT,
    transcribers: Mapping[str, _Transcriber] | None = None,
) -> ParityResult:
    """Compare the ``paddle`` and ``transformers`` engines on word/line crops."""
    requested_levels = tuple(levels)
    if not requested_levels:
        raise ParityError("at least one level is required")
    unsupported = [level for level in requested_levels if level not in _PARITY_LEVELS]
    if unsupported:
        allowed = ", ".join(repr(value) for value in _PARITY_LEVELS)
        raise ParityError(
            f"unsupported level {unsupported[0]!r} in parity; expected one of: {allowed}"
        )
    if samples < 1:
        raise ParityError("samples must be at least 1")

    index = Path(index_path)
    root_path = Path(root)
    output = Path(output_dir)
    if not root_path.is_dir():
        raise ParityError(f"dataset root not found: '{root_path}'")
    try:
        entries = _read_index(index)
    except BenchmarkError as exc:
        raise ParityError(str(exc)) from exc

    selected: list[dict[str, Any]] = []
    for level in requested_levels:
        try:
            selected.extend(
                _select_entries(entries, split="test", level=level, samples=samples, seed=seed)
            )
        except BenchmarkError as exc:
            raise ParityError(str(exc)) from exc

    engines = _resolve_engines(
        transcribers,
        level=requested_levels[0],
        checkpoint=checkpoint,
        device=device,
    )

    parity_entries: list[ParityEntry] = []
    by_level: dict[str, dict[str, int]] = {
        level: {"total": 0, "matched": 0} for level in requested_levels
    }
    matched = 0
    for entry in selected:
        sample_id = _sample_id(entry)
        level = str(entry.get("level", ""))
        image = root_path / str(entry.get("image", ""))
        if not image.is_file():
            raise ParityError(f"image not found: '{image}'")
        paddle_text = engines["paddle"].transcribe(image)
        transformers_text = engines["transformers"].transcribe(image)
        is_match = paddle_text == transformers_text
        matched += int(is_match)
        parity_entries.append(
            ParityEntry(
                sample_id=sample_id,
                level=level,
                paddle=paddle_text,
                transformers=transformers_text,
                match=is_match,
            )
        )
        stats = by_level.setdefault(level, {"total": 0, "matched": 0})
        stats["total"] += 1
        stats["matched"] += int(is_match)

    total = len(parity_entries)
    report: dict[str, Any] = {
        "command": _PARITY_COMMAND,
        "engines": list(_PARITY_ENGINES),
        "levels": list(requested_levels),
        "device": device,
        "seed": seed,
        "samples": samples,
        "checkpoint": checkpoint,
        "paddleocr_version": paddleocr_version(),
        "counts": {"total": total, "matched": matched, "mismatched": total - matched},
        "match": matched == total,
        "by_level": by_level,
        "entries": [asdict(entry) for entry in parity_entries],
    }
    output.mkdir(parents=True, exist_ok=True)
    _write_text_atomic(
        output / "parity.json",
        json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True) + "\n",
    )

    return ParityResult(
        total=total,
        matched=matched,
        entries=tuple(parity_entries),
        levels=requested_levels,
        output=output,
    )


def _resolve_engines(
    transcribers: Mapping[str, _Transcriber] | None,
    *,
    level: str,
    checkpoint: str,
    device: str,
) -> dict[str, _Transcriber]:
    provided = dict(transcribers or {})
    engines: dict[str, _Transcriber] = {}
    for name in _PARITY_ENGINES:
        if name not in ALLOWED_ENGINES:
            allowed = ", ".join(repr(value) for value in ALLOWED_ENGINES)
            raise ParityError(f"unsupported engine {name!r}; expected one of: {allowed}")
        transcriber = provided.get(name)
        if transcriber is None:
            try:
                transcriber = build_engine(
                    level,
                    checkpoint=checkpoint,
                    pipeline=False,
                    device=device,
                    engine=name,
                )
            except BenchmarkError as exc:
                raise ParityError(str(exc)) from exc
        engines[name] = transcriber
    return engines


__all__ = [
    "ParityEntry",
    "ParityError",
    "ParityResult",
    "run_parity",
]
