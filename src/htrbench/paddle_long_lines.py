"""Long-line diagnostic for the PaddleOCR recognizer (issue #48).

The diagnostic samples the longest test-split lines, transcribes each of them
with several recognizer widths (``320``, ``640``, ``1280`` and a per-image
``dynamic`` width) and reports CER plus the prediction/reference ratio per size
bucket. It always runs on the ``transformers`` engine and writes ``report.json``
and ``report.md`` inside ``--output`` only.
"""

from __future__ import annotations

import json
import math
import random
import statistics
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

import cv2

from htrbench.dataset import _write_text_atomic
from htrbench.metrics import score
from htrbench.provenance import current_commit

_COMMAND = "paddle-long-lines"
_ENGINE = "transformers"
_SPLIT = "test"
_LEVEL = "lines"
_DEFAULT_SAMPLES = 50
_DEFAULT_MIN_CHARS = 120
_DEFAULT_SEED = 42
_DEFAULT_DEVICE = "cpu"
_DEFAULT_CHECKPOINT = "PP-OCRv6_medium_rec"

_DYNAMIC = "dynamic"
_CHANNELS = 3
_HEIGHT = 48
_MIN_WIDTH = 320
_MAX_WIDTH = 1280
_WIDTH_ALIGNMENT = 32


class LongLineError(Exception):
    """Raised when the long-line diagnostic cannot be performed or is invalid."""


@dataclass(frozen=True)
class SizeBucket:
    """One fixed long-line reference-length range."""

    label: str
    minimum: int
    maximum: int | None


SIZE_BUCKETS = (
    SizeBucket("120-139", 120, 139),
    SizeBucket("140-159", 140, 159),
    SizeBucket("160+", 160, None),
)

DEFAULT_WIDTHS = ("320", "640", "1280", "dynamic")


class _Transcriber(Protocol):
    def transcribe(self, image_path: Path) -> str: ...


@dataclass(frozen=True)
class _ScoredEntry:
    sample_id: str
    reference: str
    prediction: str
    cer: float
    prediction_ratio: float
    input_shape: tuple[int, int, int]


@dataclass(frozen=True)
class LongLineResult:
    """Outcome of a successful ``paddle-long-lines`` run."""

    widths: tuple[str, ...]
    samples: int
    output: Path
    report: Path
    report_markdown: Path


def run_long_lines(
    index_path: str | Path,
    root: str | Path,
    output_dir: str | Path,
    *,
    widths: Sequence[str] = DEFAULT_WIDTHS,
    samples: int = _DEFAULT_SAMPLES,
    min_chars: int = _DEFAULT_MIN_CHARS,
    seed: int = _DEFAULT_SEED,
    device: str = _DEFAULT_DEVICE,
    checkpoint: str = _DEFAULT_CHECKPOINT,
    recognizer_factory: Callable[[tuple[int, int, int]], _Transcriber] | None = None,
) -> LongLineResult:
    """Transcribe long test-split lines at each width and write the report."""
    requested = tuple(widths)
    _validate_parameters(requested, samples=samples, min_chars=min_chars)

    index = Path(index_path)
    root_path = Path(root)
    output = Path(output_dir)
    if not index.is_file():
        raise LongLineError(f"index not found: '{index}'")
    if not root_path.is_dir():
        raise LongLineError(f"dataset root not found: '{root_path}'")

    from htrbench.paddle import BenchmarkError, _read_index, _sample_id

    try:
        entries = _read_index(index)
    except BenchmarkError as exc:
        raise LongLineError(str(exc)) from exc

    pool = [
        entry
        for entry in entries
        if entry.get("split") == _SPLIT
        and entry.get("level") == _LEVEL
        and len(str(entry.get("text", ""))) >= min_chars
    ]
    if not pool:
        raise LongLineError(
            f"no test-split lines with at least {min_chars} characters in '{index}'"
        )
    selected = pool if len(pool) <= samples else random.Random(seed).sample(pool, samples)

    factory = recognizer_factory
    if factory is None:
        factory = _default_factory(device=device, checkpoint=checkpoint)

    results = {
        label: _section(_evaluate_width(label, selected, root_path, factory, _sample_id))
        for label in requested
    }

    report: dict[str, Any] = {
        "command": _COMMAND,
        "engine": _ENGINE,
        "checkpoint": checkpoint,
        "commit": current_commit(),
        "device": device,
        "seed": seed,
        "min_chars": min_chars,
        "samples": len(selected),
        "widths": list(requested),
        "buckets": {
            bucket.label: {"min": bucket.minimum, "max": bucket.maximum} for bucket in SIZE_BUCKETS
        },
        "results": results,
    }

    report_path = output / "report.json"
    markdown_path = output / "report.md"
    _write_text_atomic(
        report_path,
        json.dumps(report, allow_nan=False, sort_keys=True, indent=2) + "\n",
    )
    _write_text_atomic(markdown_path, _render_markdown(report))

    return LongLineResult(
        widths=requested,
        samples=len(selected),
        output=output,
        report=report_path,
        report_markdown=markdown_path,
    )


def _validate_parameters(widths: Sequence[str], *, samples: int, min_chars: int) -> None:
    if samples < 1:
        raise LongLineError("samples must be at least 1")
    if min_chars < 1:
        raise LongLineError("min_chars must be at least 1")
    if not widths:
        raise LongLineError("at least one width is required")
    for label in widths:
        _parse_width(label)


def _parse_width(label: str) -> int | None:
    """Return the numeric width, or ``None`` for the ``dynamic`` label."""
    if label == _DYNAMIC:
        return None
    if not label.isdigit():
        raise LongLineError(
            f"invalid width {label!r}; expected 'dynamic' or a positive integer"
        )
    value = int(label)
    if value <= 0:
        raise LongLineError(
            f"invalid width {label!r}; expected 'dynamic' or a positive integer"
        )
    return value


def _default_factory(
    *, device: str, checkpoint: str
) -> Callable[[tuple[int, int, int]], _Transcriber]:
    def factory(input_shape: tuple[int, int, int]) -> _Transcriber:
        from htrbench.paddle import build_engine

        return build_engine(
            _LEVEL,
            checkpoint=checkpoint,
            pipeline=False,
            device=device,
            engine=_ENGINE,
            input_shape=input_shape,
        )

    return factory


def _evaluate_width(
    label: str,
    selected: Sequence[dict[str, Any]],
    root_path: Path,
    factory: Callable[[tuple[int, int, int]], _Transcriber],
    sample_id_of: Callable[[dict[str, Any]], str],
) -> list[_ScoredEntry]:
    parsed = _parse_width(label)
    records: list[_ScoredEntry] = []

    if parsed is None:
        cache: dict[tuple[int, int, int], _Transcriber] = {}
        for entry in selected:
            image = _entry_image(entry, root_path)
            width, height = _image_size(image)
            shape = (_CHANNELS, _HEIGHT, _derived_width(width, height))
            recognizer = cache.get(shape)
            if recognizer is None:
                recognizer = factory(shape)
                cache[shape] = recognizer
            records.append(
                _transcribe_entry(entry, image, recognizer, shape, sample_id_of)
            )
        return records

    shape = (_CHANNELS, _HEIGHT, parsed)
    recognizer = factory(shape)
    for entry in selected:
        image = _entry_image(entry, root_path)
        records.append(_transcribe_entry(entry, image, recognizer, shape, sample_id_of))
    return records


def _entry_image(entry: dict[str, Any], root_path: Path) -> Path:
    image = root_path / str(entry.get("image", ""))
    if not image.is_file():
        raise LongLineError(f"image not found: '{image}'")
    return image


def _image_size(path: Path) -> tuple[int, int]:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise LongLineError(f"cannot read image: '{path}'")
    height, width = image.shape[:2]
    if width <= 0 or height <= 0:
        raise LongLineError(f"image has an empty dimension: '{path}'")
    return int(width), int(height)


def _derived_width(image_width: int, image_height: int) -> int:
    target = math.ceil(_HEIGHT * image_width / image_height)
    aligned = math.ceil(target / _WIDTH_ALIGNMENT) * _WIDTH_ALIGNMENT
    return max(_MIN_WIDTH, min(_MAX_WIDTH, aligned))


def _transcribe_entry(
    entry: dict[str, Any],
    image: Path,
    recognizer: _Transcriber,
    shape: tuple[int, int, int],
    sample_id_of: Callable[[dict[str, Any]], str],
) -> _ScoredEntry:
    reference = str(entry.get("text", ""))
    prediction = recognizer.transcribe(image)
    return _ScoredEntry(
        sample_id=sample_id_of(entry),
        reference=reference,
        prediction=prediction,
        cer=score(reference, prediction).cer,
        prediction_ratio=len(prediction) / len(reference),
        input_shape=shape,
    )


def _section(records: list[_ScoredEntry]) -> dict[str, Any]:
    cers = [record.cer for record in records]
    ratios = [record.prediction_ratio for record in records]
    buckets: dict[str, Any] = {
        bucket.label: _bucket_stats(
            [record for record in records if _in_bucket(bucket, len(record.reference))]
        )
        for bucket in SIZE_BUCKETS
    }
    return {
        "count": len(records),
        "cer_median": statistics.median(cers),
        "cer_mean": statistics.fmean(cers),
        "prediction_ratio_median": statistics.median(ratios),
        "prediction_ratio_mean": statistics.fmean(ratios),
        "buckets": buckets,
        "entries": [asdict(record) for record in records],
    }


def _in_bucket(bucket: SizeBucket, length: int) -> bool:
    if length < bucket.minimum:
        return False
    return bucket.maximum is None or length <= bucket.maximum


def _bucket_stats(records: list[_ScoredEntry]) -> dict[str, Any] | None:
    if not records:
        return None
    cers = [record.cer for record in records]
    ratios = [record.prediction_ratio for record in records]
    return {
        "count": len(records),
        "cer_median": statistics.median(cers),
        "cer_mean": statistics.fmean(cers),
        "prediction_ratio_median": statistics.median(ratios),
        "prediction_ratio_mean": statistics.fmean(ratios),
    }


def _render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Diagnóstico de linha longa (PaddleOCR)",
        "",
        "| Largura | Faixa | n | CER mediana | Razão mediana |",
        "| --- | --- | --- | --- | --- |",
    ]
    for label in report["widths"]:
        section = report["results"][label]
        for bucket in SIZE_BUCKETS:
            stats = section["buckets"][bucket.label]
            if stats is None:
                lines.append(f"| {label} | {bucket.label} | 0 | — | — |")
            else:
                lines.append(
                    f"| {label} | {bucket.label} | {stats['count']} | "
                    f"{_format(stats['cer_median'])} | "
                    f"{_format(stats['prediction_ratio_median'])} |"
                )
    return "\n".join(lines) + "\n"


def _format(value: float) -> str:
    return f"{value:.3f}"


__all__ = [
    "DEFAULT_WIDTHS",
    "SIZE_BUCKETS",
    "LongLineError",
    "LongLineResult",
    "SizeBucket",
    "run_long_lines",
]
