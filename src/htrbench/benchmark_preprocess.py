"""Benchmark-facing preprocessing variants applied in memory before inference.

The benchmark ablation (ADR 0008) exposes ``none``, ``basic`` and ``complete``.
The last one is the existing ``full`` transform from :mod:`htrbench.preprocess`;
only the public benchmark name differs.
"""

from __future__ import annotations

import hashlib
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt

from htrbench.cost import summarize_timings
from htrbench.preprocess import preprocess_image

VARIANTS = ("none", "basic", "complete")
TRANSFORM_VERSION = "1"

_CANONICAL = {"none": "none", "basic": "basic", "complete": "full"}
_LEVELS = {
    "words": "line",
    "lines": "line",
    "paragraphs": "paragraph",
    "pages": "page",
}
_PREPROCESS_MODULE = Path(__file__).with_name("preprocess.py")


class BenchmarkPreprocessError(Exception):
    """Raised when a benchmark preprocessing variant cannot be applied."""


@dataclass(frozen=True)
class PreparedImage:
    """Source handed to the model plus the preprocessing time it took."""

    source: Path | npt.NDArray[np.uint8]
    seconds: float


def canonical_variant(variant: str) -> str:
    """Validate a benchmark variant and map it to the ``preprocess`` name."""
    try:
        return _CANONICAL[variant]
    except KeyError:
        allowed = ", ".join(VARIANTS)
        raise BenchmarkPreprocessError(
            f"unknown benchmark preprocessing variant '{variant}'; expected one of: {allowed}"
        ) from None


def application_level(level: str) -> str:
    """Map a dataset level to the image region the variant is applied to."""
    try:
        return _LEVELS[level]
    except KeyError:
        allowed = ", ".join(_LEVELS)
        raise BenchmarkPreprocessError(
            f"unknown benchmark level '{level}'; expected one of: {allowed}"
        ) from None


def transform_sha256(variant: str) -> str:
    """Stable hash of the benchmark variant plus the shared transform source."""
    canonical_variant(variant)
    digest = hashlib.sha256()
    digest.update(variant.encode("utf-8"))
    digest.update(b"\0")
    digest.update(TRANSFORM_VERSION.encode("utf-8"))
    digest.update(b"\0")
    digest.update(_PREPROCESS_MODULE.read_bytes())
    return digest.hexdigest()


def prepare_image(path: str | Path, variant: str) -> PreparedImage:
    """Apply a variant in memory, returning the model source and its timing."""
    canonical = canonical_variant(variant)
    source_path = Path(path)
    if canonical == "none":
        return PreparedImage(source=source_path, seconds=0.0)

    start = time.perf_counter()
    decoded = cv2.imread(str(source_path), cv2.IMREAD_COLOR)
    if decoded is None:
        raise BenchmarkPreprocessError(f"cannot decode image '{source_path}'")
    image = np.asarray(decoded, dtype=np.uint8)
    processed = preprocess_image(image, canonical)
    if processed.ndim == 2:
        processed = np.asarray(cv2.cvtColor(processed, cv2.COLOR_GRAY2BGR), dtype=np.uint8)
    seconds = time.perf_counter() - start
    return PreparedImage(source=np.asarray(processed, dtype=np.uint8), seconds=seconds)


def summarize_seconds(seconds: Sequence[float]) -> dict[str, float | int]:
    """JSON-safe preprocessing timing summary; empty input returns zeros."""
    values = [float(value) for value in seconds]
    samples = len(values)
    if samples == 0:
        return {
            "samples": 0,
            "total_seconds": 0.0,
            "seconds_per_image": 0.0,
            "p50_seconds": 0.0,
            "p95_seconds": 0.0,
        }
    total = sum(values)
    return {
        "samples": samples,
        "total_seconds": total,
        "seconds_per_image": total / samples,
        "p50_seconds": _percentile(values, 0.5),
        "p95_seconds": _percentile(values, 0.95),
    }


def summarize_latencies(seconds: Sequence[float]) -> dict[str, float | int]:
    """JSON-safe latency summary, including the model-only mean."""
    values = [float(value) for value in seconds]
    samples = len(values)
    if samples == 0:
        return {
            "p50_seconds": 0.0,
            "p95_seconds": 0.0,
            "samples": 0,
            "total_seconds": 0.0,
            "throughput_images_per_second": 0.0,
            "mean_seconds": 0.0,
        }
    total = sum(values)
    mean = total / samples
    if total <= 0.0:
        return {
            "p50_seconds": _percentile(values, 0.5),
            "p95_seconds": _percentile(values, 0.95),
            "samples": samples,
            "total_seconds": total,
            "throughput_images_per_second": 0.0,
            "mean_seconds": mean,
        }
    timings = summarize_timings(values)
    return {
        "p50_seconds": timings.p50_seconds,
        "p95_seconds": timings.p95_seconds,
        "samples": timings.samples,
        "total_seconds": timings.total_seconds,
        "throughput_images_per_second": timings.throughput_images_per_second,
        "mean_seconds": mean,
    }


def manifest_block(
    variant: str, level: str, preprocess_timing: dict[str, float | int]
) -> dict[str, object]:
    """The manifest record proving which transform ran and what it cost."""
    return {
        "variant": variant,
        "application_level": application_level(level),
        "transform_version": TRANSFORM_VERSION,
        "transform_sha256": transform_sha256(variant),
        "timing": preprocess_timing,
    }


def _percentile(values: Sequence[float], quantile: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * weight


__all__ = [
    "TRANSFORM_VERSION",
    "VARIANTS",
    "BenchmarkPreprocessError",
    "PreparedImage",
    "application_level",
    "canonical_variant",
    "manifest_block",
    "prepare_image",
    "summarize_latencies",
    "summarize_seconds",
    "transform_sha256",
]
