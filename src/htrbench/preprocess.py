"""Configurable preprocessing variants for BRESSAY pages."""

from __future__ import annotations

import base64
import html
import json
import math
import os
import random
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt

from htrbench.dataset import _write_text_atomic

VARIANTS = ("none", "basic", "full")

_IMAGE_SUFFIX = ".png"
_CLAHE_CLIP_LIMIT = 2.0
_CLAHE_TILE_GRID = (8, 8)
_DESKEW_MAX_ANGLE = 20.0
_DESKEW_LIMIT = 10.0
_DESKEW_MIN_ANGLE = 0.1
_HOUGH_THRESHOLD = 30
_HOUGH_MIN_LINE_DIVISOR = 4
_HOUGH_MAX_GAP = 5
_CANNY_LOW = 50
_CANNY_HIGH = 150
_LINE_KERNEL_DIVISOR = 3
_LINE_KERNEL_MIN = 20
_LINE_DILATE_SIZE = 3
_BACKGROUND_KERNEL = 21
_SAUVOLA_WINDOW = 31
_SAUVOLA_K = 0.2
_SAUVOLA_R = 128.0


class PreprocessError(Exception):
    """Raised when preprocessing cannot be performed or is invalid."""


@dataclass(frozen=True)
class PreprocessResult:
    """Outcome of a successful ``preprocess apply``."""

    variant: str
    images: int
    output: Path
    seconds_per_image: float


@dataclass(frozen=True)
class ReportResult:
    """Outcome of a successful ``preprocess report``."""

    images: int
    output: Path
    report: Path
    timings: dict[str, float]


def preprocess_image(image: npt.NDArray[np.uint8], variant: str) -> npt.NDArray[np.uint8]:
    """Apply one preprocessing variant to an in-memory image."""
    _check_variant(variant)
    _check_image(image)
    if variant == "none":
        return image

    gray = _to_grayscale(image)
    processed = _apply_clahe(gray)
    processed = _deskew(processed)
    if variant == "basic":
        return processed
    return _binarize(_remove_ruled_lines(processed))


def preprocess_png(data: bytes, variant: str) -> bytes:
    """Apply a variant to PNG bytes and return deterministic PNG bytes."""
    _check_variant(variant)
    decoded = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if decoded is None:
        raise PreprocessError("cannot decode input data as an image")
    image = np.asarray(decoded).astype(np.uint8, copy=False)
    processed = preprocess_image(image, variant)
    ok, encoded = cv2.imencode(_IMAGE_SUFFIX, processed)
    if not ok:
        raise PreprocessError(f"cannot encode processed image as {_IMAGE_SUFFIX}")
    return bytes(encoded.tobytes())


def run_preprocess(
    index_path: str | Path,
    root: str | Path,
    output_dir: str | Path,
    *,
    variant: str,
    seed: int = 42,
    samples: int = 12,
    split: str = "test",
    level: str = "lines",
) -> PreprocessResult:
    """Preprocess sampled images with one variant and write a manifest."""
    _check_variant(variant)
    _check_samples(samples)
    index = Path(index_path)
    root_path = Path(root)
    output = Path(output_dir)

    entries = _read_index(index)
    _check_root(root_path)
    selected = _select_entries(entries, split=split, level=level, samples=samples, seed=seed)

    latencies: list[float] = []
    for entry in selected:
        sample_id, data = _load_sample(entry, root_path)
        start = time.perf_counter()
        processed = preprocess_png(data, variant)
        latencies.append(time.perf_counter() - start)
        _write_bytes_atomic(output / "images" / f"{sample_id}{_IMAGE_SUFFIX}", processed)

    timing = _timing_summary(latencies)
    manifest: dict[str, Any] = {
        "command": "preprocess",
        "mode": "apply",
        "images": len(selected),
        "split": split,
        "level": level,
        "seed": seed,
        "preprocess": {
            "variant": variant,
            "split": split,
            "level": level,
            "seed": seed,
            "samples": len(selected),
        },
        "timing": {"preprocess": timing, "model": "N/A"},
    }
    _write_manifest(output / "manifest.json", manifest)
    return PreprocessResult(
        variant=variant,
        images=len(selected),
        output=output,
        seconds_per_image=float(timing["seconds_per_image"]),
    )


def run_report(
    index_path: str | Path,
    root: str | Path,
    output_dir: str | Path,
    *,
    seed: int = 42,
    samples: int = 12,
    split: str = "test",
    level: str = "lines",
) -> ReportResult:
    """Render a self-contained visual report of original and variant images."""
    _check_samples(samples)
    index = Path(index_path)
    root_path = Path(root)
    output = Path(output_dir)

    entries = _read_index(index)
    _check_root(root_path)
    selected = _select_entries(entries, split=split, level=level, samples=samples, seed=seed)

    latencies: dict[str, list[float]] = {variant: [] for variant in VARIANTS}
    rows: list[tuple[str, bytes, dict[str, bytes]]] = []
    for entry in selected:
        sample_id, data = _load_sample(entry, root_path)
        variant_pngs: dict[str, bytes] = {}
        for variant in VARIANTS:
            start = time.perf_counter()
            processed = preprocess_png(data, variant)
            latencies[variant].append(time.perf_counter() - start)
            _write_bytes_atomic(output / variant / f"{sample_id}{_IMAGE_SUFFIX}", processed)
            variant_pngs[variant] = processed
        rows.append((sample_id, data, variant_pngs))

    summaries = {variant: _timing_summary(latencies[variant]) for variant in VARIANTS}
    report_path = output / "report.html"
    _write_text_atomic(report_path, _render_report(rows))

    timing: dict[str, Any] = {variant: summaries[variant] for variant in VARIANTS}
    timing["model"] = "N/A"
    manifest: dict[str, Any] = {
        "command": "preprocess",
        "mode": "report",
        "images": len(selected),
        "split": split,
        "level": level,
        "seed": seed,
        "preprocess": {
            "variants": list(VARIANTS),
            "split": split,
            "level": level,
            "seed": seed,
            "samples": len(selected),
        },
        "timing": timing,
    }
    _write_manifest(output / "manifest.json", manifest)
    return ReportResult(
        images=len(selected),
        output=output,
        report=report_path,
        timings={variant: float(summaries[variant]["seconds_per_image"]) for variant in VARIANTS},
    )


def _check_variant(variant: str) -> None:
    if variant not in VARIANTS:
        allowed = ", ".join(VARIANTS)
        raise PreprocessError(
            f"unknown preprocessing variant '{variant}'; expected one of: {allowed}"
        )


def _check_image(image: npt.NDArray[np.uint8]) -> None:
    if not isinstance(image, np.ndarray):
        raise PreprocessError(f"image must be a numpy array, got {type(image).__name__}")
    if image.dtype != np.uint8:
        raise PreprocessError(f"image dtype must be uint8, got {image.dtype}")
    if image.ndim not in (2, 3):
        raise PreprocessError(f"image must be 2-D or 3-D, got {image.ndim} dimensions")


def _check_samples(samples: int) -> None:
    if samples < 1:
        raise PreprocessError(f"samples must be at least 1, got {samples}")


def _check_root(root: Path) -> None:
    try:
        is_dir = root.is_dir()
    except OSError as exc:
        raise PreprocessError(f"cannot read dataset root '{root}': {exc.strerror or exc}") from exc
    if not is_dir:
        raise PreprocessError(f"dataset root not found: '{root}'")


def _to_grayscale(image: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
    if image.ndim == 2:
        return image
    channels = image.shape[2]
    if channels == 3:
        return np.asarray(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), dtype=np.uint8)
    if channels == 4:
        return np.asarray(cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY), dtype=np.uint8)
    raise PreprocessError(f"unsupported image with {channels} channels")


def _apply_clahe(gray: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
    clahe = cv2.createCLAHE(clipLimit=_CLAHE_CLIP_LIMIT, tileGridSize=_CLAHE_TILE_GRID)
    return np.asarray(clahe.apply(gray), dtype=np.uint8)


def _deskew(gray: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
    height, width = gray.shape
    edges = cv2.Canny(gray, _CANNY_LOW, _CANNY_HIGH, apertureSize=3)
    segments = cv2.HoughLinesP(
        edges,
        1,
        math.pi / 180.0,
        threshold=_HOUGH_THRESHOLD,
        minLineLength=max(_LINE_KERNEL_MIN, width // _HOUGH_MIN_LINE_DIVISOR),
        maxLineGap=_HOUGH_MAX_GAP,
    )
    if segments is None:
        return gray
    angle = _estimate_angle(np.asarray(segments, dtype=np.int32).reshape(-1, 4))
    if angle is None or abs(angle) < _DESKEW_MIN_ANGLE:
        return gray

    bounded = max(-_DESKEW_LIMIT, min(_DESKEW_LIMIT, angle))
    center = (width / 2.0 - 0.5, height / 2.0 - 0.5)
    matrix = cv2.getRotationMatrix2D(center, bounded, 1.0)
    rotated = cv2.warpAffine(
        gray,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255,
    )
    return np.asarray(rotated, dtype=np.uint8)


def _estimate_angle(segments: npt.NDArray[np.int32]) -> float | None:
    angles: list[float] = []
    for x1, y1, x2, y2 in segments:
        delta_x = float(int(x2) - int(x1))
        delta_y = float(int(y2) - int(y1))
        if delta_x == 0.0:
            continue
        angle = math.degrees(math.atan2(delta_y, delta_x))
        if -_DESKEW_MAX_ANGLE <= angle <= _DESKEW_MAX_ANGLE:
            angles.append(angle)
    if not angles:
        return None
    return float(np.median(angles))


def _remove_ruled_lines(gray: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    height, width = gray.shape
    kernel_width = min(width, max(_LINE_KERNEL_MIN, width // _LINE_KERNEL_DIVISOR))
    kernel = np.ones((1, kernel_width), dtype=np.uint8)
    horizontal = cv2.morphologyEx(np.asarray(ink, dtype=np.uint8), cv2.MORPH_OPEN, kernel)
    line_mask = cv2.dilate(
        horizontal,
        np.ones((_LINE_DILATE_SIZE, _LINE_DILATE_SIZE), dtype=np.uint8),
        iterations=1,
    )
    background = cv2.medianBlur(gray, _BACKGROUND_KERNEL)
    cleaned = np.where(line_mask > 0, background, gray)
    return np.asarray(cleaned, dtype=np.uint8)


def _binarize(gray: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
    window = min(_SAUVOLA_WINDOW, min(gray.shape) | 1)
    values = gray.astype(np.float64)
    mean = cv2.boxFilter(values, -1, (window, window), normalize=True)
    mean_squares = cv2.boxFilter(values * values, -1, (window, window), normalize=True)
    variance = np.maximum(mean_squares - mean * mean, 0.0)
    threshold = mean * (1.0 + _SAUVOLA_K * (np.sqrt(variance) / _SAUVOLA_R - 1.0))
    binary = np.where(values > threshold, 255, 0)
    return np.asarray(binary, dtype=np.uint8)


def _read_index(index: Path) -> list[dict[str, Any]]:
    try:
        is_file = index.is_file()
    except OSError as exc:
        raise PreprocessError(f"cannot read index '{index}': {exc.strerror or exc}") from exc
    if not is_file:
        raise PreprocessError(f"index not found: '{index}'")

    entries: list[dict[str, Any]] = []
    try:
        with index.open("r", encoding="utf-8") as handle:
            for line_number, raw in enumerate(handle, start=1):
                line = raw.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise PreprocessError(
                        f"invalid JSON on line {line_number} of '{index}'"
                    ) from exc
                if not isinstance(entry, dict):
                    raise PreprocessError(f"line {line_number} of '{index}' is not an object")
                entries.append(entry)
    except OSError as exc:
        raise PreprocessError(f"cannot read index '{index}': {exc.strerror or exc}") from exc
    return entries


def _select_entries(
    entries: Sequence[dict[str, Any]],
    *,
    split: str,
    level: str,
    samples: int,
    seed: int,
) -> list[dict[str, Any]]:
    matching = [
        entry for entry in entries if entry.get("split") == split and entry.get("level") == level
    ]
    if not matching:
        raise PreprocessError(f"no index entries for split '{split}' and level '{level}'")
    if len(matching) <= samples:
        return matching
    return random.Random(seed).sample(matching, samples)


def _load_sample(entry: dict[str, Any], root: Path) -> tuple[str, bytes]:
    relative = entry.get("image")
    sample_id = entry.get("sample_id")
    if not isinstance(relative, str) or not relative:
        label = sample_id if isinstance(sample_id, str) else "unknown"
        raise PreprocessError(f"index entry for sample '{label}' has no image path")
    if not isinstance(sample_id, str) or not sample_id:
        sample_id = Path(relative).stem

    path = root / relative
    try:
        return sample_id, path.read_bytes()
    except OSError as exc:
        raise PreprocessError(
            f"cannot read image for sample '{sample_id}': '{path}': {exc.strerror or exc}"
        ) from exc


def _timing_summary(latencies: Sequence[float]) -> dict[str, Any]:
    total = float(sum(latencies))
    return {
        "total_seconds": total,
        "seconds_per_image": total / len(latencies),
        "p50_seconds": _percentile(latencies, 0.5),
        "p95_seconds": _percentile(latencies, 0.95),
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


def _render_report(rows: Sequence[tuple[str, bytes, dict[str, bytes]]]) -> str:
    headers = ("Original", "Sem", "Básico", "Completo")
    parts = [
        "<!DOCTYPE html>",
        '<html lang="pt-BR">',
        "<head>",
        '<meta charset="utf-8">',
        "<title>Pré-processamento — htrbench</title>",
        "<style>",
        "body { font-family: sans-serif; margin: 1.5rem; }",
        "table { border-collapse: collapse; }",
        "th, td { border: 1px solid #ccc; padding: 0.4rem; text-align: center; }",
        "img { max-width: 240px; image-rendering: pixelated; }",
        "</style>",
        "</head>",
        "<body>",
        "<h1>Pré-processamento: original e variantes</h1>",
        "<table>",
        "<thead><tr>",
    ]
    parts.extend(f"<th>{header}</th>" for header in headers)
    parts.extend(["</tr></thead>", "<tbody>"])
    for sample_id, original, variant_pngs in rows:
        label = html.escape(sample_id, quote=True)
        cells = [f'<img alt="{label}" src="{_data_uri(original)}">']
        cells.extend(
            f'<img alt="{label} ({variant})" src="{_data_uri(variant_pngs[variant])}">'
            for variant in VARIANTS
        )
        parts.append("<tr>" + "".join(f"<td>{cell}</td>" for cell in cells) + "</tr>")
    parts.extend(["</tbody>", "</table>", "</body>", "</html>", ""])
    return "\n".join(parts)


def _data_uri(data: bytes) -> str:
    encoded = base64.b64encode(data).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    text = (
        json.dumps(manifest, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True) + "\n"
    )
    _write_text_atomic(path, text)


def _write_bytes_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".part")
    temp_path = Path(temp_name)
    try:
        with os.fdopen(fd, "wb") as out:
            out.write(data)
        os.replace(temp_path, path)
    except BaseException:
        temp_path.unlink(missing_ok=True)
        raise


__all__ = [
    "VARIANTS",
    "PreprocessError",
    "PreprocessResult",
    "ReportResult",
    "preprocess_image",
    "preprocess_png",
    "run_preprocess",
    "run_report",
]
