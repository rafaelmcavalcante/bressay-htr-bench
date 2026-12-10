"""TrOCR benchmark slice: corrected, line-level inference only."""

from __future__ import annotations

import importlib
import json
import math
import random
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np
import numpy.typing as npt
import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]

from htrbench.benchmark_preprocess import (
    BenchmarkPreprocessError,
    canonical_variant,
    manifest_block,
    prepare_image,
    summarize_latencies,
    summarize_seconds,
)
from htrbench.cost import (
    CostConfig,
    CostError,
    HardwareInfo,
    Measurement,
    PowerSample,
    build_manifest,
    detect_hardware,
    gpu_memory_used_bytes,
    load_cost_config,
    sample_power_watts,
)
from htrbench.dataset import _write_text_atomic
from htrbench.layout import reading_order, warp_polygon
from htrbench.metrics import SampleMetrics, score
from htrbench.paddle import PREDICTION_COLUMNS, _lookup
from htrbench.provenance import current_commit
from htrbench.samples import SamplesError, read_sample_file

TROCR_CHECKPOINT = "microsoft/trocr-large-handwritten"
DETECTION_CHECKPOINT = "PP-OCRv6_medium_det"
IMAGE_SIZE = 384
MAX_LENGTH = 256
SUPPORTED_LEVELS = ("words", "lines", "paragraphs")
NOT_APPLICABLE_LEVELS = ("pages",)

_DEFAULT_SPLIT = "test"
_DEFAULT_SAMPLES = 20
_DEFAULT_SEED = 42
_LEGACY_MAX_LENGTH = 256
_NOT_APPLICABLE_REASON = (
    "TrOCR is a line-level recognizer; pages are not supported by this "
    "architecture. Paragraphs are only supported through the detector + TrOCR "
    "pipeline."
)

_COLUMN_TYPES: dict[str, pa.DataType] = {
    "sample_id": pa.string(),
    "page": pa.string(),
    "level": pa.string(),
    "split": pa.string(),
    "reference": pa.string(),
    "prediction": pa.string(),
    "status": pa.string(),
    "error": pa.string(),
    "em": pa.float64(),
    "em80": pa.float64(),
    "cer": pa.float64(),
    "wer": pa.float64(),
    "levenshtein": pa.int64(),
    "similarity": pa.float64(),
    "latency_seconds": pa.float64(),
}

_SCHEMA = pa.schema([(name, _COLUMN_TYPES[name]) for name in PREDICTION_COLUMNS])


class BenchmarkError(Exception):
    """Raised when a benchmark run cannot be performed or is invalid."""


class _Transcriber(Protocol):
    def transcribe(self, source: object) -> str: ...


@dataclass(frozen=True)
class BenchmarkResult:
    """Outcome of a successful ``benchmark`` run."""

    images: int
    ok: int
    errors: int
    output: Path
    parquet: Path
    not_applicable: int = 0


@dataclass(frozen=True)
class _Engine:
    mode: str
    config: dict[str, Any]
    run: Callable[[object], str]
    stats: dict[str, int] = field(default_factory=dict)

    def transcribe(self, source: object) -> str:
        return self.run(source)


def _import_paddleocr() -> Any:
    """Import paddleocr lazily so it stays an optional dependency."""
    return importlib.import_module("paddleocr")


def _import_transformers() -> Any:
    """Import transformers lazily so it stays an optional dependency."""
    return importlib.import_module("transformers")


def _import_torch() -> Any:
    """Import torch lazily so it stays an optional dependency."""
    return importlib.import_module("torch")


def preprocess_image(image: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
    """Letterbox an image into a square canvas, preserving its aspect ratio."""
    source = _to_bgr(image)
    height, width = source.shape[:2]
    if height < 1 or width < 1:
        raise BenchmarkError("cannot preprocess an empty image")

    scale = IMAGE_SIZE / max(height, width)
    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))
    resized = np.asarray(
        cv2.resize(source, (new_width, new_height), interpolation=interpolation),
        dtype=np.uint8,
    )

    canvas = np.full((IMAGE_SIZE, IMAGE_SIZE, 3), 255, dtype=np.uint8)
    top = (IMAGE_SIZE - new_height) // 2
    left = (IMAGE_SIZE - new_width) // 2
    canvas[top : top + new_height, left : left + new_width] = resized
    return canvas


def build_engine(
    device: str = "cpu",
    *,
    legacy: bool = False,
    checkpoint: str = TROCR_CHECKPOINT,
) -> _Engine:
    """Build the TrOCR line-level engine, or the previous defective config."""
    try:
        transformers = _import_transformers()
    except ImportError as exc:
        raise BenchmarkError(
            "transformers is not installed; install it with 'uv sync --group ml'"
        ) from exc
    try:
        torch = _import_torch()
    except ImportError as exc:
        raise BenchmarkError(
            "torch is not installed; install it with 'uv sync --group ml'"
        ) from exc

    processor = transformers.TrOCRProcessor.from_pretrained(checkpoint)
    model = transformers.VisionEncoderDecoderModel.from_pretrained(checkpoint)
    effective_device = _resolve_device(torch, device)
    model = _move_to(model, effective_device)

    config = _generation_config(legacy)
    stats: dict[str, int] = {"limit_reached": 0}

    return _Engine(
        mode="line",
        config=config,
        run=lambda path: _transcribe(
            processor, model, torch, path, config, effective_device, stats
        ),
        stats=stats,
    )


def run_benchmark(
    index_path: str | Path,
    root: str | Path,
    output_dir: str | Path,
    *,
    level: str = "lines",
    samples: int = _DEFAULT_SAMPLES,
    seed: int = _DEFAULT_SEED,
    device: str = "cpu",
    cost_config: str | Path,
    transcriber: _Transcriber | None = None,
    legacy: bool = False,
    baseline: str | Path | None = None,
    pipeline: bool = False,
    det_checkpoint: str | None = None,
    det_device: str | None = None,
    checkpoint: str = TROCR_CHECKPOINT,
    split: str = _DEFAULT_SPLIT,
    crops_per_page: float | None = None,
    paragraphs_per_page: float | None = None,
    samples_file: str | Path | None = None,
    preprocess_variant: str = "none",
) -> BenchmarkResult:
    """Run line-level predictions (or a paragraph detector+TrOCR pipeline)."""
    _validate_level(level)
    _validate_combination(level, pipeline)
    try:
        canonical_variant(preprocess_variant)
    except BenchmarkPreprocessError as exc:
        raise BenchmarkError(str(exc)) from exc
    if samples_file is None and samples < 1:
        raise BenchmarkError("samples must be at least 1")

    index = Path(index_path)
    root_path = Path(root)
    output = Path(output_dir)

    if samples_file is not None:
        try:
            selected = read_sample_file(samples_file, split=split, level=level)
        except SamplesError as exc:
            raise BenchmarkError(str(exc)) from exc
    else:
        entries = _read_index(index)
        selected = _select_entries(entries, split=split, level=level, samples=samples, seed=seed)

    try:
        config = load_cost_config(cost_config)
        hardware = detect_hardware(device)
    except CostError as exc:
        raise BenchmarkError(str(exc)) from exc

    engine_config = _generation_config(legacy)
    not_applicable = level in NOT_APPLICABLE_LEVELS
    if det_device is not None and not pipeline:
        raise BenchmarkError("det_device requires the paragraph pipeline")
    detector_checkpoint = (det_checkpoint or DETECTION_CHECKPOINT) if pipeline else None
    detector_device = (det_device or device) if pipeline else None

    rows: list[dict[str, Any]] = []
    latencies: list[float] = []
    combined_latencies: list[float] = []
    preprocess_seconds: list[float] = []
    power_samples: list[PowerSample] = []
    peak_vram: int | None = None
    ok = 0
    errors = 0
    na = 0
    limit_stats: dict[str, int] | None = None

    if not_applicable:
        workload_start = time.perf_counter()
        for entry in selected:
            na += 1
            rows.append(_not_applicable_row(entry))
        total_seconds = time.perf_counter() - workload_start
    else:
        if transcriber is not None:
            line_engine: _Transcriber = transcriber
        else:
            built_engine = build_engine(device=device, legacy=legacy, checkpoint=checkpoint)
            line_engine = built_engine
            engine_config = dict(built_engine.config)
            limit_stats = built_engine.stats
        if pipeline:
            assert detector_device is not None
            detector = _build_detector(detector_device, detector_checkpoint)
            engine: _Transcriber = _Engine(
                mode="pipeline",
                config=engine_config,
                run=lambda source: _paragraph_text(detector, line_engine, source),
            )
        else:
            engine = line_engine
        workload_start = time.perf_counter()
        if hardware.kind == "gpu":
            power_samples.append(
                PowerSample(timestamp_seconds=0.0, power_watts=_require_power_watts())
            )

        for entry in selected:
            sample_id = _sample_id(entry)
            image = root_path / str(entry.get("image", ""))
            preprocess_started = time.perf_counter()
            try:
                if not image.is_file():
                    raise FileNotFoundError(f"image not found: '{image}'")
                prepared = prepare_image(image, preprocess_variant)
            except Exception as exc:
                preprocess_elapsed = time.perf_counter() - preprocess_started
                preprocess_seconds.append(preprocess_elapsed)
                latencies.append(0.0)
                combined_latencies.append(preprocess_elapsed)
                errors += 1
                rows.append(
                    _row(
                        entry,
                        sample_id=sample_id,
                        prediction="",
                        status="error",
                        error=_describe_error(sample_id, exc),
                        latency=preprocess_elapsed,
                    )
                )
            else:
                preprocess_elapsed = prepared.seconds
                preprocess_seconds.append(preprocess_elapsed)
                start = time.perf_counter()
                try:
                    prediction = engine.transcribe(prepared.source)
                except Exception as exc:
                    model_elapsed = time.perf_counter() - start
                    latencies.append(model_elapsed)
                    combined_latencies.append(preprocess_elapsed + model_elapsed)
                    errors += 1
                    rows.append(
                        _row(
                            entry,
                            sample_id=sample_id,
                            prediction="",
                            status="error",
                            error=_describe_error(sample_id, exc),
                            latency=preprocess_elapsed + model_elapsed,
                        )
                    )
                else:
                    model_elapsed = time.perf_counter() - start
                    latencies.append(model_elapsed)
                    combined = preprocess_elapsed + model_elapsed
                    combined_latencies.append(combined)
                    ok += 1
                    metrics = score(
                        str(entry.get("text", "")),
                        prediction,
                        paragraph=(level == "paragraphs"),
                    )
                    rows.append(
                        _row(
                            entry,
                            sample_id=sample_id,
                            prediction=prediction,
                            status="ok",
                            error="",
                            latency=combined,
                            metrics=metrics,
                        )
                    )

            if hardware.kind == "gpu":
                timestamp = time.perf_counter() - workload_start
                power = _require_power_watts()
                if timestamp > power_samples[-1].timestamp_seconds:
                    power_samples.append(
                        PowerSample(timestamp_seconds=timestamp, power_watts=power)
                    )
                used = _require_gpu_memory_used()
                peak_vram = used if peak_vram is None else max(peak_vram, used)
        total_seconds = time.perf_counter() - workload_start

    if total_seconds <= 0.0:
        total_seconds = math.ulp(1.0)
    if hardware.kind == "gpu" and peak_vram is not None:
        hardware = replace(hardware, vram_peak_bytes=peak_vram)

    mean_seconds = _mean_latency(latencies)
    if not_applicable:
        latency, energy, per_1000, pricing, hardware_block = _not_applicable_sections(
            hardware, config
        )
        total_latency = summarize_latencies([])
    else:
        measurement = Measurement(
            latencies_seconds=combined_latencies,
            total_seconds=total_seconds,
            hardware=hardware,
            power_samples=tuple(power_samples),
        )
        per_page = paragraphs_per_page if level == "paragraphs" else crops_per_page
        if level == "paragraphs" and per_page is None:
            per_page = 1.0
        try:
            cost_manifest = build_manifest(measurement, config, crops_per_page=per_page)
        except CostError as exc:
            raise BenchmarkError(str(exc)) from exc
        latency = summarize_latencies(latencies)
        total_latency = summarize_latencies(combined_latencies)
        energy = cost_manifest["energy"]
        per_1000 = cost_manifest["per_1000_pages"]
        if level == "paragraphs" and paragraphs_per_page is None:
            per_1000 = {"seconds": "N/A", "usd": "N/A", "energy_joules": "N/A"}
        pricing = cost_manifest["pricing"]
        hardware_block = cost_manifest["hardware"]
    latency["mean_seconds"] = "N/A" if not_applicable else mean_seconds

    counts = (
        {"total": len(rows), "ok": 0, "errors": 0, "not_applicable": na}
        if not_applicable
        else {"total": len(rows), "ok": ok, "errors": errors}
    )

    run_config: dict[str, Any] = {
        "cost_config": str(cost_config),
        "checkpoint": checkpoint,
        "level": level,
        "split": split,
        "seed": seed,
        "samples": len(selected),
        "legacy": legacy,
        "metrics_rule": "paragraph_dehyphenation" if level == "paragraphs" else "plain",
    }
    if level == "paragraphs":
        run_config["paragraphs_per_page"] = paragraphs_per_page
    if samples_file is not None:
        run_config["sample_file"] = str(samples_file)

    supported_levels: tuple[str, ...]
    not_applicable_levels: tuple[str, ...]
    if pipeline:
        supported_levels = ("paragraphs",)
        not_applicable_levels = ("words", "lines", "pages")
    else:
        supported_levels = ("words", "lines")
        not_applicable_levels = ("paragraphs", "pages")

    manifest: dict[str, Any] = {
        "command": "benchmark",
        "model": "trocr",
        "checkpoint": checkpoint,
        "mode": "pipeline" if pipeline else "line",
        "device": hardware.kind,
        "engine": "transformers",
        "commit": current_commit(),
        "config": run_config,
        "pipeline": {
            "detector": pipeline,
            "detector_checkpoint": detector_checkpoint,
            "detector_device": detector_device,
            "segmentation": "reading_order+warp" if pipeline else None,
            "recognizer": True,
        },
        "level": level,
        "split": split,
        "seed": seed,
        "samples": len(selected),
        "counts": counts,
        "latency": latency,
        "total_latency": total_latency,
        "energy": energy,
        "per_1000_pages": per_1000,
        "paragraphs_per_page": (paragraphs_per_page if level == "paragraphs" else "N/A"),
        "pricing": pricing,
        "hardware": hardware_block,
        "artifacts": {"predictions": "predictions.parquet"},
        "preprocess": {
            "resize": engine_config["resize"],
            "image_size": engine_config["image_size"],
            "preserve_aspect": engine_config["preserve_aspect"],
            **manifest_block(preprocess_variant, level, summarize_seconds(preprocess_seconds)),
        },
        "generation": {
            "use_cache": engine_config["use_cache"],
            "max_length": engine_config["max_length"],
            "caps": {level: MAX_LENGTH for level in SUPPORTED_LEVELS},
            "applicable": True,
            "limit_reached": limit_stats.get("limit_reached", 0) if limit_stats else 0,
        },
        "levels": {
            "supported": list(supported_levels),
            "not_applicable": list(not_applicable_levels),
            "not_applicable_reason": _NOT_APPLICABLE_REASON,
        },
    }

    improved: bool | None = None
    baseline_mean: float | None = None
    if baseline is not None:
        baseline_mean = _read_baseline_mean(baseline)
        improved = mean_seconds < baseline_mean
        manifest["baseline"] = {
            "baseline_mean_seconds": baseline_mean,
            "mean_seconds": mean_seconds,
            "improved": improved,
        }

    output.mkdir(parents=True, exist_ok=True)
    parquet_path = output / "predictions.parquet"
    pq.write_table(pa.Table.from_pylist(rows, schema=_SCHEMA), parquet_path)
    _write_text_atomic(
        output / "manifest.json",
        json.dumps(manifest, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True) + "\n",
    )

    if improved is False:
        raise BenchmarkError(
            f"baseline comparison failed: mean latency {mean_seconds:.6f}s is not below "
            f"baseline {baseline_mean:.6f}s"
        )

    return BenchmarkResult(
        images=len(rows),
        ok=ok,
        errors=errors,
        output=output,
        parquet=parquet_path,
        not_applicable=na,
    )


def _generation_config(legacy: bool) -> dict[str, Any]:
    if legacy:
        return {
            "use_cache": False,
            "max_length": _LEGACY_MAX_LENGTH,
            "resize": "square",
            "image_size": IMAGE_SIZE,
            "preserve_aspect": False,
        }
    return {
        "use_cache": True,
        "max_length": MAX_LENGTH,
        "resize": "letterbox",
        "image_size": IMAGE_SIZE,
        "preserve_aspect": True,
    }


def _to_bgr(image: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
    if image.ndim == 2:
        return np.asarray(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR), dtype=np.uint8)
    if image.ndim == 3:
        channels = image.shape[2]
        if channels == 3:
            return image
        if channels == 4:
            return np.asarray(cv2.cvtColor(image, cv2.COLOR_BGRA2BGR), dtype=np.uint8)
        raise BenchmarkError(f"unsupported image with {channels} channels")
    raise BenchmarkError(f"unsupported image shape {image.shape}")


def _to_rgb(image: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
    return np.asarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), dtype=np.uint8)


def _resolve_device(torch: Any, device: str) -> str:
    if device == "cpu":
        return "cpu"
    cuda = getattr(torch, "cuda", None)
    is_available = getattr(cuda, "is_available", None)
    available = bool(callable(is_available) and is_available())
    if device == "gpu":
        if not available:
            raise BenchmarkError(
                "device 'gpu' requested but CUDA is not available; run on a CUDA-capable "
                "machine or use '--device cpu'"
            )
        return "cuda"
    if device == "auto":
        return "cuda" if available else "cpu"
    raise BenchmarkError(f"unknown device '{device}'; expected one of: auto, cpu, gpu")


def _move_to(obj: Any, device: str) -> Any:
    to = getattr(obj, "to", None)
    if callable(to):
        return to(device)
    return obj


def _read_image(path: Path) -> npt.NDArray[np.uint8]:
    decoded = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if decoded is None:
        raise BenchmarkError(f"cannot read image '{path}'")
    return np.asarray(decoded).astype(np.uint8, copy=False)


def _prepare_image(image: npt.NDArray[np.uint8], config: dict[str, Any]) -> npt.NDArray[np.uint8]:
    if config["resize"] == "square":
        source = _to_bgr(image)
        return np.asarray(cv2.resize(source, (IMAGE_SIZE, IMAGE_SIZE)), dtype=np.uint8)
    return preprocess_image(image)


def _build_detector(device: str, det_checkpoint: str | None) -> Any:
    try:
        module = _import_paddleocr()
    except ImportError as exc:
        raise BenchmarkError(
            "paddleocr is not installed; install it with 'pip install paddleocr paddlepaddle'"
        ) from exc
    return module.TextDetection(
        model_name=det_checkpoint,
        device=device,
        enable_mkldnn=False,
        engine="transformers",
    )


def _detected_polygons(
    detector: Any, source: Path | npt.NDArray[np.uint8]
) -> list[npt.NDArray[np.float64]]:
    payload: Any = str(source) if isinstance(source, Path) else source
    polygons: list[npt.NDArray[np.float64]] = []
    for result in detector.predict(input=payload) or []:
        found = _lookup(result, "dt_polys")
        if found is not None and len(found) > 0:
            polygons.extend(np.asarray(polygon, dtype=float) for polygon in found)
    return polygons


def _paragraph_text(detector: Any, line_engine: _Transcriber, source: object) -> str:
    if isinstance(source, (str, Path)):
        path = Path(source)
        image = _read_image(path)
        detector_source: Path | npt.NDArray[np.uint8] = path
    else:
        image = np.asarray(source, dtype=np.uint8)
        detector_source = np.asarray(image, dtype=np.uint8)

    polygons = _detected_polygons(detector, detector_source)
    parts: list[str] = []
    for index in reading_order(polygons):
        crop = warp_polygon(image, polygons[index])
        text = line_engine.transcribe(crop)
        if text:
            parts.append(str(text))
    return "\n".join(parts)


def _generated_length(generated: Any) -> int | None:
    try:
        return int(generated.shape[-1])
    except (AttributeError, IndexError, TypeError, ValueError):
        return None


def _transcribe(
    processor: Any,
    model: Any,
    torch: Any,
    source: object,
    config: dict[str, Any],
    device: str,
    stats: dict[str, int] | None = None,
) -> str:
    if isinstance(source, (str, Path)):
        image = _read_image(Path(source))
    else:
        image = np.asarray(source, dtype=np.uint8)
    prepared = _to_rgb(_prepare_image(image, config))
    inputs = processor(images=prepared, do_resize=False, return_tensors="pt")
    pixel_values = _move_to(inputs.pixel_values, device)
    with torch.no_grad():
        generated = model.generate(
            pixel_values,
            use_cache=config["use_cache"],
            max_length=config["max_length"],
        )
    generated_length = _generated_length(generated)
    if (
        stats is not None
        and generated_length is not None
        and generated_length >= config["max_length"]
    ):
        stats["limit_reached"] = stats.get("limit_reached", 0) + 1
    decoded = processor.batch_decode(generated, skip_special_tokens=True)
    text = decoded[0] if decoded else ""
    return str(text).strip()


def _validate_level(level: str) -> None:
    if level in SUPPORTED_LEVELS:
        return
    if level in NOT_APPLICABLE_LEVELS:
        return
    allowed = ", ".join((*SUPPORTED_LEVELS, *NOT_APPLICABLE_LEVELS))
    raise BenchmarkError(f"unknown level '{level}'; expected one of: {allowed}")


def _validate_combination(level: str, pipeline: bool) -> None:
    if level == "paragraphs" and not pipeline:
        raise BenchmarkError(
            "TrOCR paragraph level requires the detector + segmentation + "
            "line recognizer pipeline; pass --pipeline instead of sending the "
            "paragraph crop directly to the line recognizer"
        )
    if pipeline and level != "paragraphs":
        raise BenchmarkError(
            f"the paragraph pipeline (detector + segmentation + TrOCR per line) "
            f"is only valid at paragraph level, not '{level}'"
        )


def _read_index(index: Path) -> list[dict[str, Any]]:
    try:
        is_file = index.is_file()
    except OSError as exc:
        raise BenchmarkError(f"cannot read index '{index}': {exc.strerror or exc}") from exc
    if not is_file:
        raise BenchmarkError(f"index not found: '{index}'")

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
                    raise BenchmarkError(
                        f"invalid JSON on line {line_number} of '{index}'"
                    ) from exc
                if not isinstance(entry, dict):
                    raise BenchmarkError(f"line {line_number} of '{index}' is not an object")
                entries.append(entry)
    except OSError as exc:
        raise BenchmarkError(f"cannot read index '{index}': {exc.strerror or exc}") from exc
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
        raise BenchmarkError(f"no index entries for split '{split}' and level '{level}'")
    if len(matching) <= samples:
        return matching
    return random.Random(seed).sample(matching, samples)


def _sample_id(entry: dict[str, Any]) -> str:
    sample_id = entry.get("sample_id")
    if isinstance(sample_id, str) and sample_id:
        return sample_id
    image = entry.get("image")
    return Path(str(image)).stem if isinstance(image, str) else "unknown"


def _base_values(entry: dict[str, Any]) -> dict[str, Any]:
    return {
        "sample_id": _sample_id(entry),
        "page": str(entry.get("page", "")),
        "level": str(entry.get("level", "")),
        "split": str(entry.get("split", "")),
        "reference": str(entry.get("text", "")),
    }


def _row(
    entry: dict[str, Any],
    *,
    sample_id: str,
    prediction: str,
    status: str,
    error: str,
    latency: float,
    metrics: SampleMetrics | None = None,
) -> dict[str, Any]:
    values: dict[str, Any] = _base_values(entry)
    values.update(
        {
            "sample_id": sample_id,
            "prediction": prediction,
            "status": status,
            "error": error,
            "em": metrics.em if metrics is not None else None,
            "em80": metrics.em80 if metrics is not None else None,
            "cer": metrics.cer if metrics is not None else None,
            "wer": metrics.wer if metrics is not None else None,
            "levenshtein": metrics.levenshtein if metrics is not None else None,
            "similarity": metrics.similarity if metrics is not None else None,
            "latency_seconds": latency,
        }
    )
    return {column: values[column] for column in PREDICTION_COLUMNS}


def _not_applicable_row(entry: dict[str, Any]) -> dict[str, Any]:
    values: dict[str, Any] = _base_values(entry)
    values.update(
        {
            "prediction": None,
            "status": "not_applicable",
            "error": "",
            "em": None,
            "em80": None,
            "cer": None,
            "wer": None,
            "levenshtein": None,
            "similarity": None,
            "latency_seconds": None,
        }
    )
    return {column: values[column] for column in PREDICTION_COLUMNS}


def _not_applicable_sections(
    hardware: HardwareInfo, config: CostConfig
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    latency: dict[str, Any] = {
        "p50_seconds": "N/A",
        "p95_seconds": "N/A",
        "samples": 0,
        "total_seconds": "N/A",
        "throughput_images_per_second": "N/A",
    }
    energy: dict[str, Any] = {
        "j_per_image": "N/A",
        "total_joules": "N/A",
        "average_power_watts": "N/A",
        "samples": 0,
        "power_samples_watts": "N/A",
    }
    per_1000: dict[str, Any] = {"seconds": "N/A", "usd": "N/A", "energy_joules": "N/A"}
    pricing: dict[str, Any] = {
        "price_per_gpu_hour": config.price_per_gpu_hour,
        "currency": config.currency,
        "source": config.source,
        "consulted": config.consulted,
    }
    hardware_block: dict[str, Any] = {
        "kind": hardware.kind,
        "name": hardware.name,
        "cpu_count": hardware.cpu_count,
        "ram_peak_bytes": (
            hardware.ram_peak_bytes if hardware.ram_peak_bytes is not None else "N/A"
        ),
        "vram_peak_bytes": (
            hardware.vram_peak_bytes if hardware.vram_peak_bytes is not None else "N/A"
        ),
    }
    return latency, energy, per_1000, pricing, hardware_block


def _mean_latency(latencies: Sequence[float]) -> float:
    if not latencies:
        return 0.0
    return sum(latencies) / len(latencies)


def _describe_error(sample_id: str, exc: Exception) -> str:
    return f"{sample_id}: {type(exc).__name__}: {exc}"


def _read_baseline_mean(path: str | Path) -> float:
    baseline_path = Path(path)
    try:
        data = json.loads(baseline_path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise BenchmarkError(
            f"cannot read baseline '{baseline_path}': {exc.strerror or exc}"
        ) from exc
    except json.JSONDecodeError as exc:
        raise BenchmarkError(f"invalid JSON in baseline '{baseline_path}'") from exc

    latency = data.get("latency") if isinstance(data, dict) else None
    value = latency.get("mean_seconds") if isinstance(latency, dict) else None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BenchmarkError(
            f"baseline '{baseline_path}' must contain latency.mean_seconds as a number"
        )
    return float(value)


def _require_power_watts() -> float:
    try:
        return sample_power_watts()
    except CostError as exc:
        raise BenchmarkError(str(exc)) from exc


def _require_gpu_memory_used() -> int:
    try:
        return gpu_memory_used_bytes()
    except CostError as exc:
        raise BenchmarkError(str(exc)) from exc


__all__ = [
    "IMAGE_SIZE",
    "MAX_LENGTH",
    "NOT_APPLICABLE_LEVELS",
    "PREDICTION_COLUMNS",
    "SUPPORTED_LEVELS",
    "TROCR_CHECKPOINT",
    "BenchmarkError",
    "BenchmarkResult",
    "build_engine",
    "preprocess_image",
    "run_benchmark",
]
