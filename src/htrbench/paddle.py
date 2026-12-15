"""PaddleOCR benchmark slice: recognizer-only crops and full-page pipeline."""

from __future__ import annotations

import importlib
import json
import math
import random
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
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
    CostError,
    Measurement,
    PowerSample,
    build_manifest,
    detect_hardware,
    gpu_memory_used_bytes,
    load_cost_config,
    sample_power_watts,
)
from htrbench.dataset import _write_text_atomic
from htrbench.layout import reading_order
from htrbench.metrics import SampleMetrics, score
from htrbench.provenance import current_commit
from htrbench.samples import SamplesError, read_sample_file

PREDICTION_COLUMNS = (
    "sample_id",
    "page",
    "level",
    "split",
    "reference",
    "prediction",
    "status",
    "error",
    "em",
    "em80",
    "cer",
    "wer",
    "levenshtein",
    "similarity",
    "latency_seconds",
)

_LEVELS = ("words", "lines", "paragraphs", "pages")
_REC_CHECKPOINT = "PP-OCRv6_medium_rec"
_DEFAULT_SPLIT = "test"
_DEFAULT_SAMPLES = 20
_DEFAULT_SEED = 42
ALLOWED_ENGINES = ("transformers", "paddle")
DEFAULT_ENGINE = "transformers"
DEFAULT_INPUT_SHAPE = (3, 48, 320)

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
    def transcribe(self, source: Path | npt.NDArray[np.uint8]) -> str: ...


@dataclass(frozen=True)
class BenchmarkResult:
    """Outcome of a successful ``benchmark`` run."""

    images: int
    ok: int
    errors: int
    output: Path
    parquet: Path


@dataclass(frozen=True)
class _Engine:
    mode: str
    run: Callable[[Path | npt.NDArray[np.uint8]], str]

    def transcribe(self, source: Path | npt.NDArray[np.uint8]) -> str:
        return self.run(source)


def _import_paddleocr() -> Any:
    """Import paddleocr lazily so it stays an optional dependency."""
    return importlib.import_module("paddleocr")


def paddleocr_version() -> str:
    """The installed paddleocr version, or ``"unknown"`` when unavailable."""
    try:
        module = _import_paddleocr()
    except Exception:
        return "unknown"
    version = getattr(module, "__version__", None)
    if isinstance(version, str) and version:
        return version
    return "unknown"


def build_engine(
    level: str,
    *,
    checkpoint: str,
    pipeline: bool,
    device: str,
    det_checkpoint: str | None = None,
    engine: str = DEFAULT_ENGINE,
    input_shape: tuple[int, int, int] = DEFAULT_INPUT_SHAPE,
    model_dir: str | Path | None = None,
) -> _Engine:
    """Build a recognizer-only engine or a full page-level pipeline.

    ``engine`` selects the PaddleOCR inference backend (``transformers`` by
    default, or ``paddle``) and is forwarded to the paddleocr constructors
    unchanged, as is ``device`` for CPU and GPU alike. ``model_dir`` points at
    an exported inference model, taking precedence over the named checkpoint.
    """
    _validate_combination(level, pipeline)
    _validate_engine(engine)
    try:
        module = _import_paddleocr()
    except ImportError as exc:
        raise BenchmarkError(
            "paddleocr is not installed; install it with 'pip install paddleocr paddlepaddle'"
        ) from exc

    if pipeline:
        model = module.PaddleOCR(
            **(
                {"text_recognition_model_dir": str(model_dir)}
                if model_dir is not None
                else {"text_recognition_model_name": checkpoint}
            ),
            text_detection_model_name=det_checkpoint,
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            device=device,
            enable_mkldnn=False,
            engine=engine,
        )
        return _Engine(mode="pipeline", run=lambda source: _pipeline_text(model, source))

    recognizer = module.TextRecognition(
        **({"model_dir": str(model_dir)} if model_dir is not None else {"model_name": checkpoint}),
        device=device,
        enable_mkldnn=False,
        engine=engine,
        input_shape=input_shape,
    )
    if engine == "transformers":
        return _Engine(
            mode="rec",
            run=lambda source: _recognition_text(
                recognizer, _resize_to_input_shape(source, input_shape)
            ),
        )
    return _Engine(mode="rec", run=lambda source: _recognition_text(recognizer, source))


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
    pipeline: bool = False,
    det_checkpoint: str | None = None,
    checkpoint: str = _REC_CHECKPOINT,
    split: str = _DEFAULT_SPLIT,
    crops_per_page: float | None = None,
    paragraphs_per_page: float | None = None,
    samples_file: str | Path | None = None,
    engine: str = DEFAULT_ENGINE,
    input_shape: tuple[int, int, int] = DEFAULT_INPUT_SHAPE,
    model_dir: str | Path | None = None,
    preprocess_variant: str = "none",
) -> BenchmarkResult:
    """Run predictions over sampled images and write the parquet and manifest."""
    _validate_combination(level, pipeline)
    _validate_engine(engine)
    if level == "pages" and crops_per_page is not None:
        raise BenchmarkError(
            "page level uses one image per page; --crops-per-page is not allowed "
            "(a page is never the crop fallback)"
        )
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
        if level == "pages":
            selected = _read_page_sample_file(samples_file, split=split)
        else:
            try:
                selected = read_sample_file(samples_file, split=split, level=level)
            except SamplesError as exc:
                raise BenchmarkError(str(exc)) from exc
    else:
        entries = _read_index(index)
        selected = _select_entries(entries, split=split, level=level, samples=samples, seed=seed)
    if level == "pages":
        _validate_whole_page_entries(selected)

    try:
        config = load_cost_config(cost_config)
        hardware = detect_hardware(device)
    except CostError as exc:
        raise BenchmarkError(str(exc)) from exc

    backend: _Transcriber = (
        transcriber
        if transcriber is not None
        else build_engine(
            level,
            checkpoint=checkpoint,
            pipeline=pipeline,
            device=device,
            det_checkpoint=det_checkpoint,
            engine=engine,
            input_shape=input_shape,
            model_dir=model_dir,
        )
    )
    mode = "pipeline" if pipeline else "rec"

    rows: list[dict[str, Any]] = []
    latencies: list[float] = []
    combined_latencies: list[float] = []
    preprocess_seconds: list[float] = []
    power_samples: list[PowerSample] = []
    peak_vram: int | None = None
    ok = 0
    errors = 0
    workload_start = time.perf_counter()
    if hardware.kind == "gpu":
        power_samples.append(PowerSample(timestamp_seconds=0.0, power_watts=_require_power_watts()))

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
                prediction = backend.transcribe(prepared.source)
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
                    paragraph=(level in ("paragraphs", "pages")),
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
                power_samples.append(PowerSample(timestamp_seconds=timestamp, power_watts=power))
            used = _require_gpu_memory_used()
            peak_vram = used if peak_vram is None else max(peak_vram, used)

    total_seconds = time.perf_counter() - workload_start
    if total_seconds <= 0.0:
        total_seconds = math.ulp(1.0)
    if hardware.kind == "gpu" and peak_vram is not None:
        hardware = replace(hardware, vram_peak_bytes=peak_vram)
    measurement = Measurement(
        latencies_seconds=combined_latencies,
        total_seconds=total_seconds,
        hardware=hardware,
        power_samples=tuple(power_samples),
    )
    per_page = paragraphs_per_page if level == "paragraphs" else crops_per_page
    if level == "paragraphs" and per_page is None:
        per_page = 1.0
    if level == "pages":
        per_page = 1.0
    try:
        cost_manifest = build_manifest(measurement, config, crops_per_page=per_page)
    except CostError as exc:
        raise BenchmarkError(str(exc)) from exc
    if level == "paragraphs" and paragraphs_per_page is None:
        cost_manifest["per_1000_pages"] = {
            "seconds": "N/A",
            "usd": "N/A",
            "energy_joules": "N/A",
        }

    model_latency = summarize_latencies(latencies)
    total_latency = summarize_latencies(combined_latencies)
    preprocess_timing = summarize_seconds(preprocess_seconds)

    cost_per_page: dict[str, Any] | None = None
    if level == "pages":
        p50 = float(model_latency["p50_seconds"])
        price = float(cost_manifest["pricing"]["price_per_gpu_hour"])
        cost_per_page = {
            "seconds": p50,
            "usd": p50 * price / 3600.0,
            "energy_joules": cost_manifest["energy"]["j_per_image"],
        }

    output.mkdir(parents=True, exist_ok=True)
    parquet_path = output / "predictions.parquet"
    pq.write_table(pa.Table.from_pylist(rows, schema=_SCHEMA), parquet_path)

    run_config: dict[str, Any] = {
        "cost_config": str(cost_config),
        "checkpoint": checkpoint,
        "level": level,
        "split": split,
        "seed": seed,
        "samples": len(selected),
        "input_shape": list(input_shape),
        "metrics_rule": (
            "paragraph_dehyphenation" if level in ("paragraphs", "pages") else "plain"
        ),
    }
    adapted_contract: dict[str, Any] | None = None
    if model_dir is not None:
        run_config["model_dir"] = str(model_dir)
        adapted_contract = _adapted_contract(checkpoint, Path(model_dir))
    if level == "paragraphs":
        run_config["paragraphs_per_page"] = paragraphs_per_page
    if samples_file is not None:
        run_config["sample_file"] = str(samples_file)

    manifest: dict[str, Any] = {
        "command": "benchmark",
        "model": "paddleocr",
        "checkpoint": checkpoint,
        "mode": mode,
        "device": hardware.kind,
        "engine": engine,
        "input_shape": list(input_shape),
        "paddleocr_version": paddleocr_version(),
        "commit": current_commit(),
        "config": run_config,
        "pipeline": {
            "detector": pipeline,
            "recognizer": True,
            "detector_checkpoint": det_checkpoint if pipeline else None,
        },
        "level": level,
        "split": split,
        "seed": seed,
        "samples": len(selected),
        "counts": {"total": len(rows), "ok": ok, "errors": errors},
        "generation": {
            "applicable": False,
            "limit_reached": None,
            "reason": (
                "the PaddleOCR recognizer has no generation cap; the 320 px "
                "long-line collapse is documented in docs/diagnostico-linha-longa.md"
            ),
        },
        "latency": model_latency,
        "total_latency": total_latency,
        "energy": cost_manifest["energy"],
        "per_1000_pages": cost_manifest["per_1000_pages"],
        "paragraphs_per_page": (paragraphs_per_page if level == "paragraphs" else "N/A"),
        "pricing": cost_manifest["pricing"],
        "hardware": cost_manifest["hardware"],
        "preprocess": manifest_block(preprocess_variant, level, preprocess_timing),
        "artifacts": {"predictions": "predictions.parquet"},
    }
    if cost_per_page is not None:
        manifest["cost_per_page"] = cost_per_page
    if adapted_contract is not None:
        manifest.update(adapted_contract)
        manifest["experiment"] = "adapted"
    _write_text_atomic(
        output / "manifest.json",
        json.dumps(manifest, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True) + "\n",
    )

    return BenchmarkResult(
        images=len(rows),
        ok=ok,
        errors=errors,
        output=output,
        parquet=parquet_path,
    )


def _adapted_contract(checkpoint: str, model_dir: Path) -> dict[str, Any]:
    """Describe an exported fine-tuned recognizer for the evaluate.py contract."""
    from htrbench.training import hash_path

    weights: dict[str, Any] = {
        "path": str(model_dir.resolve()),
        "sha256": hash_path(model_dir),
        "base_checkpoint": checkpoint,
        "url": None,
    }
    adaptation: dict[str, Any] = {
        "method": "full",
        "base_checkpoint": checkpoint,
        "run_id": model_dir.parent.name,
    }
    train_manifest = model_dir.parent / "manifest.json"
    if train_manifest.is_file():
        try:
            payload = json.loads(train_manifest.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            payload = {}
        if isinstance(payload, dict) and payload.get("command") == "train":
            source = payload.get("adaptation")
            if isinstance(source, dict):
                for key in (
                    "method",
                    "base_checkpoint",
                    "seed",
                    "run_id",
                    "config_sha256",
                    "data_manifest_sha256",
                ):
                    if key in source:
                        adaptation[key] = source[key]
            source_weights = payload.get("weights")
            if isinstance(source_weights, dict) and source_weights.get("url"):
                weights["url"] = source_weights["url"]
    return {"weights": weights, "adaptation": adaptation}


def _validate_engine(engine: str) -> None:
    if engine not in ALLOWED_ENGINES:
        allowed = ", ".join(repr(value) for value in ALLOWED_ENGINES)
        raise BenchmarkError(f"unknown engine {engine!r}; expected one of: {allowed}")


def _validate_combination(level: str, pipeline: bool) -> None:
    if level not in _LEVELS:
        allowed = ", ".join(_LEVELS)
        raise BenchmarkError(f"unknown level '{level}'; expected one of: {allowed}")
    if level == "paragraphs" and not pipeline:
        raise BenchmarkError(
            "paragraph level requires the detector + recognizer pipeline; pass --pipeline "
            "instead of sending the paragraph crop to the line recognizer"
        )
    if level == "pages" and not pipeline:
        raise BenchmarkError(
            "page level requires the detector + recognizer pipeline; pass --pipeline"
        )
    if pipeline and level in ("words", "lines"):
        raise BenchmarkError(
            f"the pipeline (detector + recognizer) is only valid at paragraph or page "
            f"level, not '{level}'"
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


def _read_page_sample_file(path: str | Path, *, split: str) -> list[dict[str, Any]]:
    entries = _read_index(Path(path))
    crop = [entry for entry in entries if _is_crop_entry(entry)]
    if crop:
        entry = crop[0]
        raise BenchmarkError(
            f"sample file '{path}' contains ready crop/recorte entry '{_sample_id(entry)}' "
            f"(level '{entry.get('level')}'); whole-page runs require level 'pages' images, "
            "never pre-cut crops"
        )
    matching = [
        entry for entry in entries if entry.get("split") == split and entry.get("level") == "pages"
    ]
    if not matching:
        raise BenchmarkError(
            f"sample file '{path}' has no entries for split '{split}' and level 'pages'"
        )
    return matching


def _is_crop_entry(entry: dict[str, Any]) -> bool:
    return entry.get("level") != "pages" or _is_crop_image(entry.get("image"))


def _is_crop_image(image: object) -> bool:
    parts = Path(str(image or "").replace("\\", "/")).parts
    return len(parts) >= 2 and parts[0] == "data" and parts[1] in ("words", "lines", "paragraphs")


def _validate_whole_page_entries(entries: Sequence[dict[str, Any]]) -> None:
    for entry in entries:
        if not _is_crop_entry(entry):
            continue
        sample_id = _sample_id(entry)
        raise BenchmarkError(
            f"sample '{sample_id}' is a ready crop/recorte (level '{entry.get('level')}', "
            f"image '{entry.get('image')}'); whole-page level requires one full page image per "
            "sample, not pre-cut crops"
        )


def _sample_id(entry: dict[str, Any]) -> str:
    sample_id = entry.get("sample_id")
    if isinstance(sample_id, str) and sample_id:
        return sample_id
    image = entry.get("image")
    return Path(str(image)).stem if isinstance(image, str) else "unknown"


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
    values: dict[str, Any] = {
        "sample_id": sample_id,
        "page": str(entry.get("page", "")),
        "level": str(entry.get("level", "")),
        "split": str(entry.get("split", "")),
        "reference": str(entry.get("text", "")),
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
    return {column: values[column] for column in PREDICTION_COLUMNS}


def _describe_error(sample_id: str, exc: Exception) -> str:
    return f"{sample_id}: {type(exc).__name__}: {exc}"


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


def prepare_line_image(
    image: npt.NDArray[np.uint8], input_shape: tuple[int, int, int]
) -> npt.NDArray[np.uint8]:
    """Fit a line crop into ``(W, H)`` exactly like the inference recognizer.

    The crop is resized to the target height and to at most the target width,
    then padded on the right so a wide line is never stretched beyond its
    width. Training and inference must call this same function.
    """
    _channels, height, width = input_shape
    source_height, source_width = image.shape[:2]
    resized_width = min(width, max(1, round(height * source_width / source_height)))
    resized = np.asarray(cv2.resize(image, (resized_width, height)), dtype=np.uint8)
    if resized_width == width:
        return resized
    return np.asarray(
        cv2.copyMakeBorder(
            resized, 0, 0, 0, width - resized_width, cv2.BORDER_CONSTANT, value=(0, 0, 0)
        ),
        dtype=np.uint8,
    )


def _resize_to_input_shape(
    image: Path | npt.NDArray[np.uint8], input_shape: tuple[int, int, int]
) -> np.ndarray:
    """Fit a crop into ``(W, H)`` like Paddle's ``RecResizeImg``."""
    if isinstance(image, Path):
        decoded = cv2.imread(str(image), cv2.IMREAD_COLOR)
        if decoded is None:
            raise BenchmarkError(f"cannot read image: '{image}'")
        source = np.asarray(decoded, dtype=np.uint8)
    else:
        source = np.asarray(image, dtype=np.uint8)
    return np.asarray(prepare_line_image(source, input_shape))


def _recognition_text(recognizer: Any, source: Path | npt.NDArray[np.uint8]) -> str:
    payload: Any = str(source) if isinstance(source, Path) else source
    for result in recognizer.predict(input=payload) or []:
        text = _lookup(result, "rec_text")
        if text is not None:
            return str(text)
    return ""


def _pipeline_text(model: Any, source: Path | npt.NDArray[np.uint8]) -> str:
    payload: Any = str(source) if isinstance(source, Path) else source
    texts: list[str] = []
    for result in model.predict(input=payload) or []:
        lines = _lookup(result, "rec_texts")
        if not lines:
            continue
        polygons = _lookup(result, "rec_polys")
        if polygons is None or len(polygons) == 0:
            polygons = _lookup(result, "dt_polys")
        if polygons is not None and len(polygons) == len(lines):
            order = reading_order(polygons)
            texts.extend(str(lines[index]) for index in order)
        else:
            texts.extend(str(line) for line in lines)
    return "\n".join(texts)


def _lookup(result: Any, field: str) -> Any:
    payload = _payload(result)
    if isinstance(payload, dict):
        return payload.get(field)
    return getattr(payload, field, None)


def _payload(result: Any) -> Any:
    if isinstance(result, dict):
        payload: Any = result
    else:
        res = getattr(result, "res", None)
        if res is not None:
            payload = res
        else:
            data = getattr(result, "json", None)
            if data is None:
                return result
            payload = data() if callable(data) else data
    if isinstance(payload, dict):
        inner = payload.get("res")
        if isinstance(inner, dict):
            return inner
    return payload


__all__ = [
    "ALLOWED_ENGINES",
    "DEFAULT_ENGINE",
    "DEFAULT_INPUT_SHAPE",
    "PREDICTION_COLUMNS",
    "BenchmarkError",
    "BenchmarkResult",
    "build_engine",
    "paddleocr_version",
    "prepare_line_image",
    "run_benchmark",
]
