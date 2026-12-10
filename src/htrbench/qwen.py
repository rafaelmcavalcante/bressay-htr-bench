"""Qwen3-VL benchmark slice: selectable prompt variant and input resolution."""

from __future__ import annotations

import hashlib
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
from htrbench.metrics import SampleMetrics, score
from htrbench.paddle import PREDICTION_COLUMNS
from htrbench.provenance import current_commit
from htrbench.samples import SamplesError, read_sample_file

QWEN_CHECKPOINT = "Qwen/Qwen3-VL-8B-Instruct"
MIN_PIXELS = 1_024
MAX_PIXELS = 16_777_216
# Per-level generation caps calibrated from the largest reference observed with
# the real Qwen tokenizer over the main sample (words=6, lines=54,
# paragraphs=401 tokens), adding a 1.25 margin and rounding lines/paragraphs up
# to a multiple of 8; words stay short so a stray word cannot drift into a loop.
MAX_NEW_TOKENS = {"words": 16, "lines": 72, "paragraphs": 504}
REPETITION_PENALTY = 1.1
NO_REPEAT_NGRAM_SIZE = 3
SUPPORTED_LEVELS = ("words", "lines", "paragraphs")
RESOLUTION_SCALES = {"low": 0.25, "default": 1.0, "high": 4.0}
PROMPTS = {
    "simple": (
        "Transcreva o texto manuscrito nesta imagem. Retorne apenas o texto "
        "transcrito, sem explicações."
    ),
    "faithful": (
        "Transcreva fielmente o texto manuscrito nesta imagem. É uma redação em "
        "português brasileiro (pode ser uma palavra, uma frase ou um parágrafo). "
        "Retorne apenas o texto transcrito, sem explicações."
    ),
    "strict": (
        "Transcreva literalmente o texto manuscrito nesta imagem, em português "
        "brasileiro. Preserve a acentuação, a pontuação, as maiúsculas e as quebras "
        "de linha. Não complete nem corrija palavras ilegíveis. Retorne apenas a "
        "transcrição, sem comentários."
    ),
}

_DEFAULT_PROMPT = "faithful"
_DEFAULT_RESOLUTION = "default"
_DEFAULT_SPLIT = "test"
_DEFAULT_SAMPLES = 20
_DEFAULT_SEED = 42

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
    config: dict[str, Any]
    run: Callable[[Path | npt.NDArray[np.uint8]], str]
    stats: dict[str, int] = field(default_factory=dict)

    def transcribe(self, source: Path | npt.NDArray[np.uint8]) -> str:
        return self.run(source)


def _import_transformers() -> Any:
    """Import transformers lazily so it stays an optional dependency."""
    return importlib.import_module("transformers")


def _import_torch() -> Any:
    """Import torch lazily so it stays an optional dependency."""
    return importlib.import_module("torch")


def _resolve_prompt(prompt: str) -> tuple[str, str, str]:
    try:
        text = PROMPTS[prompt]
    except KeyError:
        choices = ", ".join(PROMPTS)
        raise BenchmarkError(f"unknown prompt '{prompt}'; expected one of: {choices}") from None
    return prompt, text, hashlib.sha256(text.encode("utf-8")).hexdigest()


def resolution_target_pixels(
    width: int,
    height: int,
    resolution: str,
    *,
    max_pixels: int | None = None,
) -> int:
    """Target area for an image: a native-area scale or an absolute cap.

    Named levels multiply the image's native area; ``max_pixels`` is an
    absolute target that overrides the level. The result is clamped to the
    global ``[MIN_PIXELS, MAX_PIXELS]`` range.
    """
    if max_pixels is not None:
        target = int(max_pixels)
    else:
        try:
            scale = RESOLUTION_SCALES[resolution]
        except KeyError:
            choices = ", ".join(RESOLUTION_SCALES)
            raise BenchmarkError(
                f"unknown resolution '{resolution}'; expected one of: {choices}"
            ) from None
        target = round(int(width) * int(height) * scale)
    return min(max(target, MIN_PIXELS), MAX_PIXELS)


def preprocess_image(
    image: npt.NDArray[np.uint8],
    *,
    resolution: str = _DEFAULT_RESOLUTION,
    max_pixels: int | None = None,
) -> npt.NDArray[np.uint8]:
    """Resize an image to the target area, preserving its aspect ratio."""
    height, width = image.shape[:2]
    if height < 1 or width < 1:
        raise BenchmarkError("cannot preprocess an empty image")

    target = resolution_target_pixels(width, height, resolution, max_pixels=max_pixels)
    native_area = height * width
    if target == native_area:
        return image

    factor = math.sqrt(target / native_area)
    new_width = max(1, round(width * factor))
    new_height = max(1, round(height * factor))
    interpolation = cv2.INTER_AREA if target < native_area else cv2.INTER_LINEAR
    resized = cv2.resize(image, (new_width, new_height), interpolation=interpolation)
    return np.asarray(resized, dtype=np.uint8)


def _resolve_config(
    *,
    prompt: str,
    resolution: str,
    max_pixels: int | None,
    checkpoint: str,
    level: str,
) -> dict[str, Any]:
    prompt_id, prompt_text, prompt_sha256 = _resolve_prompt(prompt)
    _validate_level(level)
    if max_pixels is not None:
        resolution_level = "custom"
        resolution_scale: float | None = None
        resolution_target = "absolute"
        custom_max_pixels: int | None = int(max_pixels)
    else:
        if resolution not in RESOLUTION_SCALES:
            choices = ", ".join(RESOLUTION_SCALES)
            raise BenchmarkError(f"unknown resolution '{resolution}'; expected one of: {choices}")
        resolution_level = resolution
        resolution_scale = RESOLUTION_SCALES[resolution]
        resolution_target = "native_area"
        custom_max_pixels = None
    return {
        "checkpoint": checkpoint,
        "prompt_id": prompt_id,
        "prompt_text": prompt_text,
        "prompt_sha256": prompt_sha256,
        "resolution": resolution_level,
        "resolution_scale": resolution_scale,
        "resolution_target": resolution_target,
        "min_pixels": MIN_PIXELS,
        "max_pixels": MAX_PIXELS,
        "custom_max_pixels": custom_max_pixels,
        "max_new_tokens": MAX_NEW_TOKENS[level],
        "repetition_penalty": REPETITION_PENALTY,
        "no_repeat_ngram_size": NO_REPEAT_NGRAM_SIZE,
    }


def build_engine(
    device: str = "cpu",
    *,
    prompt: str = _DEFAULT_PROMPT,
    resolution: str = _DEFAULT_RESOLUTION,
    max_pixels: int | None = None,
    checkpoint: str = QWEN_CHECKPOINT,
    level: str = "lines",
) -> _Engine:
    """Build the Qwen3-VL engine for the selected prompt, resolution and level."""
    config = _resolve_config(
        prompt=prompt,
        resolution=resolution,
        max_pixels=max_pixels,
        checkpoint=checkpoint,
        level=level,
    )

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

    processor = transformers.AutoProcessor.from_pretrained(
        checkpoint,
        min_pixels=config["min_pixels"],
        max_pixels=config["max_pixels"],
    )
    model = transformers.Qwen3VLForConditionalGeneration.from_pretrained(checkpoint)
    effective_device = _resolve_device(torch, device)
    model = _move_to(model, effective_device)
    eval_fn = getattr(model, "eval", None)
    if callable(eval_fn):
        eval_fn()

    stats: dict[str, int] = {"limit_reached": 0}

    return _Engine(
        mode="vlm",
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
    prompt: str = _DEFAULT_PROMPT,
    resolution: str = _DEFAULT_RESOLUTION,
    max_pixels: int | None = None,
    allow_cpu: bool = False,
    checkpoint: str = QWEN_CHECKPOINT,
    split: str = _DEFAULT_SPLIT,
    crops_per_page: float | None = None,
    samples_file: str | Path | None = None,
    preprocess_variant: str = "none",
) -> BenchmarkResult:
    """Run Qwen3-VL predictions and write the parquet and manifest."""
    _validate_level(level)
    try:
        canonical_variant(preprocess_variant)
    except BenchmarkPreprocessError as exc:
        raise BenchmarkError(str(exc)) from exc
    if samples_file is None and samples < 1:
        raise BenchmarkError("samples must be at least 1")

    engine_config = _resolve_config(
        prompt=prompt,
        resolution=resolution,
        max_pixels=max_pixels,
        checkpoint=checkpoint,
        level=level,
    )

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

    if hardware.kind != "gpu" and not allow_cpu:
        raise BenchmarkError(
            f"Qwen3-VL on {hardware.kind.upper()} is impractically slow; pass "
            "--allow-cpu to run on the CPU anyway."
        )

    if transcriber is not None:
        engine: _Transcriber = transcriber
        limit_stats: dict[str, int] | None = None
    else:
        built_engine = build_engine(
            device,
            prompt=prompt,
            resolution=resolution,
            max_pixels=max_pixels,
            checkpoint=checkpoint,
            level=level,
        )
        engine = built_engine
        limit_stats = built_engine.stats

    rows: list[dict[str, Any]] = []
    latencies: list[float] = []
    combined_latencies: list[float] = []
    preprocess_seconds: list[float] = []
    power_samples: list[PowerSample] = []
    effective_targets: list[int] = []
    peak_vram: int | None = None
    ok = 0
    errors = 0
    workload_start = time.perf_counter()
    if hardware.kind == "gpu":
        power_samples.append(PowerSample(timestamp_seconds=0.0, power_watts=_require_power_watts()))

    for entry in selected:
        sample_id = _sample_id(entry)
        image = root_path / str(entry.get("image", ""))
        target = _target_for_image(image, engine_config)
        if target is not None:
            effective_targets.append(target)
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
                    str(entry.get("text", "")), prediction, paragraph=(level == "paragraphs")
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
    try:
        cost_manifest = build_manifest(measurement, config, crops_per_page=crops_per_page)
    except CostError as exc:
        raise BenchmarkError(str(exc)) from exc

    model_latency = summarize_latencies(latencies)
    total_latency = summarize_latencies(combined_latencies)
    preprocess_timing = summarize_seconds(preprocess_seconds)

    run_config: dict[str, Any] = {
        "cost_config": str(cost_config),
        "checkpoint": checkpoint,
        "level": level,
        "split": split,
        "seed": seed,
        "samples": len(selected),
        "prompt": engine_config["prompt_id"],
        "resolution": engine_config["resolution"],
        "max_pixels": engine_config["custom_max_pixels"],
        "allow_cpu": allow_cpu,
        "metrics_rule": "paragraph_dehyphenation" if level == "paragraphs" else "plain",
    }
    if samples_file is not None:
        run_config["sample_file"] = str(samples_file)

    manifest: dict[str, Any] = {
        "command": "benchmark",
        "model": "qwen",
        "checkpoint": checkpoint,
        "mode": "vlm",
        "device": hardware.kind,
        "engine": "transformers",
        "commit": current_commit(),
        "config": run_config,
        "level": level,
        "split": split,
        "seed": seed,
        "samples": len(selected),
        "counts": {"total": len(rows), "ok": ok, "errors": errors},
        "latency": model_latency,
        "total_latency": total_latency,
        "energy": cost_manifest["energy"],
        "per_1000_pages": cost_manifest["per_1000_pages"],
        "pricing": cost_manifest["pricing"],
        "hardware": cost_manifest["hardware"],
        "artifacts": {"predictions": "predictions.parquet"},
        "preprocess": manifest_block(preprocess_variant, level, preprocess_timing),
        "prompt": {
            "id": engine_config["prompt_id"],
            "text": engine_config["prompt_text"],
            "sha256": engine_config["prompt_sha256"],
        },
        "resolution": {
            "level": engine_config["resolution"],
            "scale": engine_config["resolution_scale"],
            "target": engine_config["resolution_target"],
            "min_pixels": engine_config["min_pixels"],
            "max_pixels": engine_config["max_pixels"],
            "effective_pixels": _effective_pixels(effective_targets),
        },
        "generation": {
            "caps": dict(MAX_NEW_TOKENS),
            "max_new_tokens": engine_config["max_new_tokens"],
            "applicable": True,
            "limit_reached": limit_stats.get("limit_reached", 0) if limit_stats else 0,
            "repetition_penalty": engine_config["repetition_penalty"],
            "no_repeat_ngram_size": engine_config["no_repeat_ngram_size"],
        },
    }

    output.mkdir(parents=True, exist_ok=True)
    parquet_path = output / "predictions.parquet"
    pq.write_table(pa.Table.from_pylist(rows, schema=_SCHEMA), parquet_path)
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


def _validate_level(level: str) -> None:
    if level in SUPPORTED_LEVELS:
        return
    allowed = ", ".join(SUPPORTED_LEVELS)
    raise BenchmarkError(f"unknown level '{level}'; expected one of: {allowed}")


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
    rgb = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
    return np.asarray(rgb, dtype=np.uint8)


def _as_rgb(image: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
    """Convert a BGR/gray in-memory image to the RGB array Qwen expects."""
    if image.ndim == 2:
        return np.asarray(cv2.cvtColor(image, cv2.COLOR_GRAY2RGB), dtype=np.uint8)
    if image.ndim == 3:
        channels = image.shape[2]
        if channels == 3:
            return np.asarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), dtype=np.uint8)
        if channels == 4:
            return np.asarray(cv2.cvtColor(image, cv2.COLOR_BGRA2RGB), dtype=np.uint8)
        raise BenchmarkError(f"unsupported image with {channels} channels")
    raise BenchmarkError(f"unsupported image shape {image.shape}")


def _read_dimensions(path: Path) -> tuple[int, int] | None:
    """Native (width, height) of an image, or ``None`` when unmeasurable."""
    try:
        if not path.is_file():
            return None
        decoded = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    except Exception:
        return None
    if decoded is None:
        return None
    height, width = decoded.shape[:2]
    if height < 1 or width < 1:
        return None
    return width, height


def _target_for_image(path: Path, config: dict[str, Any]) -> int | None:
    dimensions = _read_dimensions(path)
    if dimensions is None:
        return None
    width, height = dimensions
    return resolution_target_pixels(
        width,
        height,
        config["resolution"],
        max_pixels=config["custom_max_pixels"],
    )


def _effective_pixels(targets: Sequence[int]) -> dict[str, Any]:
    """Aggregate the clamped target area per selected image.

    Each value is the requested area before the processor's patch-size
    snapping: the native area times the resolution scale, or the absolute
    ``--max-pixels`` target, clamped to ``[MIN_PIXELS, MAX_PIXELS]``.
    """
    if not targets:
        return {"samples": 0, "min": None, "median": None, "max": None}
    ordered = sorted(targets)
    middle = len(ordered) // 2
    median = ordered[middle] if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) // 2
    return {
        "samples": len(ordered),
        "min": ordered[0],
        "median": median,
        "max": ordered[-1],
    }


def _trim_generated(generated: Any, prompt_ids: Any) -> Any:
    try:
        prompt_length = int(prompt_ids.shape[-1])
    except (AttributeError, IndexError, TypeError, ValueError):
        return generated
    try:
        return generated[:, prompt_length:]
    except (IndexError, TypeError):
        return generated


def _generated_length(generated: Any) -> int | None:
    try:
        return int(generated.shape[-1])
    except (AttributeError, IndexError, TypeError, ValueError):
        return None


def _transcribe(
    processor: Any,
    model: Any,
    torch: Any,
    source: Path | npt.NDArray[np.uint8],
    config: dict[str, Any],
    device: str,
    stats: dict[str, int] | None = None,
) -> str:
    if isinstance(source, Path):
        image = _read_image(source)
    else:
        image = _as_rgb(np.asarray(source, dtype=np.uint8))
    image = preprocess_image(
        image,
        resolution=config["resolution"],
        max_pixels=config["custom_max_pixels"],
    )
    conversation = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": config["prompt_text"]},
            ],
        }
    ]
    chat = processor.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)
    raw_inputs = processor(text=[chat], images=[image], return_tensors="pt")
    inputs = {key: _move_to(value, device) for key, value in raw_inputs.items()}
    inputs.pop("token_type_ids", None)
    with torch.inference_mode():
        generated = model.generate(
            **inputs,
            max_new_tokens=config["max_new_tokens"],
            repetition_penalty=config["repetition_penalty"],
            no_repeat_ngram_size=config["no_repeat_ngram_size"],
        )
    trimmed = _trim_generated(generated, inputs.get("input_ids"))
    generated_length = _generated_length(trimmed)
    if (
        stats is not None
        and generated_length is not None
        and generated_length >= config["max_new_tokens"]
    ):
        stats["limit_reached"] = stats.get("limit_reached", 0) + 1
    decoded = processor.batch_decode(trimmed, skip_special_tokens=True)
    text = decoded[0] if decoded else ""
    return str(text).strip()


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


__all__ = [
    "MAX_NEW_TOKENS",
    "MAX_PIXELS",
    "MIN_PIXELS",
    "PREDICTION_COLUMNS",
    "PROMPTS",
    "QWEN_CHECKPOINT",
    "RESOLUTION_SCALES",
    "SUPPORTED_LEVELS",
    "BenchmarkError",
    "BenchmarkResult",
    "build_engine",
    "preprocess_image",
    "resolution_target_pixels",
    "run_benchmark",
]
