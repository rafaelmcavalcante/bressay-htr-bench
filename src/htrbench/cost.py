"""Cost measurement: latency, energy, memory, and GPU-hour pricing."""

from __future__ import annotations

import json
import math
import os
import platform
import re
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path
from typing import Any

import yaml

from htrbench.dataset import _write_text_atomic

_NOT_APPLICABLE = "N/A"
_REQUIRED_KEYS = ("price_per_gpu_hour", "currency", "source", "consulted", "crops_per_page")
_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_DEVICES = ("auto", "cpu", "gpu")


class CostError(Exception):
    """Raised when cost measurement cannot be performed or is invalid."""


@dataclass(frozen=True)
class CostConfig:
    """Reference GPU price declared in the cost config."""

    path: Path
    price_per_gpu_hour: float
    currency: str
    source: str
    consulted: str
    crops_per_page: float


@dataclass(frozen=True)
class HardwareInfo:
    """Hardware detected for a run."""

    kind: str
    name: str
    cpu_count: int
    ram_peak_bytes: int | None
    vram_peak_bytes: int | None = None


@dataclass(frozen=True)
class TimingSummary:
    """Latency percentiles and throughput for a workload."""

    p50_seconds: float
    p95_seconds: float
    samples: int
    total_seconds: float
    throughput_images_per_second: float


@dataclass(frozen=True)
class PowerSample:
    """A power reading taken during a workload."""

    timestamp_seconds: float
    power_watts: float


@dataclass(frozen=True)
class EnergySummary:
    """Energy integrated from power samples."""

    total_joules: float
    duration_seconds: float
    average_power_watts: float
    j_per_image: float
    samples: int


@dataclass(frozen=True)
class Measurement:
    """Raw measurements collected from a run."""

    latencies_seconds: Sequence[float]
    total_seconds: float
    hardware: HardwareInfo
    power_samples: tuple[PowerSample, ...] = ()


@dataclass(frozen=True)
class CostResult:
    """Outcome of a successful ``cost`` run."""

    images: int
    p50_seconds: float
    p95_seconds: float
    usd_per_1000_pages: float
    output: Path


def load_cost_config(path: str | Path) -> CostConfig:
    """Load and validate a reference price YAML config."""
    config_path = Path(path)
    try:
        is_file = config_path.is_file()
    except OSError as exc:
        raise CostError(f"cannot read cost config '{config_path}': {exc.strerror or exc}") from exc
    if not is_file:
        raise CostError(f"cost config not found: '{config_path}'")

    try:
        text = config_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise CostError(f"cannot read cost config '{config_path}': {exc.strerror or exc}") from exc

    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise CostError(f"invalid YAML in cost config '{config_path}': {exc}") from exc

    if not isinstance(data, dict):
        raise CostError(f"cost config root must be a mapping, got {type(data).__name__}")

    _validate_cost_data(data)
    return CostConfig(
        path=config_path.resolve(),
        price_per_gpu_hour=float(data["price_per_gpu_hour"]),
        currency=str(data["currency"]).strip(),
        source=str(data["source"]).strip(),
        consulted=_parse_consulted(data["consulted"]),
        crops_per_page=float(data["crops_per_page"]),
    )


def detect_hardware(device: str) -> HardwareInfo:
    """Detect CPU or NVIDIA GPU hardware, forcing CPU when requested."""
    if device == "cpu":
        return _cpu_hardware()
    if device == "gpu":
        return _gpu_hardware()
    if device == "auto":
        try:
            return _gpu_hardware()
        except CostError:
            return _cpu_hardware()
    allowed = ", ".join(_DEVICES)
    raise CostError(f"unknown device '{device}'; expected one of: {allowed}")


def summarize_timings(
    latencies_seconds: Sequence[float], *, total_seconds: float | None = None
) -> TimingSummary:
    """Summarize latency samples with interpolated percentiles and throughput."""
    values = [float(value) for value in latencies_seconds]
    if not values:
        raise CostError("cannot summarize an empty latency sample")
    for value in values:
        if not math.isfinite(value) or value < 0:
            raise CostError("latencies must be non-negative finite numbers")

    total = sum(values) if total_seconds is None else float(total_seconds)
    if not math.isfinite(total) or total <= 0:
        raise CostError("total_seconds must be a positive finite number")

    return TimingSummary(
        p50_seconds=_percentile(values, 0.5),
        p95_seconds=_percentile(values, 0.95),
        samples=len(values),
        total_seconds=total,
        throughput_images_per_second=len(values) / total,
    )


def summarize_energy(samples: Sequence[PowerSample], *, images: int) -> EnergySummary:
    """Integrate power samples trapezoidally into energy and energy per image."""
    values = list(samples)
    if len(values) < 2:
        raise CostError("energy needs at least two power samples")
    if images < 1:
        raise CostError("images must be at least 1")

    for index in range(1, len(values)):
        if not values[index].timestamp_seconds > values[index - 1].timestamp_seconds:
            raise CostError("power sample timestamps must be strictly increasing")

    for sample in values:
        if not math.isfinite(sample.timestamp_seconds):
            raise CostError("power sample timestamps must be finite")
        if not math.isfinite(sample.power_watts) or sample.power_watts <= 0:
            raise CostError("power samples must be positive finite numbers")

    total_joules = 0.0
    for first, second in zip(values, values[1:], strict=False):
        delta = second.timestamp_seconds - first.timestamp_seconds
        total_joules += delta * (first.power_watts + second.power_watts) / 2.0

    duration = values[-1].timestamp_seconds - values[0].timestamp_seconds
    if not math.isfinite(total_joules) or total_joules <= 0:
        raise CostError("power samples do not describe a positive energy expenditure")
    if not math.isfinite(duration) or duration <= 0:
        raise CostError("power samples do not describe a positive duration")

    return EnergySummary(
        total_joules=total_joules,
        duration_seconds=duration,
        average_power_watts=total_joules / duration,
        j_per_image=total_joules / images,
        samples=len(values),
    )


def cost_per_1000_pages(
    *,
    seconds_per_image: float,
    crops_per_page: float,
    price_per_gpu_hour: float,
) -> float:
    """Derive the GPU-hour cost of processing 1,000 pages."""
    for name, value in (
        ("seconds_per_image", seconds_per_image),
        ("crops_per_page", crops_per_page),
        ("price_per_gpu_hour", price_per_gpu_hour),
    ):
        if not math.isfinite(value) or value <= 0:
            raise CostError(f"{name} must be a positive finite number")
    seconds = seconds_per_image * crops_per_page * 1000.0
    return seconds * price_per_gpu_hour / 3600.0


def build_manifest(
    measurement: Measurement,
    config: CostConfig,
    *,
    crops_per_page: float | None = None,
) -> dict[str, Any]:
    """Build the cost manifest from a measurement and a price config."""
    crops = float(config.crops_per_page if crops_per_page is None else crops_per_page)
    if not math.isfinite(crops) or crops <= 0:
        raise CostError("crops_per_page must be a positive finite number")
    if not math.isfinite(config.price_per_gpu_hour) or config.price_per_gpu_hour <= 0:
        raise CostError("price_per_gpu_hour must be a positive finite number")

    timings = summarize_timings(
        measurement.latencies_seconds, total_seconds=measurement.total_seconds
    )
    hardware = measurement.hardware
    if hardware.kind not in ("cpu", "gpu"):
        raise CostError(f"unknown hardware kind '{hardware.kind}'")

    latency: dict[str, Any] = {
        "p50_seconds": timings.p50_seconds,
        "p95_seconds": timings.p95_seconds,
        "samples": timings.samples,
        "total_seconds": timings.total_seconds,
        "throughput_images_per_second": timings.throughput_images_per_second,
    }

    if hardware.kind == "gpu":
        if not measurement.power_samples:
            raise CostError("gpu measurements require power samples")
        energy_summary = summarize_energy(measurement.power_samples, images=timings.samples)
        energy: dict[str, Any] = {
            "j_per_image": energy_summary.j_per_image,
            "total_joules": energy_summary.total_joules,
            "average_power_watts": energy_summary.average_power_watts,
            "samples": energy_summary.samples,
            "power_samples_watts": [sample.power_watts for sample in measurement.power_samples],
        }
        energy_per_1000: float | str = energy_summary.j_per_image * crops * 1000.0
        vram: int | str = (
            hardware.vram_peak_bytes if hardware.vram_peak_bytes is not None else _NOT_APPLICABLE
        )
    else:
        energy = {
            "j_per_image": _NOT_APPLICABLE,
            "total_joules": _NOT_APPLICABLE,
            "average_power_watts": _NOT_APPLICABLE,
            "samples": 0,
            "power_samples_watts": _NOT_APPLICABLE,
        }
        energy_per_1000 = _NOT_APPLICABLE
        vram = _NOT_APPLICABLE

    ram: int | str = (
        hardware.ram_peak_bytes if hardware.ram_peak_bytes is not None else _NOT_APPLICABLE
    )
    seconds_per_1000 = timings.p50_seconds * crops * 1000.0
    usd_per_1000 = seconds_per_1000 * config.price_per_gpu_hour / 3600.0

    return {
        "command": "cost",
        "workload": "synthetic",
        "images": timings.samples,
        "crops_per_page": crops,
        "hardware": {
            "kind": hardware.kind,
            "name": hardware.name,
            "cpu_count": hardware.cpu_count,
            "ram_peak_bytes": ram,
            "vram_peak_bytes": vram,
        },
        "latency": latency,
        "energy": energy,
        "pricing": {
            "price_per_gpu_hour": config.price_per_gpu_hour,
            "currency": config.currency,
            "source": config.source,
            "consulted": config.consulted,
        },
        "per_1000_pages": {
            "seconds": seconds_per_1000,
            "usd": usd_per_1000,
            "energy_joules": energy_per_1000,
        },
    }


def run_cost(
    config_path: str | Path,
    output_dir: str | Path,
    *,
    images: int = 100,
    per_image_seconds: float = 0.001,
    device: str = "auto",
    crops_per_page: float | None = None,
) -> CostResult:
    """Run a synthetic workload, measure it, and write the cost manifest."""
    if images < 1:
        raise CostError("images must be at least 1")
    if not math.isfinite(per_image_seconds) or per_image_seconds < 0:
        raise CostError("per_image_seconds must be a non-negative finite number")

    config = load_cost_config(config_path)
    hardware = detect_hardware(device)

    latencies: list[float] = []
    power_samples: list[PowerSample] = []
    peak_vram: int | None = None

    workload_start = time.perf_counter()
    if hardware.kind == "gpu":
        power_samples.append(PowerSample(timestamp_seconds=0.0, power_watts=_sample_power_watts()))

    for _ in range(images):
        step_start = time.perf_counter()
        _busy_wait_until(step_start + per_image_seconds)
        latencies.append(time.perf_counter() - step_start)

        if hardware.kind == "gpu":
            timestamp = time.perf_counter() - workload_start
            power = _sample_power_watts()
            if timestamp > power_samples[-1].timestamp_seconds:
                power_samples.append(PowerSample(timestamp_seconds=timestamp, power_watts=power))
            used = _gpu_memory_used_bytes()
            peak_vram = used if peak_vram is None else max(peak_vram, used)

    total_seconds = time.perf_counter() - workload_start

    ram_peak = _peak_ram_bytes()
    if ram_peak is not None:
        hardware = replace(hardware, ram_peak_bytes=ram_peak)
    if hardware.kind == "gpu" and peak_vram is not None:
        hardware = replace(hardware, vram_peak_bytes=peak_vram)

    measurement = Measurement(
        latencies_seconds=latencies,
        total_seconds=total_seconds,
        hardware=hardware,
        power_samples=tuple(power_samples),
    )
    manifest = build_manifest(measurement, config, crops_per_page=crops_per_page)

    output = Path(output_dir)
    _write_text_atomic(
        output / "manifest.json",
        json.dumps(manifest, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True) + "\n",
    )

    latency = manifest["latency"]
    per_1000 = manifest["per_1000_pages"]
    return CostResult(
        images=int(manifest["images"]),
        p50_seconds=float(latency["p50_seconds"]),
        p95_seconds=float(latency["p95_seconds"]),
        usd_per_1000_pages=float(per_1000["usd"]),
        output=output,
    )


def _validate_cost_data(data: dict[Any, Any]) -> None:
    for key in _REQUIRED_KEYS:
        if key not in data:
            raise CostError(f"missing required key '{key}'")

    for key in data:
        if key not in _REQUIRED_KEYS:
            raise CostError(f"unknown key '{key}'")

    _require_positive_number(data, "price_per_gpu_hour")
    _require_positive_number(data, "crops_per_page")
    for key in ("currency", "source"):
        value = data[key]
        if not isinstance(value, str) or not value.strip():
            raise CostError(f"key '{key}' must be a non-empty string")
    _parse_consulted(data["consulted"])


def _require_positive_number(data: dict[Any, Any], key: str) -> None:
    value = data[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CostError(f"key '{key}' must be a positive finite number")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise CostError(f"key '{key}' must be a positive finite number")


def _parse_consulted(value: Any) -> str:
    if isinstance(value, str):
        text = value.strip()
        if not _ISO_DATE.fullmatch(text):
            raise CostError("key 'consulted' must be a bare ISO date (YYYY-MM-DD)")
        try:
            date.fromisoformat(text)
        except ValueError as exc:
            raise CostError("key 'consulted' must be a valid ISO date (YYYY-MM-DD)") from exc
        return text
    if type(value) is date:
        return value.isoformat()
    raise CostError("key 'consulted' must be a bare ISO date (YYYY-MM-DD)")


def _cpu_hardware() -> HardwareInfo:
    name = platform.processor() or platform.machine() or platform.platform()
    return HardwareInfo(
        kind="cpu",
        name=name or "cpu",
        cpu_count=max(1, os.cpu_count() or 1),
        ram_peak_bytes=_peak_ram_bytes(),
        vram_peak_bytes=None,
    )


def _gpu_hardware() -> HardwareInfo:
    line = _nvidia_smi_query("name", "memory.total")
    name_part, _, memory_part = line.partition(",")
    name = name_part.strip()
    if not name:
        raise CostError("no usable NVIDIA GPU: nvidia-smi reported no device name")
    try:
        total_mib = float(memory_part.strip())
    except ValueError as exc:
        raise CostError("cannot read NVIDIA GPU memory from nvidia-smi") from exc
    if not math.isfinite(total_mib) or total_mib <= 0:
        raise CostError("cannot read NVIDIA GPU memory from nvidia-smi")
    return HardwareInfo(
        kind="gpu",
        name=name,
        cpu_count=max(1, os.cpu_count() or 1),
        ram_peak_bytes=_peak_ram_bytes(),
        vram_peak_bytes=int(total_mib * 1024 * 1024),
    )


def _nvidia_smi_query(*fields: str) -> str:
    command = [
        "nvidia-smi",
        f"--query-gpu={','.join(fields)}",
        "--format=csv,noheader,nounits",
    ]
    try:
        completed = subprocess.run(command, capture_output=True, text=True, timeout=30, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        raise CostError("no usable NVIDIA GPU: nvidia-smi could not be executed") from exc
    if completed.returncode != 0:
        detail = completed.stderr.strip() or f"exit code {completed.returncode}"
        raise CostError(f"nvidia-smi failed: {detail}")
    lines = [line for line in completed.stdout.splitlines() if line.strip()]
    if not lines:
        raise CostError("no usable NVIDIA GPU: nvidia-smi reported no devices")
    return lines[0]


def sample_power_watts() -> float:
    """Read the current GPU power draw in watts via nvidia-smi."""
    return _sample_power_watts()


def gpu_memory_used_bytes() -> int:
    """Read the current GPU memory usage in bytes via nvidia-smi."""
    return _gpu_memory_used_bytes()


def _sample_power_watts() -> float:
    raw = _nvidia_smi_query("power.draw").strip()
    try:
        value = float(raw)
    except ValueError as exc:
        raise CostError(f"nvidia-smi returned an unusable power reading: {raw!r}") from exc
    if not math.isfinite(value) or value <= 0:
        raise CostError(f"nvidia-smi returned an unusable power reading: {raw!r}")
    return value


def _gpu_memory_used_bytes() -> int:
    raw = _nvidia_smi_query("memory.used").strip()
    try:
        value = float(raw)
    except ValueError as exc:
        raise CostError(f"nvidia-smi returned an unusable memory reading: {raw!r}") from exc
    if not math.isfinite(value) or value < 0:
        raise CostError(f"nvidia-smi returned an unusable memory reading: {raw!r}")
    return int(round(value * 1024 * 1024))


def _peak_ram_bytes() -> int | None:
    try:
        import resource
    except ImportError:  # pragma: no cover - Windows only
        return None
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return int(usage)
    return int(usage) * 1024


def _busy_wait_until(deadline: float) -> None:
    while time.perf_counter() < deadline:
        pass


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
    "CostConfig",
    "CostError",
    "CostResult",
    "EnergySummary",
    "HardwareInfo",
    "Measurement",
    "PowerSample",
    "TimingSummary",
    "build_manifest",
    "cost_per_1000_pages",
    "detect_hardware",
    "gpu_memory_used_bytes",
    "load_cost_config",
    "run_cost",
    "sample_power_watts",
    "summarize_energy",
    "summarize_timings",
]
