"""Black-box tests for the cost meter and reference pricing (issue #7).

Two layers are exercised:

- Unit tests against the ``htrbench.cost`` public seam (``load_cost_config``,
  ``detect_hardware``, ``summarize_timings``, ``summarize_energy``,
  ``cost_per_1000_pages``, ``build_manifest``). These fail with
  ``ModuleNotFoundError`` while the module does not exist — the expected
  failure for this phase.
- CLI tests running ``python -m htrbench cost`` as a subprocess (same harness
  as ``test_cli.py``), against cost YAML configs written in ``tmp_path``.

No GPU and no network are required: GPU behavior is exercised through
``build_manifest`` with an injected ``HardwareInfo(kind="gpu")`` and synthetic
``PowerSample`` objects, and ``detect_hardware("gpu")`` is only asserted to
raise on hosts without ``nvidia-smi``. Values that cannot be measured must be
the literal string ``"N/A"`` — never ``0`` or ``null``.
"""

import json
import math
import re
import shutil
from pathlib import Path

import pytest
import yaml
from test_cli import run_module

VALID_COST_CONFIG = {
    "price_per_gpu_hour": 2.19,
    "currency": "USD",
    "source": "vast.ai — RTX 4090 market price",
    "consulted": "2026-12-06",
    "crops_per_page": 446.0,
}

REQUIRED_KEYS = ("price_per_gpu_hour", "currency", "source", "consulted", "crops_per_page")


def write_cost_config(path: Path, data: dict) -> Path:
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def run_cost(config: Path, output: Path, **flags: object):
    args = ["cost", "--config", str(config), "--output", str(output)]
    for name, value in flags.items():
        args += [f"--{name.replace('_', '-')}", str(value)]
    return run_module(*args)


def read_manifest(output: Path) -> dict:
    return json.loads((output / "manifest.json").read_text(encoding="utf-8"))


def is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


# ---------------------------------------------------------------------------
# 1. summarize_timings: p50/p95 by linear interpolation, throughput
# ---------------------------------------------------------------------------


class TestSummarizeTimings:
    def test_known_list_gives_exact_interpolated_percentiles(self) -> None:
        from htrbench.cost import summarize_timings

        # position = (n - 1) * q, linear interpolation between closest ranks.
        # p50: position 1.5 -> 2.0 + 0.5 * (3.0 - 2.0) = 2.5
        # p95: position 2.85 -> 3.0 + 0.85 * (4.0 - 3.0) = 3.85
        summary = summarize_timings([1.0, 2.0, 3.0, 4.0])

        assert summary.p50_seconds == pytest.approx(2.5)
        assert summary.p95_seconds == pytest.approx(3.85)
        assert summary.samples == 4
        assert summary.total_seconds == pytest.approx(10.0)
        assert summary.throughput_images_per_second == pytest.approx(4.0 / 10.0)

    def test_p95_is_never_smaller_than_p50(self) -> None:
        from htrbench.cost import summarize_timings

        datasets = (
            [0.001] * 100,
            [1.0],
            [5.0, 1.0, 3.0, 2.0, 4.0, 2.5],
            [0.1, 100.0, 0.2],
        )
        for latencies in datasets:
            summary = summarize_timings(latencies)
            assert summary.p95_seconds >= summary.p50_seconds, latencies

    def test_total_seconds_override_changes_throughput_not_percentiles(self) -> None:
        from htrbench.cost import summarize_timings

        summary = summarize_timings([1.0, 2.0, 3.0, 4.0], total_seconds=2.0)

        assert summary.p50_seconds == pytest.approx(2.5)
        assert summary.p95_seconds == pytest.approx(3.85)
        assert summary.total_seconds == pytest.approx(2.0)
        assert summary.throughput_images_per_second == pytest.approx(4.0 / 2.0)

    @pytest.mark.parametrize(
        ("latencies", "total_seconds"),
        [
            ([], None),  # empty input
            ([0.5, float("nan")], None),  # non-finite latency
            ([0.5, float("inf")], None),  # non-finite latency
            ([0.5, -0.1], None),  # negative latency
            ([0.5], 0.0),  # non-positive total
            ([0.5], -1.0),  # non-positive total
        ],
    )
    def test_invalid_inputs_raise_cost_error(
        self, latencies: list[float], total_seconds: float | None
    ) -> None:
        from htrbench.cost import CostError, summarize_timings

        with pytest.raises(CostError):
            summarize_timings(latencies, total_seconds=total_seconds)


# ---------------------------------------------------------------------------
# 2. detect_hardware: cpu/gpu/invalid, VRAM only on GPU
# ---------------------------------------------------------------------------


class TestDetectHardware:
    def test_cpu_is_forced_even_on_a_gpu_host_and_has_no_vram(self) -> None:
        from htrbench.cost import detect_hardware

        info = detect_hardware("cpu")

        assert info.kind == "cpu"
        assert info.vram_peak_bytes is None
        assert info.cpu_count >= 1
        assert isinstance(info.name, str) and info.name

    def test_ram_peak_is_a_positive_int_when_the_platform_allows_it(self) -> None:
        from htrbench.cost import detect_hardware

        info = detect_hardware("cpu")

        assert isinstance(info.ram_peak_bytes, int) and info.ram_peak_bytes > 0

    def test_gpu_raises_cost_error_on_a_host_without_nvidia_gpu(self) -> None:
        if shutil.which("nvidia-smi") is not None:
            pytest.skip("NVIDIA GPU present on this host; the raise path cannot be exercised")
        from htrbench.cost import CostError, detect_hardware

        with pytest.raises(CostError):
            detect_hardware("gpu")

    def test_invalid_device_raises_cost_error(self) -> None:
        from htrbench.cost import CostError, detect_hardware

        with pytest.raises(CostError):
            detect_hardware("frobnicate")


# ---------------------------------------------------------------------------
# 3. load_cost_config: schema validation, key names in errors
# ---------------------------------------------------------------------------


class TestLoadCostConfig:
    def test_valid_config_returns_all_values(self, tmp_path: Path) -> None:
        from htrbench.cost import load_cost_config

        path = write_cost_config(tmp_path / "custo.yaml", dict(VALID_COST_CONFIG))
        config = load_cost_config(path)

        assert config.price_per_gpu_hour == pytest.approx(2.19)
        assert config.currency == "USD"
        assert config.source == "vast.ai — RTX 4090 market price"
        assert config.consulted == "2026-12-06"
        assert config.crops_per_page == pytest.approx(446.0)

    @pytest.mark.parametrize("key", REQUIRED_KEYS)
    def test_missing_key_raises_cost_error_naming_the_key(self, tmp_path: Path, key: str) -> None:
        from htrbench.cost import CostError, load_cost_config

        data = {k: v for k, v in VALID_COST_CONFIG.items() if k != key}
        path = write_cost_config(tmp_path / "custo.yaml", data)

        with pytest.raises(CostError) as excinfo:
            load_cost_config(path)

        assert key in str(excinfo.value)

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("price_per_gpu_hour", 0),
            ("price_per_gpu_hour", -2.19),
            ("crops_per_page", 0),
            ("crops_per_page", -1.0),
            ("currency", ""),
            ("source", ""),
            ("consulted", "not-a-date"),
            ("consulted", "2026-02-30"),  # impossible calendar date
            ("consulted", "2026-12-06T10:00:00"),  # not a bare ISO date
        ],
    )
    def test_invalid_value_raises_cost_error_naming_the_key(
        self, tmp_path: Path, field: str, value: object
    ) -> None:
        from htrbench.cost import CostError, load_cost_config

        data = VALID_COST_CONFIG | {field: value}
        path = write_cost_config(tmp_path / "custo.yaml", data)

        with pytest.raises(CostError) as excinfo:
            load_cost_config(path)

        assert field in str(excinfo.value)

    def test_unknown_key_is_rejected_and_named(self, tmp_path: Path) -> None:
        from htrbench.cost import CostError, load_cost_config

        data = VALID_COST_CONFIG | {"preco_por_hora": 1.0}
        path = write_cost_config(tmp_path / "custo.yaml", data)

        with pytest.raises(CostError) as excinfo:
            load_cost_config(path)

        assert "preco_por_hora" in str(excinfo.value)

    def test_malformed_yaml_raises_cost_error(self, tmp_path: Path) -> None:
        from htrbench.cost import CostError, load_cost_config

        path = tmp_path / "custo.yaml"
        path.write_text("price_per_gpu_hour: [this is: not valid yaml\n", encoding="utf-8")

        with pytest.raises(CostError):
            load_cost_config(path)

    def test_unreadable_file_raises_cost_error(self, tmp_path: Path) -> None:
        from htrbench.cost import CostError, load_cost_config

        with pytest.raises(CostError):
            load_cost_config(tmp_path / "ghost.yaml")


# ---------------------------------------------------------------------------
# 4. cost_per_1000_pages: derivation from the configured price
# ---------------------------------------------------------------------------


class TestCostPer1000Pages:
    def test_known_value(self) -> None:
        from htrbench.cost import cost_per_1000_pages

        # 0.001 s/image * 446 crops/page * 1000 pages = 446 s = 0.1238889 h
        # 0.1238889 h * 2.19 USD/h = 0.2713166... USD
        cost = cost_per_1000_pages(
            seconds_per_image=0.001, crops_per_page=446.0, price_per_gpu_hour=2.19
        )

        assert cost == pytest.approx(0.27131666666666666, rel=1e-9)

    def test_doubling_the_price_exactly_doubles_the_cost(self) -> None:
        from htrbench.cost import cost_per_1000_pages

        base = cost_per_1000_pages(
            seconds_per_image=0.5, crops_per_page=446.0, price_per_gpu_hour=2.19
        )
        doubled = cost_per_1000_pages(
            seconds_per_image=0.5, crops_per_page=446.0, price_per_gpu_hour=4.38
        )

        assert doubled == pytest.approx(2.0 * base)

    def test_cost_scales_linearly_with_crops_per_page(self) -> None:
        from htrbench.cost import cost_per_1000_pages

        base = cost_per_1000_pages(
            seconds_per_image=0.25, crops_per_page=200.0, price_per_gpu_hour=3.0
        )
        doubled = cost_per_1000_pages(
            seconds_per_image=0.25, crops_per_page=400.0, price_per_gpu_hour=3.0
        )

        assert doubled == pytest.approx(2.0 * base)

    @pytest.mark.parametrize(
        ("seconds_per_image", "crops_per_page", "price_per_gpu_hour"),
        [
            (float("nan"), 446.0, 2.19),
            (0.001, float("inf"), 2.19),
            (0.001, 446.0, 0.0),
            (0.001, 446.0, -2.19),
            (-0.001, 446.0, 2.19),
        ],
    )
    def test_invalid_inputs_raise_cost_error(
        self, seconds_per_image: float, crops_per_page: float, price_per_gpu_hour: float
    ) -> None:
        from htrbench.cost import CostError, cost_per_1000_pages

        with pytest.raises(CostError):
            cost_per_1000_pages(
                seconds_per_image=seconds_per_image,
                crops_per_page=crops_per_page,
                price_per_gpu_hour=price_per_gpu_hour,
            )


# ---------------------------------------------------------------------------
# 5. summarize_energy: trapezoidal integration over power samples
# ---------------------------------------------------------------------------


class TestSummarizeEnergy:
    def test_constant_power_gives_power_times_duration(self) -> None:
        from htrbench.cost import PowerSample, summarize_energy

        samples = [
            PowerSample(timestamp_seconds=0.0, power_watts=200.0),
            PowerSample(timestamp_seconds=1.0, power_watts=200.0),
            PowerSample(timestamp_seconds=2.0, power_watts=200.0),
        ]

        summary = summarize_energy(samples, images=10)

        assert summary.total_joules == pytest.approx(400.0)  # 200 W over 2 s
        assert summary.duration_seconds == pytest.approx(2.0)
        assert summary.average_power_watts == pytest.approx(200.0)
        assert summary.j_per_image == pytest.approx(40.0)  # 400 J / 10 images
        assert summary.samples == 3

    def test_total_joules_match_average_power_times_duration(self) -> None:
        from htrbench.cost import PowerSample, summarize_energy

        samples = [
            PowerSample(timestamp_seconds=0.0, power_watts=100.0),
            PowerSample(timestamp_seconds=0.5, power_watts=220.0),
            PowerSample(timestamp_seconds=1.5, power_watts=180.0),
        ]

        summary = summarize_energy(samples, images=3)

        assert summary.total_joules == pytest.approx(
            summary.average_power_watts * summary.duration_seconds
        )
        # Trapezoidal: 0.5 * (100+220)/2 + 1.0 * (220+180)/2 = 80 + 200
        assert summary.total_joules == pytest.approx(280.0)
        assert summary.j_per_image == pytest.approx(280.0 / 3.0)

    def test_all_zero_power_is_rejected_not_reported_as_zero_energy(self) -> None:
        from htrbench.cost import CostError, PowerSample, summarize_energy

        samples = [
            PowerSample(timestamp_seconds=0.0, power_watts=0.0),
            PowerSample(timestamp_seconds=1.0, power_watts=0.0),
        ]

        with pytest.raises(CostError):
            summarize_energy(samples, images=2)

    def test_single_sample_is_rejected(self) -> None:
        from htrbench.cost import CostError, PowerSample, summarize_energy

        with pytest.raises(CostError):
            summarize_energy([PowerSample(timestamp_seconds=0.0, power_watts=200.0)], images=1)

    def test_less_than_one_image_is_rejected(self) -> None:
        from htrbench.cost import CostError, PowerSample, summarize_energy

        samples = [
            PowerSample(timestamp_seconds=0.0, power_watts=200.0),
            PowerSample(timestamp_seconds=1.0, power_watts=200.0),
        ]

        with pytest.raises(CostError):
            summarize_energy(samples, images=0)

    def test_non_increasing_timestamps_are_rejected(self) -> None:
        from htrbench.cost import CostError, PowerSample, summarize_energy

        repeated = [
            PowerSample(timestamp_seconds=0.0, power_watts=200.0),
            PowerSample(timestamp_seconds=0.0, power_watts=200.0),
        ]
        decreasing = [
            PowerSample(timestamp_seconds=1.0, power_watts=200.0),
            PowerSample(timestamp_seconds=0.0, power_watts=200.0),
        ]
        for samples in (repeated, decreasing):
            with pytest.raises(CostError):
                summarize_energy(samples, images=1)

    def test_negative_or_non_finite_power_is_rejected(self) -> None:
        from htrbench.cost import CostError, PowerSample, summarize_energy

        negative = [
            PowerSample(timestamp_seconds=0.0, power_watts=-1.0),
            PowerSample(timestamp_seconds=1.0, power_watts=200.0),
        ]
        non_finite = [
            PowerSample(timestamp_seconds=0.0, power_watts=float("nan")),
            PowerSample(timestamp_seconds=1.0, power_watts=200.0),
        ]
        for samples in (negative, non_finite):
            with pytest.raises(CostError):
                summarize_energy(samples, images=1)


# ---------------------------------------------------------------------------
# 6. build_manifest: pure report from an already-collected measurement
# ---------------------------------------------------------------------------

GPU_HARDWARE_KWARGS = {
    "kind": "gpu",
    "name": "NVIDIA GeForce RTX 4090 (injected)",
    "cpu_count": 8,
    "ram_peak_bytes": 16 * 1024**3,
    "vram_peak_bytes": 8 * 1024**3,
}

GPU_POWER_SAMPLES = [
    {"timestamp_seconds": 0.0, "power_watts": 200.0},
    {"timestamp_seconds": 1.0, "power_watts": 200.0},
    {"timestamp_seconds": 2.0, "power_watts": 200.0},
]


def make_measurement(kind: str = "cpu", with_power: bool = False, images: int = 10):
    from htrbench.cost import HardwareInfo, Measurement, PowerSample

    hardware_kwargs = dict(GPU_HARDWARE_KWARGS)
    hardware_kwargs["kind"] = kind
    if kind == "cpu":
        hardware_kwargs["vram_peak_bytes"] = None
    power_samples = ()
    if with_power:
        power_samples = tuple(PowerSample(**sample) for sample in GPU_POWER_SAMPLES)
    return Measurement(
        latencies_seconds=[0.1] * images,
        total_seconds=1.0,
        hardware=HardwareInfo(**hardware_kwargs),
        power_samples=power_samples,
    )


def make_cost_config(price_per_gpu_hour: float = 2.19, crops_per_page: float = 446.0):
    from htrbench.cost import CostConfig

    return CostConfig(
        path=Path("custo.yaml"),
        price_per_gpu_hour=price_per_gpu_hour,
        currency="USD",
        source="vast.ai — RTX 4090 market price",
        consulted="2026-12-06",
        crops_per_page=crops_per_page,
    )


class TestBuildManifest:
    def test_gpu_manifest_reports_positive_energy_and_vram(self) -> None:
        from htrbench.cost import build_manifest

        manifest = build_manifest(
            make_measurement(kind="gpu", with_power=True, images=10),
            make_cost_config(),
        )

        energy = manifest["energy"]
        assert is_number(energy["j_per_image"]) and energy["j_per_image"] > 0
        assert is_number(energy["total_joules"]) and energy["total_joules"] > 0
        assert is_number(energy["average_power_watts"]) and energy["average_power_watts"] > 0
        assert energy["j_per_image"] == pytest.approx(40.0)  # 400 J / 10 images
        assert energy["samples"] == 3
        assert energy["power_samples_watts"] == [200.0, 200.0, 200.0]
        assert all(is_number(value) and value > 0 for value in energy["power_samples_watts"])

        assert manifest["hardware"]["kind"] == "gpu"
        assert is_number(manifest["hardware"]["vram_peak_bytes"])
        assert manifest["hardware"]["vram_peak_bytes"] == 8 * 1024**3
        assert is_number(manifest["hardware"]["ram_peak_bytes"])

        per_1000 = manifest["per_1000_pages"]
        assert is_number(per_1000["energy_joules"]) and per_1000["energy_joules"] > 0
        assert per_1000["energy_joules"] == pytest.approx(
            energy["j_per_image"] * manifest["crops_per_page"] * 1000
        )

    def test_gpu_energy_totals_are_compatible_with_average_power(self) -> None:
        from htrbench.cost import build_manifest

        manifest = build_manifest(
            make_measurement(kind="gpu", with_power=True, images=10),
            make_cost_config(),
        )

        energy = manifest["energy"]
        # Injected samples: 200 W constant over 2 s -> 400 J, 200 W average.
        assert energy["total_joules"] == pytest.approx(400.0)
        assert energy["average_power_watts"] == pytest.approx(200.0)
        assert energy["total_joules"] == pytest.approx(
            energy["average_power_watts"] * 2.0  # known duration of the injected samples
        )

    def test_gpu_without_power_samples_raises_cost_error(self) -> None:
        from htrbench.cost import CostError, build_manifest

        with pytest.raises(CostError):
            build_manifest(
                make_measurement(kind="gpu", with_power=False, images=10),
                make_cost_config(),
            )

    def test_cpu_energy_is_na_even_when_power_samples_are_present(self) -> None:
        from htrbench.cost import build_manifest

        manifest = build_manifest(
            make_measurement(kind="cpu", with_power=True, images=10),
            make_cost_config(),
        )

        energy = manifest["energy"]
        assert energy["j_per_image"] == "N/A"
        assert energy["total_joules"] == "N/A"
        assert energy["average_power_watts"] == "N/A"
        assert energy["power_samples_watts"] == "N/A"
        assert manifest["per_1000_pages"]["energy_joules"] == "N/A"
        assert manifest["hardware"]["vram_peak_bytes"] == "N/A"

    def test_manifest_records_hardware_and_pricing_provenance(self) -> None:
        from htrbench.cost import build_manifest

        config = make_cost_config()
        manifest = build_manifest(make_measurement(kind="cpu", images=10), config)

        hardware = manifest["hardware"]
        assert hardware["kind"] == "cpu"
        assert hardware["name"] == "NVIDIA GeForce RTX 4090 (injected)"
        assert hardware["cpu_count"] == 8

        pricing = manifest["pricing"]
        assert pricing["price_per_gpu_hour"] == pytest.approx(config.price_per_gpu_hour)
        assert pricing["currency"] == config.currency
        assert pricing["source"] == config.source
        assert pricing["consulted"] == config.consulted

    def test_different_prices_change_usd_in_the_same_proportion(self) -> None:
        from htrbench.cost import build_manifest

        measurement = make_measurement(kind="cpu", images=10)
        cheap = build_manifest(measurement, make_cost_config(price_per_gpu_hour=2.19))
        dear = build_manifest(measurement, make_cost_config(price_per_gpu_hour=4.38))

        cheap_usd = cheap["per_1000_pages"]["usd"]
        dear_usd = dear["per_1000_pages"]["usd"]
        assert is_number(cheap_usd) and cheap_usd > 0
        # Same measurement, so the only driver of the change is the price.
        assert dear_usd == pytest.approx(2.0 * cheap_usd)

    def test_crops_per_page_override_is_used(self) -> None:
        from htrbench.cost import build_manifest

        config = make_cost_config(crops_per_page=446.0)
        manifest = build_manifest(
            make_measurement(kind="cpu", images=10), config, crops_per_page=100.0
        )

        assert manifest["crops_per_page"] == pytest.approx(100.0)
        assert manifest["per_1000_pages"]["seconds"] == pytest.approx(
            manifest["latency"]["p50_seconds"] * 100.0 * 1000
        )


# ---------------------------------------------------------------------------
# 7. CLI: htrbench cost — synthetic workload, manifest shape, errors
# ---------------------------------------------------------------------------


class TestCostCommand:
    def test_help_lists_all_options(self) -> None:
        result = run_module("cost", "--help")

        assert result.returncode == 0, result.stderr
        combined = result.stdout + result.stderr
        for option in (
            "--config",
            "--output",
            "--images",
            "--per-image-seconds",
            "--device",
            "--crops-per-page",
        ):
            assert option in combined, f"missing {option} in cost help"

    def test_top_level_help_lists_the_cost_subcommand(self) -> None:
        result = run_module("--help")

        assert result.returncode == 0, result.stderr
        assert "cost" in result.stdout

    def test_cpu_run_writes_a_manifest_with_the_expected_shape(self, tmp_path: Path) -> None:
        config = write_cost_config(tmp_path / "custo.yaml", dict(VALID_COST_CONFIG))
        output = tmp_path / "out"

        result = run_cost(config, output, images=10, per_image_seconds=0.001, device="cpu")

        assert result.returncode == 0, result.stderr
        assert "Traceback" not in result.stdout + result.stderr
        manifest = read_manifest(output)

        for key in (
            "command",
            "workload",
            "images",
            "hardware",
            "latency",
            "energy",
            "pricing",
            "per_1000_pages",
        ):
            assert key in manifest, f"manifest missing key {key}"

        assert manifest["command"] == "cost"
        assert manifest["workload"] == "synthetic"
        assert manifest["images"] == 10
        assert manifest["crops_per_page"] == pytest.approx(446.0)

        hardware = manifest["hardware"]
        assert hardware["kind"] == "cpu"
        assert hardware["vram_peak_bytes"] == "N/A"
        assert is_number(hardware["ram_peak_bytes"]) and hardware["ram_peak_bytes"] > 0
        assert hardware["cpu_count"] >= 1

        latency = manifest["latency"]
        assert latency["samples"] == 10
        assert is_number(latency["p50_seconds"])
        assert is_number(latency["p95_seconds"])
        assert latency["p95_seconds"] >= latency["p50_seconds"]
        assert is_number(latency["throughput_images_per_second"])
        assert latency["throughput_images_per_second"] > 0

        pricing = manifest["pricing"]
        assert pricing["price_per_gpu_hour"] == pytest.approx(2.19)
        assert pricing["currency"] == "USD"
        assert pricing["source"] == VALID_COST_CONFIG["source"]
        assert pricing["consulted"] == "2026-12-06"

    def test_cpu_run_derives_per_1000_pages_from_the_configured_price(self, tmp_path: Path) -> None:
        config = write_cost_config(tmp_path / "custo.yaml", dict(VALID_COST_CONFIG))
        output = tmp_path / "out"

        result = run_cost(config, output, images=10, per_image_seconds=0.001, device="cpu")

        assert result.returncode == 0, result.stderr
        manifest = read_manifest(output)

        per_1000 = manifest["per_1000_pages"]
        assert per_1000["seconds"] == pytest.approx(
            manifest["latency"]["p50_seconds"] * manifest["crops_per_page"] * 1000
        )
        assert per_1000["usd"] == pytest.approx(
            per_1000["seconds"] * manifest["pricing"]["price_per_gpu_hour"] / 3600
        )

    def test_cpu_run_energy_is_never_reported_as_zero__guard_fails_if_energy_is_zero(
        self, tmp_path: Path
    ) -> None:
        # REGRESSION GUARD: this test fails if CPU energy is reported as 0.
        # On CPU the energy must be the literal "N/A" — never 0, 0.0 or null.
        config = write_cost_config(tmp_path / "custo.yaml", dict(VALID_COST_CONFIG))
        output = tmp_path / "out"

        result = run_cost(config, output, images=10, per_image_seconds=0.001, device="cpu")

        assert result.returncode == 0, result.stderr
        manifest = read_manifest(output)

        energy = manifest["energy"]
        for field in ("j_per_image", "total_joules", "average_power_watts"):
            value = energy[field]
            assert value == "N/A" or (is_number(value) and value > 0), (
                f"REGRESSION GUARD: CPU energy must be 'N/A', never 0/null; "
                f"energy.{field} = {value!r}. This test fails if CPU energy "
                "is reported as zero."
            )
        assert energy["power_samples_watts"] == "N/A", (
            f"REGRESSION GUARD: CPU power samples must be 'N/A', "
            f"got {energy['power_samples_watts']!r}"
        )
        assert energy["samples"] == 0

        per_1000 = manifest["per_1000_pages"]
        assert per_1000["energy_joules"] == "N/A", (
            f"REGRESSION GUARD: CPU per-1000-pages energy must be 'N/A', "
            f"got {per_1000['energy_joules']!r}. This test fails if CPU energy "
            "is reported as zero."
        )

    def test_cli_two_configs_with_different_prices_change_usd_proportionally(
        self, tmp_path: Path
    ) -> None:
        base_config = write_cost_config(tmp_path / "base.yaml", dict(VALID_COST_CONFIG))
        dear_config = write_cost_config(
            tmp_path / "dear.yaml", VALID_COST_CONFIG | {"price_per_gpu_hour": 4.38}
        )
        base_output = tmp_path / "out-base"
        dear_output = tmp_path / "out-dear"

        base_result = run_cost(base_config, base_output, images=10, device="cpu")
        dear_result = run_cost(dear_config, dear_output, images=10, device="cpu")

        assert base_result.returncode == 0, base_result.stderr
        assert dear_result.returncode == 0, dear_result.stderr

        base_manifest = read_manifest(base_output)
        dear_manifest = read_manifest(dear_output)
        assert dear_manifest["pricing"]["price_per_gpu_hour"] == pytest.approx(4.38)

        base_usd = base_manifest["per_1000_pages"]["usd"]
        dear_usd = dear_manifest["per_1000_pages"]["usd"]
        assert is_number(base_usd) and is_number(dear_usd)
        # Each manifest's usd is derived from its own p50 and price; the
        # cross-run ratio is loose because p50 jitters by microseconds.
        assert dear_usd == pytest.approx(2.0 * base_usd, rel=0.05)

    def test_cli_crops_per_page_override_is_used(self, tmp_path: Path) -> None:
        config = write_cost_config(tmp_path / "custo.yaml", dict(VALID_COST_CONFIG))
        output = tmp_path / "out"

        result = run_cost(config, output, images=10, device="cpu", crops_per_page=100.0)

        assert result.returncode == 0, result.stderr
        manifest = read_manifest(output)
        assert manifest["crops_per_page"] == pytest.approx(100.0)
        assert manifest["per_1000_pages"]["seconds"] == pytest.approx(
            manifest["latency"]["p50_seconds"] * 100.0 * 1000
        )

    def test_missing_config_file_fails_cleanly(self, tmp_path: Path) -> None:
        ghost = tmp_path / "ghost.yaml"
        output = tmp_path / "out"

        result = run_cost(ghost, output)

        assert result.returncode != 0
        combined = result.stdout + result.stderr
        assert "Traceback" not in combined
        assert re.search(r"not found|does not exist|no such file", combined, re.IGNORECASE), (
            combined
        )
        assert not (output / "manifest.json").exists()

    def test_invalid_device_fails_cleanly(self, tmp_path: Path) -> None:
        config = write_cost_config(tmp_path / "custo.yaml", dict(VALID_COST_CONFIG))
        output = tmp_path / "out"

        result = run_cost(config, output, device="tpu")

        assert result.returncode != 0
        combined = result.stdout + result.stderr
        assert "Traceback" not in combined
        # The cost subparser itself must reject the choice (an unknown
        # top-level command also exits non-zero, so the error must name
        # --device and the offending value).
        assert "--device" in combined, combined
        assert "tpu" in combined, combined
        assert re.search(r"invalid choice", combined, re.IGNORECASE), combined

    def test_missing_required_options_fail(self, tmp_path: Path) -> None:
        result = run_module("cost")

        assert result.returncode != 0
        combined = result.stdout + result.stderr
        assert "Traceback" not in combined
        # The cost subparser must demand its own required options (an unknown
        # top-level command also exits non-zero, so the error must name them).
        assert "--config" in combined, combined
        assert "--output" in combined, combined
        assert re.search(r"required", combined, re.IGNORECASE), combined
