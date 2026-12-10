"""Black-box tests for the benchmark preprocessing variants (issue #41).

The benchmark path must apply the ADR 0008 variants (none/basic/complete) in
memory before inference, record the variant, application level, timing and
transform hash in the manifest, and keep the same sample ids across variants.

These tests are written against the new ``htrbench.benchmark_preprocess`` seam
and the ``preprocess_variant`` keyword of the three model benchmarks. At the
base commit the module does not exist and the keyword/flag are unknown, so the
whole file fails before the implementation.
"""

import json
import math
import re
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
import pytest
from test_paddle import (
    build_index,
    is_number,
    make_pipeline_module,
    read_manifest,
    write_cost_config,
)
from test_preprocess import (
    LINE_BAND,
    STROKE_ROWS,
    build_ruled_page,
    ink_fraction,
)
from test_qwen import _fake_module_dir, run_benchmark_cli

HEX64 = re.compile(r"^[0-9a-f]{64}$")
BENCHMARK_VARIANTS = ("none", "basic", "complete")
MODELS = ("paddleocr", "trocr", "qwen")


class ArrayAwareTranscriber:
    """Injected transcriber that accepts both a Path (variant none) and the
    in-memory BGR ndarray produced by the other variants."""

    def __init__(self, default: str = "texto") -> None:
        self.default = default
        self.calls: list[object] = []

    def transcribe(self, source: object) -> str:
        self.calls.append(source)
        return self.default


def write_ruled_page(path: Path, seed: int = 1) -> Path:
    image = build_ruled_page(seed=seed)
    assert cv2.imwrite(str(path), image)
    return path


def run_model(
    model: str,
    tmp_path: Path,
    *,
    variant: str,
    n: int = 3,
    level: str = "lines",
    output_name: str = "out",
    pass_variant: bool = True,
):
    """Run one model benchmark in-process with an array-aware fake transcriber."""
    index, root, entries = build_index(tmp_path, n=n, level=level)
    cost_path = write_cost_config(tmp_path / f"custo-{output_name}.yaml")
    output = tmp_path / output_name
    transcriber = ArrayAwareTranscriber()
    kwargs: dict[str, object] = {
        "level": level,
        "samples": n,
        "seed": 42,
        "device": "cpu",
        "cost_config": cost_path,
        "transcriber": transcriber,
    }
    if pass_variant:
        kwargs["preprocess_variant"] = variant

    if model == "paddleocr":
        from htrbench.paddle import run_benchmark
    elif model == "trocr":
        from htrbench.trocr import run_benchmark
    elif model == "qwen":
        from htrbench.qwen import run_benchmark

        kwargs["allow_cpu"] = True
    else:  # pragma: no cover - parametrization guards this
        raise AssertionError(f"unknown model {model!r}")

    result = run_benchmark(index, root, output, **kwargs)
    return result, output, entries, transcriber


# ---------------------------------------------------------------------------
# 1. Module contract
# ---------------------------------------------------------------------------


class TestModuleContract:
    def test_variants_constant(self) -> None:
        from htrbench.benchmark_preprocess import VARIANTS

        assert VARIANTS == BENCHMARK_VARIANTS

    def test_complete_maps_to_the_existing_full_variant(self) -> None:
        from htrbench.benchmark_preprocess import canonical_variant

        assert canonical_variant("complete") == "full"
        assert canonical_variant("basic") == "basic"
        assert canonical_variant("none") == "none"

    def test_invalid_variant_raises_naming_the_allowed_values(self) -> None:
        from htrbench.benchmark_preprocess import (
            BenchmarkPreprocessError,
            canonical_variant,
        )

        with pytest.raises(BenchmarkPreprocessError) as excinfo:
            canonical_variant("sepiatone")

        message = str(excinfo.value)
        assert "sepiatone" in message
        for allowed in BENCHMARK_VARIANTS:
            assert allowed in message

    @pytest.mark.parametrize(
        ("level", "expected"),
        [
            ("words", "line"),
            ("lines", "line"),
            ("paragraphs", "paragraph"),
            ("pages", "page"),
        ],
    )
    def test_application_level_mapping(self, level: str, expected: str) -> None:
        from htrbench.benchmark_preprocess import application_level

        assert application_level(level) == expected

    def test_unknown_application_level_raises(self) -> None:
        from htrbench.benchmark_preprocess import (
            BenchmarkPreprocessError,
            application_level,
        )

        with pytest.raises(BenchmarkPreprocessError) as excinfo:
            application_level("sentences")

        assert "sentences" in str(excinfo.value)

    def test_transform_hash_is_stable_64_hex_and_differs_by_variant(self) -> None:
        from htrbench.benchmark_preprocess import transform_sha256

        hashes = {variant: transform_sha256(variant) for variant in BENCHMARK_VARIANTS}
        for variant, value in hashes.items():
            assert HEX64.fullmatch(value), f"{variant} hash is not 64 lowercase hex: {value!r}"
            assert transform_sha256(variant) == value, "the transform hash must be stable"
        assert len(set(hashes.values())) == len(BENCHMARK_VARIANTS), (
            "each benchmark variant must have a distinct transform hash"
        )


# ---------------------------------------------------------------------------
# 2. The variants actually transform the image (reusing the #8 fixtures)
# ---------------------------------------------------------------------------


class TestVariantTransforms:
    def test_none_returns_the_original_path_without_reading_it(self, tmp_path: Path) -> None:
        from htrbench.benchmark_preprocess import prepare_image

        ghost = tmp_path / "ghost.png"
        prepared = prepare_image(ghost, "none")

        assert isinstance(prepared.source, Path)
        assert prepared.source == ghost
        assert prepared.seconds == 0.0

    @pytest.mark.parametrize("variant", ["basic", "complete"])
    def test_prepare_image_returns_a_three_channel_bgr_ndarray(
        self, tmp_path: Path, variant: str
    ) -> None:
        from htrbench.benchmark_preprocess import prepare_image

        path = write_ruled_page(tmp_path / "line.png")

        prepared = prepare_image(path, variant)

        assert isinstance(prepared.source, np.ndarray)
        assert prepared.source.dtype == np.uint8
        assert prepared.source.ndim == 3
        assert prepared.source.shape[2] == 3
        assert prepared.seconds >= 0.0

    def test_basic_is_not_a_silent_noop(self, tmp_path: Path) -> None:
        from htrbench.benchmark_preprocess import prepare_image

        path = write_ruled_page(tmp_path / "line.png", seed=6)
        original = cv2.imread(str(path), cv2.IMREAD_COLOR)
        assert original is not None

        prepared = prepare_image(path, "basic")

        assert not np.array_equal(prepared.source, original), "basic must change the image"
        mad = float(np.abs(prepared.source.astype(np.int16) - original.astype(np.int16)).mean())
        assert mad > 1.0, f"basic changed the image by only MAD={mad}"

    def test_complete_removes_the_pauta_but_keeps_the_handwriting(self, tmp_path: Path) -> None:
        """REGRESSION GUARD: fails if ``complete`` stops removing ruled lines."""
        from htrbench.benchmark_preprocess import prepare_image

        image = build_ruled_page(seed=12)
        path = write_ruled_page(tmp_path / "ruled.png", seed=12)

        lines_before = ink_fraction(image, LINE_BAND)
        strokes_before = ink_fraction(image, STROKE_ROWS)
        assert lines_before > 0.35, "fixture is broken: ruled lines are not dark"
        assert strokes_before > 0.2, "fixture is broken: handwriting strokes are not dark"

        prepared = prepare_image(path, "complete")
        processed = prepared.source[:, :, 0]
        assert np.array_equal(prepared.source[:, :, 0], prepared.source[:, :, 1])

        lines_after = ink_fraction(processed, LINE_BAND)
        strokes_after = ink_fraction(processed, STROKE_ROWS)

        assert lines_after <= 0.4 * lines_before, (
            "REGRESSION GUARD: complete did not remove the ruled lines — dark "
            f"fraction on line rows went from {lines_before:.3f} to {lines_after:.3f}"
        )
        assert lines_after < 0.15
        assert strokes_after > 0.05, "complete erased the handwriting strokes"

    def test_undecodable_file_raises(self, tmp_path: Path) -> None:
        from htrbench.benchmark_preprocess import (
            BenchmarkPreprocessError,
            prepare_image,
        )

        broken = tmp_path / "broken.png"
        broken.write_bytes(b"not an image")

        with pytest.raises(BenchmarkPreprocessError):
            prepare_image(broken, "basic")


# ---------------------------------------------------------------------------
# 3. Each model records the variant, level, timing and total latency
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("model", MODELS)
def test_model_records_variant_and_total_cost(model: str, tmp_path: Path) -> None:
    result, output, entries, transcriber = run_model(model, tmp_path, variant="complete", n=3)

    assert result.ok == 3
    assert result.errors == 0
    assert result.parquet.exists()
    assert any(isinstance(call, np.ndarray) for call in transcriber.calls), (
        "complete must feed the model an in-memory preprocessed ndarray"
    )

    manifest = read_manifest(output)
    block = manifest["preprocess"]
    assert block["variant"] == "complete"
    assert block["application_level"] == "line"
    assert HEX64.fullmatch(block["transform_sha256"])
    assert block["transform_version"] == "1"

    timing = block["timing"]
    assert timing["samples"] == 3
    for key in ("total_seconds", "seconds_per_image", "p50_seconds", "p95_seconds"):
        assert is_number(timing[key]) and timing[key] > 0.0, (
            f"preprocess.timing.{key} must be a positive number for complete, got {timing[key]!r}"
        )

    assert "latency" in manifest
    assert "total_latency" in manifest
    assert manifest["latency"]["samples"] == 3
    assert manifest["total_latency"]["samples"] == 3
    assert manifest["total_latency"]["p50_seconds"] >= manifest["latency"]["p50_seconds"], (
        "combined latency must include the preprocessing time"
    )
    assert manifest["total_latency"]["mean_seconds"] >= manifest["latency"]["mean_seconds"]

    sample_ids = pq.read_table(output / "predictions.parquet").column("sample_id").to_pylist()
    assert sample_ids == [entry["sample_id"] for entry in entries]


# ---------------------------------------------------------------------------
# 4. Same sample ids and split across the three variants
# ---------------------------------------------------------------------------


def test_all_variants_use_the_same_sample_ids_and_split(tmp_path: Path) -> None:
    sample_ids: dict[str, list[str]] = {}
    splits: dict[str, str] = {}

    for variant in BENCHMARK_VARIANTS:
        _result, output, _entries, _transcriber = run_model(
            "paddleocr",
            tmp_path,
            variant=variant,
            n=4,
            output_name=f"out-{variant}",
        )
        manifest = read_manifest(output)
        assert manifest["preprocess"]["variant"] == variant
        sample_ids[variant] = (
            pq.read_table(output / "predictions.parquet").column("sample_id").to_pylist()
        )
        splits[variant] = manifest["split"]

    assert sample_ids["none"] == sample_ids["basic"] == sample_ids["complete"], (
        "the ablation must compare exactly the same sample ids across variants"
    )
    assert splits["none"] == splits["basic"] == splits["complete"] == "test"


# ---------------------------------------------------------------------------
# 5. Default keeps recording the none variant
# ---------------------------------------------------------------------------


def test_default_run_records_the_none_variant(tmp_path: Path) -> None:
    result, output, _entries, _transcriber = run_model(
        "paddleocr", tmp_path, variant="none", n=3, pass_variant=False
    )

    assert result.ok == 3
    manifest = read_manifest(output)
    block = manifest["preprocess"]
    assert block["variant"] == "none"
    assert block["application_level"] == "line"
    assert HEX64.fullmatch(block["transform_sha256"])
    assert block["timing"]["samples"] == 3
    assert block["timing"]["total_seconds"] == 0.0


# ---------------------------------------------------------------------------
# 6. Invalid variant is rejected as each module's BenchmarkError
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("model", MODELS)
def test_invalid_variant_raises_the_model_benchmark_error(model: str, tmp_path: Path) -> None:
    index, root, _entries = build_index(tmp_path, n=2)
    cost_path = write_cost_config(tmp_path / "custo.yaml")

    import htrbench.paddle as paddle
    import htrbench.qwen as qwen
    import htrbench.trocr as trocr

    module = {"paddleocr": paddle, "trocr": trocr, "qwen": qwen}[model]
    kwargs: dict[str, object] = {
        "level": "lines",
        "samples": 2,
        "seed": 42,
        "device": "cpu",
        "cost_config": cost_path,
        "transcriber": ArrayAwareTranscriber(),
        "preprocess_variant": "sepiatone",
    }
    if model == "qwen":
        kwargs["allow_cpu"] = True

    with pytest.raises(module.BenchmarkError) as excinfo:
        module.run_benchmark(index, root, tmp_path / "out", **kwargs)

    assert "sepiatone" in str(excinfo.value)
    assert not (tmp_path / "out" / "manifest.json").exists()


# ---------------------------------------------------------------------------
# 7. CLI: --preprocess is accepted and recorded
# ---------------------------------------------------------------------------


def test_cli_accepts_preprocess_and_records_the_variant(tmp_path: Path) -> None:
    index, root, _entries = build_index(tmp_path, n=3)
    cost_path = write_cost_config(tmp_path / "custo.yaml")
    output = tmp_path / "cli-out"
    fake_dir = _fake_module_dir(tmp_path)

    result = run_benchmark_cli(
        "benchmark",
        "--model",
        "qwen",
        "--index",
        str(index),
        "--root",
        str(root),
        "--output",
        str(output),
        "--level",
        "lines",
        "--samples",
        "3",
        "--seed",
        "42",
        "--device",
        "cpu",
        "--allow-cpu",
        "--cost-config",
        str(cost_path),
        "--preprocess",
        "complete",
        pythonpath=fake_dir,
    )

    assert result.returncode == 0, result.stderr
    assert "Traceback" not in result.stdout + result.stderr
    manifest = read_manifest(output)
    assert manifest["preprocess"]["variant"] == "complete"
    assert manifest["preprocess"]["application_level"] == "line"


# ---------------------------------------------------------------------------
# 8. Pipeline application levels: paragraph and page
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("level", "expected"), [("paragraphs", "paragraph"), ("pages", "page")])
def test_pipeline_application_level(level: str, expected: str, tmp_path: Path, monkeypatch) -> None:
    import htrbench.paddle as paddle

    calls: dict = {}
    fake = make_pipeline_module(calls)
    monkeypatch.setattr(paddle, "_import_paddleocr", lambda: fake)

    index, root, _entries = build_index(tmp_path, n=2, level=level)
    cost_path = write_cost_config(tmp_path / "custo.yaml")
    output = tmp_path / "out"

    result = paddle.run_benchmark(
        index,
        root,
        output,
        level=level,
        samples=2,
        seed=42,
        device="cpu",
        cost_config=cost_path,
        pipeline=True,
        preprocess_variant="complete",
    )

    assert result.ok == 2
    manifest = read_manifest(output)
    assert manifest["preprocess"]["variant"] == "complete"
    assert manifest["preprocess"]["application_level"] == expected
    assert manifest["preprocess"]["timing"]["samples"] == 2


# ---------------------------------------------------------------------------
# 9. Summaries are JSON-safe, including the empty/zero cases
# ---------------------------------------------------------------------------


def test_summaries_are_json_safe_for_empty_and_zero_samples() -> None:
    from htrbench.benchmark_preprocess import summarize_latencies, summarize_seconds

    seconds = summarize_seconds([])
    assert seconds == {
        "samples": 0,
        "total_seconds": 0.0,
        "seconds_per_image": 0.0,
        "p50_seconds": 0.0,
        "p95_seconds": 0.0,
    }
    json.dumps(seconds, allow_nan=False)

    latencies = summarize_latencies([])
    assert latencies["samples"] == 0
    assert latencies["total_seconds"] == 0.0
    assert latencies["throughput_images_per_second"] == 0.0
    assert latencies["mean_seconds"] == 0.0
    json.dumps(latencies, allow_nan=False)

    zero = summarize_latencies([0.0, 0.0])
    assert zero["throughput_images_per_second"] == 0.0
    assert math.isfinite(zero["mean_seconds"])
    json.dumps(zero, allow_nan=False)
