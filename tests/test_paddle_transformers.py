"""Tests for the PaddleOCR ``transformers`` engine and manifest provenance (issue #47).

The engine seam follows ``tests/test_paddle.py``: ``htrbench.paddle.build_engine``
accepts ``engine`` ("transformers" default, "paddle") and forwards it to the
paddleocr constructors, which the fake modules record. The manifest gains
top-level ``device``, ``engine`` and ``paddleocr_version`` keys. CLI tests run
``python -m htrbench benchmark`` as a subprocess against the fake paddleocr
module placed on ``PYTHONPATH``.

``paddleocr``/``paddlepaddle`` are NOT installed and no test may require them.
"""

import json
import types
from pathlib import Path

import pytest
from test_cli import run_module
from test_paddle import (
    FAKE_PADDLEOCR_SOURCE,
    REQUIRED_MANIFEST_KEYS,
    FakeTranscriber,
    build_index,
    make_pipeline_module,
    make_rec_only_module,
    read_manifest,
    run_benchmark_cli,
    write_cost_config,
)

REPO_ROOT = Path(__file__).resolve().parent.parent

ALLOWED_ENGINES = ("transformers", "paddle")
DEFAULT_ENGINE = "transformers"


# ---------------------------------------------------------------------------
# 1. build_engine selects and forwards the engine
# ---------------------------------------------------------------------------


class TestBuildEngineSelectsEngine:
    @pytest.mark.parametrize("level", ["words", "lines"])
    def test_default_engine_is_transformers_for_rec(self, monkeypatch, level: str) -> None:
        import htrbench.paddle as paddle_module

        calls: dict = {}
        monkeypatch.setattr(paddle_module, "_import_paddleocr", lambda: make_rec_only_module(calls))

        paddle_module.build_engine(
            level,
            checkpoint="PP-OCRv6_medium_rec",
            pipeline=False,
            device="cpu",
        )

        assert calls["recognizer_kwargs"].get("engine") == DEFAULT_ENGINE, (
            "build_engine must forward engine='transformers' by default to TextRecognition"
        )

    @pytest.mark.parametrize("engine", ALLOWED_ENGINES)
    def test_explicit_engine_is_forwarded_to_recognizer(self, monkeypatch, engine: str) -> None:
        import htrbench.paddle as paddle_module

        calls: dict = {}
        monkeypatch.setattr(paddle_module, "_import_paddleocr", lambda: make_rec_only_module(calls))

        paddle_module.build_engine(
            "lines",
            checkpoint="PP-OCRv6_medium_rec",
            pipeline=False,
            device="cpu",
            engine=engine,
        )

        assert calls["recognizer_kwargs"].get("engine") == engine

    @pytest.mark.parametrize("engine", ALLOWED_ENGINES)
    def test_engine_is_forwarded_to_page_pipeline(self, monkeypatch, engine: str) -> None:
        import htrbench.paddle as paddle_module

        calls: dict = {}
        monkeypatch.setattr(paddle_module, "_import_paddleocr", lambda: make_pipeline_module(calls))

        paddle_module.build_engine(
            "pages",
            checkpoint="PP-OCRv6_medium_rec",
            pipeline=True,
            device="cpu",
            det_checkpoint="FAKE-DET",
            engine=engine,
        )

        assert calls["pipeline_kwargs"].get("engine") == engine, (
            "PaddleOCR(...) must be constructed with the selected engine"
        )

    def test_invalid_engine_raises_benchmark_error_naming_allowed_engines(
        self, monkeypatch
    ) -> None:
        import htrbench.paddle as paddle_module

        calls: dict = {}
        monkeypatch.setattr(paddle_module, "_import_paddleocr", lambda: make_rec_only_module(calls))

        with pytest.raises(paddle_module.BenchmarkError) as excinfo:
            paddle_module.build_engine(
                "lines",
                checkpoint="PP-OCRv6_medium_rec",
                pipeline=False,
                device="cpu",
                engine="bogus",
            )

        message = str(excinfo.value)
        for allowed in ALLOWED_ENGINES:
            assert allowed in message, (
                f"the error must name the allowed engine {allowed!r}; got {message!r}"
            )
        assert calls == {}, "no paddleocr object may be constructed for an invalid engine"


# ---------------------------------------------------------------------------
# 2. device is forwarded unchanged for CPU and GPU through one code path
# ---------------------------------------------------------------------------


class TestDeviceForwarding:
    @pytest.mark.parametrize("device", ["cpu", "gpu"])
    def test_device_is_forwarded_unchanged_to_the_recognizer(
        self, tmp_path: Path, monkeypatch, device: str
    ) -> None:
        import htrbench.paddle as paddle_module

        calls: dict = {}
        monkeypatch.setattr(paddle_module, "_import_paddleocr", lambda: make_rec_only_module(calls))

        engine = paddle_module.build_engine(
            "lines",
            checkpoint="PP-OCRv6_medium_rec",
            pipeline=False,
            device=device,
        )
        assert engine.mode == "rec"

        assert calls["recognizer_kwargs"].get("device") == device, (
            "the device string must reach TextRecognition unchanged for cpu and gpu alike"
        )

    @pytest.mark.parametrize("device", ["cpu", "gpu"])
    def test_device_is_forwarded_unchanged_to_the_pipeline(self, monkeypatch, device: str) -> None:
        import htrbench.paddle as paddle_module

        calls: dict = {}
        monkeypatch.setattr(paddle_module, "_import_paddleocr", lambda: make_pipeline_module(calls))

        engine = paddle_module.build_engine(
            "pages",
            checkpoint="PP-OCRv6_medium_rec",
            pipeline=True,
            device=device,
            det_checkpoint="FAKE-DET",
        )
        assert engine.mode == "pipeline"

        assert calls["pipeline_kwargs"].get("device") == device


# ---------------------------------------------------------------------------
# 3. paddleocr_version() reports the installed version or "unknown"
# ---------------------------------------------------------------------------


class TestPaddleocrVersion:
    def test_returns_the_module_version_as_a_string(self, monkeypatch) -> None:
        import htrbench.paddle as paddle_module

        monkeypatch.setattr(
            paddle_module,
            "_import_paddleocr",
            lambda: types.SimpleNamespace(__version__="3.5.0"),
        )

        reported = paddle_module.paddleocr_version()

        assert reported == "3.5.0"
        assert isinstance(reported, str)

    def test_returns_unknown_when_paddleocr_is_unavailable(self, monkeypatch) -> None:
        import htrbench.paddle as paddle_module

        def broken_import():
            raise ImportError("No module named 'paddleocr'")

        monkeypatch.setattr(paddle_module, "_import_paddleocr", broken_import)

        reported = paddle_module.paddleocr_version()

        assert reported == "unknown", "a missing paddleocr must not raise"

    def test_returns_unknown_when_the_module_has_no_version(self, monkeypatch) -> None:
        import htrbench.paddle as paddle_module

        monkeypatch.setattr(paddle_module, "_import_paddleocr", lambda: types.SimpleNamespace())

        reported = paddle_module.paddleocr_version()

        assert reported == "unknown"
        assert isinstance(reported, str)


# ---------------------------------------------------------------------------
# 4. run_benchmark accepts engine and records provenance in the manifest
# ---------------------------------------------------------------------------


def _run_smoke(
    tmp_path: Path,
    monkeypatch=None,
    *,
    level: str = "lines",
    n: int = 3,
    device: str = "cpu",
    **kwargs,
):
    """Run a small benchmark with an injected transcriber; return (result, output)."""
    import htrbench.paddle as paddle_module

    tmp_path.mkdir(parents=True, exist_ok=True)
    if monkeypatch is not None and "engine" not in kwargs:
        # A fake module with __version__ proves the manifest records the
        # producing environment even when a transcriber is injected.
        module = make_rec_only_module()
        module.__version__ = "3.5.0"
        monkeypatch.setattr(paddle_module, "_import_paddleocr", lambda: module)

    index, root, _ = build_index(tmp_path, n=n, level=level)
    cost_path = write_cost_config(tmp_path / "custo.yaml")
    output = tmp_path / "out"
    result = paddle_module.run_benchmark(
        index,
        root,
        output,
        level=level,
        samples=n,
        seed=42,
        device=device,
        cost_config=cost_path,
        transcriber=FakeTranscriber(),
        **kwargs,
    )
    return result, output


class TestRunBenchmarkEngine:
    def test_run_benchmark_forwards_the_default_engine_to_build_engine(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        import htrbench.paddle as paddle_module

        calls: dict = {}
        monkeypatch.setattr(paddle_module, "_import_paddleocr", lambda: make_rec_only_module(calls))

        result = paddle_module.run_benchmark(
            *build_index(tmp_path, n=3, level="lines")[:2],
            tmp_path / "out",
            level="lines",
            samples=3,
            seed=42,
            device="cpu",
            cost_config=write_cost_config(tmp_path / "custo.yaml"),
        )

        assert result.ok == 3
        assert calls["recognizer_kwargs"].get("engine") == DEFAULT_ENGINE, (
            "run_benchmark must pass engine='transformers' to build_engine by default"
        )

    def test_run_benchmark_engine_paddle_is_forwarded_and_recorded(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        import htrbench.paddle as paddle_module

        calls: dict = {}
        monkeypatch.setattr(paddle_module, "_import_paddleocr", lambda: make_rec_only_module(calls))
        index, root, _ = build_index(tmp_path, n=3, level="lines")
        cost_path = write_cost_config(tmp_path / "custo.yaml")

        result = paddle_module.run_benchmark(
            index,
            root,
            tmp_path / "out",
            level="lines",
            samples=3,
            seed=42,
            device="cpu",
            cost_config=cost_path,
            engine="paddle",
        )

        assert result.ok == 3
        assert calls["recognizer_kwargs"].get("engine") == "paddle"
        assert read_manifest(tmp_path / "out")["engine"] == "paddle"

    def test_invalid_engine_raises_before_writing_any_artifact(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        import htrbench.paddle as paddle_module

        calls: dict = {}
        monkeypatch.setattr(paddle_module, "_import_paddleocr", lambda: make_rec_only_module(calls))
        index, root, _ = build_index(tmp_path, n=3, level="lines")
        cost_path = write_cost_config(tmp_path / "custo.yaml")
        output = tmp_path / "out"

        with pytest.raises(paddle_module.BenchmarkError) as excinfo:
            paddle_module.run_benchmark(
                index,
                root,
                output,
                level="lines",
                samples=3,
                seed=42,
                device="cpu",
                cost_config=cost_path,
                engine="bogus",
            )

        for allowed in ALLOWED_ENGINES:
            assert allowed in str(excinfo.value)
        assert not (output / "manifest.json").exists()
        assert not (output / "predictions.parquet").exists()


class TestManifestProvenance:
    def test_manifest_records_device_engine_and_paddleocr_version(self, tmp_path, monkeypatch):
        _, output = _run_smoke(tmp_path, monkeypatch, device="cpu")

        manifest = read_manifest(output)
        assert manifest["device"] == "cpu"
        assert manifest["engine"] == DEFAULT_ENGINE
        assert manifest["paddleocr_version"] == "3.5.0", (
            "the manifest must record the paddleocr version of the producing environment"
        )

    def test_manifest_records_unknown_version_without_a_paddleocr_module(self, tmp_path) -> None:
        _, output = _run_smoke(tmp_path)

        manifest = read_manifest(output)
        assert manifest["paddleocr_version"] == "unknown"

    def test_cpu_and_gpu_runs_share_one_code_path_and_record_their_device(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        import htrbench.paddle as paddle_module
        from htrbench.cost import HardwareInfo

        power_readings: list[float] = []
        memory_readings: list[int] = []

        def fake_power_watts() -> float:
            value = (100.0, 120.0, 110.0)[len(power_readings) % 3]
            power_readings.append(value)
            return value

        def fake_gpu_memory_used_bytes() -> int:
            value = 1_000_000 * (len(memory_readings) + 1)
            memory_readings.append(value)
            return value

        monkeypatch.setattr(
            paddle_module,
            "detect_hardware",
            lambda device: HardwareInfo(
                kind="gpu",
                name="Fake GPU",
                cpu_count=8,
                ram_peak_bytes=1234,
                vram_peak_bytes=None,
            ),
        )
        monkeypatch.setattr(paddle_module, "sample_power_watts", fake_power_watts)
        monkeypatch.setattr(paddle_module, "gpu_memory_used_bytes", fake_gpu_memory_used_bytes)

        _, gpu_output = _run_smoke(tmp_path / "gpu", monkeypatch, device="gpu")

        monkeypatch.undo()
        _, cpu_output = _run_smoke(tmp_path / "cpu")

        gpu_manifest = read_manifest(gpu_output)
        cpu_manifest = read_manifest(cpu_output)

        assert gpu_manifest["device"] == "gpu"
        assert cpu_manifest["device"] == "cpu"
        assert gpu_manifest["engine"] == DEFAULT_ENGINE
        assert cpu_manifest["engine"] == DEFAULT_ENGINE, (
            "CPU and GPU must run the same engine path and record the same engine"
        )
        assert gpu_manifest["hardware"]["kind"] == "gpu"
        assert cpu_manifest["hardware"]["kind"] == "cpu"

    def test_existing_manifest_keys_do_not_regress(self, tmp_path, monkeypatch) -> None:
        _, output = _run_smoke(tmp_path, monkeypatch)

        manifest = read_manifest(output)
        for key in REQUIRED_MANIFEST_KEYS:
            assert key in manifest, f"manifest regressed: missing key {key!r}"
        assert manifest["command"] == "benchmark"
        assert manifest["model"] == "paddleocr"
        assert manifest["counts"] == {"total": 3, "ok": 3, "errors": 0}


# ---------------------------------------------------------------------------
# 5. CLI: --engine for paddleocr, rejected for trocr/qwen
# ---------------------------------------------------------------------------


class TestBenchmarkCliEngine:
    def _fake_module_dir(self, tmp_path: Path) -> Path:
        fake_dir = tmp_path / "fake-site"
        fake_dir.mkdir()
        (fake_dir / "paddleocr.py").write_text(FAKE_PADDLEOCR_SOURCE, encoding="utf-8")
        return fake_dir

    @pytest.mark.parametrize("engine", ALLOWED_ENGINES)
    def test_cli_benchmark_engine_is_recorded_in_the_manifest(
        self, tmp_path: Path, engine: str
    ) -> None:
        index, root, _ = build_index(tmp_path, n=3, level="lines")
        cost_path = write_cost_config(tmp_path / "custo.yaml")
        output = tmp_path / "out"
        marker = tmp_path / "constructor-marker.jsonl"

        result = run_benchmark_cli(
            "benchmark",
            "--model",
            "paddleocr",
            "--engine",
            engine,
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
            "--cost-config",
            str(cost_path),
            pythonpath=self._fake_module_dir(tmp_path),
            marker=marker,
        )

        assert result.returncode == 0, result.stderr
        combined = result.stdout + result.stderr
        assert "Traceback" not in combined
        assert "unrecognized arguments" not in combined

        manifest = read_manifest(output)
        assert manifest["engine"] == engine
        assert manifest["device"] == "cpu"

        assert marker.exists(), "the fake recognizer was never constructed"
        engine_kwargs = [
            json.loads(line)["kwargs"]["engine"]
            for line in marker.read_text(encoding="utf-8").splitlines()
            if line.strip()
            and json.loads(line)["class"] == "TextRecognition"
            and "engine" in json.loads(line)["kwargs"]
        ]
        assert engine in engine_kwargs, (
            f"--engine {engine} must reach the TextRecognition constructor; "
            f"recorded engines: {engine_kwargs}"
        )

    def test_cli_default_engine_is_transformers(self, tmp_path: Path) -> None:
        index, root, _ = build_index(tmp_path, n=3, level="lines")
        cost_path = write_cost_config(tmp_path / "custo.yaml")
        output = tmp_path / "out"

        result = run_benchmark_cli(
            "benchmark",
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
            "--cost-config",
            str(cost_path),
            pythonpath=self._fake_module_dir(tmp_path),
        )

        assert result.returncode == 0, result.stderr
        assert read_manifest(output)["engine"] == DEFAULT_ENGINE

    @pytest.mark.parametrize("model", ["trocr", "qwen"])
    def test_cli_rejects_engine_for_non_paddle_models(self, tmp_path: Path, model: str) -> None:
        index, root, _ = build_index(tmp_path, n=1, level="lines")
        output = tmp_path / "out"

        result = run_module(
            "benchmark",
            "--model",
            model,
            "--engine",
            "transformers",
            "--index",
            str(index),
            "--root",
            str(root),
            "--output",
            str(output),
            "--level",
            "lines",
            "--samples",
            "1",
            "--seed",
            "42",
        )

        assert result.returncode != 0
        combined = result.stdout + result.stderr
        assert "Traceback" not in combined, "--engine with a non-paddle model must fail cleanly"
        assert "unrecognized arguments" not in combined, (
            "the benchmark command must accept --engine and reject it explicitly "
            "for non-paddle models"
        )
        assert "--engine" in combined, "the error message must name the offending flag"
        assert not (output / "manifest.json").exists()
        assert not (output / "predictions.parquet").exists()
