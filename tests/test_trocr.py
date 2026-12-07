"""Black-box tests for the TrOCR benchmark slice (issue #10).

Same two layers as ``tests/test_paddle.py``:

- Unit tests against the ``htrbench.trocr`` public seam (``TROCR_CHECKPOINT``,
  ``SUPPORTED_LEVELS``, ``NOT_APPLICABLE_LEVELS``, ``IMAGE_SIZE``,
  ``PREDICTION_COLUMNS``, ``BenchmarkError``, ``BenchmarkResult``,
  ``preprocess_image``, ``build_engine``, ``run_benchmark``). These fail with
  ``ModuleNotFoundError`` while the module does not exist.
- CLI tests running ``python -m htrbench benchmark`` as a subprocess (same
  harness as ``test_cli.py``) against a synthetic JSONL index built at runtime
  in ``tmp_path``.

``transformers``, ``torch`` and ``Pillow`` are NOT installed and no test may
require them, download a model, or touch the network: every engine path goes
either through an injected ``transcriber`` or through fake ``transformers``/
``torch`` modules returned by monkeypatched ``_import_transformers``/
``_import_torch`` (in-process) or placed on ``PYTHONPATH`` (subprocess). The
fake modules record processor and ``generate`` calls in a marker file so the
tests can assert the corrected generation contract (``use_cache=True``, native
``max_length=20``, letterboxed 384x384 input with ``do_resize=False``) without
snapshotting private structures.
"""

import importlib.util
import json
import os
import re
import subprocess
import sys
import types
import uuid
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
import pytest
from test_cli import run_module
from test_paddle import (
    FakeTranscriber,
    build_crop,
    build_index,
    is_number,
    read_manifest,
    write_cost_config,
)

REPO_ROOT = Path(__file__).resolve().parent.parent

TROCR_CHECKPOINT = "microsoft/trocr-large-handwritten"
IMAGE_SIZE = 384

TROCR_REQUIRED_MANIFEST_KEYS = (
    "command",
    "model",
    "checkpoint",
    "mode",
    "level",
    "split",
    "seed",
    "samples",
    "counts",
    "latency",
    "energy",
    "per_1000_pages",
    "pricing",
    "hardware",
    "artifacts",
    "preprocess",
    "generation",
    "levels",
)


# ---------------------------------------------------------------------------
# Fake transformers/torch modules (offline, no model download)
# ---------------------------------------------------------------------------

FAKE_TRANSFORMERS_SOURCE = '''\
"""Fake transformers package: offline TrOCR processor/model for tests."""
import json
import os


def _default(obj):
    item = getattr(obj, "item", None)
    if callable(item):
        try:
            return item()
        except Exception:
            pass
    return str(obj)


def _record(payload):
    marker = os.environ.get("TROCRFAKE_MARKER")
    if not marker:
        return
    with open(marker, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, default=_default) + "\\n")


class _Dummy:
    def __init__(self, *args, **kwargs):
        pass

    def __call__(self, *args, **kwargs):
        return _Dummy()

    def __getattr__(self, name):
        return _Dummy()


class FakeTensor:
    def __init__(self, payload):
        self.payload = payload


class FakeIds:
    def __init__(self):
        self.payload = [[0, 1, 2, 3]]


class FakeGenerationConfig:
    def __init__(self):
        self.max_length = 20
        self.num_beams = 4


class TrOCRProcessor:
    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *args, **kwargs):
        _record(
            {
                "event": "processor_from_pretrained",
                "checkpoint": str(pretrained_model_name_or_path),
            }
        )
        return cls()

    def __call__(self, *args, **kwargs):
        images = kwargs.pop("images", None)
        if images is None and args:
            images = args[0]
        shape = list(getattr(images, "shape", ()) or ())
        _record({"event": "process", "image_shape": shape, "kwargs": kwargs})
        return _Batch(pixel_values=FakeTensor(shape))

    def batch_decode(self, sequences=None, skip_special_tokens=True, **kwargs):
        return [os.environ.get("TROCRFAKE_TEXT", "FACSIMILE")]

    def decode(self, token_ids=None, skip_special_tokens=True, **kwargs):
        return os.environ.get("TROCRFAKE_TEXT", "FACSIMILE")


class _Batch(dict):
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


class VisionEncoderDecoderModel:
    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *args, **kwargs):
        _record(
            {
                "event": "model_from_pretrained",
                "checkpoint": str(pretrained_model_name_or_path),
            }
        )
        return cls()

    def __init__(self):
        self.generation_config = FakeGenerationConfig()

    def generate(self, *args, **kwargs):
        kwargs.pop("pixel_values", None)
        _record({"event": "generate", "kwargs": kwargs})
        return FakeIds()


def __getattr__(name):
    return _Dummy
'''

FAKE_TORCH_SOURCE = '''\
"""Fake torch package: minimal offline surface for TrOCR tests."""


class _Dummy:
    def __init__(self, *args, **kwargs):
        pass

    def __call__(self, *args, **kwargs):
        return _Dummy()

    def __getattr__(self, name):
        return _Dummy()


class _Cuda:
    @staticmethod
    def is_available():
        return False


cuda = _Cuda()


class no_grad:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def __getattr__(name):
    return _Dummy
'''

FAKE_EXPLODING_SOURCE = """\
raise ImportError("fake transformers/torch must never be imported for this level")
"""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _load_fake(source: str, tmp_path: Path):
    """Materialize a fake module source and import it without touching
    ``sys.path`` (in-process stand-in for monkeypatched import seams)."""
    directory = tmp_path / "inproc-fakes"
    directory.mkdir(exist_ok=True)
    path = directory / f"fake_{uuid.uuid4().hex}.py"
    path.write_text(source, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _install_fakes(monkeypatch, tmp_path) -> Path:
    """Monkeypatch ``_import_transformers``/``_import_torch`` to return the
    fakes and point their marker file at ``tmp_path``; return the marker."""
    import htrbench.trocr as trocr

    marker = tmp_path / "trocr-fake-marker.jsonl"
    monkeypatch.setenv("TROCRFAKE_MARKER", str(marker))
    transformers_fake = _load_fake(FAKE_TRANSFORMERS_SOURCE, tmp_path)
    torch_fake = _load_fake(FAKE_TORCH_SOURCE, tmp_path)
    monkeypatch.setattr(trocr, "_import_transformers", lambda: transformers_fake)
    monkeypatch.setattr(trocr, "_import_torch", lambda: torch_fake)
    return marker


def read_events(marker: Path) -> list[dict]:
    if not marker.exists():
        return []
    return [
        json.loads(line) for line in marker.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _config_value(engine, key: str):
    config = engine.config
    if isinstance(config, dict):
        return config[key]
    return getattr(config, key)


def content_bbox(image: np.ndarray) -> tuple[int, int, int, int]:
    """Bounding box (top, bottom, left, right) of the non-white content."""
    mask = image.min(axis=2) < 250
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    assert rows.size and cols.size, "no non-white content found"
    return int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1


def run_lines_smoke(
    tmp_path: Path,
    *,
    n: int = 20,
    legacy: bool = False,
    baseline: Path | None = None,
    output_name: str = "out",
):
    """Run the 20-image smoke benchmark with an injected transcriber; return
    (result, output dir, index entries)."""
    from htrbench.trocr import run_benchmark

    index, root, entries = build_index(tmp_path, n=n)
    cost_path = write_cost_config(tmp_path / "custo.yaml")
    output = tmp_path / output_name
    responses = {entry["sample_id"]: entry["text"] for entry in entries}
    result = run_benchmark(
        index,
        root,
        output,
        level="lines",
        samples=n,
        seed=42,
        device="cpu",
        cost_config=cost_path,
        transcriber=FakeTranscriber(responses),
        legacy=legacy,
        baseline=baseline,
    )
    return result, output, entries


def write_baseline_manifest(path: Path, mean_seconds: float) -> Path:
    path.write_text(json.dumps({"latency": {"mean_seconds": mean_seconds}}), encoding="utf-8")
    return path


def _fake_module_dir(tmp_path: Path, *, exploding: bool = False) -> Path:
    fake_dir = tmp_path / "fake-site"
    fake_dir.mkdir(exist_ok=True)
    if exploding:
        (fake_dir / "transformers.py").write_text(FAKE_EXPLODING_SOURCE, encoding="utf-8")
        (fake_dir / "torch.py").write_text(FAKE_EXPLODING_SOURCE, encoding="utf-8")
    else:
        (fake_dir / "transformers.py").write_text(FAKE_TRANSFORMERS_SOURCE, encoding="utf-8")
        (fake_dir / "torch.py").write_text(FAKE_TORCH_SOURCE, encoding="utf-8")
    return fake_dir


def run_benchmark_cli(
    *args: str,
    pythonpath: Path | None = None,
    marker: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    """Same subprocess harness as ``test_cli.run_module``, with an optional
    fake-module directory prepended to ``PYTHONPATH`` and the fake TrOCR
    marker file path exported."""
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    if pythonpath is not None:
        existing = env.get("PYTHONPATH")
        env["PYTHONPATH"] = f"{pythonpath}{os.pathsep}{existing}" if existing else str(pythonpath)
    if marker is not None:
        env["TROCRFAKE_MARKER"] = str(marker)
    return subprocess.run(
        [sys.executable, "-m", "htrbench", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        cwd=REPO_ROOT,
    )


# ---------------------------------------------------------------------------
# 1. Public surface constants
# ---------------------------------------------------------------------------


class TestPublicSurface:
    def test_checkpoint_and_image_size_constants(self) -> None:
        import htrbench.trocr as trocr

        assert trocr.TROCR_CHECKPOINT == TROCR_CHECKPOINT
        assert trocr.IMAGE_SIZE == IMAGE_SIZE

    def test_supported_and_not_applicable_levels(self) -> None:
        import htrbench.trocr as trocr

        assert trocr.SUPPORTED_LEVELS == ("words", "lines")
        assert trocr.NOT_APPLICABLE_LEVELS == ("paragraphs", "pages")

    def test_prediction_columns_match_paddle_exactly(self) -> None:
        import htrbench.trocr as trocr

        import htrbench.paddle

        assert trocr.PREDICTION_COLUMNS == htrbench.paddle.PREDICTION_COLUMNS

    def test_benchmark_result_exposes_standard_fields_plus_not_applicable(self) -> None:
        import htrbench.trocr as trocr

        assert issubclass(trocr.BenchmarkError, Exception)
        result = trocr.BenchmarkResult(
            images=1,
            ok=1,
            errors=0,
            output=Path("out"),
            parquet=Path("out/predictions.parquet"),
        )
        assert result.images == 1
        assert result.ok == 1
        assert result.errors == 0
        assert result.not_applicable == 0


# ---------------------------------------------------------------------------
# 2. preprocess_image: letterboxed 384x384, aspect preserved (criterion 4)
# ---------------------------------------------------------------------------


class TestPreprocessImage:
    def test_output_shape_dtype_and_grayscale_input(self) -> None:
        import htrbench.trocr as trocr

        out = trocr.preprocess_image(build_crop(seed=1))  # 240x80 grayscale

        assert out.shape == (IMAGE_SIZE, IMAGE_SIZE, 3)
        assert out.dtype == np.uint8

    def test_accepts_three_channel_input(self) -> None:
        import htrbench.trocr as trocr

        gray = np.full((160, 240), 100, dtype=np.uint8)
        out = trocr.preprocess_image(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))

        assert out.shape == (IMAGE_SIZE, IMAGE_SIZE, 3)

    def test_wide_line_keeps_its_ten_to_one_aspect(self) -> None:
        import htrbench.trocr as trocr

        out = trocr.preprocess_image(np.full((80, 800), 100, dtype=np.uint8))

        assert out.shape == (IMAGE_SIZE, IMAGE_SIZE, 3)
        top, bottom, left, right = content_bbox(out)
        width, height = right - left, bottom - top
        assert width >= IMAGE_SIZE - 2, "a wide line must fill the output width"
        assert 30 <= height <= 48, f"content height must be ~384*80/800, got {height}"
        assert 8.0 <= width / height <= 12.0, "the ~10:1 aspect ratio must be preserved"

    def test_three_to_two_line_keeps_its_aspect_with_white_padding(self) -> None:
        import htrbench.trocr as trocr

        out = trocr.preprocess_image(np.full((160, 240), 100, dtype=np.uint8))

        assert out.shape == (IMAGE_SIZE, IMAGE_SIZE, 3)
        top, bottom, left, right = content_bbox(out)
        width, height = right - left, bottom - top
        assert width >= IMAGE_SIZE - 2, "width is the constrained side for 240x160"
        assert 240 <= height <= 272, f"content height must be ~384*160/240, got {height}"
        assert 1.3 <= width / height <= 1.7, "the ~3:2 aspect ratio must be preserved"
        assert tuple(out[2, 2]) == (255, 255, 255), "letterbox padding must be white"

    def test_never_stretches_a_wide_line_into_a_square_content_box(self) -> None:
        import htrbench.trocr as trocr

        out = trocr.preprocess_image(np.full((80, 800), 100, dtype=np.uint8))
        top, bottom, left, right = content_bbox(out)

        assert bottom - top < IMAGE_SIZE, (
            "a square-stretched resize would fill the whole output height"
        )


# ---------------------------------------------------------------------------
# 3. build_engine: corrected vs legacy config, seams, missing deps
# ---------------------------------------------------------------------------


class TestBuildEngine:
    def test_corrected_engine_mode_config_and_transcription(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        import htrbench.trocr as trocr

        marker = _install_fakes(monkeypatch, tmp_path)

        engine = trocr.build_engine(device="cpu")

        assert engine.mode == "line"
        assert _config_value(engine, "use_cache") is True
        assert _config_value(engine, "max_length") == 20, (
            "the corrected engine must keep the checkpoint's native generation length"
        )
        assert _config_value(engine, "resize") == "letterbox"
        assert _config_value(engine, "image_size") == IMAGE_SIZE

        image = tmp_path / "crop.png"
        assert cv2.imwrite(str(image), build_crop(seed=1))
        assert engine.transcribe(image) == "FACSIMILE"

        events = read_events(marker)
        assert any(
            event["event"] == "model_from_pretrained"
            and event["checkpoint"] == trocr.TROCR_CHECKPOINT
            for event in events
        )

    def test_legacy_engine_reproduces_the_previous_defective_config(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        import htrbench.trocr as trocr

        _install_fakes(monkeypatch, tmp_path)

        engine = trocr.build_engine(device="cpu", legacy=True)

        assert engine.mode == "line"
        assert _config_value(engine, "use_cache") is False
        assert _config_value(engine, "max_length") == 256
        assert _config_value(engine, "resize") == "square"
        assert _config_value(engine, "image_size") == IMAGE_SIZE

    def test_missing_transformers_raises_benchmark_error_naming_the_install(
        self, monkeypatch
    ) -> None:
        import htrbench.trocr as trocr

        def broken_import():
            raise ImportError("No module named 'transformers'")

        monkeypatch.setattr(trocr, "_import_transformers", broken_import)
        monkeypatch.setattr(trocr, "_import_torch", lambda: types.ModuleType("fake_torch"))

        with pytest.raises(trocr.BenchmarkError) as excinfo:
            trocr.build_engine(device="cpu")

        message = str(excinfo.value)
        assert "transformers" in message.lower()
        assert "install" in message.lower(), "the error must tell the user how to install it"

    def test_missing_torch_raises_benchmark_error_naming_the_install(self, monkeypatch) -> None:
        import htrbench.trocr as trocr

        def broken_import():
            raise ImportError("No module named 'torch'")

        monkeypatch.setattr(
            trocr, "_import_transformers", lambda: types.ModuleType("fake_transformers")
        )
        monkeypatch.setattr(trocr, "_import_torch", broken_import)

        with pytest.raises(trocr.BenchmarkError) as excinfo:
            trocr.build_engine(device="cpu")

        message = str(excinfo.value)
        assert "torch" in message.lower()
        assert "install" in message.lower()


# ---------------------------------------------------------------------------
# 4. Generation contract: cache on, native length, letterboxed input
#    (criteria 3, 4 and 6)
# ---------------------------------------------------------------------------


class TestGenerationContract:
    def test_processor_receives_letterboxed_square_image_without_resizing(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        import htrbench.trocr as trocr

        marker = _install_fakes(monkeypatch, tmp_path)
        image = tmp_path / "wide.png"
        assert cv2.imwrite(str(image), np.full((80, 800), 100, dtype=np.uint8))

        engine = trocr.build_engine(device="cpu")
        assert engine.transcribe(image) == "FACSIMILE"

        process = [e for e in read_events(marker) if e["event"] == "process"]
        assert process, "the processor must be invoked for the line crop"
        assert process[-1]["image_shape"] == [IMAGE_SIZE, IMAGE_SIZE, 3], (
            f"the model input must be a 384x384 3-channel image, got {process[-1]['image_shape']}"
        )
        assert process[-1]["kwargs"].get("do_resize") is False, (
            "the processor must not resize again; aspect is preserved by the letterbox"
        )

    def test_corrected_generate_uses_cache_and_native_length(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        import htrbench.trocr as trocr

        marker = _install_fakes(monkeypatch, tmp_path)
        image = tmp_path / "crop.png"
        assert cv2.imwrite(str(image), build_crop(seed=1))

        engine = trocr.build_engine(device="cpu")
        assert engine.transcribe(image) == "FACSIMILE"

        generate = [e for e in read_events(marker) if e["event"] == "generate"]
        assert generate, "generate must be called for the line crop"
        for event in generate:
            kwargs = event["kwargs"]
            assert kwargs.get("use_cache") is True, (
                "the corrected decode must keep the cache enabled: the smoke latency "
                "baseline only improves when use_cache=True reaches generate"
            )
            max_length = kwargs.get("max_length")
            assert max_length != 256, "256 is the defective legacy generation limit"
            assert max_length in (None, 20), (
                "generation must keep the checkpoint's native length (20), never 256"
            )

    def test_run_benchmark_predictions_are_plain_decoded_strings(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        import htrbench.trocr as trocr

        _install_fakes(monkeypatch, tmp_path)
        index, root, _ = build_index(tmp_path, n=3)
        cost_path = write_cost_config(tmp_path / "custo.yaml")

        result = trocr.run_benchmark(
            index,
            root,
            tmp_path / "out",
            level="lines",
            samples=3,
            seed=42,
            device="cpu",
            cost_config=cost_path,
        )

        assert result.ok == 3
        assert result.errors == 0
        table = pq.read_table(tmp_path / "out" / "predictions.parquet")
        assert table.num_rows == 3
        predictions = table.column("prediction").to_pylist()
        assert set(predictions) == {"FACSIMILE"}, "every prediction must be the decoded text"
        assert all(prediction == prediction.strip() for prediction in predictions), (
            "decoded predictions must not carry appended padding"
        )


# ---------------------------------------------------------------------------
# 5. 20-line smoke with an injected transcriber (criterion 1)
# ---------------------------------------------------------------------------


class TestSmokeTwentyLines:
    def test_result_fields_and_artifacts_are_written(self, tmp_path: Path) -> None:
        from htrbench.trocr import BenchmarkResult

        (
            result,
            output,
            _,
        ) = run_lines_smoke(tmp_path)

        assert isinstance(result, BenchmarkResult)
        assert result.images == 20
        assert result.ok == 20
        assert result.errors == 0
        assert result.not_applicable == 0
        assert Path(result.output) == output
        assert Path(result.parquet) == output / "predictions.parquet"
        assert result.parquet.exists()
        assert (output / "manifest.json").exists()

    def test_parquet_has_standard_columns_and_twenty_ok_rows(self, tmp_path: Path) -> None:
        from htrbench.trocr import PREDICTION_COLUMNS

        _, output, entries = run_lines_smoke(tmp_path)

        table = pq.read_table(output / "predictions.parquet")
        assert table.column_names == list(PREDICTION_COLUMNS), (
            "the parquet schema must be exactly the standard prediction columns"
        )
        assert table.num_rows == 20
        assert table.column("sample_id").to_pylist() == [entry["sample_id"] for entry in entries]
        assert set(table.column("status").to_pylist()) == {"ok"}

    def test_manifest_records_the_full_contract(self, tmp_path: Path) -> None:
        from htrbench.trocr import TROCR_CHECKPOINT

        _, output, _ = run_lines_smoke(tmp_path)

        manifest = read_manifest(output)
        for key in TROCR_REQUIRED_MANIFEST_KEYS:
            assert key in manifest, f"manifest is missing required key {key!r}"

        assert manifest["command"] == "benchmark"
        assert manifest["model"] == "trocr"
        assert manifest["checkpoint"] == TROCR_CHECKPOINT
        assert manifest["mode"] == "line"
        assert manifest["level"] == "lines"
        assert manifest["split"] == "test"
        assert manifest["seed"] == 42
        assert manifest["samples"] == 20
        assert manifest["counts"] == {"total": 20, "ok": 20, "errors": 0}
        assert manifest["artifacts"] == {"predictions": "predictions.parquet"}

        preprocess = manifest["preprocess"]
        assert preprocess["resize"] == "letterbox"
        assert preprocess["image_size"] == IMAGE_SIZE
        assert preprocess["preserve_aspect"] is True

        generation = manifest["generation"]
        assert generation["use_cache"] is True
        assert generation["max_length"] == 20

        levels = manifest["levels"]
        assert set(levels["supported"]) == {"words", "lines"}
        assert set(levels["not_applicable"]) == {"paragraphs", "pages"}
        assert isinstance(levels["not_applicable_reason"], str)
        assert levels["not_applicable_reason"], "the N/A reason must be a non-empty string"

    def test_supported_run_reports_finite_mean_latency(self, tmp_path: Path) -> None:
        _, output, _ = run_lines_smoke(tmp_path)

        latency = read_manifest(output)["latency"]
        assert is_number(latency["mean_seconds"]) and latency["mean_seconds"] > 0, (
            "latency.mean_seconds must be present and finite for a supported run"
        )

    def test_legacy_run_manifest_records_the_defective_config(self, tmp_path: Path) -> None:
        _, output, _ = run_lines_smoke(tmp_path, legacy=True)

        manifest = read_manifest(output)
        assert manifest["preprocess"]["resize"] == "square"
        assert manifest["preprocess"]["preserve_aspect"] is False
        assert manifest["generation"]["use_cache"] is False
        assert manifest["generation"]["max_length"] == 256


# ---------------------------------------------------------------------------
# 6. Baseline latency comparison (criterion 2)
# ---------------------------------------------------------------------------


class TestBaselineLatencyComparison:
    def test_baseline_far_higher_reports_improvement(self, tmp_path: Path) -> None:
        _, output, _ = run_lines_smoke(
            tmp_path, baseline=write_baseline_manifest(tmp_path / "baseline.json", 1e9)
        )

        manifest = read_manifest(output)
        block = manifest["baseline"]
        assert block["baseline_mean_seconds"] == 1e9
        assert is_number(block["mean_seconds"]) and block["mean_seconds"] > 0
        assert block["mean_seconds"] == manifest["latency"]["mean_seconds"]
        assert block["improved"] is True

    def test_baseline_zero_mean_raises_and_records_no_improvement(self, tmp_path: Path) -> None:
        from htrbench.trocr import BenchmarkError

        baseline = write_baseline_manifest(tmp_path / "baseline.json", 0)

        with pytest.raises(BenchmarkError):
            run_lines_smoke(tmp_path, baseline=baseline, output_name="out-fail")

        manifest = read_manifest(tmp_path / "out-fail")
        block = manifest["baseline"]
        assert block["baseline_mean_seconds"] == 0
        assert block["improved"] is False
        assert is_number(block["mean_seconds"]) and block["mean_seconds"] > 0


# ---------------------------------------------------------------------------
# 7. Not-applicable levels: paragraphs/pages never touch the model (criterion 5)
# ---------------------------------------------------------------------------


class ExplodingTranscriber:
    def transcribe(self, image_path: object) -> str:
        raise AssertionError("the model must never be invoked for not-applicable levels")


class TestNotApplicableLevels:
    @pytest.mark.parametrize("level", ["paragraphs", "pages"])
    def test_not_applicable_level_never_imports_or_calls_the_model(
        self, tmp_path: Path, monkeypatch, level: str
    ) -> None:
        import htrbench.trocr as trocr

        def explode():
            raise AssertionError("transformers/torch must not be imported for N/A levels")

        monkeypatch.setattr(trocr, "_import_transformers", explode)
        monkeypatch.setattr(trocr, "_import_torch", explode)
        index, root, entries = build_index(tmp_path, n=3, level=level)
        cost_path = write_cost_config(tmp_path / "custo.yaml")

        result = trocr.run_benchmark(
            index,
            root,
            tmp_path / "out",
            level=level,
            samples=3,
            seed=42,
            device="cpu",
            cost_config=cost_path,
            transcriber=ExplodingTranscriber(),
        )

        assert result.images == 3
        assert result.ok == 0
        assert result.errors == 0
        assert result.not_applicable == 3

    @pytest.mark.parametrize("level", ["paragraphs", "pages"])
    def test_not_applicable_rows_have_null_predictions_and_metrics(
        self, tmp_path: Path, level: str
    ) -> None:
        from htrbench.trocr import PREDICTION_COLUMNS, run_benchmark

        index, root, entries = build_index(tmp_path, n=3, level=level)
        cost_path = write_cost_config(tmp_path / "custo.yaml")

        run_benchmark(
            index,
            root,
            tmp_path / "out",
            level=level,
            samples=3,
            seed=42,
            device="cpu",
            cost_config=cost_path,
            transcriber=ExplodingTranscriber(),
        )

        table = pq.read_table(tmp_path / "out" / "predictions.parquet")
        assert table.column_names == list(PREDICTION_COLUMNS)
        assert table.num_rows == 3
        assert table.column("sample_id").to_pylist() == [entry["sample_id"] for entry in entries]
        assert set(table.column("status").to_pylist()) == {"not_applicable"}
        predictions = table.column("prediction").to_pylist()
        assert all(prediction is None for prediction in predictions), (
            f"N/A predictions must be null, never an empty string: {predictions!r}"
        )
        assert table.column("error").to_pylist() == [""] * 3
        for column in ("em", "em80", "cer", "wer", "levenshtein", "similarity"):
            assert table.column(column).to_pylist() == [None] * 3, (
                f"N/A rows must have null {column}"
            )
        latencies = table.column("latency_seconds").to_pylist()
        assert all(
            latency is None or (is_number(latency) and latency >= 0) for latency in latencies
        )

    def test_not_applicable_manifest_counts_and_levels(self, tmp_path: Path) -> None:
        import htrbench.trocr as trocr

        index, root, _ = build_index(tmp_path, n=3, level="paragraphs")
        cost_path = write_cost_config(tmp_path / "custo.yaml")

        trocr.run_benchmark(
            index,
            root,
            tmp_path / "out",
            level="paragraphs",
            samples=3,
            seed=42,
            device="cpu",
            cost_config=cost_path,
            transcriber=ExplodingTranscriber(),
        )

        manifest = read_manifest(tmp_path / "out")
        assert manifest["command"] == "benchmark"
        assert manifest["model"] == "trocr"
        assert manifest["level"] == "paragraphs"
        assert manifest["counts"] == {"total": 3, "ok": 0, "errors": 0, "not_applicable": 3}
        assert manifest["levels"]["not_applicable_reason"]


# ---------------------------------------------------------------------------
# 8. CLI: python -m htrbench benchmark --model trocr
# ---------------------------------------------------------------------------


class TestTrocrCli:
    def test_lines_smoke_exits_zero_writes_artifacts_and_keeps_the_cache_on(
        self, tmp_path: Path
    ) -> None:
        index, root, _ = build_index(tmp_path, n=20)
        cost_path = write_cost_config(tmp_path / "custo.yaml")
        output = tmp_path / "out"
        marker = tmp_path / "trocr-marker.jsonl"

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
            "20",
            "--seed",
            "42",
            "--device",
            "cpu",
            "--cost-config",
            str(cost_path),
            "--model",
            "trocr",
            pythonpath=_fake_module_dir(tmp_path),
            marker=marker,
        )

        assert result.returncode == 0, result.stderr
        combined = result.stdout + result.stderr
        assert "Traceback" not in combined
        assert re.search(r"\b20\b", result.stdout), "summary must print the image counts"
        assert "predictions.parquet" in combined
        assert "manifest.json" in combined

        manifest = read_manifest(output)
        assert manifest["command"] == "benchmark"
        assert manifest["model"] == "trocr"
        assert manifest["checkpoint"] == TROCR_CHECKPOINT
        assert manifest["mode"] == "line"
        assert manifest["counts"] == {"total": 20, "ok": 20, "errors": 0}
        assert manifest["generation"]["use_cache"] is True
        assert manifest["generation"]["max_length"] == 20
        assert manifest["preprocess"]["preserve_aspect"] is True

        table = pq.read_table(output / "predictions.parquet")
        assert table.num_rows == 20
        assert set(table.column("status").to_pylist()) == {"ok"}

        events = read_events(marker)
        generate = [event for event in events if event["event"] == "generate"]
        assert generate, "generate must be recorded by the fake transformers module"
        for event in generate:
            assert event["kwargs"].get("use_cache") is True
        process = [event for event in events if event["event"] == "process"]
        assert process and process[-1]["image_shape"] == [IMAGE_SIZE, IMAGE_SIZE, 3]

    def test_paragraphs_exits_zero_without_importing_transformers_or_torch(
        self, tmp_path: Path
    ) -> None:
        index, root, _ = build_index(tmp_path, n=3, level="paragraphs")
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
            "paragraphs",
            "--samples",
            "3",
            "--seed",
            "42",
            "--device",
            "cpu",
            "--cost-config",
            str(cost_path),
            "--model",
            "trocr",
            pythonpath=_fake_module_dir(tmp_path, exploding=True),
        )

        assert result.returncode == 0, result.stderr
        assert "Traceback" not in result.stdout + result.stderr, (
            "the exploding fake modules prove transformers/torch were never imported"
        )

        table = pq.read_table(output / "predictions.parquet")
        assert table.num_rows == 3
        assert set(table.column("status").to_pylist()) == {"not_applicable"}
        assert all(p is None for p in table.column("prediction").to_pylist())
        manifest = read_manifest(output)
        assert manifest["counts"] == {"total": 3, "ok": 0, "errors": 0, "not_applicable": 3}

    def test_baseline_improvement_exits_zero_and_records_the_block(self, tmp_path: Path) -> None:
        index, root, _ = build_index(tmp_path, n=3)
        cost_path = write_cost_config(tmp_path / "custo.yaml")
        baseline = write_baseline_manifest(tmp_path / "baseline.json", 1e9)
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
            "--model",
            "trocr",
            "--baseline",
            str(baseline),
            pythonpath=_fake_module_dir(tmp_path),
        )

        assert result.returncode == 0, result.stderr
        manifest = read_manifest(output)
        block = manifest["baseline"]
        assert block["baseline_mean_seconds"] == 1e9
        assert is_number(block["mean_seconds"]) and block["mean_seconds"] > 0
        assert block["improved"] is True

    def test_baseline_not_improved_exits_non_zero(self, tmp_path: Path) -> None:
        index, root, _ = build_index(tmp_path, n=3)
        cost_path = write_cost_config(tmp_path / "custo.yaml")
        baseline = write_baseline_manifest(tmp_path / "baseline.json", 0)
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
            "--model",
            "trocr",
            "--baseline",
            str(baseline),
            pythonpath=_fake_module_dir(tmp_path),
        )

        assert result.returncode != 0
        combined = result.stdout + result.stderr
        assert "Traceback" not in combined
        assert "unrecognized arguments" not in combined, (
            "--baseline must be a valid benchmark argument and fail on validation"
        )
        assert "baseline" in combined.lower(), "the error must mention the baseline comparison"

    def test_legacy_flag_with_paddleocr_exits_non_zero_without_artifacts(
        self, tmp_path: Path
    ) -> None:
        index, root, _ = build_index(tmp_path, n=3)
        cost_path = write_cost_config(tmp_path / "custo.yaml")
        output = tmp_path / "out"

        result = run_module(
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
            "--cost-config",
            str(cost_path),
            "--model",
            "paddleocr",
            "--legacy",
        )

        assert result.returncode != 0
        combined = result.stdout + result.stderr
        assert "Traceback" not in combined
        assert "unrecognized arguments" not in combined, (
            "--legacy must be a valid benchmark argument and fail on validation"
        )
        assert "legacy" in combined.lower(), "the error must name the invalid flag combination"
        assert not (output / "manifest.json").exists()
        assert not (output / "predictions.parquet").exists()
