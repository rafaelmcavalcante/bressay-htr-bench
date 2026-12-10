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
tests can assert the corrected generation contract (``use_cache=True``,
``max_length=256`` from ``MAX_LENGTH``, letterboxed 384x384 input with
``do_resize=False``) without
snapshotting private structures. The fake ``generate`` returns a tensor-like
object whose ``shape`` lets the engine measure the generated length; env
``TROCRFAKE_TOKENS`` controls that length (default 4).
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
    FAKE_PADDLEOCR_SOURCE,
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


class FakeSequences:
    """Minimal tensor stand-in: ``shape`` and 2-D slicing so the engine can
    measure how many tokens were generated."""

    def __init__(self, rows):
        self._rows = [list(row) for row in rows]

    @property
    def shape(self):
        return [len(row) for row in self._rows]

    def __getitem__(self, key):
        if isinstance(key, tuple):
            rows = self._rows[key[0]]
            columns = key[1]
        else:
            rows = self._rows
            columns = key
        if isinstance(columns, slice):
            return FakeSequences([row[columns] for row in rows])
        return FakeSequences([[row[columns]] for row in rows])


class FakeIds(FakeSequences):
    def __init__(self):
        total = int(os.environ.get("TROCRFAKE_TOKENS", "4") or 4)
        super().__init__([list(range(total))])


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

    def test_max_length_is_256(self) -> None:
        import htrbench.trocr as trocr

        assert trocr.MAX_LENGTH == 256, (
            "the corrected TrOCR generation length must be 256 tokens, "
            "not the checkpoint's default of 20"
        )

    def test_supported_and_not_applicable_levels(self) -> None:
        import htrbench.trocr as trocr

        assert trocr.SUPPORTED_LEVELS == ("words", "lines", "paragraphs"), (
            "since issue #38 paragraphs are supported through the detection + TrOCR pipeline"
        )
        assert trocr.NOT_APPLICABLE_LEVELS == ("pages",)

    def test_prediction_columns_match_paddle_exactly(self) -> None:
        import htrbench.paddle
        import htrbench.trocr as trocr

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
        assert _config_value(engine, "max_length") == trocr.MAX_LENGTH == 256, (
            "the corrected engine must use max_length=256, not the checkpoint's 20"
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

    def test_corrected_generate_uses_cache_and_256_tokens(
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
            assert kwargs.get("max_length") == trocr.MAX_LENGTH, (
                "generate must receive max_length=256, not the checkpoint's native 20"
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
# 4b. Limit counting: outputs that hit max_length (issue #46)
# ---------------------------------------------------------------------------


class TestGenerationLimitCounting:
    """The fake ``generate`` returns an object whose ``shape`` works like a
    tensor; env ``TROCRFAKE_TOKENS`` controls the generated sequence length."""

    def _run_fake_model_benchmark(self, tmp_path: Path, monkeypatch, n: int = 3) -> dict:
        import htrbench.trocr as trocr

        _install_fakes(monkeypatch, tmp_path)
        index, root, _ = build_index(tmp_path, n=n)
        cost_path = write_cost_config(tmp_path / "custo.yaml")
        result = trocr.run_benchmark(
            index,
            root,
            tmp_path / "out",
            level="lines",
            samples=n,
            seed=42,
            device="cpu",
            cost_config=cost_path,
        )
        assert result.ok == n
        return read_manifest(tmp_path / "out")["generation"]

    def test_outputs_that_hit_the_cap_are_counted(self, tmp_path: Path, monkeypatch) -> None:
        import htrbench.trocr as trocr

        monkeypatch.setenv("TROCRFAKE_TOKENS", str(trocr.MAX_LENGTH))

        generation = self._run_fake_model_benchmark(tmp_path, monkeypatch)

        assert generation["limit_reached"] == 3, (
            "every fake output generated exactly max_length tokens; all must be counted"
        )

    def test_short_outputs_are_not_counted(self, tmp_path: Path, monkeypatch) -> None:
        generation = self._run_fake_model_benchmark(tmp_path, monkeypatch)

        assert generation["limit_reached"] == 0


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
        assert generation["max_length"] == 256
        assert generation["caps"] == {"words": 256, "lines": 256, "paragraphs": 256}, (
            "the manifest must record the cap for every level (256 for TrOCR)"
        )
        assert generation["limit_reached"] == 0, (
            "the fake decoder returns short outputs; none may reach the cap"
        )
        assert isinstance(generation["limit_reached"], int)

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
        assert manifest["generation"]["caps"] == {
            "words": 256,
            "lines": 256,
            "paragraphs": 256,
        }, "the legacy path must record the caps block as well (all 256 for TrOCR)"
        assert manifest["generation"]["limit_reached"] == 0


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
    def test_pages_with_pipeline_is_rejected(self, tmp_path: Path) -> None:
        import htrbench.trocr as trocr

        index, root, _ = build_index(tmp_path, n=3, level="pages")
        cost_path = write_cost_config(tmp_path / "custo.yaml")
        output = tmp_path / "out"

        with pytest.raises(trocr.BenchmarkError):
            trocr.run_benchmark(
                index,
                root,
                output,
                level="pages",
                pipeline=True,
                samples=3,
                seed=42,
                device="cpu",
                cost_config=cost_path,
                transcriber=ExplodingTranscriber(),
            )

        assert not (output / "manifest.json").exists()
        assert not (output / "predictions.parquet").exists()

    @pytest.mark.parametrize("level", ["pages"])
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

    @pytest.mark.parametrize("level", ["pages"])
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

        index, root, _ = build_index(tmp_path, n=3, level="pages")
        cost_path = write_cost_config(tmp_path / "custo.yaml")

        trocr.run_benchmark(
            index,
            root,
            tmp_path / "out",
            level="pages",
            samples=3,
            seed=42,
            device="cpu",
            cost_config=cost_path,
            transcriber=ExplodingTranscriber(),
        )

        manifest = read_manifest(tmp_path / "out")
        assert manifest["command"] == "benchmark"
        assert manifest["model"] == "trocr"
        assert manifest["level"] == "pages"
        assert manifest["counts"] == {"total": 3, "ok": 0, "errors": 0, "not_applicable": 3}
        assert manifest["levels"]["not_applicable_reason"]

    def test_paragraph_level_without_pipeline_is_rejected(self, tmp_path: Path) -> None:
        from htrbench.trocr import BenchmarkError, run_benchmark

        index, root, _ = build_index(tmp_path, n=3, level="paragraphs")
        cost_path = write_cost_config(tmp_path / "custo.yaml")
        output = tmp_path / "out"

        with pytest.raises(BenchmarkError) as excinfo:
            run_benchmark(
                index,
                root,
                output,
                level="paragraphs",
                samples=3,
                seed=42,
                device="cpu",
                cost_config=cost_path,
                transcriber=ExplodingTranscriber(),
            )

        assert "paragraph" in str(excinfo.value).lower()
        assert not (output / "manifest.json").exists()
        assert not (output / "predictions.parquet").exists()


# ---------------------------------------------------------------------------
# 7b. Paragraph pipeline: TextDetection + reading order + warp + TrOCR per
#     line (issue #38)
# ---------------------------------------------------------------------------


class _DetectorResult(dict):
    def __getattr__(self, name: str):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


# Two synthetic paragraph "text lines" inside a 240x80 page: line 1 is dark
# ink, line 2 is mid-gray ink, so a warped line crop can be classified by its
# ink darkness without any model download.
LINE1_RECT = (10, 10, 200, 30)
LINE2_RECT = (10, 40, 120, 70)
LINE1_POLY = np.array([[10.0, 10.0], [200.0, 10.0], [200.0, 30.0], [10.0, 30.0]], dtype=float)
LINE2_POLY = np.array([[10.0, 40.0], [120.0, 40.0], [120.0, 70.0], [10.0, 70.0]], dtype=float)


def build_paragraph_image() -> np.ndarray:
    image = np.full((80, 240, 3), 255, dtype=np.uint8)
    x0, y0, x1, y1 = LINE1_RECT
    image[y0:y1, x0:x1] = 20
    x0, y0, x1, y1 = LINE2_RECT
    image[y0:y1, x0:x1] = 150
    return image


def build_paragraph_index(
    tmp_path: Path, *, n: int = 2, text: str | None = None
) -> tuple[Path, Path, list[dict]]:
    """Synthetic paragraph-level BRESSAY tree; returns (index, root, entries)."""
    root = tmp_path / "bressay"
    entries: list[dict] = []
    for i in range(1, n + 1):
        page = f"{i:04d}"
        sample_id = f"{page}-P01"
        rel = f"data/paragraphs/{page}/{sample_id}.png"
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        assert cv2.imwrite(str(path), build_paragraph_image())
        entries.append(
            {
                "level": "paragraphs",
                "split": "test",
                "page": page,
                "sample_id": sample_id,
                "image": rel,
                "text": text if text is not None else f"texto do {sample_id}",
            }
        )
    index_path = tmp_path / "index.jsonl"
    index_path.write_text(
        "\n".join(json.dumps(entry) for entry in entries) + "\n", encoding="utf-8"
    )
    return index_path, root, entries


def make_detector_module(calls: dict, polys: list[np.ndarray]):
    """Fake paddleocr module exposing only ``TextDetection``; it returns the
    given polygons (in an arbitrary order) as ``dt_polys``."""

    class Exploding:
        def __init__(self, *args: object, **kwargs: object) -> None:
            raise AssertionError(
                "only TextDetection must be constructed for the paragraph pipeline"
            )

    class FakeDetector:
        def __init__(self, *args: object, **kwargs: object) -> None:
            calls["detector_kwargs"] = dict(kwargs)

        def predict(self, input=None, **kwargs: object):  # noqa: A002
            calls.setdefault("detector_inputs", []).append(input)
            return [
                _DetectorResult(
                    {
                        "dt_polys": [np.asarray(poly, dtype=float) for poly in polys],
                        "dt_scores": [0.9] * len(polys),
                    }
                )
            ]

    return types.SimpleNamespace(
        TextDetection=FakeDetector,
        TextRecognition=Exploding,
        PaddleOCR=Exploding,
    )


class LineInkTranscriber:
    """Per-line TrOCR stand-in: classifies the warped line crop by ink
    darkness (dark -> "am-", mid-gray -> "plamente") and records the crops."""

    def __init__(self, calls: dict) -> None:
        self.calls = calls

    def transcribe(self, source: object) -> str:
        if isinstance(source, (str, Path)):
            image = cv2.imread(str(source), cv2.IMREAD_COLOR)
            assert image is not None, f"cannot read warped line crop {source!r}"
        else:
            image = np.asarray(source)
        ink = float(image.mean())
        self.calls.setdefault("line_inks", []).append(ink)
        return "am-" if ink < 100.0 else "plamente"


def _install_paragraph_fakes(monkeypatch, tmp_path: Path, calls: dict, polys: list[np.ndarray]):
    """Wire the fake detector into every plausible import seam and replace the
    TrOCR engine builder with the ink classifier; returns the classifier."""
    import htrbench.paddle as paddle_module
    import htrbench.trocr as trocr_module

    fake = make_detector_module(calls, polys)
    monkeypatch.setattr(paddle_module, "_import_paddleocr", lambda: fake, raising=False)
    if hasattr(trocr_module, "_import_paddleocr"):
        monkeypatch.setattr(trocr_module, "_import_paddleocr", lambda: fake, raising=False)

    classifier = LineInkTranscriber(calls)
    fake_engine = types.SimpleNamespace(mode="line", config={}, transcribe=classifier.transcribe)
    monkeypatch.setattr(trocr_module, "build_engine", lambda *a, **k: fake_engine, raising=False)
    return classifier


def run_paragraph_pipeline(
    tmp_path: Path,
    monkeypatch,
    *,
    extra_kwargs: dict | None = None,
    device: str = "cpu",
):
    """Run a two-paragraph TrOCR pipeline benchmark with the fake detector and
    the ink-classifier per-line transcriber; returns (result, calls, entries)."""
    import htrbench.trocr as trocr

    index, root, entries = build_paragraph_index(tmp_path, n=2)
    cost_path = write_cost_config(tmp_path / "custo.yaml")
    calls: dict = {}
    # The detector order is deliberately the reverse of the reading order:
    # line 2 (below) is reported before line 1 (above).
    classifier = _install_paragraph_fakes(monkeypatch, tmp_path, calls, [LINE2_POLY, LINE1_POLY])
    output = tmp_path / "out"

    result = trocr.run_benchmark(
        index,
        root,
        output,
        level="paragraphs",
        pipeline=True,
        det_checkpoint="FAKE-DET",
        samples=2,
        seed=42,
        device=device,
        cost_config=cost_path,
        transcriber=classifier,
        **(extra_kwargs or {}),
    )
    return result, calls, entries, output


class TestParagraphPipeline:
    def test_detected_polygons_accepts_numpy_arrays(self) -> None:
        import htrbench.trocr as trocr

        class Detector:
            def predict(self, input=None, **kwargs: object):  # noqa: A002
                return [
                    {
                        "dt_polys": np.array(
                            [
                                [[10, 10], [100, 10], [100, 30], [10, 30]],
                                [[10, 50], [100, 50], [100, 70], [10, 70]],
                            ],
                            dtype=float,
                        )
                    }
                ]

        polygons = trocr._detected_polygons(Detector(), Path("paragraph.png"))

        assert len(polygons) == 2

    def test_paragraph_run_scores_parquet_with_the_paragraph_rule(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        import htrbench.trocr as trocr

        index, root, _ = build_paragraph_index(tmp_path, n=2, text="am-\nplamente")
        cost_path = write_cost_config(tmp_path / "custo.yaml")
        calls: dict = {}
        fake = make_detector_module(calls, [LINE1_POLY])
        monkeypatch.setattr(trocr, "_import_paddleocr", lambda: fake)

        class Transcriber:
            def transcribe(self, source: object) -> str:
                return "amplamente"

        trocr.run_benchmark(
            index,
            root,
            tmp_path / "out",
            level="paragraphs",
            pipeline=True,
            det_checkpoint="FAKE-DET",
            samples=2,
            seed=42,
            device="cpu",
            cost_config=cost_path,
            transcriber=Transcriber(),
        )

        rows = pq.read_table(tmp_path / "out" / "predictions.parquet").to_pylist()
        assert all(row["em"] == 1.0 for row in rows)
        assert all(row["cer"] == 0.0 for row in rows)
        assert read_manifest(tmp_path / "out")["config"]["metrics_rule"] == (
            "paragraph_dehyphenation"
        )

    def test_paragraph_pipeline_detects_orders_warps_and_transcribes_lines(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        result, calls, _entries, output = run_paragraph_pipeline(tmp_path, monkeypatch)

        assert result.ok == 2
        assert result.errors == 0

        predictions = pq.read_table(output / "predictions.parquet").column("prediction").to_pylist()
        assert len(predictions) == 2
        for prediction in predictions:
            assert " ".join(str(prediction).split()) == "am- plamente", (
                "the paragraph prediction must join the warped lines in reading order: "
                f"got {prediction!r}"
            )

        assert calls.get("detector_inputs"), "the detector must be invoked for each paragraph"
        assert "FAKE-DET" in json.dumps(
            {key: str(value) for key, value in calls.get("detector_kwargs", {}).items()}
        ), "the detector must be built with the detection checkpoint"
        assert len(calls.get("line_inks", [])) == 4, (
            "each paragraph must be transcribed once per detected line (2 paragraphs x 2 lines)"
        )

    def test_paragraph_manifest_records_pipeline_detector_and_segmentation(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        from htrbench.trocr import TROCR_CHECKPOINT

        _result, _calls, _entries, output = run_paragraph_pipeline(tmp_path, monkeypatch)

        manifest = read_manifest(output)
        assert manifest["command"] == "benchmark"
        assert manifest["model"] == "trocr"
        assert manifest["checkpoint"] == TROCR_CHECKPOINT
        assert manifest["mode"] == "pipeline"
        assert manifest["level"] == "paragraphs"
        pipeline_block = manifest["pipeline"]
        assert pipeline_block["detector"], "the manifest must record the detector"
        assert "segmentation" in pipeline_block, (
            "the manifest must record the segmentation (reading order) step"
        )
        assert "FAKE-DET" in json.dumps(pipeline_block), (
            "the manifest must register the detector checkpoint"
        )
        assert manifest["counts"] == {"total": 2, "ok": 2, "errors": 0}

    def test_paragraph_detector_uses_the_transformers_engine(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        _result, calls, _entries, _output = run_paragraph_pipeline(tmp_path, monkeypatch)

        assert calls["detector_kwargs"]["engine"] == "transformers", (
            "the paragraph detector must use the transformers engine; the paddle "
            "static runner does not support every CUDA architecture (e.g. Blackwell)"
        )

    def test_paragraph_detector_can_run_on_its_own_device(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        _result, calls, _entries, output = run_paragraph_pipeline(
            tmp_path,
            monkeypatch,
            device="cpu",
            extra_kwargs={"det_device": "gpu"},
        )

        assert calls["detector_kwargs"]["device"] == "gpu", (
            "the paragraph detector must use det_device, not the recognizer device"
        )
        manifest = read_manifest(output)
        assert manifest["pipeline"]["detector_device"] == "gpu"

    def test_paragraph_run_per_1000_pages_is_na_without_paragraphs_per_page(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        _result, _calls, _entries, output = run_paragraph_pipeline(tmp_path, monkeypatch)

        per_1000 = read_manifest(output)["per_1000_pages"]
        assert per_1000["seconds"] == "N/A", (
            f"a paragraph run must not reuse crops_per_page; got {per_1000['seconds']!r}"
        )
        assert per_1000["usd"] == "N/A"

    def test_paragraph_run_uses_explicit_paragraphs_per_page(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        _result, _calls, _entries, output = run_paragraph_pipeline(
            tmp_path, monkeypatch, extra_kwargs={"paragraphs_per_page": 3.5}
        )

        manifest = read_manifest(output)
        per_1000 = manifest["per_1000_pages"]
        assert is_number(per_1000["seconds"]) and per_1000["seconds"] > 0
        assert per_1000["seconds"] == pytest.approx(
            manifest["latency"]["p50_seconds"] * 3.5 * 1000.0, rel=1e-9
        ), "per_1000_pages.seconds must use the explicit paragraphs_per_page"
        assert "3.5" in json.dumps(manifest), (
            "the manifest must record the paragraphs_per_page value explicitly"
        )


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
        assert manifest["generation"]["max_length"] == 256
        assert manifest["generation"]["caps"] == {"words": 256, "lines": 256, "paragraphs": 256}
        assert manifest["generation"]["limit_reached"] == 0
        assert manifest["preprocess"]["preserve_aspect"] is True

        table = pq.read_table(output / "predictions.parquet")
        assert table.num_rows == 20
        assert set(table.column("status").to_pylist()) == {"ok"}

        events = read_events(marker)
        generate = [event for event in events if event["event"] == "generate"]
        assert generate, "generate must be recorded by the fake transformers module"
        for event in generate:
            assert event["kwargs"].get("use_cache") is True
            assert event["kwargs"].get("max_length") == 256, (
                "the CLI path must pass max_length=256 to model.generate"
            )
        process = [event for event in events if event["event"] == "process"]
        assert process and process[-1]["image_shape"] == [IMAGE_SIZE, IMAGE_SIZE, 3]

    def test_paragraphs_without_pipeline_exits_non_zero_without_touching_the_model(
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

        assert result.returncode != 0, (
            "a paragraph run without --pipeline must be rejected, not reported as N/A"
        )
        combined = result.stdout + result.stderr
        assert "Traceback" not in combined, (
            "the exploding fake modules prove transformers/torch were never imported"
        )
        assert "paragraph" in combined.lower(), "the error must name the invalid combination"
        assert not (output / "manifest.json").exists()
        assert not (output / "predictions.parquet").exists()

    def test_paragraphs_pipeline_exits_zero_and_records_the_pipeline_manifest(
        self, tmp_path: Path
    ) -> None:
        index, root, _ = build_paragraph_index(tmp_path, n=2)
        cost_path = write_cost_config(tmp_path / "custo.yaml")
        output = tmp_path / "out"
        marker = tmp_path / "trocr-marker.jsonl"

        fake_dir = _fake_module_dir(tmp_path)
        (fake_dir / "paddleocr.py").write_text(FAKE_PADDLEOCR_SOURCE, encoding="utf-8")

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
            "--pipeline",
            "--det-checkpoint",
            "FAKE-DET",
            "--samples",
            "2",
            "--seed",
            "42",
            "--device",
            "cpu",
            "--cost-config",
            str(cost_path),
            "--model",
            "trocr",
            pythonpath=fake_dir,
            marker=marker,
        )

        assert result.returncode == 0, result.stderr
        combined = result.stdout + result.stderr
        assert "Traceback" not in combined

        manifest = read_manifest(output)
        assert manifest["model"] == "trocr"
        assert manifest["mode"] == "pipeline"
        assert manifest["level"] == "paragraphs"
        pipeline_block = manifest["pipeline"]
        assert pipeline_block["detector"]
        assert "segmentation" in pipeline_block
        assert "FAKE-DET" in json.dumps(pipeline_block)
        assert manifest["counts"] == {"total": 2, "ok": 2, "errors": 0}

        events = read_events(marker)
        assert any(event["event"] == "generate" for event in events), (
            "TrOCR generate must run once per detected line"
        )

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
