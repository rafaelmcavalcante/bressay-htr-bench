"""Black-box tests for the PaddleOCR benchmark slice (issue #9).

Two layers are exercised:

- Unit tests against the ``htrbench.paddle`` public seam (``PREDICTION_COLUMNS``,
  ``BenchmarkError``, ``BenchmarkResult``, ``run_benchmark``, ``build_engine``,
  ``_import_paddleocr``). These fail with ``ModuleNotFoundError`` while the
  module does not exist — the expected failure for this phase.
- CLI tests running ``python -m htrbench benchmark`` as a subprocess (same
  harness as ``test_cli.py``), against a synthetic JSONL index built at runtime
  in ``tmp_path``.

``paddleocr``/``paddlepaddle`` are NOT installed and no test may require them,
download models, or touch the network: every engine path goes either through an
injected ``transcriber`` or through a fake module returned by a monkeypatched
``_import_paddleocr`` (in-process) or by a fake ``paddleocr.py`` placed on
``PYTHONPATH`` (subprocess). The fake ``paddleocr`` module records constructor
calls in a marker file so the tests can prove the detector is never built in
rec-only mode and is built at page level with ``--pipeline``.
"""

import json
import math
import os
import random
import re
import subprocess
import sys
import types
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
import pytest
import yaml
from test_cli import run_module

REPO_ROOT = Path(__file__).resolve().parent.parent

WIDTH, HEIGHT = 240, 80

REQUIRED_MANIFEST_KEYS = (
    "command",
    "model",
    "checkpoint",
    "mode",
    "pipeline",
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
)


# ---------------------------------------------------------------------------
# Synthetic BRESSAY-like crops and the JSONL index fixture
# ---------------------------------------------------------------------------


def build_crop(seed: int = 1) -> np.ndarray:
    """A 240x80 grayscale word/line crop: light gradient background with dark
    handwriting-like strokes."""
    rng = np.random.default_rng(seed)
    gradient = np.linspace(200.0, 230.0, WIDTH)
    image = np.clip(gradient[None, :] + rng.uniform(-10.0, 10.0, (HEIGHT, WIDTH)), 0, 255)
    image = image.astype(np.uint8)
    mask = rng.random((HEIGHT, WIDTH)) < 0.15
    image[mask] = 60
    return image


def build_index(
    tmp_path: Path,
    *,
    n: int = 20,
    level: str = "lines",
    split: str = "test",
    extras: bool = False,
    pages: int = 0,
) -> tuple[Path, Path, list[dict]]:
    """Write a synthetic BRESSAY tree plus JSONL index; return
    (index path, dataset root, index entries).

    ``n`` entries of ``level``/``split`` are created; optionally ``pages``
    page-level entries and two non-matching extras (one words-level, one
    training-split) that the default split/level filter must ignore.
    """
    root = tmp_path / "bressay"
    entries: list[dict] = []

    def add_entry(entry_level: str, entry_split: str, page: str) -> dict:
        sample_id = f"{page}-{entry_level[0].upper()}01"
        rel = f"data/{entry_level}/{page}/{sample_id}.png"
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        assert cv2.imwrite(str(path), build_crop(seed=len(entries) + 1))
        entry = {
            "level": entry_level,
            "split": entry_split,
            "page": page,
            "sample_id": sample_id,
            "image": rel,
            "text": f"texto do {sample_id}",
        }
        entries.append(entry)
        return entry

    for i in range(1, n + 1):
        add_entry(level, split, f"{i:04d}")
    for i in range(1, pages + 1):
        add_entry("pages", split, f"p{i:03d}")
    if extras:
        add_entry("words", "test", "9000")
        add_entry(level, "training", "9001")

    index_path = tmp_path / "index.jsonl"
    index_path.write_text(
        "\n".join(json.dumps(entry) for entry in entries) + "\n", encoding="utf-8"
    )
    return index_path, root, entries


# ---------------------------------------------------------------------------
# Fakes: injected transcribers and fake paddleocr modules
# ---------------------------------------------------------------------------


class FakeTranscriber:
    """Injected stand-in for the PaddleOCR recognizer.

    ``responses`` maps markers (sample ids) that appear in the image file name
    to canned transcriptions; ``fail_for`` lists markers whose transcription
    raises ``RuntimeError("boom")``.
    """

    def __init__(
        self,
        responses: dict[str, str] | None = None,
        *,
        default: str = "",
        fail_for: Sequence[str] = (),
    ) -> None:
        self.responses = dict(responses or {})
        self.default = default
        self.fail_for = tuple(fail_for)
        self.calls: list[Path] = []

    def transcribe(self, image_path: object) -> str:
        path = Path(image_path)  # type: ignore[arg-type]
        self.calls.append(path)
        name = path.name
        if any(marker in name for marker in self.fail_for):
            raise RuntimeError("boom")
        for marker, text in self.responses.items():
            if marker in name:
                return text
        return self.default


class _FakeResult(dict):
    """Dict that also supports attribute access, like paddleocr Result objects."""

    def __getattr__(self, name: str):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


def make_rec_only_module(calls: dict | None = None, text: str = "FACSIMILE"):
    """Fake paddleocr module for rec-only mode: the recognizer returns canned
    text; any detector/pipeline construction raises (a test failure signal)."""
    calls = {} if calls is None else calls

    class ExplodingDetector:
        def __init__(self, *args: object, **kwargs: object) -> None:
            raise AssertionError("TextDetection must not be constructed in rec-only mode")

    class ExplodingPipeline:
        def __init__(self, *args: object, **kwargs: object) -> None:
            raise AssertionError("PaddleOCR must not be constructed in rec-only mode")

    class FakeRecognizer:
        def __init__(self, *args: object, **kwargs: object) -> None:
            if args:
                calls.setdefault("recognizer_args", []).extend(args)
            calls["recognizer_kwargs"] = dict(kwargs)

        def predict(self, input=None, **kwargs: object):  # noqa: A002
            calls.setdefault("predict_inputs", []).append(input)
            return [_FakeResult({"rec_text": text})]

    return types.SimpleNamespace(
        TextRecognition=FakeRecognizer,
        TextDetection=ExplodingDetector,
        PaddleOCR=ExplodingPipeline,
    )


def make_pipeline_module(
    calls: dict | None = None, texts: Sequence[str] = ("linha um", "linha dois")
):
    """Fake paddleocr module for page-level pipeline mode: ``PaddleOCR`` records
    its constructor kwargs and returns ``rec_texts`` for each page."""
    calls = {} if calls is None else calls

    class FakePipeline:
        def __init__(self, *args: object, **kwargs: object) -> None:
            if args:
                calls.setdefault("pipeline_args", []).extend(args)
            calls["pipeline_kwargs"] = dict(kwargs)

        def predict(self, input=None, **kwargs: object):  # noqa: A002
            calls.setdefault("predict_inputs", []).append(input)
            return [_FakeResult({"rec_texts": list(texts)})]

    class UnusedRecognizer:
        def __init__(self, *args: object, **kwargs: object) -> None:
            calls["recognizer_kwargs"] = dict(kwargs)

        def predict(self, input=None, **kwargs: object):  # noqa: A002
            return [_FakeResult({"rec_text": "should not be used"})]

    return types.SimpleNamespace(
        TextRecognition=UnusedRecognizer,
        PaddleOCR=FakePipeline,
    )


def make_paragraph_pipeline_module(
    calls: dict | None = None, entries: Sequence[tuple[str, object]] = ()
):
    """Fake paddleocr module for paragraph-level pipeline mode: ``PaddleOCR``
    returns ``rec_texts`` together with ``rec_polys``; ``entries`` is a list of
    ``(text, polygon)`` pairs given in an arbitrary (non reading) order, so the
    test can prove the concatenation follows ``rec_polys`` via the layout
    reading order, not the order of ``rec_texts``."""
    calls = {} if calls is None else calls

    class FakePipeline:
        def __init__(self, *args: object, **kwargs: object) -> None:
            if args:
                calls.setdefault("pipeline_args", []).extend(args)
            calls["pipeline_kwargs"] = dict(kwargs)

        def predict(self, input=None, **kwargs: object):  # noqa: A002
            calls.setdefault("predict_inputs", []).append(input)
            return [
                _FakeResult(
                    {
                        "rec_texts": [text for text, _poly in entries],
                        "rec_polys": [np.asarray(poly, dtype=float) for _text, poly in entries],
                    }
                )
            ]

    class UnusedRecognizer:
        def __init__(self, *args: object, **kwargs: object) -> None:
            calls["recognizer_kwargs"] = dict(kwargs)

        def predict(self, input=None, **kwargs: object):  # noqa: A002
            return [_FakeResult({"rec_text": "should not be used"})]

    return types.SimpleNamespace(
        TextRecognition=UnusedRecognizer,
        TextDetection=UnusedRecognizer,
        PaddleOCR=FakePipeline,
    )


FAKE_PADDLEOCR_SOURCE = '''\
"""Fake paddleocr package used to drive the benchmark CLI without paddle."""
import json
import os


class _FakeResult(dict):
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


def _record(kind, kwargs):
    marker = os.environ.get("PADDLEFAKE_MARKER")
    if not marker:
        return
    with open(marker, "a", encoding="utf-8") as handle:
        payload = {"class": kind, "kwargs": {k: str(v) for k, v in sorted(kwargs.items())}}
        handle.write(json.dumps(payload) + "\\n")


class TextRecognition:
    def __init__(self, *args, **kwargs):
        _record("TextRecognition", kwargs)
        self.args = args
        self.kwargs = kwargs

    def predict(self, input=None, **kwargs):
        return [_FakeResult({"rec_text": os.environ.get("PADDLEFAKE_TEXT", "FACSIMILE")})]


class TextDetection:
    def __init__(self, *args, **kwargs):
        _record("TextDetection", kwargs)
        self.args = args
        self.kwargs = kwargs

    def predict(self, input=None, **kwargs):
        polys = [
            [[10.0, 40.0], [120.0, 40.0], [120.0, 70.0], [10.0, 70.0]],
            [[10.0, 10.0], [200.0, 10.0], [200.0, 30.0], [10.0, 30.0]],
        ]
        return [_FakeResult({"dt_polys": polys, "dt_scores": [0.9, 0.9]})]


class PaddleOCR:
    def __init__(self, *args, **kwargs):
        _record("PaddleOCR", kwargs)
        self.args = args
        self.kwargs = kwargs

    def predict(self, input=None, **kwargs):
        # The fake returns two lines in the SAME vertical band with their
        # rec_texts order ("alpha" right, "beta" left) deliberately opposite to
        # the reading order of rec_polys ("beta" is left of "alpha"), so any
        # test can prove the concatenation follows the polygon order.
        polys = [
            [[300.0, 100.0], [380.0, 100.0], [380.0, 130.0], [300.0, 130.0]],
            [[50.0, 100.0], [180.0, 100.0], [180.0, 130.0], [50.0, 130.0]],
        ]
        return [_FakeResult({"rec_texts": ["alpha", "beta"], "rec_polys": polys})]
'''


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def write_cost_config(path: Path, crops_per_page: float = 3.0) -> Path:
    data = {
        "price_per_gpu_hour": 2.19,
        "currency": "USD",
        "source": "test market price",
        "consulted": "2026-12-06",
        "crops_per_page": crops_per_page,
    }
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def read_manifest(output: Path) -> dict:
    return json.loads((output / "manifest.json").read_text(encoding="utf-8"))


def read_marker_classes(marker: Path) -> set[str]:
    """The fake paddleocr module appends one JSON object per constructor call;
    return the set of recorded class names."""
    return {
        json.loads(line)["class"]
        for line in marker.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }


def is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def normalize_predict_input(value: object) -> object:
    """Normalize one recorded ``predict`` input: a one-element list/tuple is
    unwrapped, a path-like becomes a ``Path``, and a numpy payload (the
    transformers engine sends the resized crop array) is passed through."""
    if isinstance(value, (list, tuple)):
        assert len(value) == 1, f"predict must receive one image, got {value!r}"
        value = value[0]
    if isinstance(value, np.ndarray):
        return value
    return Path(value)  # type: ignore[arg-type]


def run_smoke(
    tmp_path: Path,
    *,
    n: int = 20,
    imperfect: str | None = None,
    fail_for: Sequence[str] = (),
    level: str = "lines",
):
    """Run the 20-image smoke benchmark with an injected transcriber; return
    (result, output dir, index entries, transcriber)."""
    from htrbench.paddle import run_benchmark

    index, root, entries = build_index(tmp_path, n=n, level=level)
    cost_path = write_cost_config(tmp_path / "custo.yaml")
    output = tmp_path / "out"
    responses = {entry["sample_id"]: entry["text"] for entry in entries}
    if imperfect is not None:
        responses[imperfect] = responses[imperfect] + " extra"
    transcriber = FakeTranscriber(responses, fail_for=fail_for)
    result = run_benchmark(
        index,
        root,
        output,
        level=level,
        samples=n,
        seed=42,
        device="cpu",
        cost_config=cost_path,
        transcriber=transcriber,
    )
    return result, output, entries, transcriber


def run_benchmark_cli(
    *args: str,
    pythonpath: Path | None = None,
    marker: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    """Same subprocess harness as ``test_cli.run_module``, with an optional
    fake-module directory prepended to ``PYTHONPATH`` and the fake paddleocr
    marker file path exported."""
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    if pythonpath is not None:
        existing = env.get("PYTHONPATH")
        env["PYTHONPATH"] = f"{pythonpath}{os.pathsep}{existing}" if existing else str(pythonpath)
    if marker is not None:
        env["PADDLEFAKE_MARKER"] = str(marker)
    return subprocess.run(
        [sys.executable, "-m", "htrbench", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        cwd=REPO_ROOT,
    )


# ---------------------------------------------------------------------------
# 1. PREDICTION_COLUMNS: the exact standard schema
# ---------------------------------------------------------------------------


class TestPredictionColumns:
    def test_columns_are_the_exact_standard_tuple(self) -> None:
        from htrbench.paddle import PREDICTION_COLUMNS

        assert PREDICTION_COLUMNS == (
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


# ---------------------------------------------------------------------------
# 2. 20-image smoke with an injected transcriber (acceptance criterion 1)
# ---------------------------------------------------------------------------


class TestSmokeTwentyImages:
    def test_result_fields_and_artifacts_are_written(self, tmp_path: Path) -> None:
        from htrbench.paddle import BenchmarkResult

        result, output, _, transcriber = run_smoke(tmp_path)

        assert isinstance(result, BenchmarkResult)
        assert result.images == 20
        assert result.ok == 20
        assert result.errors == 0
        assert Path(result.output) == output
        assert Path(result.parquet) == output / "predictions.parquet"
        assert result.parquet.exists()
        assert (output / "manifest.json").exists()
        assert len(transcriber.calls) == 20

    def test_parquet_has_standard_columns_and_twenty_ordered_rows(self, tmp_path: Path) -> None:
        from htrbench.paddle import PREDICTION_COLUMNS

        _, output, entries, _ = run_smoke(tmp_path)

        table = pq.read_table(output / "predictions.parquet")
        assert table.column_names == list(PREDICTION_COLUMNS), (
            "the parquet schema must be exactly the standard prediction columns"
        )
        assert table.num_rows == 20
        assert table.column("sample_id").to_pylist() == [entry["sample_id"] for entry in entries]

    def test_rows_carry_index_metadata_predictions_and_status(self, tmp_path: Path) -> None:
        _, output, entries, _ = run_smoke(tmp_path)

        table = pq.read_table(output / "predictions.parquet")
        by_id = {entry["sample_id"]: entry for entry in entries}
        ids = table.column("sample_id").to_pylist()
        assert set(ids) == set(by_id)
        for column, key in (
            ("page", "page"),
            ("level", "level"),
            ("split", "split"),
            ("reference", "text"),
            ("prediction", "text"),
        ):
            assert table.column(column).to_pylist() == [by_id[sample_id][key] for sample_id in ids]
        assert set(table.column("status").to_pylist()) == {"ok"}
        assert table.column("error").to_pylist() == [""] * 20

    def test_metrics_for_known_reference_prediction_pairs(self, tmp_path: Path) -> None:
        _, output, _, _ = run_smoke(tmp_path, imperfect="0004-L01")

        table = pq.read_table(output / "predictions.parquet")
        ids = table.column("sample_id").to_pylist()
        em = table.column("em").to_pylist()
        em80 = table.column("em80").to_pylist()
        cer = table.column("cer").to_pylist()
        wer = table.column("wer").to_pylist()
        levenshtein = table.column("levenshtein").to_pylist()
        similarity = table.column("similarity").to_pylist()
        latencies = table.column("latency_seconds").to_pylist()

        for index, sample_id in enumerate(ids):
            if sample_id == "0004-L01":
                continue
            assert em[index] == 1.0, f"perfect match must give em=1 for {sample_id}"
            assert em80[index] == 1.0
            assert cer[index] == 0.0
            assert wer[index] == 0.0
            assert levenshtein[index] == 0
            assert similarity[index] == 1.0
            assert is_number(latencies[index]) and latencies[index] >= 0

        imperfect_index = ids.index("0004-L01")
        assert em[imperfect_index] == 0.0
        assert em80[imperfect_index] == 1.0, "one extra token keeps similarity above 80%"
        assert cer[imperfect_index] > 0.0
        assert wer[imperfect_index] > 0.0
        assert levenshtein[imperfect_index] > 0
        assert 0.0 < similarity[imperfect_index] < 1.0

    def test_manifest_records_counts_and_required_keys(self, tmp_path: Path) -> None:
        _, output, _, _ = run_smoke(tmp_path)

        manifest = read_manifest(output)
        for key in REQUIRED_MANIFEST_KEYS:
            assert key in manifest, f"manifest is missing required key {key!r}"

        assert manifest["command"] == "benchmark"
        assert manifest["model"] == "paddleocr"
        assert manifest["checkpoint"] == "PP-OCRv6_medium_rec"
        assert manifest["mode"] == "rec"
        assert manifest["pipeline"]["detector"] is False
        assert manifest["pipeline"]["recognizer"] is True
        assert manifest["pipeline"]["detector_checkpoint"] is None
        assert manifest["level"] == "lines"
        assert manifest["split"] == "test"
        assert manifest["seed"] == 42
        assert manifest["samples"] == 20
        assert manifest["counts"] == {"total": 20, "ok": 20, "errors": 0}
        assert manifest["artifacts"] == {"predictions": "predictions.parquet"}


# ---------------------------------------------------------------------------
# 3. Errors on individual images must not crash the run (criterion 4)
# ---------------------------------------------------------------------------


class TestErrorHandling:
    def test_transcriber_exception_becomes_one_error_row_and_run_completes(
        self, tmp_path: Path
    ) -> None:
        victim = "0007-L01"

        result, output, _, _ = run_smoke(tmp_path, fail_for=(victim,))

        assert result.images == 20
        assert result.ok == 19
        assert result.errors == 1

        table = pq.read_table(output / "predictions.parquet")
        assert table.num_rows == 20
        statuses = table.column("status").to_pylist()
        assert statuses.count("error") == 1
        assert statuses.count("ok") == 19

        error_index = statuses.index("error")
        assert table.column("sample_id").to_pylist()[error_index] == victim
        error_message = table.column("error").to_pylist()[error_index]
        assert isinstance(error_message, str) and error_message, "error rows need a message"
        assert victim in error_message, "the error must mention the failing sample"
        for key in ("em", "em80", "cer", "wer", "levenshtein", "similarity"):
            assert table.column(key).to_pylist()[error_index] is None, (
                f"error rows must have null {key}"
            )

        ok_indices = [i for i, status in enumerate(statuses) if status == "ok"]
        assert all(table.column("error").to_pylist()[i] == "" for i in ok_indices)

        manifest = read_manifest(output)
        assert manifest["counts"] == {"total": 20, "ok": 19, "errors": 1}

    def test_missing_image_file_becomes_an_error_row_without_crashing(self, tmp_path: Path) -> None:
        from htrbench.paddle import run_benchmark

        index, root, entries = build_index(tmp_path, n=20)
        cost_path = write_cost_config(tmp_path / "custo.yaml")
        victim = entries[5]["sample_id"]
        (root / entries[5]["image"]).unlink()
        responses = {entry["sample_id"]: entry["text"] for entry in entries}

        result = run_benchmark(
            index,
            root,
            tmp_path / "out",
            level="lines",
            samples=20,
            seed=42,
            device="cpu",
            cost_config=cost_path,
            transcriber=FakeTranscriber(responses),
        )

        assert result.images == 20
        assert result.ok == 19
        assert result.errors == 1

        table = pq.read_table(tmp_path / "out" / "predictions.parquet")
        statuses = table.column("status").to_pylist()
        assert statuses.count("error") == 1
        error_index = statuses.index("error")
        assert table.column("sample_id").to_pylist()[error_index] == victim
        error_message = table.column("error").to_pylist()[error_index]
        assert isinstance(error_message, str) and error_message
        for key in ("em", "em80", "cer", "wer", "levenshtein", "similarity"):
            assert table.column(key).to_pylist()[error_index] is None

        manifest = read_manifest(tmp_path / "out")
        assert manifest["counts"] == {"total": 20, "ok": 19, "errors": 1}


# ---------------------------------------------------------------------------
# 4. Rec-only mode must never construct the detector (criteria 2 and 6)
# ---------------------------------------------------------------------------


class TestRecOnlyNeverBuildsDetector:
    @pytest.mark.parametrize("engine", ["transformers", "paddle"])
    @pytest.mark.parametrize("level", ["words", "lines"])
    def test_build_engine_never_constructs_detector(
        self, tmp_path: Path, monkeypatch, level: str, engine: str
    ) -> None:
        import htrbench.paddle as paddle_module

        calls: dict = {}
        monkeypatch.setattr(paddle_module, "_import_paddleocr", lambda: make_rec_only_module(calls))

        built = paddle_module.build_engine(
            level,
            checkpoint="PP-OCRv6_medium_rec",
            pipeline=False,
            device="cpu",
            det_checkpoint=None,
            engine=engine,
        )
        assert built.mode == "rec"

        image = tmp_path / "crop.png"
        assert cv2.imwrite(str(image), build_crop(seed=1))
        text = built.transcribe(image)

        assert text == "FACSIMILE"
        assert calls["recognizer_kwargs"].get("model_name") == "PP-OCRv6_medium_rec"
        assert "cpu" in str(calls["recognizer_kwargs"].get("device", "")).lower()
        assert len(calls["predict_inputs"]) == 1
        payload = normalize_predict_input(calls["predict_inputs"][0])
        if engine == "transformers":
            # the transformers engine resizes the crop to the default
            # input_shape (3, 48, 320) and sends the (H, W, 3) array
            assert isinstance(payload, np.ndarray)
            assert payload.shape == (48, 320, 3)
        else:
            assert payload == image, "the paddle engine must keep receiving the image path"

    @pytest.mark.parametrize("level", ["words", "lines"])
    def test_run_benchmark_works_with_exploding_detector_fake(
        self, tmp_path: Path, monkeypatch, level: str
    ) -> None:
        import htrbench.paddle as paddle_module

        monkeypatch.setattr(
            paddle_module, "_import_paddleocr", lambda: make_rec_only_module(text="FACSIMILE")
        )
        index, root, _ = build_index(tmp_path, n=5, level=level)
        cost_path = write_cost_config(tmp_path / "custo.yaml")

        result = paddle_module.run_benchmark(
            index,
            root,
            tmp_path / "out",
            level=level,
            samples=5,
            seed=42,
            device="cpu",
            cost_config=cost_path,
        )

        assert result.ok == 5
        assert result.errors == 0
        table = pq.read_table(tmp_path / "out" / "predictions.parquet")
        assert table.num_rows == 5
        assert set(table.column("prediction").to_pylist()) == {"FACSIMILE"}
        manifest = read_manifest(tmp_path / "out")
        assert manifest["mode"] == "rec"


class TestTransformersResize:
    def test_transformers_engine_resizes_to_input_shape_and_fails_on_missing_image(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        import htrbench.paddle as paddle_module

        calls: dict = {}
        monkeypatch.setattr(paddle_module, "_import_paddleocr", lambda: make_rec_only_module(calls))

        engine = paddle_module.build_engine(
            "lines",
            checkpoint="PP-OCRv6_medium_rec",
            pipeline=False,
            device="cpu",
            engine="transformers",
            input_shape=(3, 48, 640),
        )
        assert engine.mode == "rec"

        image = tmp_path / "crop.png"
        assert cv2.imwrite(str(image), build_crop(seed=1))  # 240x80, not 48 high
        text = engine.transcribe(image)

        assert text == "FACSIMILE"
        assert len(calls["predict_inputs"]) == 1
        payload = normalize_predict_input(calls["predict_inputs"][0])
        assert isinstance(payload, np.ndarray)
        assert payload.shape == (48, 640, 3), (
            "the transformers engine must resize the crop to the requested "
            "input_shape and hand predict an (H, W, 3) array"
        )
        assert calls["recognizer_kwargs"].get("input_shape") == (3, 48, 640)

        with pytest.raises(paddle_module.BenchmarkError):
            engine.transcribe(tmp_path / "missing.png")


# ---------------------------------------------------------------------------
# 5. Page-level pipeline: detector + recognizer, recorded in the manifest
#    (criterion 3)
# ---------------------------------------------------------------------------


class TestPagePipeline:
    def test_build_engine_pipeline_uses_detector_and_joins_texts(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        import htrbench.paddle as paddle_module

        calls: dict = {}
        monkeypatch.setattr(paddle_module, "_import_paddleocr", lambda: make_pipeline_module(calls))

        engine = paddle_module.build_engine(
            "pages",
            checkpoint="PP-OCRv6_medium_rec",
            pipeline=True,
            device="cpu",
            det_checkpoint="FAKE-DET",
        )
        assert engine.mode == "pipeline"

        image = tmp_path / "page.png"
        assert cv2.imwrite(str(image), build_crop(seed=2))
        text = engine.transcribe(image)

        assert " ".join(text.split()) == "linha um linha dois"
        kwargs = calls["pipeline_kwargs"]
        assert kwargs.get("text_recognition_model_name") == "PP-OCRv6_medium_rec"
        assert kwargs.get("text_detection_model_name") == "FAKE-DET"
        assert "cpu" in str(kwargs.get("device", "")).lower()
        assert [normalize_predict_input(value) for value in calls["predict_inputs"]] == [image]

    def test_run_benchmark_pages_manifest_records_pipeline(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        import htrbench.paddle as paddle_module

        monkeypatch.setattr(paddle_module, "_import_paddleocr", lambda: make_pipeline_module())
        index, root, _ = build_index(tmp_path, n=0, pages=3)
        cost_path = write_cost_config(tmp_path / "custo.yaml")

        result = paddle_module.run_benchmark(
            index,
            root,
            tmp_path / "out",
            level="pages",
            pipeline=True,
            det_checkpoint="FAKE-DET",
            samples=3,
            seed=42,
            device="cpu",
            cost_config=cost_path,
        )

        assert result.ok == 3
        assert result.errors == 0
        manifest = read_manifest(tmp_path / "out")
        assert manifest["mode"] == "pipeline"
        assert manifest["pipeline"]["detector"] is True
        assert manifest["pipeline"]["recognizer"] is True
        assert manifest["pipeline"]["detector_checkpoint"] == "FAKE-DET"
        assert manifest["counts"] == {"total": 3, "ok": 3, "errors": 0}

    def test_rec_manifest_records_no_detector(self, tmp_path: Path, monkeypatch) -> None:
        import htrbench.paddle as paddle_module

        monkeypatch.setattr(paddle_module, "_import_paddleocr", lambda: make_rec_only_module())
        index, root, _ = build_index(tmp_path, n=3)
        cost_path = write_cost_config(tmp_path / "custo.yaml")

        paddle_module.run_benchmark(
            index,
            root,
            tmp_path / "out",
            level="lines",
            samples=3,
            seed=42,
            device="cpu",
            cost_config=cost_path,
        )

        manifest = read_manifest(tmp_path / "out")
        assert manifest["mode"] == "rec"
        assert manifest["pipeline"]["detector"] is False
        assert manifest["pipeline"]["detector_checkpoint"] is None


# ---------------------------------------------------------------------------
# 5b. Paragraph-level pipeline (issue #38)
# ---------------------------------------------------------------------------


def paragraph_entries() -> list[tuple[str, np.ndarray]]:
    """Three paragraph lines whose rec_texts order is deliberately shuffled
    against the reading order of their polygons: rows top to bottom, and left
    before right within the same vertical band (rows 1 and 2 share a band)."""
    return [
        (
            "segunda linha",
            np.array([[300.0, 100.0], [380.0, 100.0], [380.0, 130.0], [300.0, 130.0]]),
        ),
        (
            "terceira linha",
            np.array([[50.0, 200.0], [180.0, 200.0], [180.0, 230.0], [50.0, 230.0]]),
        ),
        (
            "primeira linha",
            np.array([[50.0, 100.0], [180.0, 100.0], [180.0, 130.0], [50.0, 130.0]]),
        ),
    ]


class TestParagraphPipeline:
    def test_pipeline_text_accepts_numpy_rec_polys(self, tmp_path: Path) -> None:
        import htrbench.paddle as paddle_module

        class Model:
            def predict(self, input=None, **kwargs: object):  # noqa: A002
                return [
                    {
                        "rec_texts": ["segunda", "primeira"],
                        "rec_polys": np.array(
                            [
                                [[10, 50], [100, 50], [100, 70], [10, 70]],
                                [[10, 10], [100, 10], [100, 30], [10, 30]],
                            ],
                            dtype=float,
                        ),
                    }
                ]

        text = paddle_module._pipeline_text(Model(), tmp_path / "paragraph.png")

        assert text == "primeira\nsegunda"

    def test_paragraph_run_scores_parquet_with_the_paragraph_rule(self, tmp_path: Path) -> None:
        from htrbench.paddle import run_benchmark

        index, root, _ = build_index(tmp_path, n=2, level="paragraphs")
        entries = [
            json.loads(line)
            for line in index.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        for entry in entries:
            entry["text"] = "am-\nplamente"
        index.write_text("\n".join(json.dumps(entry) for entry in entries) + "\n", encoding="utf-8")
        cost_path = write_cost_config(tmp_path / "custo.yaml")

        run_benchmark(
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
            transcriber=FakeTranscriber(default="amplamente"),
        )

        rows = pq.read_table(tmp_path / "out" / "predictions.parquet").to_pylist()
        assert all(row["em"] == 1.0 for row in rows)
        assert all(row["cer"] == 0.0 for row in rows)
        assert read_manifest(tmp_path / "out")["config"]["metrics_rule"] == (
            "paragraph_dehyphenation"
        )

    def test_build_engine_paragraph_pipeline_joins_texts_in_reading_order(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        import htrbench.paddle as paddle_module

        calls: dict = {}
        monkeypatch.setattr(
            paddle_module,
            "_import_paddleocr",
            lambda: make_paragraph_pipeline_module(calls, paragraph_entries()),
        )

        engine = paddle_module.build_engine(
            "paragraphs",
            checkpoint="PP-OCRv6_medium_rec",
            pipeline=True,
            device="cpu",
            det_checkpoint="FAKE-DET",
        )
        assert engine.mode == "pipeline"

        image = tmp_path / "paragraph.png"
        assert cv2.imwrite(str(image), build_crop(seed=3))
        text = engine.transcribe(image)

        assert " ".join(text.split()) == "primeira linha segunda linha terceira linha", (
            "the paragraph text must follow the reading order of rec_polys "
            "(top to bottom, left to right within a band), not the order of rec_texts"
        )
        kwargs = calls["pipeline_kwargs"]
        assert kwargs.get("text_recognition_model_name") == "PP-OCRv6_medium_rec"
        assert kwargs.get("text_detection_model_name") == "FAKE-DET"
        assert "cpu" in str(kwargs.get("device", "")).lower()

    def test_paragraph_run_manifest_records_pipeline_mode_and_level(self, tmp_path: Path) -> None:
        from htrbench.paddle import run_benchmark

        index, root, _ = build_index(tmp_path, n=3, level="paragraphs")
        cost_path = write_cost_config(tmp_path / "custo.yaml")

        result = run_benchmark(
            index,
            root,
            tmp_path / "out",
            level="paragraphs",
            pipeline=True,
            det_checkpoint="FAKE-DET",
            samples=3,
            seed=42,
            device="cpu",
            cost_config=cost_path,
            transcriber=FakeTranscriber(),
        )

        assert result.ok == 3
        assert result.errors == 0
        manifest = read_manifest(tmp_path / "out")
        assert manifest["mode"] == "pipeline"
        assert manifest["level"] == "paragraphs"
        assert manifest["pipeline"]["detector"] is True
        assert manifest["pipeline"]["recognizer"] is True
        assert manifest["pipeline"]["detector_checkpoint"] == "FAKE-DET"
        assert manifest["counts"] == {"total": 3, "ok": 3, "errors": 0}

    def test_paragraph_run_without_pipeline_is_rejected(self, tmp_path: Path) -> None:
        from htrbench.paddle import BenchmarkError, run_benchmark

        index, root, _ = build_index(tmp_path, n=3, level="paragraphs")
        cost_path = write_cost_config(tmp_path / "custo.yaml")
        output = tmp_path / "out"

        with pytest.raises(BenchmarkError) as excinfo:
            run_benchmark(
                index,
                root,
                output,
                level="paragraphs",
                pipeline=False,
                samples=3,
                seed=42,
                device="cpu",
                cost_config=cost_path,
                transcriber=FakeTranscriber(),
            )

        assert "paragraph" in str(excinfo.value).lower()
        assert not (output / "manifest.json").exists()
        assert not (output / "predictions.parquet").exists()

    @pytest.mark.parametrize("level", ["words", "lines"])
    def test_pipeline_stays_rejected_for_word_and_line_levels(
        self, tmp_path: Path, level: str
    ) -> None:
        from htrbench.paddle import BenchmarkError, run_benchmark

        index, root, _ = build_index(tmp_path, n=3, level=level)
        cost_path = write_cost_config(tmp_path / "custo.yaml")
        output = tmp_path / "out"

        with pytest.raises(BenchmarkError) as excinfo:
            run_benchmark(
                index,
                root,
                output,
                level=level,
                pipeline=True,
                samples=3,
                seed=42,
                device="cpu",
                cost_config=cost_path,
                transcriber=FakeTranscriber(),
            )

        assert "pipeline" in str(excinfo.value).lower()
        assert not (output / "manifest.json").exists()

    def test_paragraph_run_per_1000_pages_is_na_without_paragraphs_per_page(
        self, tmp_path: Path
    ) -> None:
        from htrbench.paddle import run_benchmark

        index, root, _ = build_index(tmp_path, n=3, level="paragraphs")
        # The cost config still carries the line-level crops_per_page fallback;
        # a paragraph run must NOT reuse it.
        cost_path = write_cost_config(tmp_path / "custo.yaml", crops_per_page=3.0)

        run_benchmark(
            index,
            root,
            tmp_path / "out",
            level="paragraphs",
            pipeline=True,
            samples=3,
            seed=42,
            device="cpu",
            cost_config=cost_path,
            transcriber=FakeTranscriber(),
        )

        per_1000 = read_manifest(tmp_path / "out")["per_1000_pages"]
        assert per_1000["seconds"] == "N/A", (
            f"a paragraph run must not reuse crops_per_page; got {per_1000['seconds']!r}"
        )
        assert per_1000["usd"] == "N/A"

    def test_paragraph_run_uses_explicit_paragraphs_per_page(self, tmp_path: Path) -> None:
        from htrbench.paddle import run_benchmark

        index, root, _ = build_index(tmp_path, n=3, level="paragraphs")
        cost_path = write_cost_config(tmp_path / "custo.yaml", crops_per_page=3.0)

        run_benchmark(
            index,
            root,
            tmp_path / "out",
            level="paragraphs",
            pipeline=True,
            samples=3,
            seed=42,
            device="cpu",
            cost_config=cost_path,
            transcriber=FakeTranscriber(),
            paragraphs_per_page=4.0,
        )

        manifest = read_manifest(tmp_path / "out")
        per_1000 = manifest["per_1000_pages"]
        assert is_number(per_1000["seconds"]) and per_1000["seconds"] > 0
        assert per_1000["seconds"] == pytest.approx(
            manifest["latency"]["p50_seconds"] * 4.0 * 1000.0, rel=1e-9
        ), "per_1000_pages.seconds must use the explicit paragraphs_per_page"
        recorded = json.dumps(manifest)
        assert "4.0" in recorded, (
            "the manifest must record the paragraphs_per_page value explicitly"
        )


# ---------------------------------------------------------------------------
# 6. Invalid level/pipeline combinations (criteria 3 and 6)
# ---------------------------------------------------------------------------


class TestInvalidCombos:
    @pytest.mark.parametrize(
        ("level", "pipeline"),
        [("lines", True), ("words", True), ("paragraphs", False)],
    )
    def test_invalid_combos_raise_before_writing_any_artifact(
        self, tmp_path: Path, level: str, pipeline: bool
    ) -> None:
        from htrbench.paddle import BenchmarkError, run_benchmark

        index, root, _ = build_index(tmp_path, n=3)
        cost_path = write_cost_config(tmp_path / "custo.yaml")
        output = tmp_path / "out"

        with pytest.raises(BenchmarkError):
            run_benchmark(
                index,
                root,
                output,
                level=level,
                pipeline=pipeline,
                samples=3,
                seed=42,
                device="cpu",
                cost_config=cost_path,
                transcriber=FakeTranscriber(),
            )

        assert not (output / "manifest.json").exists()
        assert not (output / "predictions.parquet").exists()


# ---------------------------------------------------------------------------
# 7. Missing paddleocr package surfaces a clear BenchmarkError
# ---------------------------------------------------------------------------


class TestMissingPaddleocr:
    def test_build_engine_surfaces_benchmark_error_naming_the_install(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        import htrbench.paddle as paddle_module

        def broken_import():
            raise ImportError("No module named 'paddleocr'")

        monkeypatch.setattr(paddle_module, "_import_paddleocr", broken_import)

        with pytest.raises(paddle_module.BenchmarkError) as excinfo:
            paddle_module.build_engine(
                "lines",
                checkpoint="PP-OCRv6_medium_rec",
                pipeline=False,
                device="cpu",
            )

        message = str(excinfo.value)
        assert "paddleocr" in message.lower()
        assert "install" in message.lower(), "the error must tell the user how to install it"

    def test_run_benchmark_without_transcriber_surfaces_benchmark_error(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        import htrbench.paddle as paddle_module

        def broken_import():
            raise ImportError("No module named 'paddleocr'")

        monkeypatch.setattr(paddle_module, "_import_paddleocr", broken_import)
        index, root, _ = build_index(tmp_path, n=3)
        cost_path = write_cost_config(tmp_path / "custo.yaml")

        with pytest.raises(paddle_module.BenchmarkError):
            paddle_module.run_benchmark(
                index,
                root,
                tmp_path / "out",
                level="lines",
                samples=3,
                seed=42,
                device="cpu",
                cost_config=cost_path,
                transcriber=None,
            )


# ---------------------------------------------------------------------------
# 8. Seed determinism and split/level selection
# ---------------------------------------------------------------------------


class TestSeedDeterminism:
    def test_same_seed_selects_the_same_rows_in_the_same_order(self, tmp_path: Path) -> None:
        from htrbench.paddle import run_benchmark

        index, root, _ = build_index(tmp_path, n=30)
        cost_path = write_cost_config(tmp_path / "custo.yaml")

        for directory in ("first", "second"):
            run_benchmark(
                index,
                root,
                tmp_path / directory,
                level="lines",
                samples=20,
                seed=42,
                device="cpu",
                cost_config=cost_path,
                transcriber=FakeTranscriber(),
            )

        first_ids = (
            pq.read_table(tmp_path / "first" / "predictions.parquet")
            .column("sample_id")
            .to_pylist()
        )
        second_ids = (
            pq.read_table(tmp_path / "second" / "predictions.parquet")
            .column("sample_id")
            .to_pylist()
        )
        assert first_ids == second_ids, "same seed must select the same samples"

    def test_selection_matches_the_repo_seed_convention(self, tmp_path: Path) -> None:
        from htrbench.paddle import run_benchmark

        index, root, entries = build_index(tmp_path, n=30)
        cost_path = write_cost_config(tmp_path / "custo.yaml")

        run_benchmark(
            index,
            root,
            tmp_path / "out",
            level="lines",
            samples=20,
            seed=42,
            device="cpu",
            cost_config=cost_path,
            transcriber=FakeTranscriber(),
        )

        matching = [
            entry for entry in entries if entry["level"] == "lines" and entry["split"] == "test"
        ]
        expected = [entry["sample_id"] for entry in random.Random(42).sample(matching, 20)]
        ids = (
            pq.read_table(tmp_path / "out" / "predictions.parquet").column("sample_id").to_pylist()
        )
        assert ids == expected

    def test_different_seed_can_change_the_selection(self, tmp_path: Path) -> None:
        from htrbench.paddle import run_benchmark

        index, root, _ = build_index(tmp_path, n=30)
        cost_path = write_cost_config(tmp_path / "custo.yaml")

        for seed, directory in ((42, "seed-42"), (43, "seed-43")):
            run_benchmark(
                index,
                root,
                tmp_path / directory,
                level="lines",
                samples=20,
                seed=seed,
                device="cpu",
                cost_config=cost_path,
                transcriber=FakeTranscriber(),
            )

        ids_42 = set(
            pq.read_table(tmp_path / "seed-42" / "predictions.parquet")
            .column("sample_id")
            .to_pylist()
        )
        ids_43 = set(
            pq.read_table(tmp_path / "seed-43" / "predictions.parquet")
            .column("sample_id")
            .to_pylist()
        )
        assert ids_42 != ids_43, "different seeds must be able to select different samples"

    def test_selection_respects_split_and_level_filters(self, tmp_path: Path) -> None:
        from htrbench.paddle import run_benchmark

        index, root, entries = build_index(tmp_path, n=6, extras=True)
        cost_path = write_cost_config(tmp_path / "custo.yaml")

        run_benchmark(
            index,
            root,
            tmp_path / "out",
            level="lines",
            samples=6,
            seed=42,
            device="cpu",
            cost_config=cost_path,
            transcriber=FakeTranscriber(),
        )

        ids = set(
            pq.read_table(tmp_path / "out" / "predictions.parquet").column("sample_id").to_pylist()
        )
        expected = {
            entry["sample_id"]
            for entry in entries
            if entry["level"] == "lines" and entry["split"] == "test"
        }
        assert ids == expected
        assert "9000-W01" not in ids, "words-level entry must be excluded"
        assert "9001-L01" not in ids, "training-split entry must be excluded"

    def test_samples_larger_than_the_pool_selects_everything(self, tmp_path: Path) -> None:
        from htrbench.paddle import run_benchmark

        index, root, _ = build_index(tmp_path, n=6)
        cost_path = write_cost_config(tmp_path / "custo.yaml")

        result = run_benchmark(
            index,
            root,
            tmp_path / "out",
            level="lines",
            samples=50,
            seed=42,
            device="cpu",
            cost_config=cost_path,
            transcriber=FakeTranscriber(),
        )

        assert result.images == 6
        table = pq.read_table(tmp_path / "out" / "predictions.parquet")
        assert table.num_rows == 6
        assert read_manifest(tmp_path / "out")["counts"] == {"total": 6, "ok": 6, "errors": 0}


# ---------------------------------------------------------------------------
# 9. Latency, energy, and cost per 1,000 pages (criterion 5)
# ---------------------------------------------------------------------------


class TestLatencyEnergyCost:
    def test_manifest_has_latency_energy_and_cost_sections(self, tmp_path: Path) -> None:
        _, output, _, _ = run_smoke(tmp_path)

        manifest = read_manifest(output)

        latency = manifest["latency"]
        for key in ("p50_seconds", "p95_seconds", "total_seconds", "throughput_images_per_second"):
            assert is_number(latency[key]) and latency[key] > 0, (
                f"latency.{key} must be a positive finite number, got {latency[key]!r}"
            )
        assert latency["samples"] == 20
        assert latency["p50_seconds"] <= latency["total_seconds"]
        assert latency["p95_seconds"] <= latency["total_seconds"]
        assert latency["throughput_images_per_second"] == pytest.approx(
            20 / latency["total_seconds"], rel=1e-6
        )

        energy = manifest["energy"]
        assert energy["j_per_image"] == "N/A"
        assert energy["total_joules"] == "N/A"
        assert energy["average_power_watts"] == "N/A"
        assert energy["samples"] == 0

        per_1000 = manifest["per_1000_pages"]
        assert is_number(per_1000["seconds"]) and per_1000["seconds"] > 0
        assert is_number(per_1000["usd"]) and per_1000["usd"] > 0
        assert per_1000["energy_joules"] == "N/A" or (
            is_number(per_1000["energy_joules"]) and per_1000["energy_joules"] >= 0
        )

        hardware = manifest["hardware"]
        assert hardware["kind"] == "cpu"
        assert isinstance(hardware["name"], str) and hardware["name"]
        assert hardware["cpu_count"] >= 1

    def test_per_1000_pages_tracks_crops_per_page_and_pricing_echoes_config(
        self, tmp_path: Path
    ) -> None:
        from htrbench.paddle import run_benchmark

        index, root, _ = build_index(tmp_path, n=5)

        def run(crops: float | None, name: str) -> dict:
            cost_path = write_cost_config(tmp_path / f"custo-{name}.yaml", crops_per_page=3.0)
            output = tmp_path / f"out-{name}"
            kwargs = {"crops_per_page": crops} if crops is not None else {}
            run_benchmark(
                index,
                root,
                output,
                level="lines",
                samples=5,
                seed=42,
                device="cpu",
                cost_config=cost_path,
                transcriber=FakeTranscriber(),
                **kwargs,
            )
            return read_manifest(output)

        low = run(2.0, "low")
        high = run(8.0, "high")
        fallback = run(None, "fallback")

        for manifest, crops in ((low, 2.0), (high, 8.0), (fallback, 3.0)):
            per_1000 = manifest["per_1000_pages"]
            assert per_1000["seconds"] == pytest.approx(
                manifest["latency"]["p50_seconds"] * crops * 1000.0, rel=1e-9
            ), f"per_1000_pages.seconds must be p50 x crops_per_page({crops}) x 1000"
            assert per_1000["usd"] == pytest.approx(
                per_1000["seconds"] * 2.19 / 3600.0, rel=1e-9
            ), "usd must be seconds priced at the configured GPU-hour rate"

        pricing = low["pricing"]
        assert pricing["price_per_gpu_hour"] == 2.19
        assert pricing["currency"] == "USD"
        assert pricing["source"] == "test market price"
        assert pricing["consulted"] == "2026-12-06"


# ---------------------------------------------------------------------------
# 9b. GPU branch: energy integrated from injected power readings
# ---------------------------------------------------------------------------


class TestGpuEnergy:
    def test_gpu_run_measures_energy_from_injected_readings(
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

        index, root, _ = build_index(tmp_path, n=3)
        cost_path = write_cost_config(tmp_path / "custo.yaml")

        result = paddle_module.run_benchmark(
            index,
            root,
            tmp_path / "out",
            level="lines",
            samples=3,
            seed=42,
            device="gpu",
            cost_config=cost_path,
            transcriber=FakeTranscriber(),
        )

        assert result.ok == 3
        assert result.errors == 0

        manifest = read_manifest(tmp_path / "out")

        hardware = manifest["hardware"]
        assert hardware["kind"] == "gpu"
        assert hardware["name"] == "Fake GPU"
        assert hardware["cpu_count"] == 8
        assert hardware["ram_peak_bytes"] == 1234
        assert memory_readings, "gpu memory must be sampled during the run"
        assert hardware["vram_peak_bytes"] == max(memory_readings)

        energy = manifest["energy"]
        assert is_number(energy["j_per_image"]) and energy["j_per_image"] > 0
        assert is_number(energy["total_joules"]) and energy["total_joules"] > 0
        assert is_number(energy["average_power_watts"]) and energy["average_power_watts"] > 0
        assert energy["samples"] >= 2

        power_samples_watts = energy["power_samples_watts"]
        assert isinstance(power_samples_watts, list)
        assert len(power_samples_watts) == energy["samples"]
        injected = {100.0, 120.0, 110.0}
        assert set(power_samples_watts) <= injected, (
            f"power_samples_watts must reflect the injected readings, got {power_samples_watts}"
        )

        per_1000 = manifest["per_1000_pages"]
        assert is_number(per_1000["energy_joules"]) and per_1000["energy_joules"] > 0


# ---------------------------------------------------------------------------
# 10. CLI: python -m htrbench benchmark (criterion 1 plus detector markers)
# ---------------------------------------------------------------------------


class TestBenchmarkCli:
    def _fake_module_dir(self, tmp_path: Path) -> Path:
        fake_dir = tmp_path / "fake-site"
        fake_dir.mkdir()
        (fake_dir / "paddleocr.py").write_text(FAKE_PADDLEOCR_SOURCE, encoding="utf-8")
        return fake_dir

    def test_lines_smoke_exits_zero_prints_summary_and_never_builds_detector(
        self, tmp_path: Path
    ) -> None:
        index, root, _ = build_index(tmp_path, n=20)
        cost_path = write_cost_config(tmp_path / "custo.yaml")
        output = tmp_path / "out"
        marker = tmp_path / "detector-marker.jsonl"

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
            pythonpath=self._fake_module_dir(tmp_path),
            marker=marker,
        )

        assert result.returncode == 0, result.stderr
        combined = result.stdout + result.stderr
        assert "Traceback" not in combined
        assert re.search(r"\b20\b", result.stdout), "summary must print the image counts"
        assert "predictions.parquet" in combined
        assert "manifest.json" in combined

        manifest = read_manifest(output)
        assert manifest["counts"] == {"total": 20, "ok": 20, "errors": 0}
        assert manifest["mode"] == "rec"

        table = pq.read_table(output / "predictions.parquet")
        assert table.num_rows == 20
        assert set(table.column("status").to_pylist()) == {"ok"}

        assert marker.exists(), "the fake paddleocr recognizer was never constructed"
        recorded = read_marker_classes(marker)
        assert recorded == {"TextRecognition"}, (
            f"the detector must never be constructed in rec-only mode; "
            f"recorded constructor calls: {sorted(recorded)}"
        )

    def test_pages_pipeline_constructs_detector_and_records_it(self, tmp_path: Path) -> None:
        index, root, _ = build_index(tmp_path, n=0, pages=3)
        cost_path = write_cost_config(tmp_path / "custo.yaml")
        output = tmp_path / "out"
        marker = tmp_path / "detector-marker.jsonl"

        result = run_benchmark_cli(
            "benchmark",
            "--index",
            str(index),
            "--root",
            str(root),
            "--output",
            str(output),
            "--level",
            "pages",
            "--pipeline",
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

        assert marker.exists(), "page-level --pipeline must construct the detector"
        marker_text = marker.read_text(encoding="utf-8")
        assert "PaddleOCR" in marker_text

        manifest = read_manifest(output)
        assert manifest["mode"] == "pipeline"
        assert manifest["pipeline"]["detector"] is True
        assert manifest["counts"] == {"total": 3, "ok": 3, "errors": 0}

    def test_paragraphs_pipeline_exits_zero_and_records_mode_and_paragraphs_per_page(
        self, tmp_path: Path
    ) -> None:
        index, root, _ = build_index(tmp_path, n=3, level="paragraphs")
        cost_path = write_cost_config(tmp_path / "custo.yaml")
        output = tmp_path / "out"
        marker = tmp_path / "detector-marker.jsonl"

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
            "--samples",
            "3",
            "--seed",
            "42",
            "--device",
            "cpu",
            "--cost-config",
            str(cost_path),
            "--paragraphs-per-page",
            "4.5",
            pythonpath=self._fake_module_dir(tmp_path),
            marker=marker,
        )

        assert result.returncode == 0, result.stderr
        combined = result.stdout + result.stderr
        assert "Traceback" not in combined

        manifest = read_manifest(output)
        assert manifest["mode"] == "pipeline"
        assert manifest["level"] == "paragraphs"
        assert manifest["pipeline"]["detector"] is True
        assert manifest["counts"] == {"total": 3, "ok": 3, "errors": 0}
        assert manifest["per_1000_pages"]["seconds"] == pytest.approx(
            manifest["latency"]["p50_seconds"] * 4.5 * 1000.0, rel=1e-9
        ), "--paragraphs-per-page must drive the paragraph cost model"

        table = pq.read_table(output / "predictions.parquet")
        assert table.num_rows == 3

    def test_paragraphs_without_pipeline_exits_non_zero_without_artifacts(
        self, tmp_path: Path
    ) -> None:
        index, root, _ = build_index(tmp_path, n=3, level="paragraphs")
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
            "paragraphs",
            "--samples",
            "3",
            "--seed",
            "42",
        )

        assert result.returncode != 0
        combined = result.stdout + result.stderr
        assert "Traceback" not in combined
        assert "unrecognized arguments" not in combined, (
            "the benchmark command must accept these arguments and fail on validation"
        )
        assert "not implemented" not in combined.lower()
        assert "paragraph" in combined.lower(), "the error must name the invalid combination"
        assert not (output / "manifest.json").exists()
        assert not (output / "predictions.parquet").exists()

    def test_pipeline_with_lines_exits_non_zero_without_traceback_or_artifacts(
        self, tmp_path: Path
    ) -> None:
        index, root, _ = build_index(tmp_path, n=3)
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
            "--pipeline",
            "--samples",
            "3",
            "--seed",
            "42",
        )

        assert result.returncode != 0
        combined = result.stdout + result.stderr
        assert "Traceback" not in combined
        assert "unrecognized arguments" not in combined, (
            "the benchmark command must accept these arguments and fail on validation"
        )
        assert "not implemented" not in combined.lower()
        assert "pipeline" in combined.lower(), "the error must name the invalid combination"
        assert not (output / "manifest.json").exists()
        assert not (output / "predictions.parquet").exists()


class TestAdaptedRunContract:
    def test_model_dir_benchmark_records_the_adapted_contract(self, tmp_path: Path) -> None:
        import hashlib

        from htrbench.paddle import run_benchmark

        index, root, entries = build_index(tmp_path, n=2)
        output = tmp_path / "eval"
        export = tmp_path / "ft-run" / "export"
        export.mkdir(parents=True)
        (export / "inference.json").write_text("{}", encoding="utf-8")
        (tmp_path / "ft-run" / "manifest.json").write_text(
            json.dumps(
                {
                    "command": "train",
                    "adaptation": {
                        "method": "full",
                        "base_checkpoint": "PP-OCRv6_medium_rec",
                        "seed": 42,
                        "run_id": "ft-run",
                        "config_sha256": "c" * 64,
                        "data_manifest_sha256": "d" * 64,
                    },
                }
            ),
            encoding="utf-8",
        )
        transcriber = FakeTranscriber({entry["sample_id"]: entry["text"] for entry in entries})

        run_benchmark(
            index,
            root,
            output,
            level="lines",
            samples=2,
            seed=42,
            device="cpu",
            cost_config=write_cost_config(tmp_path / "custo.yaml"),
            transcriber=transcriber,
            model_dir=export,
        )

        manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["experiment"] == "adapted"
        assert manifest["weights"]["path"] == str(export.resolve())
        assert manifest["weights"]["base_checkpoint"] == "PP-OCRv6_medium_rec"
        assert manifest["weights"]["sha256"] == hashlib.sha256(b"inference.json\0{}\0").hexdigest()
        assert manifest["adaptation"]["run_id"] == "ft-run"
        assert manifest["adaptation"]["config_sha256"] == "c" * 64
