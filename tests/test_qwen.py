"""Black-box tests for the Qwen3-VL benchmark slice (issue #11).

Same two layers as ``tests/test_paddle.py`` and ``tests/test_trocr.py``:

- Unit tests against the ``htrbench.qwen`` public seam (``QWEN_CHECKPOINT``,
  ``SUPPORTED_LEVELS``, ``PROMPTS``, ``RESOLUTION_SCALES``, ``DEFAULT_MAX_PIXELS``,
  ``MIN_PIXELS``, ``MAX_NEW_TOKENS``, ``PREDICTION_COLUMNS``, ``BenchmarkError``,
  ``BenchmarkResult``, ``build_engine``, ``run_benchmark``). These fail with
  ``ModuleNotFoundError`` while the module does not exist — the expected failure
  for this phase.
- CLI tests running ``python -m htrbench benchmark --model qwen`` as a subprocess
  (same harness as ``test_cli.py``) against a synthetic JSONL index built at
  runtime in ``tmp_path``.

``transformers``, ``torch`` and ``Pillow`` are NOT installed and no test may
require them, download a model, or touch the network: every engine path goes
either through an injected ``transcriber`` or through fake ``transformers``/
``torch`` modules returned by monkeypatched ``_import_transformers``/
``_import_torch`` (in-process) or placed on ``PYTHONPATH`` (subprocess). The
fake ``transformers`` module records ``from_pretrained`` kwargs (especially
``max_pixels``/``min_pixels``), records the prompt text in
``apply_chat_template`` and the ``generate`` kwargs, returns fixed padded text
(so stripping is observable), and can sleep proportionally to ``max_pixels`` so
the cost-per-resolution direction is measurable offline.
"""

import dataclasses
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import cv2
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
from test_trocr import _load_fake, read_events

REPO_ROOT = Path(__file__).resolve().parent.parent

QWEN_CHECKPOINT = "Qwen/Qwen3-VL-8B-Instruct"

QWEN_PROMPTS = {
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

DEFAULT_MAX_PIXELS = 16_777_216
MIN_PIXELS = 65_536
MAX_NEW_TOKENS = 256
EXPECTED_MAX_PIXELS = {"low": 4_194_304, "default": 16_777_216, "high": 67_108_864}

QWEN_REQUIRED_MANIFEST_KEYS = (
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
    "prompt",
    "resolution",
    "generation",
)


def expected_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Fake transformers/torch modules (offline, no model download)
# ---------------------------------------------------------------------------

FAKE_TRANSFORMERS_SOURCE = '''\
"""Fake transformers package: offline Qwen3-VL processor/model for tests."""
import json
import os
import time


def _default(obj):
    item = getattr(obj, "item", None)
    if callable(item):
        try:
            return item()
        except Exception:
            pass
    return str(obj)


def _record(payload):
    marker = os.environ.get("QWENFAKE_MARKER")
    if not marker:
        return
    with open(marker, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, default=_default, ensure_ascii=False) + "\\n")


def _serialize_kwargs(kwargs):
    out = {}
    for key, value in kwargs.items():
        item = getattr(value, "item", None)
        if callable(item):
            try:
                out[key] = item()
                continue
            except Exception:
                pass
        if value is None or isinstance(value, (int, float, str, bool, list, dict)):
            out[key] = value
        else:
            out[key] = str(value)
    return out


class _Dummy:
    def __init__(self, *args, **kwargs):
        pass

    def __call__(self, *args, **kwargs):
        return _Dummy()

    def __getattr__(self, name):
        return _Dummy()


class FakeIds:
    def __init__(self):
        self.payload = [[0, 1, 2, 3]]


class _Inputs(dict):
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


class _Processor:
    def __init__(self, **kwargs):
        self.kwargs = dict(kwargs)

    def apply_chat_template(self, conversation, **kwargs):
        _record(
            {
                "event": "chat_template",
                "conversation": conversation,
                "kwargs": _serialize_kwargs(kwargs),
            }
        )
        return "CHAT-TEMPLATE-TEXT"

    def __call__(self, *args, **kwargs):
        max_pixels = self.kwargs.get("max_pixels")
        factor = float(os.environ.get("QWENFAKE_SLEEP_MS_AT_DEFAULT", "0") or 0)
        if (
            factor > 0
            and isinstance(max_pixels, (int, float))
            and not isinstance(max_pixels, bool)
        ):
            time.sleep(max_pixels / 16777216.0 * factor / 1000.0)
        _record({"event": "process", "kwargs": _serialize_kwargs(kwargs)})
        return _Inputs({"input_ids": FakeIds(), "pixel_values": _Dummy()})

    def batch_decode(self, sequences=None, skip_special_tokens=True, **kwargs):
        _record({"event": "batch_decode"})
        return [os.environ.get("QWENFAKE_TEXT", "  FACSIMILE  ")]


class AutoProcessor:
    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *args, **kwargs):
        _record(
            {
                "event": "processor_from_pretrained",
                "checkpoint": str(pretrained_model_name_or_path),
                "kwargs": kwargs,
            }
        )
        return _Processor(**kwargs)


class Qwen3VLForConditionalGeneration:
    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *args, **kwargs):
        _record(
            {
                "event": "model_from_pretrained",
                "checkpoint": str(pretrained_model_name_or_path),
            }
        )
        return cls()

    def to(self, device):
        _record({"event": "to", "device": device})
        return self

    def eval(self):
        return self

    def generate(self, *args, **kwargs):
        _record({"event": "generate", "kwargs": _serialize_kwargs(kwargs)})
        return FakeIds()


def __getattr__(name):
    return _Dummy
'''

FAKE_TORCH_SOURCE = '''\
"""Fake torch package: minimal offline surface for Qwen tests."""
import os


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
        return os.environ.get("QWENFAKE_CUDA") == "1"


cuda = _Cuda()


class no_grad:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class inference_mode:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


float32 = "float32"
bfloat16 = "bfloat16"


def __getattr__(name):
    return _Dummy
'''


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _install_fakes(monkeypatch, tmp_path) -> Path:
    """Monkeypatch ``_import_transformers``/``_import_torch`` to return the
    fakes and point their marker file at ``tmp_path``; return the marker."""
    import htrbench.qwen as qwen

    marker = tmp_path / "qwen-fake-marker.jsonl"
    monkeypatch.setenv("QWENFAKE_MARKER", str(marker))
    transformers_fake = _load_fake(FAKE_TRANSFORMERS_SOURCE, tmp_path)
    torch_fake = _load_fake(FAKE_TORCH_SOURCE, tmp_path)
    monkeypatch.setattr(qwen, "_import_transformers", lambda: transformers_fake)
    monkeypatch.setattr(qwen, "_import_torch", lambda: torch_fake)
    return marker


def run_smoke(
    tmp_path: Path,
    *,
    n: int = 20,
    level: str = "lines",
    prompt: str = "faithful",
    resolution: str = "default",
    max_pixels: int | None = None,
    allow_cpu: bool = True,
    device: str = "cpu",
    output_name: str = "out",
):
    """Run the benchmark with an injected transcriber; return
    (result, output dir, index entries, transcriber)."""
    from htrbench.qwen import run_benchmark

    index, root, entries = build_index(tmp_path, n=n, level=level)
    cost_path = write_cost_config(tmp_path / "custo.yaml")
    output = tmp_path / output_name
    responses = {entry["sample_id"]: entry["text"] for entry in entries}
    transcriber = FakeTranscriber(responses)
    result = run_benchmark(
        index,
        root,
        output,
        level=level,
        samples=n,
        seed=42,
        device=device,
        cost_config=cost_path,
        prompt=prompt,
        resolution=resolution,
        max_pixels=max_pixels,
        allow_cpu=allow_cpu,
        transcriber=transcriber,
    )
    return result, output, entries, transcriber


def _fake_module_dir(tmp_path: Path) -> Path:
    fake_dir = tmp_path / "fake-site"
    fake_dir.mkdir(exist_ok=True)
    (fake_dir / "transformers.py").write_text(FAKE_TRANSFORMERS_SOURCE, encoding="utf-8")
    (fake_dir / "torch.py").write_text(FAKE_TORCH_SOURCE, encoding="utf-8")
    return fake_dir


def run_benchmark_cli(
    *args: str,
    pythonpath: Path | None = None,
    marker: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    """Same subprocess harness as ``test_cli.run_module``, with an optional
    fake-module directory prepended to ``PYTHONPATH`` and the fake Qwen marker
    file path exported."""
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    if pythonpath is not None:
        existing = env.get("PYTHONPATH")
        env["PYTHONPATH"] = f"{pythonpath}{os.pathsep}{existing}" if existing else str(pythonpath)
    if marker is not None:
        env["QWENFAKE_MARKER"] = str(marker)
    return subprocess.run(
        [sys.executable, "-m", "htrbench", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        cwd=REPO_ROOT,
    )


def assert_prompt_block_matches(manifest: dict, prompt_id: str) -> None:
    """The manifest prompt block must record exactly the selected prompt:
    its id, its full text, and the sha256 of the utf-8 text (criterion 6)."""
    prompt = manifest["prompt"]
    text = QWEN_PROMPTS[prompt_id]
    assert prompt["id"] == prompt_id, (
        f"manifest must record the selected prompt id {prompt_id!r}, got {prompt['id']!r}"
    )
    assert prompt["text"] == text, "manifest must record the full selected prompt text"
    assert prompt["sha256"] == expected_sha256(text), (
        "manifest must record the sha256 of the selected prompt text"
    )


# ---------------------------------------------------------------------------
# 1. Public surface constants
# ---------------------------------------------------------------------------


class TestPublicSurface:
    def test_checkpoint_and_numeric_constants(self) -> None:
        import htrbench.qwen as qwen

        assert qwen.QWEN_CHECKPOINT == QWEN_CHECKPOINT
        assert qwen.DEFAULT_MAX_PIXELS == DEFAULT_MAX_PIXELS
        assert qwen.MIN_PIXELS == MIN_PIXELS
        assert qwen.MAX_NEW_TOKENS == MAX_NEW_TOKENS

    def test_supported_levels(self) -> None:
        import htrbench.qwen as qwen

        assert qwen.SUPPORTED_LEVELS == ("words", "lines", "paragraphs")

    def test_three_prompts_with_the_exact_agreed_texts(self) -> None:
        import htrbench.qwen as qwen

        assert set(qwen.PROMPTS) == {"simple", "faithful", "strict"}
        for prompt_id, text in QWEN_PROMPTS.items():
            assert qwen.PROMPTS[prompt_id] == text, (
                f"PROMPTS[{prompt_id!r}] must be the exact agreed text"
            )

    def test_resolution_scales(self) -> None:
        import htrbench.qwen as qwen

        assert qwen.RESOLUTION_SCALES == {"low": 0.25, "default": 1.0, "high": 4.0}

    def test_prediction_columns_match_paddle_exactly(self) -> None:
        import htrbench.qwen as qwen

        import htrbench.paddle

        assert qwen.PREDICTION_COLUMNS == htrbench.paddle.PREDICTION_COLUMNS

    def test_benchmark_error_and_frozen_result_without_not_applicable(self) -> None:
        import htrbench.qwen as qwen

        assert issubclass(qwen.BenchmarkError, Exception)
        field_names = {field.name for field in dataclasses.fields(qwen.BenchmarkResult)}
        assert field_names == {"images", "ok", "errors", "output", "parquet"}, (
            "BenchmarkResult must expose exactly images/ok/errors/output/parquet"
        )
        result = qwen.BenchmarkResult(
            images=1,
            ok=1,
            errors=0,
            output=Path("out"),
            parquet=Path("out/predictions.parquet"),
        )
        assert (result.images, result.ok, result.errors) == (1, 1, 0)
        with pytest.raises(dataclasses.FrozenInstanceError):
            result.ok = 2
        with pytest.raises(TypeError):
            qwen.BenchmarkResult(
                images=1,
                ok=1,
                errors=0,
                output=Path("out"),
                parquet=Path("p"),
                not_applicable=1,
            )


# ---------------------------------------------------------------------------
# 2. build_engine: config, resolution -> exact max_pixels, invalid inputs,
#    missing dependencies
# ---------------------------------------------------------------------------


class TestBuildEngineConfig:
    def test_default_engine_mode_and_config(self, tmp_path: Path, monkeypatch) -> None:
        import htrbench.qwen as qwen

        _install_fakes(monkeypatch, tmp_path)

        engine = qwen.build_engine(device="cpu")

        assert engine.mode == "vlm"
        config = engine.config
        assert config["checkpoint"] == QWEN_CHECKPOINT
        assert config["prompt_id"] == "faithful"
        assert config["prompt_text"] == QWEN_PROMPTS["faithful"]
        assert config["prompt_sha256"] == expected_sha256(QWEN_PROMPTS["faithful"])
        assert config["resolution"] == "default"
        assert config["max_pixels"] == DEFAULT_MAX_PIXELS
        assert config["min_pixels"] == MIN_PIXELS
        assert config["max_new_tokens"] == MAX_NEW_TOKENS

    @pytest.mark.parametrize(
        ("resolution", "max_pixels"),
        [("low", 4_194_304), ("default", 16_777_216), ("high", 67_108_864)],
    )
    def test_resolution_levels_map_to_the_exact_effective_max_pixels(
        self, tmp_path: Path, monkeypatch, resolution: str, max_pixels: int
    ) -> None:
        import htrbench.qwen as qwen

        _install_fakes(monkeypatch, tmp_path)

        engine = qwen.build_engine(device="cpu", resolution=resolution)

        assert engine.config["resolution"] == resolution
        assert engine.config["max_pixels"] == max_pixels, (
            f"resolution {resolution!r} must yield exactly {max_pixels} max pixels"
        )
        assert engine.config["min_pixels"] == MIN_PIXELS

    def test_explicit_max_pixels_wins_and_records_custom_resolution(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        import htrbench.qwen as qwen

        _install_fakes(monkeypatch, tmp_path)

        engine = qwen.build_engine(device="cpu", max_pixels=8_388_608)

        assert engine.config["max_pixels"] == 8_388_608
        assert engine.config["resolution"] == "custom"
        assert engine.config["min_pixels"] == MIN_PIXELS

    def test_unknown_prompt_id_raises_naming_the_valid_choices(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        import htrbench.qwen as qwen

        _install_fakes(monkeypatch, tmp_path)

        with pytest.raises(qwen.BenchmarkError) as excinfo:
            qwen.build_engine(device="cpu", prompt="bogus")

        message = str(excinfo.value)
        for choice in ("simple", "faithful", "strict"):
            assert choice in message, f"error must name the valid prompt {choice!r}"

    def test_unknown_resolution_raises_naming_the_valid_choices(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        import htrbench.qwen as qwen

        _install_fakes(monkeypatch, tmp_path)

        with pytest.raises(qwen.BenchmarkError) as excinfo:
            qwen.build_engine(device="cpu", resolution="bogus")

        message = str(excinfo.value)
        for choice in ("low", "default", "high"):
            assert choice in message, f"error must name the valid resolution {choice!r}"

    def test_missing_transformers_raises_naming_the_ml_install(self, monkeypatch) -> None:
        import htrbench.qwen as qwen

        def broken_import():
            raise ImportError("No module named 'transformers'")

        monkeypatch.setattr(qwen, "_import_transformers", broken_import)
        monkeypatch.setattr(qwen, "_import_torch", lambda: types_module("fake_torch"))

        with pytest.raises(qwen.BenchmarkError) as excinfo:
            qwen.build_engine(device="cpu")

        assert "uv sync --group ml" in str(excinfo.value)

    def test_missing_torch_raises_naming_the_ml_install(self, monkeypatch) -> None:
        import htrbench.qwen as qwen

        def broken_import():
            raise ImportError("No module named 'torch'")

        monkeypatch.setattr(qwen, "_import_transformers", lambda: types_module("fake_tr"))
        monkeypatch.setattr(qwen, "_import_torch", broken_import)

        with pytest.raises(qwen.BenchmarkError) as excinfo:
            qwen.build_engine(device="cpu")

        assert "uv sync --group ml" in str(excinfo.value)

    def test_transcribe_returns_the_stripped_decoded_text(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        import htrbench.qwen as qwen

        marker = _install_fakes(monkeypatch, tmp_path)
        assert os.environ.get("QWENFAKE_TEXT") is None, (
            "the fake decoder returns padded text; stripping must be observable"
        )

        engine = qwen.build_engine(device="cpu")
        image = tmp_path / "crop.png"
        assert cv2.imwrite(str(image), build_crop(seed=1))

        assert engine.transcribe(image) == "FACSIMILE"

        events = read_events(marker)
        assert any(event["event"] == "generate" for event in events), (
            "the model must generate for the crop"
        )


def types_module(name: str):
    import types

    return types.ModuleType(name)


# ---------------------------------------------------------------------------
# 3. Generation contract: prompt text, pixel limits, max_new_tokens (criterion 3)
# ---------------------------------------------------------------------------


class TestGenerationContract:
    def test_processor_receives_the_selected_prompt_and_pixel_limits(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        import htrbench.qwen as qwen

        marker = _install_fakes(monkeypatch, tmp_path)
        image = tmp_path / "crop.png"
        assert cv2.imwrite(str(image), build_crop(seed=1))

        engine = qwen.build_engine(device="cpu", prompt="strict", resolution="low")
        assert engine.transcribe(image) == "FACSIMILE"

        events = read_events(marker)
        blob = json.dumps(events, ensure_ascii=False)
        assert QWEN_PROMPTS["strict"] in blob, (
            "the fake processor must receive the exact selected prompt text"
        )
        assert QWEN_PROMPTS["simple"] not in blob, "the unselected simple prompt must not leak"
        assert QWEN_PROMPTS["faithful"] not in blob, "the unselected faithful prompt must not leak"

        from_pretrained = [
            event for event in events if event["event"] == "processor_from_pretrained"
        ]
        assert from_pretrained, "the processor must be built via from_pretrained"
        kwargs = from_pretrained[-1]["kwargs"]
        assert kwargs.get("max_pixels") == 4_194_304, (
            "the effective low-resolution max_pixels must reach the processor's "
            "from_pretrained as a keyword argument"
        )
        assert kwargs.get("min_pixels") == MIN_PIXELS, (
            "min_pixels must reach the processor's from_pretrained as a keyword argument"
        )

    def test_generate_receives_max_new_tokens_256(self, tmp_path: Path, monkeypatch) -> None:
        import htrbench.qwen as qwen

        marker = _install_fakes(monkeypatch, tmp_path)
        image = tmp_path / "crop.png"
        assert cv2.imwrite(str(image), build_crop(seed=1))

        engine = qwen.build_engine(device="cpu")
        assert engine.transcribe(image) == "FACSIMILE"

        generate = [event for event in read_events(marker) if event["event"] == "generate"]
        assert generate, "generate must be called for the crop"
        for event in generate:
            assert event["kwargs"].get("max_new_tokens") == MAX_NEW_TOKENS, (
                "generate must be capped at max_new_tokens=256"
            )


# ---------------------------------------------------------------------------
# 4. 20-image smoke with an injected transcriber (criterion 4)
# ---------------------------------------------------------------------------


class TestSmokeTwentyImages:
    def test_result_fields_and_artifacts_are_written(self, tmp_path: Path) -> None:
        from htrbench.qwen import BenchmarkResult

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

    def test_parquet_has_standard_columns_and_twenty_ok_rows(self, tmp_path: Path) -> None:
        from htrbench.qwen import PREDICTION_COLUMNS

        _, output, entries, _ = run_smoke(tmp_path)

        table = pq.read_table(output / "predictions.parquet")
        assert table.column_names == list(PREDICTION_COLUMNS), (
            "the parquet schema must be exactly the standard prediction columns"
        )
        assert table.num_rows == 20
        assert table.column("sample_id").to_pylist() == [entry["sample_id"] for entry in entries]
        assert set(table.column("status").to_pylist()) == {"ok"}
        predictions = table.column("prediction").to_pylist()
        assert predictions == [entry["text"] for entry in entries]
        assert all(prediction == prediction.strip() for prediction in predictions)

    def test_manifest_records_the_full_contract(self, tmp_path: Path) -> None:
        _, output, _, _ = run_smoke(tmp_path)

        manifest = read_manifest(output)
        for key in QWEN_REQUIRED_MANIFEST_KEYS:
            assert key in manifest, f"manifest is missing required key {key!r}"

        assert manifest["command"] == "benchmark"
        assert manifest["model"] == "qwen"
        assert manifest["checkpoint"] == QWEN_CHECKPOINT
        assert manifest["mode"] == "vlm"
        assert manifest["level"] == "lines"
        assert manifest["split"] == "test"
        assert manifest["seed"] == 42
        assert manifest["samples"] == 20
        assert manifest["counts"] == {"total": 20, "ok": 20, "errors": 0}
        assert manifest["artifacts"] == {"predictions": "predictions.parquet"}

        assert_prompt_block_matches(manifest, "faithful")

        resolution = manifest["resolution"]
        assert resolution["level"] == "default"
        assert resolution["max_pixels"] == DEFAULT_MAX_PIXELS
        assert resolution["min_pixels"] == MIN_PIXELS
        assert resolution["scale"] == pytest.approx(1.0)

        assert manifest["generation"]["max_new_tokens"] == MAX_NEW_TOKENS

        hardware = manifest["hardware"]
        assert hardware["kind"] == "cpu"
        assert isinstance(hardware["name"], str) and hardware["name"]
        assert hardware["cpu_count"] >= 1

        latency = manifest["latency"]
        for key in ("p50_seconds", "p95_seconds", "total_seconds"):
            assert is_number(latency[key]) and latency[key] > 0

        per_1000 = manifest["per_1000_pages"]
        assert is_number(per_1000["seconds"]) and per_1000["seconds"] > 0
        assert is_number(per_1000["usd"]) and per_1000["usd"] > 0

        pricing = manifest["pricing"]
        assert pricing["price_per_gpu_hour"] == 2.19
        assert pricing["currency"] == "USD"

    def test_run_with_injected_transcriber_never_imports_transformers_or_torch(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        import htrbench.qwen as qwen

        def explode():
            raise AssertionError(
                "transformers/torch must not be imported when a transcriber is injected"
            )

        monkeypatch.setattr(qwen, "_import_transformers", explode)
        monkeypatch.setattr(qwen, "_import_torch", explode)

        result, output, _, _ = run_smoke(tmp_path, n=3)

        assert result.ok == 3
        assert result.errors == 0
        assert (output / "manifest.json").exists()


# ---------------------------------------------------------------------------
# 5. The selected prompt must be registered in the manifest (criterion 6)
# ---------------------------------------------------------------------------


class TestPromptRecordedInManifest:
    @pytest.mark.parametrize("prompt_id", ["simple", "faithful", "strict"])
    def test_manifest_prompt_block_matches_the_selected_prompt_exactly(
        self, tmp_path: Path, prompt_id: str
    ) -> None:
        _, output, _, _ = run_smoke(tmp_path, n=3, prompt=prompt_id)

        manifest = read_manifest(output)
        assert_prompt_block_matches(manifest, prompt_id)

    def test_dropping_or_hardcoding_the_prompt_block_fails(self, tmp_path: Path) -> None:
        """The id, text, and sha256 must all change with the selection: a
        manifest that hardcodes one prompt or drops any field fails here."""
        manifests = {}
        for prompt_id in ("simple", "strict"):
            _, output, _, _ = run_smoke(
                tmp_path, n=3, prompt=prompt_id, output_name=f"out-{prompt_id}"
            )
            manifests[prompt_id] = read_manifest(output)

        assert manifests["simple"]["prompt"] != manifests["strict"]["prompt"], (
            "different selected prompts must produce different manifest prompt blocks"
        )
        assert manifests["simple"]["prompt"]["sha256"] != (manifests["strict"]["prompt"]["sha256"])


# ---------------------------------------------------------------------------
# 6. The selected resolution must be registered in the manifest (criterion 7)
# ---------------------------------------------------------------------------


class TestResolutionRecordedInManifest:
    @pytest.mark.parametrize(
        ("resolution", "max_pixels", "scale"),
        [("low", 4_194_304, 0.25), ("default", 16_777_216, 1.0), ("high", 67_108_864, 4.0)],
    )
    def test_manifest_resolution_block_matches_the_selected_level(
        self, tmp_path: Path, resolution: str, max_pixels: int, scale: float
    ) -> None:
        _, output, _, _ = run_smoke(tmp_path, n=3, resolution=resolution)

        manifest = read_manifest(output)
        block = manifest["resolution"]
        assert block["level"] == resolution
        assert block["max_pixels"] == max_pixels, (
            f"resolution {resolution!r} must record the effective max_pixels {max_pixels}"
        )
        assert block["min_pixels"] == MIN_PIXELS
        assert block["scale"] == pytest.approx(scale)

    def test_explicit_max_pixels_is_recorded_as_custom_resolution(self, tmp_path: Path) -> None:
        _, output, _, _ = run_smoke(tmp_path, n=3, max_pixels=8_388_608)

        block = read_manifest(output)["resolution"]
        assert block["level"] == "custom"
        assert block["max_pixels"] == 8_388_608
        assert block["scale"] == pytest.approx(8_388_608 / DEFAULT_MAX_PIXELS)


# ---------------------------------------------------------------------------
# 7. Supported levels run; pages and unknown levels are rejected
# ---------------------------------------------------------------------------


class TestLevels:
    @pytest.mark.parametrize("level", ["words", "lines", "paragraphs"])
    def test_supported_levels_run_end_to_end(self, tmp_path: Path, level: str) -> None:
        result, output, _, _ = run_smoke(tmp_path, n=3, level=level)

        assert result.ok == 3
        assert result.errors == 0
        manifest = read_manifest(output)
        assert manifest["level"] == level
        assert manifest["counts"] == {"total": 3, "ok": 3, "errors": 0}

    @pytest.mark.parametrize("level", ["pages", "sentences"])
    def test_rejected_levels_raise_and_write_nothing(self, tmp_path: Path, level: str) -> None:
        from htrbench.qwen import BenchmarkError, run_benchmark

        index, root, _ = build_index(tmp_path, n=3, level=level)
        cost_path = write_cost_config(tmp_path / "custo.yaml")
        output = tmp_path / "out"

        with pytest.raises(BenchmarkError) as excinfo:
            run_benchmark(
                index,
                root,
                output,
                level=level,
                samples=3,
                seed=42,
                device="cpu",
                cost_config=cost_path,
                allow_cpu=True,
                transcriber=FakeTranscriber(),
            )

        assert "level" in str(excinfo.value).lower(), (
            "the error must be about the level, not a crash"
        )
        assert not (output / "manifest.json").exists()
        assert not (output / "predictions.parquet").exists()


# ---------------------------------------------------------------------------
# 8. CPU guard: explicit opt-in required, message explains why (criterion 5)
# ---------------------------------------------------------------------------


class TestCpuGuard:
    def test_cpu_without_opt_in_raises_before_writing_any_artifact(self, tmp_path: Path) -> None:
        from htrbench.qwen import BenchmarkError

        output = tmp_path / "out"

        with pytest.raises(BenchmarkError) as excinfo:
            run_smoke(tmp_path, n=3, allow_cpu=False, output_name="out")

        message = str(excinfo.value)
        assert "cpu" in message.lower(), "the error must explain the CPU situation"
        assert "allow-cpu" in message.lower() or "allow_cpu" in message.lower(), (
            "the error must name the explicit opt-in flag"
        )
        assert "impractic" in message.lower() or "slow" in message.lower(), (
            "the error must explain that Qwen on CPU is impractically slow"
        )
        assert not (output / "manifest.json").exists()
        assert not (output / "predictions.parquet").exists()

    def test_device_auto_on_a_cpu_machine_also_requires_opt_in(self, tmp_path: Path) -> None:
        from htrbench.qwen import BenchmarkError

        output = tmp_path / "out"

        with pytest.raises(BenchmarkError) as excinfo:
            run_smoke(tmp_path, n=3, device="auto", allow_cpu=False, output_name="out")

        message = str(excinfo.value)
        assert "allow-cpu" in message.lower() or "allow_cpu" in message.lower()
        assert not (output / "manifest.json").exists()
        assert not (output / "predictions.parquet").exists()

    def test_gpu_hardware_bypasses_the_guard_and_records_energy(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        import htrbench.qwen as qwen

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
            qwen,
            "detect_hardware",
            lambda device: HardwareInfo(
                kind="gpu",
                name="Fake GPU",
                cpu_count=8,
                ram_peak_bytes=1234,
                vram_peak_bytes=None,
            ),
        )
        monkeypatch.setattr(qwen, "sample_power_watts", fake_power_watts)
        monkeypatch.setattr(qwen, "gpu_memory_used_bytes", fake_gpu_memory_used_bytes)

        result, output, _, _ = run_smoke(
            tmp_path, n=3, device="gpu", allow_cpu=False, output_name="out-gpu"
        )

        assert result.ok == 3
        assert result.errors == 0

        manifest = read_manifest(output)
        hardware = manifest["hardware"]
        assert hardware["kind"] == "gpu"
        assert hardware["name"] == "Fake GPU"
        assert hardware["cpu_count"] == 8
        assert hardware["vram_peak_bytes"] == max(memory_readings)

        energy = manifest["energy"]
        assert is_number(energy["j_per_image"]) and energy["j_per_image"] > 0
        assert is_number(energy["total_joules"]) and energy["total_joules"] > 0
        assert energy["samples"] >= 2


# ---------------------------------------------------------------------------
# 9. Cost direction: USD per 1,000 pages grows with resolution (criterion 8)
# ---------------------------------------------------------------------------


class TestCostDirection:
    def test_usd_per_1000_pages_strictly_increases_with_resolution(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        import htrbench.qwen as qwen

        _install_fakes(monkeypatch, tmp_path)
        # The fake processor sleeps proportionally to max_pixels: ~7.5ms at low,
        # 30ms at default, 120ms at high — fast and clearly monotonic.
        monkeypatch.setenv("QWENFAKE_SLEEP_MS_AT_DEFAULT", "30")

        index, root, _ = build_index(tmp_path, n=5)
        cost_path = write_cost_config(tmp_path / "custo.yaml")

        manifests: dict[str, dict] = {}
        for resolution in ("low", "default", "high"):
            output = tmp_path / f"out-{resolution}"
            result = qwen.run_benchmark(
                index,
                root,
                output,
                level="lines",
                samples=5,
                seed=42,
                device="cpu",
                cost_config=cost_path,
                resolution=resolution,
                allow_cpu=True,
            )
            assert result.ok == 5
            manifests[resolution] = read_manifest(output)

        expected = {"low": 4_194_304, "default": 16_777_216, "high": 67_108_864}
        for resolution, max_pixels in expected.items():
            assert manifests[resolution]["resolution"]["max_pixels"] == max_pixels

        usd = {
            resolution: manifests[resolution]["per_1000_pages"]["usd"]
            for resolution in ("low", "default", "high")
        }
        for value in usd.values():
            assert is_number(value) and value > 0
        assert usd["low"] < usd["default"] < usd["high"], (
            f"cost per 1,000 pages must increase with resolution, got {usd}"
        )


# ---------------------------------------------------------------------------
# 10. Deterministic selection (criterion 10)
# ---------------------------------------------------------------------------


class TestSeedDeterminism:
    def test_same_seed_selects_the_same_rows_in_the_same_order(self, tmp_path: Path) -> None:
        from htrbench.qwen import run_benchmark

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
                allow_cpu=True,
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

    def test_different_seed_can_change_the_selection(self, tmp_path: Path) -> None:
        from htrbench.qwen import run_benchmark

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
                allow_cpu=True,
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


# ---------------------------------------------------------------------------
# 11. CLI: python -m htrbench benchmark --model qwen (criterion 9)
# ---------------------------------------------------------------------------


class TestQwenCli:
    def test_smoke_exits_zero_writes_artifacts_and_records_the_flags(self, tmp_path: Path) -> None:
        index, root, _ = build_index(tmp_path, n=20)
        cost_path = write_cost_config(tmp_path / "custo.yaml")
        output = tmp_path / "out"
        marker = tmp_path / "qwen-marker.jsonl"

        result = run_benchmark_cli(
            "benchmark",
            "--index",
            str(index),
            "--root",
            str(root),
            "--output",
            str(output),
            "--model",
            "qwen",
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
            "--prompt",
            "strict",
            "--resolution",
            "low",
            "--allow-cpu",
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
        assert manifest["model"] == "qwen"
        assert manifest["checkpoint"] == QWEN_CHECKPOINT
        assert manifest["mode"] == "vlm"
        assert manifest["counts"] == {"total": 20, "ok": 20, "errors": 0}
        assert_prompt_block_matches(manifest, "strict")
        assert manifest["resolution"]["level"] == "low"
        assert manifest["resolution"]["max_pixels"] == 4_194_304
        assert manifest["generation"]["max_new_tokens"] == MAX_NEW_TOKENS

        table = pq.read_table(output / "predictions.parquet")
        assert table.num_rows == 20
        assert set(table.column("status").to_pylist()) == {"ok"}
        assert set(table.column("prediction").to_pylist()) == {"FACSIMILE"}

        events = read_events(marker)
        from_pretrained = [
            event for event in events if event["event"] == "processor_from_pretrained"
        ]
        assert from_pretrained, "the fake processor must be constructed"
        kwargs = from_pretrained[-1]["kwargs"]
        assert kwargs.get("max_pixels") == 4_194_304
        assert kwargs.get("min_pixels") == MIN_PIXELS

    def test_default_flags_record_the_faithful_prompt_and_default_resolution(
        self, tmp_path: Path
    ) -> None:
        index, root, _ = build_index(tmp_path, n=3)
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
            "--model",
            "qwen",
            "--samples",
            "3",
            "--device",
            "cpu",
            "--cost-config",
            str(cost_path),
            "--allow-cpu",
            pythonpath=_fake_module_dir(tmp_path),
        )

        assert result.returncode == 0, result.stderr
        manifest = read_manifest(output)
        assert_prompt_block_matches(manifest, "faithful")
        assert manifest["resolution"]["level"] == "default"
        assert manifest["resolution"]["max_pixels"] == DEFAULT_MAX_PIXELS

    def test_custom_max_pixels_records_custom_resolution(self, tmp_path: Path) -> None:
        index, root, _ = build_index(tmp_path, n=3)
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
            "--model",
            "qwen",
            "--samples",
            "3",
            "--device",
            "cpu",
            "--cost-config",
            str(cost_path),
            "--max-pixels",
            "8388608",
            "--allow-cpu",
            pythonpath=_fake_module_dir(tmp_path),
        )

        assert result.returncode == 0, result.stderr
        manifest = read_manifest(output)
        assert manifest["resolution"]["level"] == "custom"
        assert manifest["resolution"]["max_pixels"] == 8_388_608

    def test_cpu_without_allow_cpu_exits_non_zero_and_writes_no_artifacts(
        self, tmp_path: Path
    ) -> None:
        index, root, _ = build_index(tmp_path, n=3)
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
            "--model",
            "qwen",
            "--samples",
            "3",
            "--device",
            "cpu",
            "--cost-config",
            str(cost_path),
            pythonpath=_fake_module_dir(tmp_path),
        )

        assert result.returncode != 0
        combined = result.stdout + result.stderr
        assert "Traceback" not in combined
        assert "unrecognized arguments" not in combined, (
            "--allow-cpu must be a valid benchmark argument"
        )
        assert "cpu" in combined.lower(), "the error must mention the CPU"
        assert "allow-cpu" in combined.lower() or "allow_cpu" in combined.lower(), (
            "the error must name the --allow-cpu opt-in flag"
        )
        assert not (output / "manifest.json").exists()
        assert not (output / "predictions.parquet").exists()

    @pytest.mark.parametrize(
        ("model", "extra_args", "needle"),
        [
            ("paddleocr", ["--prompt", "strict"], "prompt"),
            ("trocr", ["--prompt", "strict"], "prompt"),
            ("paddleocr", ["--resolution", "low"], "resolution"),
            ("trocr", ["--resolution", "low"], "resolution"),
            ("paddleocr", ["--max-pixels", "123456"], "pixels"),
            ("trocr", ["--allow-cpu"], "allow-cpu"),
        ],
    )
    def test_qwen_only_flag_with_other_models_exits_non_zero_without_artifacts(
        self, tmp_path: Path, model: str, extra_args: list[str], needle: str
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
            "--model",
            model,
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
            *extra_args,
        )

        assert result.returncode != 0
        combined = result.stdout + result.stderr
        assert "Traceback" not in combined
        assert "unrecognized arguments" not in combined, (
            "the qwen-only flag must be a valid benchmark argument that is "
            "rejected on validation, not an unknown flag"
        )
        assert needle in combined.lower(), "the error must name the offending flag"
        assert not (output / "manifest.json").exists()
        assert not (output / "predictions.parquet").exists()

    @pytest.mark.parametrize(
        ("flag", "value", "needle"),
        [("--prompt", "bogus", "prompt"), ("--resolution", "bogus", "resolution")],
    )
    def test_invalid_prompt_or_resolution_is_rejected(
        self, tmp_path: Path, flag: str, value: str, needle: str
    ) -> None:
        index, root, _ = build_index(tmp_path, n=3)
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
            "--model",
            "qwen",
            "--samples",
            "3",
            "--device",
            "cpu",
            "--cost-config",
            str(cost_path),
            "--allow-cpu",
            flag,
            value,
            pythonpath=_fake_module_dir(tmp_path),
        )

        assert result.returncode != 0
        combined = result.stdout + result.stderr
        assert "Traceback" not in combined
        assert needle in combined.lower(), "the error must name the rejected flag"
        assert not (output / "manifest.json").exists()
        assert not (output / "predictions.parquet").exists()
