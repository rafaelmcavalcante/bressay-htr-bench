"""Black-box tests for the Qwen3-VL benchmark slice (issue #11).

Same two layers as ``tests/test_paddle.py`` and ``tests/test_trocr.py``:

- Unit tests against the ``htrbench.qwen`` public seam (``QWEN_CHECKPOINT``,
  ``SUPPORTED_LEVELS``, ``PROMPTS``, ``RESOLUTION_SCALES``, ``MIN_PIXELS``,
  ``MAX_PIXELS``, ``MAX_NEW_TOKENS``, ``PREDICTION_COLUMNS``, ``BenchmarkError``,
  ``BenchmarkResult``, ``resolution_target_pixels``, ``preprocess_image``,
  ``build_engine``, ``run_benchmark``). These fail with ``ModuleNotFoundError``
  while the module does not exist — the expected failure for this phase.
- CLI tests running ``python -m htrbench benchmark --model qwen`` as a subprocess
  (same harness as ``test_cli.py``) against a synthetic JSONL index built at
  runtime in ``tmp_path``.

``transformers``, ``torch`` and ``Pillow`` are NOT installed and no test may
require them, download a model, or touch the network: every engine path goes
either through an injected ``transcriber`` or through fake ``transformers``/
``torch`` modules returned by monkeypatched ``_import_transformers``/
``_import_torch`` (in-process) or placed on ``PYTHONPATH`` (subprocess). The
fake ``transformers`` module records ``from_pretrained`` kwargs (especially
``max_pixels``/``min_pixels``), records the area of the image it receives in
``__call__``, records the prompt text in ``apply_chat_template`` and the
``generate`` kwargs, returns fixed padded text (so stripping is observable),
and can sleep proportionally to the received image area (env
``QWENFAKE_SLEEP_MS_AT_BASE``) so the cost-per-resolution direction is
measurable offline. ``generate`` returns a tensor-like object whose ``shape``
and slicing support let the engine measure the generated length; env
``QWENFAKE_NEW_TOKENS`` controls how many new tokens it produces (default 4).

Resolution contract (issue #11 revision): the levels 0.25x/1x/4x scale each
image's native area — the engine resizes the image with ``preprocess_image``
before the processor — clamped to the global floor ``MIN_PIXELS`` (1,024) and
ceiling ``MAX_PIXELS`` (16,777,216). ``max_pixels`` selects an absolute custom
target for every image instead of a level.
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
import numpy as np
import pyarrow.parquet as pq
import pytest
from test_cli import run_module
from test_paddle import (
    HEIGHT,
    WIDTH,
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

MAX_PIXELS = 16_777_216
MIN_PIXELS = 1_024
CUSTOM_MAX_PIXELS = 8_388_608
# Targets for the synthetic 240x80 crops (native area 19,200 px).
EXPECTED_TARGETS = {"low": 4_800, "default": 19_200, "high": 76_800}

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


class FakeSequences:
    """Minimal tensor stand-in: ``shape`` and 2-D slicing so the engine can
    trim the prompt and measure how many new tokens were generated."""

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
        super().__init__([[0, 1, 2, 3]])


class _Inputs(dict):
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


def _image_area(image) -> int | None:
    shape = getattr(image, "shape", None)
    if not isinstance(shape, (tuple, list)) or len(shape) < 2:
        return None
    try:
        return int(shape[0]) * int(shape[1])
    except (TypeError, ValueError):
        return None


def _first_images(args, kwargs):
    """The images argument, whether passed by keyword or positionally."""
    for candidate in [kwargs.get("images"), *args]:
        if (
            isinstance(candidate, (list, tuple))
            and candidate
            and _image_area(candidate[0]) is not None
        ):
            return candidate
    return None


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
        images = _first_images(args, kwargs)
        area = _image_area(images[0]) if images else None
        factor = float(os.environ.get("QWENFAKE_SLEEP_MS_AT_BASE", "0") or 0)
        if factor > 0 and area:
            # Sleep proportional to the received image area; the base is one
            # 240x80 crop (19,200 px) so the factor is milliseconds per crop.
            time.sleep(area / 19200.0 * factor / 1000.0)
        _record(
            {
                "event": "process",
                "kwargs": _serialize_kwargs(kwargs),
                "image_area": area,
            }
        )
        return _Inputs(
            {
                "input_ids": FakeIds(),
                "pixel_values": _Dummy(),
                "token_type_ids": FakeIds(),
                "mm_token_type_ids": FakeIds(),
            }
        )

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
        new_tokens = int(os.environ.get("QWENFAKE_NEW_TOKENS", "4") or 4)
        return FakeSequences([[0, 1, 2, 3] + list(range(10, 10 + new_tokens))])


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
        assert qwen.MAX_PIXELS == MAX_PIXELS
        assert qwen.MIN_PIXELS == MIN_PIXELS

    def test_max_new_tokens_is_a_per_level_cap_mapping(self) -> None:
        import htrbench.qwen as qwen

        caps = qwen.MAX_NEW_TOKENS
        assert isinstance(caps, dict), (
            "MAX_NEW_TOKENS must be a mapping from level name to int cap, not a fixed int"
        )
        assert set(caps) == {"words", "lines", "paragraphs"}, (
            "caps must cover exactly the words/lines/paragraphs levels"
        )
        for level, cap in caps.items():
            assert isinstance(cap, int) and not isinstance(cap, bool) and cap > 0, (
                f"the cap for {level!r} must be a positive int, got {cap!r}"
            )
        assert caps["words"] < caps["lines"] < caps["paragraphs"], (
            f"caps must be distinct and strictly ordered words < lines < paragraphs, got {caps}"
        )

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
        import htrbench.paddle
        import htrbench.qwen as qwen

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
# 2. resolution_target_pixels / preprocess_image: native-area scaling
# ---------------------------------------------------------------------------


class TestPreprocessImage:
    @pytest.mark.parametrize(
        ("resolution", "target"),
        [("low", 4_800), ("default", 19_200), ("high", 76_800)],
    )
    def test_resolution_target_pixels_scales_the_native_area(
        self, resolution: str, target: int
    ) -> None:
        import htrbench.qwen as qwen

        assert qwen.resolution_target_pixels(WIDTH, HEIGHT, resolution) == target

    def test_custom_max_pixels_is_used_as_an_absolute_target(self) -> None:
        import htrbench.qwen as qwen

        assert (
            qwen.resolution_target_pixels(WIDTH, HEIGHT, "low", max_pixels=CUSTOM_MAX_PIXELS)
            == CUSTOM_MAX_PIXELS
        )

    def test_target_is_clamped_to_the_global_floor_and_ceiling(self) -> None:
        import htrbench.qwen as qwen

        assert qwen.resolution_target_pixels(1, 1, "low") == MIN_PIXELS
        assert qwen.resolution_target_pixels(1, 1, "default") == MIN_PIXELS
        assert qwen.resolution_target_pixels(1, 1, "high") == MIN_PIXELS
        assert qwen.resolution_target_pixels(10_000, 10_000, "default") == MAX_PIXELS
        assert qwen.resolution_target_pixels(10_000, 10_000, "high") == MAX_PIXELS
        assert qwen.resolution_target_pixels(WIDTH, HEIGHT, "default", max_pixels=10) == MIN_PIXELS

    def test_unknown_resolution_raises_naming_the_valid_levels(self) -> None:
        import htrbench.qwen as qwen

        with pytest.raises(qwen.BenchmarkError) as excinfo:
            qwen.resolution_target_pixels(WIDTH, HEIGHT, "bogus")

        message = str(excinfo.value)
        for choice in ("low", "default", "high"):
            assert choice in message, f"error must name the valid level {choice!r}"

    @pytest.mark.parametrize(
        ("resolution", "target"),
        [("low", 4_800), ("default", 19_200), ("high", 76_800)],
    )
    def test_preprocess_image_hits_the_target_area_and_preserves_the_aspect(
        self, resolution: str, target: int
    ) -> None:
        import htrbench.qwen as qwen

        crop = build_crop(seed=1)
        assert crop.shape == (HEIGHT, WIDTH)

        out = qwen.preprocess_image(crop, resolution=resolution)

        area = out.shape[0] * out.shape[1]
        assert area == pytest.approx(target, rel=0.10), (
            f"{resolution!r} must resize the {WIDTH}x{HEIGHT} crop to ~{target} px, got {out.shape}"
        )
        aspect = out.shape[1] / out.shape[0]
        assert 2.7 <= aspect <= 3.3, f"preprocess must preserve the ~3:1 aspect, got {aspect:.2f}"

    def test_default_level_leaves_a_native_area_image_unchanged(self) -> None:
        import htrbench.qwen as qwen

        crop = build_crop(seed=1)
        out = qwen.preprocess_image(crop, resolution="default")

        assert out.shape == crop.shape, "native-area target must keep the same shape"
        assert out.shape[0] * out.shape[1] == crop.shape[0] * crop.shape[1], (
            "native-area target must keep the same area"
        )

    def test_empty_image_is_rejected(self) -> None:
        import htrbench.qwen as qwen

        with pytest.raises(qwen.BenchmarkError):
            qwen.preprocess_image(np.empty((0, 0), dtype=np.uint8))


# ---------------------------------------------------------------------------
# 3. build_engine: config, resolution -> native-area target, invalid inputs,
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
        assert config["resolution_scale"] == pytest.approx(1.0)
        assert config["resolution_target"] == "native_area"
        assert config["min_pixels"] == MIN_PIXELS
        assert config["max_pixels"] == MAX_PIXELS
        assert config["custom_max_pixels"] is None
        assert config["max_new_tokens"] == qwen.MAX_NEW_TOKENS["lines"], (
            "the default engine (level='lines') must use the lines cap"
        )

    @pytest.mark.parametrize(
        ("resolution", "scale"),
        [("low", 0.25), ("default", 1.0), ("high", 4.0)],
    )
    def test_named_levels_target_the_native_area(
        self, tmp_path: Path, monkeypatch, resolution: str, scale: float
    ) -> None:
        import htrbench.qwen as qwen

        _install_fakes(monkeypatch, tmp_path)

        engine = qwen.build_engine(device="cpu", resolution=resolution)

        assert engine.config["resolution"] == resolution
        assert engine.config["resolution_scale"] == pytest.approx(scale)
        assert engine.config["resolution_target"] == "native_area", (
            f"resolution {resolution!r} must scale the native area, not a fixed cap"
        )
        assert engine.config["custom_max_pixels"] is None
        assert engine.config["min_pixels"] == MIN_PIXELS
        assert engine.config["max_pixels"] == MAX_PIXELS

    def test_explicit_max_pixels_is_an_absolute_custom_target(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        import htrbench.qwen as qwen

        _install_fakes(monkeypatch, tmp_path)

        engine = qwen.build_engine(device="cpu", max_pixels=CUSTOM_MAX_PIXELS)

        assert engine.config["resolution"] == "custom"
        assert engine.config["resolution_scale"] is None
        assert engine.config["resolution_target"] == "absolute"
        assert engine.config["custom_max_pixels"] == CUSTOM_MAX_PIXELS
        assert engine.config["min_pixels"] == MIN_PIXELS
        assert engine.config["max_pixels"] == MAX_PIXELS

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
# 4. Generation contract: prompt text, pixel limits, max_new_tokens (criterion 3)
# ---------------------------------------------------------------------------


class TestGenerationContract:
    @pytest.mark.parametrize(
        ("resolution", "target"),
        [("low", 4_800), ("default", 19_200), ("high", 76_800)],
    )
    def test_processor_receives_the_prompt_and_the_resized_image(
        self, tmp_path: Path, monkeypatch, resolution: str, target: int
    ) -> None:
        import htrbench.qwen as qwen

        marker = _install_fakes(monkeypatch, tmp_path)
        image = tmp_path / "crop.png"
        assert cv2.imwrite(str(image), build_crop(seed=1))

        engine = qwen.build_engine(device="cpu", prompt="strict", resolution=resolution)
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
        assert kwargs.get("min_pixels") == MIN_PIXELS, (
            "the global floor min_pixels=1024 must reach the processor's "
            "from_pretrained as a keyword argument"
        )
        assert kwargs.get("max_pixels") == MAX_PIXELS, (
            "the global ceiling max_pixels=16777216 must reach the processor's "
            "from_pretrained as a keyword argument"
        )

        process = [event for event in events if event["event"] == "process"]
        assert process, "the processor must be called for the crop"
        area = process[-1].get("image_area")
        assert area == pytest.approx(target, rel=0.10), (
            f"the engine must resize the 240x80 crop to ~{target} px for "
            f"resolution {resolution!r} before the processor, got {area} px"
        )

    @pytest.mark.parametrize("level", ["words", "lines", "paragraphs"])
    def test_generate_receives_the_cap_for_the_selected_level(
        self, tmp_path: Path, monkeypatch, level: str
    ) -> None:
        import htrbench.qwen as qwen

        marker = _install_fakes(monkeypatch, tmp_path)
        image = tmp_path / "crop.png"
        assert cv2.imwrite(str(image), build_crop(seed=1))

        engine = qwen.build_engine(device="cpu", level=level)
        assert engine.transcribe(image) == "FACSIMILE"

        generate = [event for event in read_events(marker) if event["event"] == "generate"]
        assert generate, "generate must be called for the crop"
        for event in generate:
            assert event["kwargs"].get("max_new_tokens") == qwen.MAX_NEW_TOKENS[level], (
                f"generate must receive the {level!r} cap as max_new_tokens"
            )

    def test_default_engine_level_is_lines(self, tmp_path: Path, monkeypatch) -> None:
        import htrbench.qwen as qwen

        marker = _install_fakes(monkeypatch, tmp_path)
        image = tmp_path / "crop.png"
        assert cv2.imwrite(str(image), build_crop(seed=1))

        engine = qwen.build_engine(device="cpu")
        assert engine.transcribe(image) == "FACSIMILE"

        generate = [event for event in read_events(marker) if event["event"] == "generate"]
        assert generate, "generate must be called for the crop"
        for event in generate:
            assert event["kwargs"].get("max_new_tokens") == qwen.MAX_NEW_TOKENS["lines"], (
                "build_engine must default to level='lines' and pass its cap to generate"
            )

    def test_generate_carries_repetition_control(self, tmp_path: Path, monkeypatch) -> None:
        import htrbench.qwen as qwen

        marker = _install_fakes(monkeypatch, tmp_path)
        image = tmp_path / "crop.png"
        assert cv2.imwrite(str(image), build_crop(seed=1))

        engine = qwen.build_engine(device="cpu")
        assert engine.transcribe(image) == "FACSIMILE"

        generate = [event for event in read_events(marker) if event["event"] == "generate"]
        assert generate, "generate must be called for the crop"
        kwargs = generate[-1]["kwargs"]
        penalty = kwargs.get("repetition_penalty")
        ngram = kwargs.get("no_repeat_ngram_size")
        assert (
            isinstance(penalty, (int, float)) and not isinstance(penalty, bool) and penalty > 1
        ), "generate must receive a repetition penalty > 1 so 'Transcrito:' loops cannot repeat"
        assert isinstance(ngram, int) and not isinstance(ngram, bool) and ngram >= 1, (
            "generate must receive a no-repeat n-gram size >= 1"
        )

    def test_generate_drops_token_type_ids_but_keeps_mm_token_type_ids(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        """The real Qwen3-VL processor can return ``token_type_ids``, which
        ``model.generate`` must not receive, while Qwen3-VL's forward needs
        ``mm_token_type_ids``: the engine must drop only the former."""
        import htrbench.qwen as qwen

        marker = _install_fakes(monkeypatch, tmp_path)
        image = tmp_path / "crop.png"
        assert cv2.imwrite(str(image), build_crop(seed=1))

        engine = qwen.build_engine(device="cpu")
        assert engine.transcribe(image) == "FACSIMILE"

        generate = [event for event in read_events(marker) if event["event"] == "generate"]
        assert generate, "generate must be called for the crop"
        for event in generate:
            assert "token_type_ids" not in event["kwargs"], (
                "token_type_ids must be dropped before model.generate"
            )
            assert "mm_token_type_ids" in event["kwargs"], (
                "mm_token_type_ids must be forwarded to model.generate"
            )


# ---------------------------------------------------------------------------
# 4b. Limit counting and level pass-through (issue #46)
# ---------------------------------------------------------------------------


class TestGenerationLimitCounting:
    """The fake ``generate`` returns an object whose ``shape`` and slicing
    work like a tensor, so the engine can measure the generated length; env
    ``QWENFAKE_NEW_TOKENS`` controls how many new tokens it produces."""

    def _run_fake_model_benchmark(self, tmp_path: Path, monkeypatch, n: int = 3) -> dict:
        import htrbench.qwen as qwen

        _install_fakes(monkeypatch, tmp_path)
        index, root, _ = build_index(tmp_path, n=n)
        cost_path = write_cost_config(tmp_path / "custo.yaml")
        result = qwen.run_benchmark(
            index,
            root,
            tmp_path / "out",
            level="lines",
            samples=n,
            seed=42,
            device="cpu",
            cost_config=cost_path,
            allow_cpu=True,
        )
        assert result.ok == n
        return read_manifest(tmp_path / "out")["generation"]

    def test_outputs_that_hit_the_cap_are_counted(self, tmp_path: Path, monkeypatch) -> None:
        import htrbench.qwen as qwen

        cap = qwen.MAX_NEW_TOKENS["lines"]
        assert cap > 6, (
            "precondition: the calibrated lines cap must exceed the fake's shortest "
            "outputs so the reach/not-reach boundary is unambiguous"
        )
        monkeypatch.setenv("QWENFAKE_NEW_TOKENS", str(cap))

        generation = self._run_fake_model_benchmark(tmp_path, monkeypatch)

        assert generation["limit_reached"] == 3, (
            "every fake output generated exactly the cap in new tokens; all must be counted"
        )

    def test_short_outputs_are_not_counted(self, tmp_path: Path, monkeypatch) -> None:
        monkeypatch.setenv("QWENFAKE_NEW_TOKENS", "2")

        generation = self._run_fake_model_benchmark(tmp_path, monkeypatch)

        assert generation["limit_reached"] == 0

    @pytest.mark.parametrize("level", ["words", "paragraphs"])
    def test_run_benchmark_uses_the_cap_for_its_level(self, tmp_path: Path, level: str) -> None:
        import htrbench.qwen as qwen

        _, output, _, _ = run_smoke(tmp_path, n=3, level=level)

        generation = read_manifest(output)["generation"]
        assert generation["max_new_tokens"] == qwen.MAX_NEW_TOKENS[level], (
            f"run_benchmark(level={level!r}) must use that level's cap as max_new_tokens"
        )
        assert generation["caps"] == dict(qwen.MAX_NEW_TOKENS), (
            "the manifest must record the cap for every level regardless of the run's level"
        )


# ---------------------------------------------------------------------------
# 5. 20-image smoke with an injected transcriber (criterion 4)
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
        import htrbench.qwen as qwen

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
        assert resolution["scale"] == pytest.approx(1.0)
        assert resolution["target"] == "native_area"
        assert resolution["min_pixels"] == MIN_PIXELS
        assert resolution["max_pixels"] == MAX_PIXELS
        effective = resolution["effective_pixels"]
        assert effective["samples"] == 20
        assert effective["min"] == effective["median"] == effective["max"] == 19_200, (
            "effective_pixels must be computed from the selected images' native "
            "dimensions (twenty 240x80 crops at the default level)"
        )

        generation = manifest["generation"]
        assert generation["caps"] == dict(qwen.MAX_NEW_TOKENS), (
            "the manifest must record the cap for every level"
        )
        assert generation["max_new_tokens"] == qwen.MAX_NEW_TOKENS["lines"], (
            "the manifest must record the cap actually used for the run's level"
        )
        assert generation["limit_reached"] == 0, (
            "the fake decoder returns short outputs; none may reach the cap"
        )
        assert isinstance(generation["limit_reached"], int)
        assert generation["repetition_penalty"] > 1, (
            "the manifest must record the repetition penalty used"
        )
        assert isinstance(generation["no_repeat_ngram_size"], int) and (
            generation["no_repeat_ngram_size"] >= 1
        ), "the manifest must record the no-repeat n-gram size used"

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
# 6. The selected prompt must be registered in the manifest (criterion 6)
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
# 7. The selected resolution must be registered in the manifest (criterion 7)
# ---------------------------------------------------------------------------


class TestResolutionRecordedInManifest:
    @pytest.mark.parametrize(
        ("resolution", "scale", "target"),
        [("low", 0.25, 4_800), ("default", 1.0, 19_200), ("high", 4.0, 76_800)],
    )
    def test_manifest_resolution_block_matches_the_selected_level(
        self, tmp_path: Path, resolution: str, scale: float, target: int
    ) -> None:
        _, output, _, _ = run_smoke(tmp_path, n=3, resolution=resolution)

        block = read_manifest(output)["resolution"]
        assert block["level"] == resolution
        assert block["scale"] == pytest.approx(scale)
        assert block["target"] == "native_area", (
            f"resolution {resolution!r} must record the native-area target"
        )
        assert block["min_pixels"] == MIN_PIXELS
        assert block["max_pixels"] == MAX_PIXELS
        effective = block["effective_pixels"]
        assert effective == {
            "samples": 3,
            "min": target,
            "median": target,
            "max": target,
        }, (
            f"resolution {resolution!r} must record effective_pixels computed from "
            f"the three 240x80 crops' native area: {target} px each"
        )

    def test_effective_pixels_strictly_increase_with_resolution(self, tmp_path: Path) -> None:
        medians: dict[str, int] = {}
        for resolution in ("low", "default", "high"):
            _, output, _, _ = run_smoke(
                tmp_path, n=3, resolution=resolution, output_name=f"out-{resolution}"
            )
            medians[resolution] = read_manifest(output)["resolution"]["effective_pixels"]["median"]

        assert medians["low"] < medians["default"] < medians["high"], (
            f"effective_pixels must strictly increase low < default < high, got {medians}"
        )

    def test_explicit_max_pixels_is_recorded_as_an_absolute_custom_target(
        self, tmp_path: Path
    ) -> None:
        _, output, _, _ = run_smoke(tmp_path, n=3, max_pixels=CUSTOM_MAX_PIXELS)

        block = read_manifest(output)["resolution"]
        assert block["level"] == "custom"
        assert block["scale"] is None
        assert block["target"] == "absolute"
        effective = block["effective_pixels"]
        assert effective["samples"] == 3
        assert effective["min"] == effective["median"] == effective["max"] == CUSTOM_MAX_PIXELS, (
            "the absolute max-pixels target must be recorded as the effective area of every image"
        )

    def test_effective_pixels_are_null_when_no_image_can_be_measured(self, tmp_path: Path) -> None:
        from htrbench.qwen import run_benchmark

        index, root, entries = build_index(tmp_path, n=3)
        for entry in entries:
            (root / str(entry["image"])).unlink()
        cost_path = write_cost_config(tmp_path / "custo.yaml")
        output = tmp_path / "out"

        result = run_benchmark(
            index,
            root,
            output,
            level="lines",
            samples=3,
            seed=42,
            device="cpu",
            cost_config=cost_path,
            allow_cpu=True,
            transcriber=FakeTranscriber(),
        )

        assert (result.ok, result.errors) == (0, 3)
        effective = read_manifest(output)["resolution"]["effective_pixels"]
        assert effective["samples"] == 0
        assert effective["min"] is None
        assert effective["median"] is None
        assert effective["max"] is None


# ---------------------------------------------------------------------------
# 8. Supported levels run; pages and unknown levels are rejected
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
# 9. CPU guard: explicit opt-in required, message explains why (criterion 5)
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

    def test_device_auto_on_a_cpu_machine_also_requires_opt_in(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        import htrbench.qwen as qwen
        from htrbench.cost import HardwareInfo
        from htrbench.qwen import BenchmarkError

        monkeypatch.setattr(
            qwen,
            "detect_hardware",
            lambda device: HardwareInfo(
                kind="cpu",
                name="Fake CPU",
                cpu_count=8,
                ram_peak_bytes=1234,
                vram_peak_bytes=None,
            ),
        )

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
# 10. Cost direction: USD per 1,000 pages grows with resolution (criterion 8)
# ---------------------------------------------------------------------------


class TestCostDirection:
    def test_usd_per_1000_pages_strictly_increases_with_resolution(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        import htrbench.qwen as qwen

        _install_fakes(monkeypatch, tmp_path)
        # The fake processor sleeps proportionally to the area of the image it
        # receives (base = one 240x80 crop): ~10ms per low crop, ~40ms default,
        # ~160ms high — fast and clearly monotonic.
        monkeypatch.setenv("QWENFAKE_SLEEP_MS_AT_BASE", "40")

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

        usd = {
            resolution: manifests[resolution]["per_1000_pages"]["usd"]
            for resolution in ("low", "default", "high")
        }
        for value in usd.values():
            assert is_number(value) and value > 0
        assert usd["low"] < usd["default"] < usd["high"], (
            f"cost per 1,000 pages must increase with resolution, got {usd}"
        )

        for resolution, target in EXPECTED_TARGETS.items():
            block = manifests[resolution]["resolution"]
            assert block["level"] == resolution
            assert block["effective_pixels"]["median"] == target, (
                f"resolution {resolution!r} must record the {target} px target for the 240x80 crops"
            )


# ---------------------------------------------------------------------------
# 11. Deterministic selection (criterion 10)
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
# 12. CLI: python -m htrbench benchmark --model qwen (criterion 9)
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
        assert manifest["resolution"]["target"] == "native_area"
        assert manifest["resolution"]["effective_pixels"]["median"] == 4_800

        import htrbench.qwen as qwen

        generation = manifest["generation"]
        assert generation["caps"] == dict(qwen.MAX_NEW_TOKENS)
        assert generation["max_new_tokens"] == qwen.MAX_NEW_TOKENS["lines"]
        assert generation["limit_reached"] == 0
        assert generation["repetition_penalty"] > 1
        assert generation["no_repeat_ngram_size"] >= 1

        table = pq.read_table(output / "predictions.parquet")
        assert table.num_rows == 20
        assert set(table.column("status").to_pylist()) == {"ok"}
        assert set(table.column("prediction").to_pylist()) == {"FACSIMILE"}

        events = read_events(marker)
        generate = [event for event in events if event["event"] == "generate"]
        assert generate, "the fake model must generate for every crop"
        for event in generate:
            assert event["kwargs"].get("max_new_tokens") == qwen.MAX_NEW_TOKENS["lines"], (
                "the CLI path must pass the lines cap to model.generate"
            )
            assert event["kwargs"].get("repetition_penalty", 1) > 1, (
                "the CLI path must pass repetition control to model.generate"
            )
            assert event["kwargs"].get("no_repeat_ngram_size", 0) >= 1
        from_pretrained = [
            event for event in events if event["event"] == "processor_from_pretrained"
        ]
        assert from_pretrained, "the fake processor must be constructed"
        kwargs = from_pretrained[-1]["kwargs"]
        assert kwargs.get("max_pixels") == MAX_PIXELS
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
        assert manifest["resolution"]["target"] == "native_area"
        assert manifest["resolution"]["scale"] == pytest.approx(1.0)
        assert manifest["resolution"]["effective_pixels"]["median"] == 19_200

    def test_max_pixels_means_an_absolute_target_for_every_image(self, tmp_path: Path) -> None:
        """``--max-pixels`` is an absolute target area applied to every image,
        not a processor cap: it selects the custom/absolute resolution."""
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
        block = manifest["resolution"]
        assert block["level"] == "custom"
        assert block["target"] == "absolute"
        assert block["scale"] is None
        effective = block["effective_pixels"]
        assert effective["samples"] == 3
        assert effective["min"] == effective["median"] == effective["max"] == 8_388_608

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
