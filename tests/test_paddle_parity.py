"""Tests for the Paddle ``paddle`` vs ``transformers`` parity smoke (issue #47).

Two layers:

- In-process tests of ``htrbench.paddle_parity.run_parity`` with transcribers
  injected by the test (so ``paddleocr``/``paddlepaddle`` are never needed), and
  with a fake paddleocr module (via ``monkeypatch`` on
  ``htrbench.paddle._import_paddleocr``) when the function must build the
  engines itself.
- CLI tests running ``python -m htrbench paddle-parity`` as a subprocess with a
  fake ``paddleocr.py`` on ``PYTHONPATH`` that answers differently per engine,
  so parity matches and mismatches can both be driven without paddle.
"""

import json
import os
import random
import subprocess
import sys
import types
from pathlib import Path

import cv2
import pytest
from test_paddle import build_crop

REPO_ROOT = Path(__file__).resolve().parent.parent

PARITY_CHECKPOINT = "PP-OCRv6_medium_rec"


# ---------------------------------------------------------------------------
# Synthetic mixed words+lines index
# ---------------------------------------------------------------------------


def build_mixed_index(
    tmp_path: Path,
    *,
    n_words: int = 6,
    n_lines: int = 6,
    extras: bool = False,
) -> tuple[Path, Path, list[dict]]:
    """Write a synthetic BRESSAY tree plus JSONL index with both ``words`` and
    ``lines`` test entries; return (index path, dataset root, entries).

    With ``extras`` two non-matching entries are added: a lines-level training
    entry and a paragraphs-level test entry, which the default split/level
    filter must ignore.
    """
    root = tmp_path / "bressay"
    entries: list[dict] = []

    def add_entry(entry_level: str, entry_split: str, page: str) -> dict:
        sample_id = f"{page}-{entry_level[0].upper()}01"
        rel = f"data/{entry_level}/{page}/{sample_id}.png"
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        assert cv2.imwrite(str(path), build_crop(seed=len(entries) + 1))
        entries.append(
            {
                "level": entry_level,
                "split": entry_split,
                "page": page,
                "sample_id": sample_id,
                "image": rel,
                "text": f"texto do {sample_id}",
            }
        )

    for i in range(1, n_words + 1):
        add_entry("words", "test", f"{i:04d}")
    for i in range(1, n_lines + 1):
        add_entry("lines", "test", f"{i:04d}")
    if extras:
        add_entry("lines", "training", "9001")
        add_entry("paragraphs", "test", "9002")

    index_path = tmp_path / "index.jsonl"
    index_path.write_text(
        "\n".join(json.dumps(entry) for entry in entries) + "\n", encoding="utf-8"
    )
    return index_path, root, entries


def responses_for(entries: list[dict]) -> dict[str, str]:
    return {entry["sample_id"]: entry["text"] for entry in entries}


# ---------------------------------------------------------------------------
# Fake paddleocr module sources for the subprocess CLI tests
# ---------------------------------------------------------------------------


FAKE_PARITY_PADDLEOCR_SOURCE = '''\
"""Fake paddleocr package whose recognizer answers differently per engine."""
import os


class _FakeResult(dict):
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


class TextRecognition:
    def __init__(self, *args, **kwargs):
        self.engine = str(kwargs.get("engine", "unknown"))

    def predict(self, input=None, **kwargs):
        if self.engine == "paddle":
            text = os.environ.get("PADDLEFAKE_PADDLE_TEXT", "FACSIMILE")
        else:
            text = os.environ.get("PADDLEFAKE_TRANSFORMERS_TEXT", "FACSIMILE")
        return [_FakeResult({"rec_text": text})]


class TextDetection:
    def __init__(self, *args, **kwargs):
        raise AssertionError("the detector must not be built in parity rec-only mode")


class PaddleOCR:
    def __init__(self, *args, **kwargs):
        raise AssertionError("the pipeline must not be built in parity rec-only mode")
'''


def run_parity_cli(
    *args: str,
    pythonpath: Path | None = None,
    env_extra: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Subprocess harness for the paddle-parity command, with an optional fake
    module directory on PYTHONPATH and extra environment variables."""
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    if pythonpath is not None:
        existing = env.get("PYTHONPATH")
        env["PYTHONPATH"] = f"{pythonpath}{os.pathsep}{existing}" if existing else str(pythonpath)
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        [sys.executable, "-m", "htrbench", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        cwd=REPO_ROOT,
    )


def make_engine_recording_module(calls: dict) -> types.SimpleNamespace:
    """Fake paddleocr module for engine-building mode: ``TextRecognition``
    records the ``engine`` constructor kwarg and returns a fixed text; any
    detector/pipeline construction raises (a test failure signal)."""

    class Boom:
        def __init__(self, *args: object, **kwargs: object) -> None:
            raise AssertionError("parity rec-only mode must not build the detector or pipeline")

    class FakeRecognizer:
        def __init__(self, *args: object, **kwargs: object) -> None:
            calls.setdefault("engines", []).append(str(kwargs.get("engine")))

        def predict(self, input=None, **kwargs: object):  # noqa: A002
            return [{"rec_text": "FACSIMILE"}]

    module = types.SimpleNamespace(
        TextRecognition=FakeRecognizer, TextDetection=Boom, PaddleOCR=Boom
    )
    module.__version__ = "3.5.0"
    return module


def read_report(output: Path) -> dict:
    return json.loads((output / "parity.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# 1. In-process parity with injected transcribers
# ---------------------------------------------------------------------------


class TestInjectedTranscribers:
    def test_matching_transcribers_produce_a_full_parity_result(self, tmp_path: Path) -> None:
        from htrbench.paddle_parity import ParityResult, run_parity

        index, root, entries = build_mixed_index(tmp_path)
        output = tmp_path / "out"
        responses = responses_for(entries)
        paddle = _RespTranscriber(responses)
        transformers = _RespTranscriber(responses)

        result = run_parity(
            index,
            root,
            output,
            levels=("words", "lines"),
            samples=4,
            seed=42,
            device="cpu",
            transcribers={"paddle": paddle, "transformers": transformers},
        )

        assert isinstance(result, ParityResult)
        assert result.total == 8
        assert result.matched == 8
        assert len(result.entries) == 8
        assert result.levels == ("words", "lines")
        assert Path(result.output) == output
        for entry in result.entries:
            assert entry.match is True
            assert entry.paddle == entry.transformers == responses[entry.sample_id]
        assert paddle.calls and transformers.calls, "both transcribers must be exercised"

    def test_entries_expose_sample_id_level_and_both_predictions(self, tmp_path: Path) -> None:
        from htrbench.paddle_parity import run_parity

        index, root, entries = build_mixed_index(tmp_path)
        responses = responses_for(entries)

        result = run_parity(
            index,
            root,
            tmp_path / "out",
            levels=("lines",),
            samples=3,
            transcribers={
                "paddle": _RespTranscriber(responses),
                "transformers": _RespTranscriber(responses),
            },
        )

        assert result.entries, "the parity result must expose its entries"
        for entry in result.entries:
            assert isinstance(entry.sample_id, str) and entry.sample_id
            assert entry.level == "lines"
            assert entry.paddle == responses[entry.sample_id]
            assert entry.transformers == responses[entry.sample_id]
            assert entry.match is True

    def test_mismatch_is_reported_not_swallowed(self, tmp_path: Path) -> None:
        from htrbench.paddle_parity import run_parity

        index, root, entries = build_mixed_index(tmp_path)
        output = tmp_path / "out"
        responses = responses_for(entries)
        victim = next(entry["sample_id"] for entry in entries if entry["level"] == "lines")
        altered = dict(responses)
        altered[victim] = altered[victim] + " extra"

        result = run_parity(
            index,
            root,
            output,
            levels=("words", "lines"),
            samples=4,
            transcribers={
                "paddle": _RespTranscriber(responses),
                "transformers": _RespTranscriber(altered),
            },
        )

        assert result.total == 8
        assert result.matched == 7
        report = read_report(output)
        assert report["counts"] == {"total": 8, "matched": 7, "mismatched": 1}
        assert report["match"] is False
        mismatched = [entry for entry in result.entries if not entry.match]
        assert len(mismatched) == 1
        assert mismatched[0].sample_id == victim
        assert mismatched[0].paddle != mismatched[0].transformers

    def test_exact_string_equality_decides_the_match(self, tmp_path: Path) -> None:
        from htrbench.paddle_parity import run_parity

        index, root, entries = build_mixed_index(tmp_path)
        responses = responses_for(entries)
        padded = {key: value + " " for key, value in responses.items()}

        result = run_parity(
            index,
            root,
            tmp_path / "out",
            levels=("words",),
            samples=3,
            transcribers={
                "paddle": _RespTranscriber(responses),
                "transformers": _RespTranscriber(padded),
            },
        )

        assert result.total == 3
        assert result.matched == 0, "a trailing space must break exact string equality"


class _RespTranscriber:
    """Minimal transcriber stub answering with a canned text per sample id."""

    def __init__(self, responses: dict[str, str]) -> None:
        self.responses = responses
        self.calls: list[Path] = []

    def transcribe(self, image_path: object) -> str:
        path = Path(image_path)  # type: ignore[arg-type]
        self.calls.append(path)
        for marker, text in self.responses.items():
            if marker in path.name:
                return text
        return ""


# ---------------------------------------------------------------------------
# 2. Per-level selection matches the repo seed convention
# ---------------------------------------------------------------------------


class TestSelection:
    def test_selection_matches_run_benchmark_seed_convention_per_level(self, tmp_path: Path):
        from htrbench.paddle_parity import run_parity

        index, root, entries = build_mixed_index(tmp_path, extras=True)
        output = tmp_path / "out"
        responses = responses_for(entries)

        result = run_parity(
            index,
            root,
            output,
            levels=("words", "lines"),
            samples=4,
            seed=42,
            transcribers={
                "paddle": _RespTranscriber(responses),
                "transformers": _RespTranscriber(responses),
            },
        )

        ids_by_level: dict[str, set[str]] = {}
        for entry in result.entries:
            ids_by_level.setdefault(entry.level, set()).add(entry.sample_id)
        for level in ("words", "lines"):
            matching = [
                entry for entry in entries if entry["level"] == level and entry["split"] == "test"
            ]
            expected = {e["sample_id"] for e in random.Random(42).sample(matching, 4)}
            assert ids_by_level.get(level) == expected, (
                f"{level} selection must be random.Random(42).sample over the "
                "test-split entries of that level"
            )
        all_ids = {entry.sample_id for entry in result.entries}
        assert "9001-L01" not in all_ids, "training-split entry must be excluded"
        assert "9002-P01" not in all_ids, "paragraphs entry must be excluded"

    def test_only_requested_levels_are_compared(self, tmp_path: Path) -> None:
        from htrbench.paddle_parity import run_parity

        index, root, entries = build_mixed_index(tmp_path)
        responses = responses_for(entries)

        result = run_parity(
            index,
            root,
            tmp_path / "out",
            levels=("words",),
            samples=3,
            transcribers={
                "paddle": _RespTranscriber(responses),
                "transformers": _RespTranscriber(responses),
            },
        )

        assert result.levels == ("words",)
        assert result.total == 3
        assert {entry.level for entry in result.entries} == {"words"}


# ---------------------------------------------------------------------------
# 3. Errors
# ---------------------------------------------------------------------------


class TestParityErrors:
    @pytest.mark.parametrize("levels", [("pages",), ("paragraphs",), ("words", "bogus")])
    def test_unsupported_level_raises_parity_error(self, tmp_path: Path, levels) -> None:
        from htrbench.paddle_parity import ParityError, run_parity

        index, root, entries = build_mixed_index(tmp_path)
        responses = responses_for(entries)

        with pytest.raises(ParityError):
            run_parity(
                index,
                root,
                tmp_path / "out",
                levels=levels,
                samples=2,
                transcribers={
                    "paddle": _RespTranscriber(responses),
                    "transformers": _RespTranscriber(responses),
                },
            )

    def test_samples_below_one_raises(self, tmp_path: Path) -> None:
        from htrbench.paddle_parity import ParityError, run_parity

        index, root, _ = build_mixed_index(tmp_path)

        with pytest.raises(ParityError):
            run_parity(index, root, tmp_path / "out", samples=0)

    def test_missing_index_raises(self, tmp_path: Path) -> None:
        from htrbench.paddle_parity import ParityError, run_parity

        _, root, _ = build_mixed_index(tmp_path)

        with pytest.raises(ParityError):
            run_parity(tmp_path / "nope.jsonl", root, tmp_path / "out")

    def test_missing_root_raises(self, tmp_path: Path) -> None:
        from htrbench.paddle_parity import ParityError, run_parity

        index, _, _ = build_mixed_index(tmp_path)

        with pytest.raises(ParityError):
            run_parity(index, tmp_path / "no-root", tmp_path / "out")


# ---------------------------------------------------------------------------
# 4. parity.json report
# ---------------------------------------------------------------------------


class TestReport:
    def test_report_records_the_full_contract(self, tmp_path: Path, monkeypatch) -> None:
        from htrbench.paddle_parity import run_parity

        import htrbench.paddle as paddle_module

        index, root, entries = build_mixed_index(tmp_path)
        output = tmp_path / "out"
        responses = responses_for(entries)
        monkeypatch.setattr(
            paddle_module,
            "_import_paddleocr",
            lambda: types.SimpleNamespace(__version__="3.5.0"),
        )

        run_parity(
            index,
            root,
            output,
            levels=("words", "lines"),
            samples=4,
            seed=42,
            device="cpu",
            checkpoint=PARITY_CHECKPOINT,
            transcribers={
                "paddle": _RespTranscriber(responses),
                "transformers": _RespTranscriber(responses),
            },
        )

        report = read_report(output)
        assert report["command"] == "paddle-parity"
        assert report["engines"] == ["paddle", "transformers"]
        assert report["levels"] == ["words", "lines"]
        assert report["device"] == "cpu"
        assert report["seed"] == 42
        assert report["samples"] == 4
        assert report["checkpoint"] == PARITY_CHECKPOINT
        assert report["paddleocr_version"] == "3.5.0"
        assert report["counts"] == {"total": 8, "matched": 8, "mismatched": 0}
        assert report["match"] is True
        assert report["by_level"] == {
            "words": {"total": 4, "matched": 4},
            "lines": {"total": 4, "matched": 4},
        }
        assert len(report["entries"]) == 8
        for entry in report["entries"]:
            assert set(entry) >= {
                "sample_id",
                "level",
                "paddle",
                "transformers",
                "match",
            }

    def test_by_level_tracks_mismatches(self, tmp_path: Path) -> None:
        from htrbench.paddle_parity import run_parity

        index, root, entries = build_mixed_index(tmp_path)
        output = tmp_path / "out"
        responses = responses_for(entries)
        victim = next(entry["sample_id"] for entry in entries if entry["level"] == "words")
        altered = dict(responses)
        altered[victim] = "outra coisa"

        run_parity(
            index,
            root,
            output,
            levels=("words", "lines"),
            samples=4,
            transcribers={
                "paddle": _RespTranscriber(responses),
                "transformers": _RespTranscriber(altered),
            },
        )

        report = read_report(output)
        assert report["by_level"]["words"] == {"total": 4, "matched": 3}
        assert report["by_level"]["lines"] == {"total": 4, "matched": 4}
        assert report["counts"] == {"total": 8, "matched": 7, "mismatched": 1}
        assert report["match"] is False


# ---------------------------------------------------------------------------
# 5. Engine building when transcribers are omitted
# ---------------------------------------------------------------------------


class TestEngineBuilding:
    def test_omitted_transcribers_build_both_engines_through_build_engine(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        from htrbench.paddle_parity import run_parity

        import htrbench.paddle as paddle_module

        calls: dict = {}
        monkeypatch.setattr(
            paddle_module, "_import_paddleocr", lambda: make_engine_recording_module(calls)
        )
        index, root, _ = build_mixed_index(tmp_path)
        output = tmp_path / "out"

        result = run_parity(
            index,
            root,
            output,
            levels=("lines",),
            samples=4,
            seed=42,
            device="cpu",
        )

        assert result.total == 4
        assert result.matched == 4
        assert sorted(calls["engines"]) == ["paddle", "transformers"], (
            "run_parity must build one recognizer-only engine per engine name"
        )
        report = read_report(output)
        assert report["match"] is True
        assert report["paddleocr_version"] == "3.5.0"
        for entry in report["entries"]:
            assert entry["paddle"] == entry["transformers"] == "FACSIMILE"


# ---------------------------------------------------------------------------
# 6. CLI: python -m htrbench paddle-parity
# ---------------------------------------------------------------------------


class TestParityCli:
    def _fake_module_dir(self, tmp_path: Path) -> Path:
        fake_dir = tmp_path / "fake-site"
        fake_dir.mkdir()
        (fake_dir / "paddleocr.py").write_text(FAKE_PARITY_PADDLEOCR_SOURCE, encoding="utf-8")
        return fake_dir

    def test_parity_cli_exits_zero_and_writes_the_report_on_full_match(
        self, tmp_path: Path
    ) -> None:
        index, root, _ = build_mixed_index(tmp_path)
        output = tmp_path / "out"

        result = run_parity_cli(
            "paddle-parity",
            "--index",
            str(index),
            "--root",
            str(root),
            "--output",
            str(output),
            "--levels",
            "words",
            "lines",
            "--samples",
            "4",
            "--seed",
            "42",
            "--device",
            "cpu",
            pythonpath=self._fake_module_dir(tmp_path),
        )

        assert result.returncode == 0, result.stderr
        combined = result.stdout + result.stderr
        assert "Traceback" not in combined

        report = read_report(output)
        assert report["command"] == "paddle-parity"
        assert report["match"] is True
        assert report["counts"] == {"total": 8, "matched": 8, "mismatched": 0}
        assert report["device"] == "cpu"
        assert len(report["entries"]) == 8

    def test_parity_cli_uses_the_default_levels(self, tmp_path: Path) -> None:
        index, root, _ = build_mixed_index(tmp_path)
        output = tmp_path / "out"

        result = run_parity_cli(
            "paddle-parity",
            "--index",
            str(index),
            "--root",
            str(root),
            "--output",
            str(output),
            "--samples",
            "3",
            pythonpath=self._fake_module_dir(tmp_path),
        )

        assert result.returncode == 0, result.stderr
        report = read_report(output)
        assert report["levels"] == ["words", "lines"]
        assert report["counts"]["total"] == 6

    def test_parity_cli_exits_nonzero_and_reports_the_mismatch(self, tmp_path: Path) -> None:
        index, root, _ = build_mixed_index(tmp_path)
        output = tmp_path / "out"

        result = run_parity_cli(
            "paddle-parity",
            "--index",
            str(index),
            "--root",
            str(root),
            "--output",
            str(output),
            "--samples",
            "3",
            pythonpath=self._fake_module_dir(tmp_path),
            env_extra={
                "PADDLEFAKE_PADDLE_TEXT": "alfa",
                "PADDLEFAKE_TRANSFORMERS_TEXT": "beta",
            },
        )

        assert result.returncode != 0, "any mismatch must make the parity smoke fail"
        combined = result.stdout + result.stderr
        assert "Traceback" not in combined

        report = read_report(output)
        assert report["match"] is False
        assert report["counts"]["mismatched"] == report["counts"]["total"] == 6
        for entry in report["entries"]:
            assert entry["match"] is False

    def test_parity_cli_rejects_an_unsupported_level_without_traceback(
        self, tmp_path: Path
    ) -> None:
        index, root, _ = build_mixed_index(tmp_path)
        output = tmp_path / "out"

        result = run_parity_cli(
            "paddle-parity",
            "--index",
            str(index),
            "--root",
            str(root),
            "--output",
            str(output),
            "--levels",
            "words",
            "bogus",
            pythonpath=self._fake_module_dir(tmp_path),
        )

        assert result.returncode != 0
        combined = result.stdout + result.stderr
        assert "Traceback" not in combined
        assert "unrecognized arguments" not in combined, (
            "the paddle-parity command must accept --levels words lines and fail "
            "on validation, not on parsing"
        )
        assert "bogus" in combined, "the error must name the unsupported level"
        assert not (output / "parity.json").exists()
