"""Tests for the Paddle long-line diagnostic (issue #48).

Two layers:

- In-process tests of ``htrbench.paddle_long_lines.run_long_lines`` with a
  ``recognizer_factory`` injected by the test (the agreed seam), so
  ``paddleocr``/``paddlepaddle`` are never needed, download models, or touch
  the network; synthetic JSONL indexes and image trees are built at runtime in
  ``tmp_path``.
- CLI tests running ``python -m htrbench paddle-long-lines`` and
  ``python -m htrbench benchmark --input-shape`` as subprocesses with a fake
  ``paddleocr.py`` on ``PYTHONPATH`` (same harness as ``test_paddle.py``) that
  records ``TextRecognition`` constructor kwargs in a marker file.

The ``input_shape`` plumbing of ``htrbench.paddle`` (``DEFAULT_INPUT_SHAPE``,
``build_engine``, ``run_benchmark``, the training recipe) is also exercised
here because issue #48 spans both modules.
"""

import json
import os
import random
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml
from test_paddle import (
    FAKE_PADDLEOCR_SOURCE,
    FakeTranscriber,
    make_rec_only_module,
    write_cost_config,
)

REPO_ROOT = Path(__file__).resolve().parent.parent

EXPECTED_BUCKET_LABELS = ("120-139", "140-159", "160+")


# ---------------------------------------------------------------------------
# Synthetic long-line JSONL index and image tree
# ---------------------------------------------------------------------------


def write_image(path: Path, size: tuple[int, int]) -> None:
    width, height = size
    path.parent.mkdir(parents=True, exist_ok=True)
    image = np.full((height, width), 205, dtype=np.uint8)
    assert cv2.imwrite(str(path), image)


def build_long_index(
    tmp_path: Path,
    *,
    long_lengths: Sequence[int] = (130, 130, 130),
    short_count: int = 0,
    extras: bool = False,
    image_size: tuple[int, int] = (640, 80),
    long_sizes: Sequence[tuple[int, int]] | None = None,
    text_char: str | None = None,
) -> tuple[Path, Path, list[dict]]:
    """Write a synthetic BRESSAY tree plus JSONL index; return
    (index path, dataset root, index entries).

    ``long_lengths`` drives one test/lines entry per item whose ``text`` has
    exactly that many characters; ``long_sizes`` optionally overrides the
    (width, height) of each long entry's image (needed to pin the dynamic
    width derivation). ``short_count`` adds test/lines entries below the
    long-line threshold, ``extras`` adds a long training-split line and a long
    words-level entry that the selection filter must ignore. ``text_char``
    replaces the readable filler with a single repeated character (used to pin
    hand-computed CER math through the annotation cleanup unchanged).
    """
    root = tmp_path / "bressay"
    entries: list[dict] = []
    sizes = list(long_sizes) if long_sizes is not None else [image_size] * len(long_lengths)
    assert len(sizes) == len(long_lengths), "long_sizes must align with long_lengths"

    def add_entry(
        entry_level: str, entry_split: str, page: str, text: str, size: tuple[int, int]
    ) -> None:
        sample_id = f"{page}-{entry_level[0].upper()}01"
        rel = f"data/{entry_level}/{page}/{sample_id}.png"
        path = root / rel
        write_image(path, size)
        entries.append(
            {
                "level": entry_level,
                "split": entry_split,
                "page": page,
                "sample_id": sample_id,
                "image": rel,
                "text": text,
            }
        )

    for i, length in enumerate(long_lengths, start=1):
        text = text_char * length if text_char is not None else ("linha longa " * 30)[:length]
        add_entry("lines", "test", f"{i:04d}", text, sizes[i - 1])
    for i in range(1, short_count + 1):
        add_entry("lines", "test", f"9{i:03d}", "curta " * 8, image_size)
    if extras:
        add_entry("lines", "training", "9500", "x" * 130, image_size)
        add_entry("words", "test", "9501", "x" * 130, image_size)

    index_path = tmp_path / "index.jsonl"
    index_path.write_text(
        "\n".join(json.dumps(entry) for entry in entries) + "\n", encoding="utf-8"
    )
    return index_path, root, entries


# ---------------------------------------------------------------------------
# Fakes: injected recognizer factory and recording recognizers
# ---------------------------------------------------------------------------


class FakeRecognizer:
    """Injected stand-in for one PaddleOCR recognizer built for one shape."""

    def __init__(
        self,
        input_shape: tuple[int, int, int],
        responses: dict[str, str],
        default: str,
    ) -> None:
        self.input_shape = input_shape
        self.responses = responses
        self.default = default
        self.calls: list[Path] = []

    def transcribe(self, image_path: object) -> str:
        path = Path(image_path)  # type: ignore[arg-type]
        self.calls.append(path)
        for marker, text in self.responses.items():
            if marker in path.name:
                return text
        return self.default


class RecordingFactory:
    """The ``recognizer_factory`` test seam: records every ``input_shape`` it
    is called with and hands back a :class:`FakeRecognizer` for it."""

    def __init__(self, responses: dict[str, str] | None = None, *, default: str = "FACSIMILE"):
        self.responses = dict(responses or {})
        self.default = default
        self.shapes: list[tuple[int, int, int]] = []
        self.recognizers: list[FakeRecognizer] = []

    def __call__(self, *args: object, **kwargs: object) -> FakeRecognizer:
        if "input_shape" in kwargs:
            shape = kwargs["input_shape"]
        else:
            assert args, "the factory must receive the input shape"
            shape = args[0]
        assert shape is not None
        normalized = tuple(int(value) for value in shape)  # type: ignore[arg-type]
        self.shapes.append(normalized)  # type: ignore[arg-type]
        recognizer = FakeRecognizer(normalized, self.responses, self.default)  # type: ignore[arg-type]
        self.recognizers.append(recognizer)
        return recognizer

    def usage_counts(self) -> dict[tuple[int, int, int], int]:
        return {recognizer.input_shape: len(recognizer.calls) for recognizer in self.recognizers}


def run_diagnostic(
    tmp_path: Path,
    *,
    widths: Sequence[str] = ("320",),
    samples: int = 50,
    min_chars: int = 120,
    seed: int = 42,
    checkpoint: str = "PP-OCRv6_medium_rec",
    factory: RecordingFactory | None = None,
    name: str = "out",
    **index_kwargs: object,
):
    """Build the synthetic index and run ``run_long_lines`` with an injected
    factory; return (result, output dir, index entries, factory)."""
    from htrbench.paddle_long_lines import run_long_lines

    index, root, entries = build_long_index(tmp_path, **index_kwargs)  # type: ignore[arg-type]
    output = tmp_path / name
    if factory is None:
        factory = RecordingFactory()
    result = run_long_lines(
        index,
        root,
        output,
        widths=tuple(widths),  # type: ignore[arg-type]
        samples=samples,
        min_chars=min_chars,
        seed=seed,
        device="cpu",
        checkpoint=checkpoint,
        recognizer_factory=factory,
    )
    return result, output, entries, factory


def read_report(output: Path) -> dict:
    return json.loads((output / "report.json").read_text(encoding="utf-8"))


def read_report_strict(output: Path) -> dict:
    """Parse report.json rejecting NaN/Infinity, which strict JSON forbids."""

    def reject_constant(value: str) -> float:
        raise AssertionError(f"report.json must be strict JSON; found {value!r}")

    text = (output / "report.json").read_text(encoding="utf-8")
    return json.loads(text, parse_constant=reject_constant)


def bucket_labels_of(buckets: object) -> list[str]:
    """Extract the bucket labels regardless of the concrete representation."""
    labels = []
    for bucket in buckets:  # type: ignore[union-attr]
        if isinstance(bucket, str):
            labels.append(bucket)
        elif isinstance(bucket, dict):
            labels.append(str(bucket["label"]))
        else:
            labels.append(str(bucket.label))
    return labels


def bucket_bounds_of(report: dict) -> dict[str, tuple[object, object]]:
    """Extract label -> (min, max) from report["buckets"], tolerating a
    mapping or a list of label/min/max records."""
    raw = report["buckets"]
    if isinstance(raw, dict):
        return {str(label): (info.get("min"), info.get("max")) for label, info in raw.items()}
    bounds: dict[str, tuple[object, object]] = {}
    for bucket in raw:
        if isinstance(bucket, dict):
            bounds[str(bucket["label"])] = (bucket.get("min"), bucket.get("max"))
        else:
            bounds[str(bucket[0])] = (bucket[1], bucket[2])
    return bounds


def assert_no_artifacts(output: Path) -> None:
    assert not (output / "report.json").exists(), "no artifact may be written on failure"
    assert not (output / "report.md").exists(), "no artifact may be written on failure"


# ---------------------------------------------------------------------------
# Subprocess harness (same style as test_paddle.py / test_cli.py)
# ---------------------------------------------------------------------------


def run_cli(
    *args: str,
    pythonpath: Path | None = None,
    env_extra: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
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


def fake_module_dir(tmp_path: Path) -> Path:
    fake_dir = tmp_path / "fake-site"
    fake_dir.mkdir(exist_ok=True)
    (fake_dir / "paddleocr.py").write_text(FAKE_PADDLEOCR_SOURCE, encoding="utf-8")
    return fake_dir


def marker_records(marker: Path) -> list[dict]:
    return [
        json.loads(line) for line in marker.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def write_v1_sentinels(tmp_path: Path) -> dict[Path, bytes]:
    """Create an unrelated v1 results tree that the diagnostic must not touch."""
    base = tmp_path / "results-v1" / "benchmark"
    base.mkdir(parents=True)
    files = {
        base / "manifest.json": b'{"sentinel": "v1-manifest"}\n',
        base / "predictions.parquet": b"SENTINEL-PARQUET",
    }
    for path, payload in files.items():
        path.write_bytes(payload)
    return files


# ---------------------------------------------------------------------------
# 1. Module contract: constants and result dataclass
# ---------------------------------------------------------------------------


class TestModuleContract:
    def test_default_widths_are_the_four_agreed_labels(self) -> None:
        from htrbench.paddle_long_lines import DEFAULT_WIDTHS

        assert DEFAULT_WIDTHS == ("320", "640", "1280", "dynamic")

    def test_size_buckets_are_the_three_fixed_long_line_ranges(self) -> None:
        from htrbench.paddle_long_lines import SIZE_BUCKETS

        assert tuple(bucket_labels_of(SIZE_BUCKETS)) == EXPECTED_BUCKET_LABELS

    def test_long_line_error_is_an_exception(self) -> None:
        from htrbench.paddle_long_lines import LongLineError

        assert issubclass(LongLineError, Exception)

    def test_result_exposes_widths_samples_and_artifact_paths(self, tmp_path: Path) -> None:
        from htrbench.paddle_long_lines import LongLineResult

        output = tmp_path / "out"
        result, _output, _entries, _factory = run_diagnostic(tmp_path, widths=("320",), name="out")

        assert isinstance(result, LongLineResult)
        assert result.widths == ("320",)
        assert result.samples == 3
        assert Path(result.output) == output
        assert Path(result.report) == output / "report.json"
        assert Path(result.report_markdown) == output / "report.md"
        assert result.report.exists()
        assert result.report_markdown.exists()


# ---------------------------------------------------------------------------
# 2. Selection semantics
# ---------------------------------------------------------------------------


class TestSelection:
    def test_only_long_test_split_lines_are_selected(self, tmp_path: Path) -> None:
        _result, output, _entries, _factory = run_diagnostic(
            tmp_path, long_lengths=(130, 145, 165), short_count=2, extras=True
        )

        report = read_report(output)
        selected = {entry["sample_id"] for entry in report["results"]["320"]["entries"]}
        assert selected == {"0001-L01", "0002-L01", "0003-L01"}
        assert "9500-L01" not in selected, "training-split long line must be excluded"
        assert "9501-W01" not in selected, "words-level long entry must be excluded"

    def test_selection_matches_the_repo_seed_convention_and_is_deterministic(
        self, tmp_path: Path
    ) -> None:
        long_lengths = tuple(130 for _ in range(10))
        index, root, entries = build_long_index(tmp_path, long_lengths=long_lengths)
        pool = [
            entry["sample_id"]
            for entry in entries
            if entry["level"] == "lines" and entry["split"] == "test" and len(entry["text"]) >= 120
        ]
        expected = set(random.Random(42).sample(pool, 6))

        from htrbench.paddle_long_lines import run_long_lines

        selected_per_run: list[set[str]] = []
        for name in ("first", "second"):
            factory = RecordingFactory()
            run_long_lines(
                index,
                root,
                tmp_path / name,
                widths=("320",),
                samples=6,
                seed=42,
                recognizer_factory=factory,
            )
            report = read_report(tmp_path / name)
            selected_per_run.append(
                {entry["sample_id"] for entry in report["results"]["320"]["entries"]}
            )

        assert selected_per_run[0] == expected, (
            "the diagnostic must sample like random.Random(seed).sample over the "
            "long test-split lines, as paddle._select_entries does"
        )
        assert selected_per_run[0] == selected_per_run[1], (
            "the same seed must select the same samples across runs"
        )

    def test_fewer_long_lines_than_samples_uses_all_of_them(self, tmp_path: Path) -> None:
        result, output, _entries, _factory = run_diagnostic(
            tmp_path, long_lengths=(130, 140, 165), samples=50
        )

        assert result.samples == 3
        report = read_report(output)
        assert report["results"]["320"]["count"] == 3
        assert len(report["results"]["320"]["entries"]) == 3

    def test_zero_long_lines_raises_long_line_error_without_artifacts(self, tmp_path: Path) -> None:
        from htrbench.paddle_long_lines import LongLineError

        output = tmp_path / "out"
        with pytest.raises(LongLineError):
            run_diagnostic(tmp_path, long_lengths=(), short_count=3, name="out")

        assert_no_artifacts(output)


# ---------------------------------------------------------------------------
# 3. Width semantics: numeric and dynamic
# ---------------------------------------------------------------------------


class TestWidthSemantics:
    def test_numeric_widths_build_one_recognizer_each_with_the_expected_shape(
        self, tmp_path: Path
    ) -> None:
        result, _output, entries, factory = run_diagnostic(tmp_path, widths=("320", "640"))

        assert result.widths == ("320", "640")
        assert sorted(factory.shapes) == [(3, 48, 320), (3, 48, 640)], (
            "each numeric width must build exactly one recognizer with input_shape = (3, 48, width)"
        )
        assert set(factory.usage_counts().values()) == {3}, (
            "every sample must be transcribed once per width"
        )
        # every recognizer must see the same three images
        image_paths = [
            {Path(call).resolve() for call in recognizer.calls}
            for recognizer in factory.recognizers
        ]
        assert image_paths[0] == image_paths[1]
        assert len(image_paths[0]) == 3

    def test_dynamic_width_derives_per_image_and_rounds_to_a_multiple_of_32(
        self, tmp_path: Path
    ) -> None:
        # derived width = clamp(next multiple of 32 >= ceil(48 * w / h), 320, 1280)
        # (640, 80)  -> ceil(384.0) = 384  -> 384
        # (512, 64)  -> ceil(384.0) = 384  -> 384   (same width, one recognizer)
        # (1280, 48) -> ceil(1280.0) = 1280 -> 1280
        # (300, 80)  -> ceil(180.0) = 180  -> 192  -> clamped to 320
        # (2000, 80) -> ceil(1200.0) = 1200 -> 1216 (rounded up, inside the clamp)
        sizes = [(640, 80), (512, 64), (1280, 48), (300, 80), (2000, 80)]
        derived = [384, 384, 1280, 320, 1216]

        _result, output, entries, factory = run_diagnostic(
            tmp_path, widths=("dynamic",), long_lengths=(130,) * 5, long_sizes=sizes
        )

        assert sorted(factory.shapes) == [
            (3, 48, 320),
            (3, 48, 384),
            (3, 48, 1216),
            (3, 48, 1280),
        ], "dynamic must build one recognizer per distinct derived width"
        assert factory.usage_counts() == {
            (3, 48, 320): 1,
            (3, 48, 384): 2,
            (3, 48, 1216): 1,
            (3, 48, 1280): 1,
        }, "the recognizer of a derived width must be reused for every image with it"

        expected_shape_by_id = {
            entry["sample_id"]: [3, 48, width]
            for entry, width in zip(entries, derived, strict=True)
        }
        report = read_report(output)
        for entry in report["results"]["dynamic"]["entries"]:
            assert list(entry["input_shape"]) == expected_shape_by_id[entry["sample_id"]], (
                "each entry must record the derived input_shape actually used"
            )

    def test_numeric_and_dynamic_are_separate_report_entries(self, tmp_path: Path) -> None:
        _result, output, _entries, factory = run_diagnostic(
            tmp_path,
            widths=("320", "dynamic"),
            long_lengths=(130, 130),
            long_sizes=[(640, 80), (640, 80)],
        )

        report = read_report(output)
        assert set(report["results"]) == {"320", "dynamic"}

        numeric_shapes = {
            tuple(entry["input_shape"]) for entry in report["results"]["320"]["entries"]
        }
        dynamic_shapes = {
            tuple(entry["input_shape"]) for entry in report["results"]["dynamic"]["entries"]
        }
        assert numeric_shapes == {(3, 48, 320)}
        assert dynamic_shapes == {(3, 48, 384)}, (
            "the dynamic width of a 640x80 image is 384, independent of the numeric 320"
        )
        assert sorted(factory.shapes) == [(3, 48, 320), (3, 48, 384)]

    @pytest.mark.parametrize("width", ["0", "-320", "abc", "64.5", ""])
    def test_invalid_width_raises_before_any_work_or_artifact(
        self, tmp_path: Path, width: str
    ) -> None:
        from htrbench.paddle_long_lines import LongLineError

        factory = RecordingFactory()
        output = tmp_path / "out"
        with pytest.raises(LongLineError):
            run_diagnostic(tmp_path, widths=(width,), factory=factory, name="out")

        assert_no_artifacts(output)
        assert factory.shapes == [], "no recognizer may be built for an invalid width"

    def test_empty_width_list_raises_long_line_error(self, tmp_path: Path) -> None:
        from htrbench.paddle_long_lines import LongLineError

        output = tmp_path / "out"
        with pytest.raises(LongLineError):
            run_diagnostic(tmp_path, widths=(), name="out")

        assert_no_artifacts(output)


# ---------------------------------------------------------------------------
# 4. Failure cases: clear LongLineError and no artifacts
# ---------------------------------------------------------------------------


class TestFailureCases:
    def test_missing_index_raises(self, tmp_path: Path) -> None:
        from htrbench.paddle_long_lines import LongLineError, run_long_lines

        root = tmp_path / "bressay"
        root.mkdir()
        output = tmp_path / "out"

        with pytest.raises(LongLineError):
            run_long_lines(
                tmp_path / "nope.jsonl",
                root,
                output,
                recognizer_factory=RecordingFactory(),
            )

        assert_no_artifacts(output)

    def test_missing_dataset_root_raises(self, tmp_path: Path) -> None:
        from htrbench.paddle_long_lines import LongLineError, run_long_lines

        index, _root, _entries = build_long_index(tmp_path)
        output = tmp_path / "out"

        with pytest.raises(LongLineError):
            run_long_lines(
                index,
                tmp_path / "no-root",
                output,
                recognizer_factory=RecordingFactory(),
            )

        assert_no_artifacts(output)

    @pytest.mark.parametrize("samples", [0, -3])
    def test_non_positive_samples_raises(self, tmp_path: Path, samples: int) -> None:
        from htrbench.paddle_long_lines import LongLineError

        output = tmp_path / "out"
        with pytest.raises(LongLineError):
            run_diagnostic(tmp_path, samples=samples, name="out")

        assert_no_artifacts(output)

    @pytest.mark.parametrize("min_chars", [0, -1])
    def test_min_chars_below_one_raises(self, tmp_path: Path, min_chars: int) -> None:
        from htrbench.paddle_long_lines import LongLineError

        output = tmp_path / "out"
        with pytest.raises(LongLineError):
            run_diagnostic(tmp_path, min_chars=min_chars, name="out")

        assert_no_artifacts(output)


# ---------------------------------------------------------------------------
# 5. report.json contract
# ---------------------------------------------------------------------------


class TestReportJson:
    def test_report_records_the_full_top_level_contract(self, tmp_path: Path) -> None:
        _result, output, _entries, _factory = run_diagnostic(
            tmp_path,
            widths=("320", "640"),
            checkpoint="PP-OCRv6_medium_rec",
        )

        report = read_report(output)
        assert report["command"] == "paddle-long-lines"
        assert report["engine"] == "transformers", (
            "the diagnostic must always run on the transformers engine"
        )
        assert report["checkpoint"] == "PP-OCRv6_medium_rec"
        assert report["device"] == "cpu"
        assert report["seed"] == 42
        assert report["min_chars"] == 120
        assert report["samples"] == 3
        assert report["widths"] == ["320", "640"]
        assert sorted(bucket_labels_of(report["buckets"])) == sorted(EXPECTED_BUCKET_LABELS)
        assert bucket_bounds_of(report) == {
            "120-139": (120, 139),
            "140-159": (140, 159),
            "160+": (160, None),
        }
        assert set(report["results"]) == {"320", "640"}

    def test_report_is_valid_strict_json_without_nan_or_infinity(self, tmp_path: Path) -> None:
        _result, output, _entries, _factory = run_diagnostic(tmp_path, widths=("320",))

        report = read_report_strict(output)
        assert report["command"] == "paddle-long-lines"

    def test_results_carry_bucket_statistics_and_auditable_entries(self, tmp_path: Path) -> None:
        _result, output, _entries, _factory = run_diagnostic(
            tmp_path, widths=("320", "640"), long_lengths=(130, 130, 130)
        )

        report = read_report(output)
        for width in ("320", "640"):
            section = report["results"][width]
            assert section["count"] == 3
            for key in (
                "cer_median",
                "cer_mean",
                "prediction_ratio_median",
                "prediction_ratio_mean",
            ):
                assert isinstance(section[key], (int, float)), f"results[{width}][{key}] missing"
            assert set(section["buckets"]) == set(EXPECTED_BUCKET_LABELS)
            entries = section["entries"]
            assert len(entries) == 3
            for entry in entries:
                assert set(entry) >= {
                    "sample_id",
                    "reference",
                    "prediction",
                    "cer",
                    "prediction_ratio",
                    "input_shape",
                }
                assert list(entry["input_shape"]) == [3, 48, int(width)]
                assert entry["prediction_ratio"] == pytest.approx(
                    len(entry["prediction"]) / len(entry["reference"])
                ), "the ratio must be len(prediction) / len(reference)"

    def test_median_and_mean_math_is_pinned_with_hand_computed_values(self, tmp_path: Path) -> None:
        # 4 references of 130 chars ("x" * 130) in bucket 120-139; each
        # prediction replaces k leading chars by "y", so CER = k / 130.
        lengths = (130, 130, 130, 130)
        ks = (13, 26, 39, 117)  # CERs 0.1, 0.2, 0.3, 0.9
        index, root, entries = build_long_index(tmp_path, long_lengths=lengths, text_char="x")
        responses = {
            entry["sample_id"]: "y" * k + "x" * (130 - k)
            for entry, k in zip(entries, ks, strict=True)
        }
        factory = RecordingFactory(responses)

        from htrbench.paddle_long_lines import run_long_lines

        run_long_lines(
            index,
            root,
            tmp_path / "out",
            widths=("320",),
            samples=4,
            recognizer_factory=factory,
        )

        report = read_report(tmp_path / "out")
        section = report["results"]["320"]
        assert section["count"] == 4
        # median of [0.1, 0.2, 0.3, 0.9] splits the even count evenly: 0.25
        assert section["cer_median"] == pytest.approx(0.25)
        # a lower-median implementation would give 0.2; mean is 0.375
        assert section["cer_mean"] == pytest.approx(0.375)
        assert section["prediction_ratio_median"] == pytest.approx(1.0)
        assert section["prediction_ratio_mean"] == pytest.approx(1.0)

        per_entry = {entry["sample_id"]: entry for entry in section["entries"]}
        for entry, k in zip(entries, ks, strict=True):
            assert per_entry[entry["sample_id"]]["cer"] == pytest.approx(k / 130)

        bucket = section["buckets"]["120-139"]
        assert bucket["cer_median"] == pytest.approx(0.25)
        assert bucket["cer_mean"] == pytest.approx(0.375)

    def test_bucket_statistics_are_scoped_and_empty_buckets_are_null(self, tmp_path: Path) -> None:
        # one sample per bucket; each prediction swaps one char, CER = 1/length
        lengths = (125, 145, 161)
        index, root, entries = build_long_index(tmp_path, long_lengths=lengths, text_char="x")
        responses = {entry["sample_id"]: "y" + entry["text"][1:] for entry in entries}
        factory = RecordingFactory(responses)

        from htrbench.paddle_long_lines import run_long_lines

        run_long_lines(
            index,
            root,
            tmp_path / "out",
            widths=("320",),
            samples=3,
            recognizer_factory=factory,
        )

        report = read_report(tmp_path / "out")
        section = report["results"]["320"]
        assert section["buckets"]["120-139"]["cer_median"] == pytest.approx(1 / 125)
        assert section["buckets"]["140-159"]["cer_median"] == pytest.approx(1 / 145)
        assert section["buckets"]["160+"]["cer_median"] == pytest.approx(1 / 161)

    def test_empty_buckets_are_null_not_nan(self, tmp_path: Path) -> None:
        # all references fall in 120-139, so the other two buckets are empty
        _result, output, _entries, _factory = run_diagnostic(
            tmp_path, widths=("320",), long_lengths=(130, 130, 130, 130)
        )

        report = read_report_strict(output)
        buckets = report["results"]["320"]["buckets"]
        assert buckets["140-159"] is None
        assert buckets["160+"] is None
        assert buckets["120-139"] is not None

    def test_checkpoint_and_device_are_echoed_from_the_call(self, tmp_path: Path) -> None:
        _result, output, _entries, _factory = run_diagnostic(
            tmp_path, widths=("320",), checkpoint="CUSTOM-REC"
        )

        report = read_report(output)
        assert report["checkpoint"] == "CUSTOM-REC"
        assert report["device"] == "cpu"


# ---------------------------------------------------------------------------
# 6. report.md contract
# ---------------------------------------------------------------------------


class TestReportMarkdown:
    def test_markdown_table_has_the_agreed_portuguese_header(self, tmp_path: Path) -> None:
        _result, output, _entries, _factory = run_diagnostic(tmp_path, widths=("320",))

        markdown = (output / "report.md").read_text(encoding="utf-8")
        for label in ("Largura", "Faixa", "n", "CER mediana", "Razão mediana"):
            assert label in markdown, f"the report.md table header must name {label!r}"

    def test_every_width_and_bucket_combination_appears(self, tmp_path: Path) -> None:
        _result, output, _entries, _factory = run_diagnostic(
            tmp_path,
            widths=("320", "dynamic"),
            long_lengths=(125, 145, 161),
        )

        markdown = (output / "report.md").read_text(encoding="utf-8")
        lines = markdown.splitlines()
        for width in ("320", "dynamic"):
            for bucket in EXPECTED_BUCKET_LABELS:
                assert any(width in line and bucket in line for line in lines), (
                    f"report.md must show the {width} x {bucket} combination"
                )


# ---------------------------------------------------------------------------
# 7. htrbench.paddle input_shape plumbing
# ---------------------------------------------------------------------------


class TestPaddleInputShape:
    def test_default_input_shape_constant(self) -> None:
        from htrbench.paddle import DEFAULT_INPUT_SHAPE

        assert DEFAULT_INPUT_SHAPE == (3, 48, 320)

    def test_build_engine_forwards_input_shape_to_the_recognizer(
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
            input_shape=(3, 48, 640),
        )
        assert engine.mode == "rec"
        assert calls["recognizer_kwargs"].get("input_shape") == (3, 48, 640), (
            "build_engine must forward input_shape unchanged to TextRecognition"
        )

        default_engine = paddle_module.build_engine(
            "lines",
            checkpoint="PP-OCRv6_medium_rec",
            pipeline=False,
            device="cpu",
        )
        assert default_engine.mode == "rec", (
            "the default must still not require the caller to pass input_shape"
        )

    def test_run_benchmark_records_the_used_input_shape_in_the_manifest(
        self, tmp_path: Path
    ) -> None:
        from htrbench.paddle import run_benchmark

        index, root, _entries = build_long_index(tmp_path, long_lengths=(130,))
        cost_path = write_cost_config(tmp_path / "custo.yaml")

        run_benchmark(
            index,
            root,
            tmp_path / "default",
            samples=1,
            device="cpu",
            cost_config=cost_path,
            transcriber=FakeTranscriber(),
        )
        default_manifest = json.loads(
            (tmp_path / "default" / "manifest.json").read_text(encoding="utf-8")
        )
        assert default_manifest["input_shape"] == [3, 48, 320], (
            "the manifest must record the input shape at top level as a JSON list"
        )
        assert default_manifest["config"]["input_shape"] == [3, 48, 320]

        run_benchmark(
            index,
            root,
            tmp_path / "override",
            samples=1,
            device="cpu",
            cost_config=cost_path,
            transcriber=FakeTranscriber(),
            input_shape=(3, 48, 640),
        )
        override_manifest = json.loads(
            (tmp_path / "override" / "manifest.json").read_text(encoding="utf-8")
        )
        assert override_manifest["input_shape"] == [3, 48, 640]
        assert override_manifest["config"]["input_shape"] == [3, 48, 640]

    def test_training_recipe_input_shape_matches_the_inference_default(self) -> None:
        from htrbench.paddle import DEFAULT_INPUT_SHAPE

        recipe_path = REPO_ROOT / "configs" / "treino" / "paddle_rec.yaml"
        recipe = yaml.safe_load(recipe_path.read_text(encoding="utf-8"))
        assert recipe["training"]["input_shape"] == list(DEFAULT_INPUT_SHAPE), (
            "the registered training recipe must stay aligned with the inference "
            "input_shape default"
        )


# ---------------------------------------------------------------------------
# 8. CLI: python -m htrbench benchmark --input-shape
# ---------------------------------------------------------------------------


class TestBenchmarkCliInputShape:
    def test_input_shape_flag_records_the_override_in_the_manifest(self, tmp_path: Path) -> None:
        index, root, _entries = build_long_index(tmp_path, long_lengths=(130, 130, 130))
        cost_path = write_cost_config(tmp_path / "custo.yaml")
        output = tmp_path / "out"

        result = run_cli(
            "benchmark",
            "--model",
            "paddleocr",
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
            "--device",
            "cpu",
            "--cost-config",
            str(cost_path),
            "--input-shape",
            "3",
            "48",
            "640",
            pythonpath=fake_module_dir(tmp_path),
        )

        assert result.returncode == 0, result.stderr
        combined = result.stdout + result.stderr
        assert "Traceback" not in combined
        manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["input_shape"] == [3, 48, 640], (
            "an explicit --input-shape override must be reflected in the manifest"
        )
        assert manifest["config"]["input_shape"] == [3, 48, 640]

    def test_benchmark_without_the_flag_keeps_the_default_shape(self, tmp_path: Path) -> None:
        index, root, _entries = build_long_index(tmp_path, long_lengths=(130,))
        cost_path = write_cost_config(tmp_path / "custo.yaml")
        output = tmp_path / "out"

        result = run_cli(
            "benchmark",
            "--model",
            "paddleocr",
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
            "--device",
            "cpu",
            "--cost-config",
            str(cost_path),
            pythonpath=fake_module_dir(tmp_path),
        )

        assert result.returncode == 0, result.stderr
        manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["input_shape"] == [3, 48, 320]

    @pytest.mark.parametrize("model", ["trocr", "qwen"])
    def test_input_shape_flag_is_rejected_for_non_paddle_models(
        self, tmp_path: Path, model: str
    ) -> None:
        index, root, _entries = build_long_index(tmp_path, long_lengths=(130,))
        output = tmp_path / "out"

        result = run_cli(
            "benchmark",
            "--model",
            model,
            "--index",
            str(index),
            "--root",
            str(root),
            "--output",
            str(output),
            "--input-shape",
            "3",
            "48",
            "640",
        )

        assert result.returncode != 0
        combined = result.stdout + result.stderr
        assert "Traceback" not in combined
        assert "unrecognized arguments" not in combined, (
            "the benchmark command must accept --input-shape and reject it in "
            "validation for non-paddle models, not fail on parsing"
        )
        assert "--input-shape" in combined, "the error must name the rejected flag"


# ---------------------------------------------------------------------------
# 9. CLI: python -m htrbench paddle-long-lines
# ---------------------------------------------------------------------------


class TestLongLinesCli:
    def test_cli_exits_zero_prints_summary_and_records_transformers_shapes(
        self, tmp_path: Path
    ) -> None:
        index, root, _entries = build_long_index(tmp_path, long_lengths=(130, 130, 130))
        output = tmp_path / "diag"
        marker = tmp_path / "marker.jsonl"
        sentinels = write_v1_sentinels(tmp_path)

        result = run_cli(
            "paddle-long-lines",
            "--index",
            str(index),
            "--root",
            str(root),
            "--output",
            str(output),
            "--samples",
            "3",
            "--device",
            "cpu",
            pythonpath=fake_module_dir(tmp_path),
            env_extra={"PADDLEFAKE_MARKER": str(marker)},
        )

        assert result.returncode == 0, result.stderr
        combined = result.stdout + result.stderr
        assert "Traceback" not in combined
        assert "report.json" in combined, "the summary must name the report.json artifact"

        report = read_report(output)
        assert report["command"] == "paddle-long-lines"
        assert report["engine"] == "transformers"
        assert report["widths"] == ["320", "640", "1280", "dynamic"]
        assert (output / "report.md").exists()

        assert marker.exists(), "the fake paddleocr recognizer was never constructed"
        records = marker_records(marker)
        classes = {record["class"] for record in records}
        assert classes == {"TextRecognition"}, (
            f"only the recognizer may be constructed; got {sorted(classes)}"
        )
        kwargs_list = [record["kwargs"] for record in records]
        assert all(kwargs.get("engine") == "transformers" for kwargs in kwargs_list), (
            "every recognizer must be built with the transformers engine"
        )
        shapes = {kwargs.get("input_shape") for kwargs in kwargs_list}
        assert {
            "(3, 48, 320)",
            "(3, 48, 640)",
            "(3, 48, 1280)",
            "(3, 48, 384)",
        } <= shapes, (
            "the numeric widths and the dynamic width of the 640x80 fixture "
            f"images must appear as recorded input shapes; got {sorted(shapes)}"
        )

        for path, payload in sentinels.items():
            assert path.read_bytes() == payload, (
                "the diagnostic must not touch anything outside --output"
            )

    def test_cli_honors_widths_samples_and_checkpoint(self, tmp_path: Path) -> None:
        index, root, _entries = build_long_index(tmp_path, long_lengths=(130, 130, 130))
        output = tmp_path / "diag"
        marker = tmp_path / "marker.jsonl"

        result = run_cli(
            "paddle-long-lines",
            "--index",
            str(index),
            "--root",
            str(root),
            "--output",
            str(output),
            "--widths",
            "320",
            "--samples",
            "2",
            "--min-chars",
            "120",
            "--seed",
            "42",
            "--checkpoint",
            "CUSTOM-REC",
            pythonpath=fake_module_dir(tmp_path),
            env_extra={"PADDLEFAKE_MARKER": str(marker)},
        )

        assert result.returncode == 0, result.stderr
        report = read_report(output)
        assert report["widths"] == ["320"]
        assert report["results"]["320"]["count"] == 2
        assert report["checkpoint"] == "CUSTOM-REC"
        shapes = {record["kwargs"].get("input_shape") for record in marker_records(marker)}
        assert shapes == {"(3, 48, 320)"}

    def test_cli_invalid_width_exits_non_zero_without_report(self, tmp_path: Path) -> None:
        index, root, _entries = build_long_index(tmp_path, long_lengths=(130,))
        output = tmp_path / "diag"

        result = run_cli(
            "paddle-long-lines",
            "--index",
            str(index),
            "--root",
            str(root),
            "--output",
            str(output),
            "--widths",
            "bogus",
            pythonpath=fake_module_dir(tmp_path),
        )

        assert result.returncode != 0
        combined = result.stdout + result.stderr
        assert "Traceback" not in combined
        assert "bogus" in combined, "the error must name the invalid width"
        assert not (output / "report.json").exists()
        assert not (output / "report.md").exists()
