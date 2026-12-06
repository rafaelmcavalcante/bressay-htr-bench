"""Black-box tests for the configurable preprocessing stage (issue #8).

Two layers are exercised:

- Unit tests against the ``htrbench.preprocess`` public seam (``VARIANTS``,
  ``PreprocessError``, ``preprocess_image``, ``preprocess_png``,
  ``run_preprocess``, ``run_report``). These fail with ``ModuleNotFoundError``
  while the module does not exist — the expected failure for this phase.
- CLI tests running ``python -m htrbench preprocess apply|report`` as a
  subprocess (same harness as ``test_cli.py``), against a synthetic JSONL
  index built at runtime in ``tmp_path``.

Synthetic BRESSAY-like pages are drawn with numpy/cv2: a light, noisy
background with a brightness gradient, dark horizontal ruled lines ("pauta")
spanning the full width, and short dark strokes standing in for handwriting
between the lines. No network, no committed binary fixtures.
"""

import json
import math
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
import pytest
from test_cli import run_module

WIDTH, HEIGHT = 240, 80

# Rows covered by each 2px ruled line and rows carrying handwriting strokes.
# Strokes stay >= 5 rows away from any line, so legitimate line removal cannot
# erase them; only dropping the line-removal step keeps the line bands dark.
LINE_ROWS = (14, 15, 30, 31, 46, 47, 62, 63)
STROKE_ROWS = (7, 8, 22, 23, 38, 39, 54, 55, 70, 71)
LINE_BAND = sorted({r + d for r in LINE_ROWS for d in (-1, 0, 1) if 0 <= r + d < HEIGHT})

N_SAMPLES = 12
ALL_VARIANTS = ("none", "basic", "full")


# ---------------------------------------------------------------------------
# Synthetic ruled-paper builders and the JSONL index fixture
# ---------------------------------------------------------------------------


def build_ruled_page(seed: int = 1) -> np.ndarray:
    """A 240x80 grayscale page: light noisy background with a gradient, dark
    ruled lines across the full width, and dark handwriting-like strokes."""
    rng = np.random.default_rng(seed)
    gradient = np.linspace(195.0, 225.0, WIDTH)
    image = np.clip(gradient[None, :] + rng.uniform(-12.0, 12.0, (HEIGHT, WIDTH)), 0, 255)
    image = image.astype(np.uint8)
    image[LINE_ROWS, :] = (70 + rng.integers(0, 10, (len(LINE_ROWS), WIDTH))).astype(np.uint8)
    strokes = (40 + rng.integers(0, 20, (HEIGHT, WIDTH))).astype(np.uint8)
    mask = np.zeros((HEIGHT, WIDTH), dtype=bool)
    for row in STROKE_ROWS:
        mask[row, rng.random(WIDTH) < 0.35] = True
    image[mask] = strokes[mask]
    return image


def build_color_page(seed: int = 2) -> np.ndarray:
    """A textured BGR page with strongly different channel values, so that a
    silent passthrough is impossible and grayscale conversion is visible."""
    rng = np.random.default_rng(seed)
    blue = np.full((HEIGHT, WIDTH), 150.0)
    green = np.tile(np.linspace(90.0, 180.0, WIDTH), (HEIGHT, 1))
    red = np.full((HEIGHT, WIDTH), 60.0)
    noise = rng.uniform(-30.0, 30.0, (HEIGHT, WIDTH, 3))
    bgr = np.stack([blue, green, red], axis=-1) + noise
    return np.clip(bgr, 0, 255).astype(np.uint8)


def build_index(tmp_path: Path, *, extras: bool = False) -> tuple[Path, Path, list[dict]]:
    """Write a synthetic BRESSAY tree plus JSONL index; return
    (index path, dataset root, index entries).

    With ``extras`` two non-matching entries are added (one "words"-level, one
    "training"-split) that must be ignored by the default split/level filter.
    """
    root = tmp_path / "bressay"
    entries: list[dict] = []

    def add_entry(page: str, level: str, split: str, image: np.ndarray) -> dict:
        sample_id = f"{page}-{level[0].upper()}01"
        rel = f"data/{level}/{page}/{sample_id}.png"
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        assert cv2.imwrite(str(path), image)
        entry = {
            "level": level,
            "split": split,
            "page": page,
            "sample_id": sample_id,
            "image": rel,
            "text": f"texto do {sample_id}",
        }
        entries.append(entry)
        return entry

    for i in range(1, N_SAMPLES + 1):
        add_entry(f"0101-{i:03d}", "lines", "test", build_ruled_page(seed=i))
    if extras:
        add_entry("0101-090", "words", "test", build_ruled_page(seed=90))
        add_entry("0101-091", "lines", "training", build_ruled_page(seed=91))

    index_path = tmp_path / "index.jsonl"
    index_path.write_text(
        "\n".join(json.dumps(entry) for entry in entries) + "\n", encoding="utf-8"
    )
    return index_path, root, entries


def png_bytes(image: np.ndarray) -> bytes:
    ok, buffer = cv2.imencode(".png", image)
    assert ok
    return buffer.tobytes()


def read_png(data: bytes) -> np.ndarray:
    decoded = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    assert decoded is not None, "output is not a valid PNG"
    return decoded


def read_manifest(output: Path) -> dict:
    return json.loads((output / "manifest.json").read_text(encoding="utf-8"))


def is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def ink_fraction(image: np.ndarray, rows: Sequence[int]) -> float:
    """Fraction of dark pixels in the given rows, robust to the polarity of a
    binary output (polarity is decided by the whole-image median, i.e. the
    paper background)."""
    data = image.astype(np.int16)
    if float(np.median(data)) < 128.0:
        data = 255 - data
    band = data[list(rows), :]
    return float((band < 128).mean())


def run_apply(index: Path, root: Path, output: Path, *, variant: str = "basic", **flags: object):
    args = [
        "preprocess",
        "apply",
        "--index",
        str(index),
        "--root",
        str(root),
        "--output",
        str(output),
        "--variant",
        variant,
    ]
    for name, value in flags.items():
        args += [f"--{name.replace('_', '-')}", str(value)]
    return run_module(*args)


def run_report_cli(index: Path, root: Path, output: Path, **flags: object):
    args = [
        "preprocess",
        "report",
        "--index",
        str(index),
        "--root",
        str(root),
        "--output",
        str(output),
    ]
    for name, value in flags.items():
        args += [f"--{name.replace('_', '-')}", str(value)]
    return run_module(*args)


# ---------------------------------------------------------------------------
# 1. preprocess_image: variants, no-op contract, determinism, errors
# ---------------------------------------------------------------------------


class TestPreprocessImage:
    def test_variants_constant(self) -> None:
        from htrbench.preprocess import VARIANTS

        assert VARIANTS == ("none", "basic", "full")

    def test_none_returns_the_input_unchanged(self) -> None:
        from htrbench.preprocess import preprocess_image

        gray = build_ruled_page(seed=3)
        out = preprocess_image(gray, "none")

        assert out.dtype == np.uint8
        assert out.shape == gray.shape
        assert np.array_equal(out, gray)

        color = build_color_page(seed=4)
        out_color = preprocess_image(color, "none")

        assert out_color.dtype == np.uint8
        assert out_color.shape == color.shape
        assert np.array_equal(out_color, color)

    def test_invalid_variant_raises_preprocess_error(self) -> None:
        from htrbench.preprocess import PreprocessError, preprocess_image, preprocess_png

        image = build_ruled_page(seed=5)
        data = png_bytes(image)
        with pytest.raises(PreprocessError):
            preprocess_image(image, "sepiatone")
        with pytest.raises(PreprocessError):
            preprocess_png(data, "sepiatone")

    def test_basic_is_not_a_silent_noop_on_non_uniform_grayscale(self) -> None:
        from htrbench.preprocess import preprocess_image

        image = build_ruled_page(seed=6)
        out = preprocess_image(image, "basic")

        assert out.dtype == np.uint8
        assert out.shape == image.shape
        assert not np.array_equal(out, image), "basic must measurably change the image"
        mad = float(np.abs(out.astype(np.int16) - image.astype(np.int16)).mean())
        assert mad > 1.0, f"basic changed the image by only MAD={mad}"

    def test_basic_converts_color_input_to_single_channel_and_changes_it(self) -> None:
        from htrbench.preprocess import preprocess_image

        bgr = build_color_page(seed=7)
        out = preprocess_image(bgr, "basic")

        assert out.dtype == np.uint8
        assert out.ndim == 2, "basic must produce a grayscale (single-channel) image"
        plain_gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        mad = float(np.abs(out.astype(np.int16) - plain_gray.astype(np.int16)).mean())
        assert not np.array_equal(out, plain_gray), "basic must go beyond plain grayscale"
        assert mad > 1.0, f"basic differed from plain grayscale by only MAD={mad}"

    @pytest.mark.parametrize("variant", ["basic", "full"])
    def test_transformations_are_deterministic(self, variant: str) -> None:
        from htrbench.preprocess import preprocess_image

        image = build_ruled_page(seed=8)
        first = preprocess_image(image, variant)
        second = preprocess_image(image, variant)

        assert np.array_equal(first, second), f"variant {variant} is not deterministic"

    def test_full_output_is_binary_uint8(self) -> None:
        from htrbench.preprocess import preprocess_image

        image = build_ruled_page(seed=9)
        out = preprocess_image(image, "full")

        assert out.dtype == np.uint8
        assert len(np.unique(out)) <= 2, "full must return a binary image"


# ---------------------------------------------------------------------------
# 2. preprocess_png: byte-identical outputs on repeated calls
# ---------------------------------------------------------------------------


class TestPreprocessPng:
    @pytest.mark.parametrize("variant", ALL_VARIANTS)
    def test_same_input_and_variant_give_byte_identical_png(self, variant: str) -> None:
        from htrbench.preprocess import preprocess_png

        data = png_bytes(build_ruled_page(seed=10))
        first = preprocess_png(data, variant)
        second = preprocess_png(data, variant)

        assert isinstance(first, bytes)
        assert first == second, f"preprocess_png is not byte-deterministic for {variant}"

    def test_none_png_decodes_to_the_original_pixels(self) -> None:
        from htrbench.preprocess import preprocess_png

        image = build_ruled_page(seed=11)
        data = png_bytes(image)
        out = preprocess_png(data, "none")

        decoded = read_png(out)
        assert np.array_equal(decoded.squeeze(), image)


# ---------------------------------------------------------------------------
# 3. run_preprocess: result fields, outputs, selection, manifest contract
# ---------------------------------------------------------------------------


class TestRunPreprocess:
    def test_result_fields_and_transformed_pngs_are_written(self, tmp_path: Path) -> None:
        from htrbench.preprocess import run_preprocess

        index, root, entries = build_index(tmp_path)
        output = tmp_path / "prep"

        result = run_preprocess(index, root, output, variant="basic")

        assert result.variant == "basic"
        assert result.images == N_SAMPLES
        assert Path(result.output) == output
        assert is_number(result.seconds_per_image) and result.seconds_per_image > 0

        images_dir = output / "images"
        written = {path.name for path in images_dir.glob("*.png")}
        expected = {f"{entry['sample_id']}.png" for entry in entries}
        assert written == expected
        for name in written:
            read_png((images_dir / name).read_bytes())

    def test_selection_filters_split_and_level(self, tmp_path: Path) -> None:
        from htrbench.preprocess import run_preprocess

        index, root, entries = build_index(tmp_path, extras=True)
        output = tmp_path / "prep"

        result = run_preprocess(index, root, output, variant="none")
        assert result.images == N_SAMPLES
        written = {path.stem for path in (output / "images").glob("*.png")}
        assert written == {
            entry["sample_id"]
            for entry in entries
            if entry["level"] == "lines" and entry["split"] == "test"
        }
        # Both extras must be excluded, each by a different filter dimension.
        assert "0101-090-W01" not in written  # words-level, excluded by level
        assert "0101-091-L01" not in written  # training-split, excluded by split

        training_output = tmp_path / "prep-training"
        training = run_preprocess(
            index, root, training_output, variant="none", split="training", level="lines"
        )
        training_written = {path.stem for path in (training_output / "images").glob("*.png")}
        assert training_written == {"0101-091-L01"}
        assert training.images == 1  # all available filtered entries, fewer than samples=12

    def test_same_seed_selects_the_same_samples(self, tmp_path: Path) -> None:
        from htrbench.preprocess import run_preprocess

        index, root, _ = build_index(tmp_path)

        first_dir = tmp_path / "first"
        second_dir = tmp_path / "second"
        first = run_preprocess(index, root, first_dir, variant="none", samples=6, seed=42)
        second = run_preprocess(index, root, second_dir, variant="none", samples=6, seed=42)

        assert first.images == 6
        assert second.images == 6
        first_ids = {path.stem for path in (first_dir / "images").glob("*.png")}
        second_ids = {path.stem for path in (second_dir / "images").glob("*.png")}
        assert first_ids == second_ids, "same seed must select the same samples"

    def test_invalid_variant_raises_preprocess_error(self, tmp_path: Path) -> None:
        from htrbench.preprocess import PreprocessError, run_preprocess

        index, root, _ = build_index(tmp_path)
        with pytest.raises(PreprocessError):
            run_preprocess(index, root, tmp_path / "out", variant="sepiatone")

    @pytest.mark.parametrize("variant", ALL_VARIANTS)
    def test_manifest_records_the_variant_used(self, tmp_path: Path, variant: str) -> None:
        from htrbench.preprocess import run_preprocess

        index, root, _ = build_index(tmp_path)
        output = tmp_path / f"prep-{variant}"

        run_preprocess(index, root, output, variant=variant)

        manifest = read_manifest(output)
        assert manifest["command"] == "preprocess"
        assert manifest["mode"] == "apply"
        assert manifest["images"] == N_SAMPLES
        assert manifest["preprocess"]["variant"] == variant

    def test_manifest_reports_preprocess_timing_separately_from_the_model(
        self, tmp_path: Path
    ) -> None:
        from htrbench.preprocess import run_preprocess

        index, root, _ = build_index(tmp_path)
        output = tmp_path / "prep"

        run_preprocess(index, root, output, variant="basic")

        timing = read_manifest(output)["timing"]
        assert "preprocess" in timing, "preprocess timing must be its own key in timing"
        preprocess_timing = timing["preprocess"]
        for key in ("total_seconds", "seconds_per_image", "p50_seconds", "p95_seconds"):
            assert is_number(preprocess_timing[key]) and preprocess_timing[key] > 0, (
                f"timing.preprocess.{key} must be a positive number, got {preprocess_timing[key]!r}"
            )
        # Model timing is reported separately and must be the literal "N/A"
        # (never 0 or null, never an object the preprocess timing hides under).
        assert isinstance(timing["model"], str)
        assert timing["model"] == "N/A"


# ---------------------------------------------------------------------------
# 4. run_report: result fields, HTML content, manifest contract
# ---------------------------------------------------------------------------


class TestRunReport:
    def test_report_result_fields(self, tmp_path: Path) -> None:
        from htrbench.preprocess import run_report

        index, root, _ = build_index(tmp_path)
        output = tmp_path / "report-out"

        result = run_report(index, root, output)

        assert result.images == N_SAMPLES
        assert Path(result.output) == output
        assert Path(result.report) == output / "report.html"
        assert result.report.exists()
        for variant in ALL_VARIANTS:
            assert variant in result.timings
            assert is_number(result.timings[variant]) and result.timings[variant] > 0

    def test_report_html_shows_original_and_three_variants_side_by_side(
        self, tmp_path: Path
    ) -> None:
        from htrbench.preprocess import run_report

        index, root, _ = build_index(tmp_path)
        output = tmp_path / "report-out"

        result = run_report(index, root, output)
        html = result.report.read_text(encoding="utf-8")

        for header in ("Original", "Sem", "Básico", "Completo"):
            assert header in html, f"report is missing the {header!r} column header"
        # One image cell per sample per column: 12 samples x 4 columns, all
        # embedded as data URIs — not external links.
        assert html.count("data:image/png;base64,") >= 4 * N_SAMPLES, (
            "report must embed every original/variant image pair as data URIs"
        )
        assert "src=" in html

    def test_report_manifest_records_all_variants_and_per_variant_timings(
        self, tmp_path: Path
    ) -> None:
        from htrbench.preprocess import run_report

        index, root, _ = build_index(tmp_path)
        output = tmp_path / "report-out"

        run_report(index, root, output)

        manifest = read_manifest(output)
        assert manifest["command"] == "preprocess"
        assert manifest["mode"] == "report"
        assert set(manifest["preprocess"]["variants"]) >= set(ALL_VARIANTS)

        timing = manifest["timing"]
        for variant in ALL_VARIANTS:
            assert isinstance(timing[variant], dict), f"timing.{variant} must be an object"
            assert any(is_number(value) and value > 0 for value in timing[variant].values()), (
                f"timing.{variant} must contain a positive numeric measurement"
            )
        assert timing["model"] == "N/A"

    def test_report_writes_transformed_pngs_for_all_three_variants(self, tmp_path: Path) -> None:
        from htrbench.preprocess import run_report

        index, root, _ = build_index(tmp_path)
        output = tmp_path / "report-out"

        run_report(index, root, output)

        pngs = list(output.rglob("*.png"))
        assert len(pngs) >= 3 * N_SAMPLES, (
            f"report must write transformed PNGs for all three variants "
            f"(found {len(pngs)} files under {output})"
        )
        for path in pngs:
            read_png(path.read_bytes())


# ---------------------------------------------------------------------------
# 5. CLI: htrbench preprocess apply / report
# ---------------------------------------------------------------------------


class TestPreprocessCli:
    def test_top_level_help_lists_the_preprocess_subcommand(self) -> None:
        result = run_module("--help")

        assert result.returncode == 0, result.stderr
        assert "preprocess" in result.stdout

    @pytest.mark.parametrize("variant", ALL_VARIANTS)
    def test_apply_exits_zero_prints_manifest_path_and_records_variant(
        self, tmp_path: Path, variant: str
    ) -> None:
        index, root, _ = build_index(tmp_path)
        output = tmp_path / f"out-{variant}"

        result = run_apply(index, root, output, variant=variant)

        assert result.returncode == 0, result.stderr
        assert "Traceback" not in result.stdout + result.stderr
        assert "manifest.json" in result.stdout
        manifest = read_manifest(output)
        assert manifest["preprocess"]["variant"] == variant

    def test_apply_two_runs_produce_byte_identical_pngs(self, tmp_path: Path) -> None:
        index, root, _ = build_index(tmp_path)
        first_dir = tmp_path / "run-1"
        second_dir = tmp_path / "run-2"

        first = run_apply(index, root, first_dir, variant="full")
        second = run_apply(index, root, second_dir, variant="full")

        assert first.returncode == 0, first.stderr
        assert second.returncode == 0, second.stderr
        first_images = {
            path.name: path.read_bytes() for path in sorted((first_dir / "images").glob("*.png"))
        }
        second_images = {
            path.name: path.read_bytes() for path in sorted((second_dir / "images").glob("*.png"))
        }
        assert set(first_images) == set(second_images)
        assert first_images, "apply must write at least one transformed PNG"
        for name, data in first_images.items():
            assert second_images[name] == data, f"PNG {name} differs between identical runs"

    def test_report_exits_zero_prints_report_path_and_html_has_headers(
        self, tmp_path: Path
    ) -> None:
        index, root, _ = build_index(tmp_path)
        output = tmp_path / "report-out"

        result = run_report_cli(index, root, output)

        assert result.returncode == 0, result.stderr
        assert "Traceback" not in result.stdout + result.stderr
        assert "report.html" in result.stdout
        html = (output / "report.html").read_text(encoding="utf-8")
        for header in ("Original", "Sem", "Básico", "Completo"):
            assert header in html

    def test_invalid_variant_exits_non_zero_without_traceback(self, tmp_path: Path) -> None:
        index, root, _ = build_index(tmp_path)
        output = tmp_path / "out"

        result = run_apply(index, root, output, variant="sepiatone")

        assert result.returncode != 0
        combined = result.stdout + result.stderr
        assert "Traceback" not in combined
        assert "sepiatone" in combined, "the error must name the offending variant"
        assert not (output / "manifest.json").exists()

    def test_missing_index_exits_non_zero_without_traceback(self, tmp_path: Path) -> None:
        index, root, _ = build_index(tmp_path)
        ghost = tmp_path / "ghost-index.jsonl"
        output = tmp_path / "out"

        result = run_apply(ghost, root, output, variant="none")

        assert result.returncode != 0
        combined = result.stdout + result.stderr
        assert "Traceback" not in combined
        assert "ghost-index.jsonl" in combined, "the error must name the missing index"
        assert not (output / "manifest.json").exists()

    def test_missing_root_exits_non_zero_without_traceback(self, tmp_path: Path) -> None:
        index, _, _ = build_index(tmp_path)
        ghost_root = tmp_path / "ghost-root"
        output = tmp_path / "out"

        result = run_apply(index, ghost_root, output, variant="none")

        assert result.returncode != 0
        combined = result.stdout + result.stderr
        assert "Traceback" not in combined
        assert "ghost-root" in combined, "the error must name the missing dataset root"
        assert not (output / "manifest.json").exists()

    def test_missing_image_file_exits_non_zero_without_traceback(self, tmp_path: Path) -> None:
        index, root, entries = build_index(tmp_path)
        victim = root / entries[0]["image"]
        victim.unlink()
        output = tmp_path / "out"

        result = run_apply(index, root, output, variant="none")

        assert result.returncode != 0
        combined = result.stdout + result.stderr
        assert "Traceback" not in combined
        assert entries[0]["sample_id"] in combined, (
            "the error must name the sample whose image is missing"
        )
        assert not (output / "manifest.json").exists()

    def test_report_with_missing_index_exits_non_zero_without_traceback(
        self, tmp_path: Path
    ) -> None:
        index, root, _ = build_index(tmp_path)
        ghost = tmp_path / "ghost-index.jsonl"
        output = tmp_path / "out"

        result = run_report_cli(ghost, root, output)

        assert result.returncode != 0
        combined = result.stdout + result.stderr
        assert "Traceback" not in combined
        assert "ghost-index.jsonl" in combined
        assert not (output / "report.html").exists()


# ---------------------------------------------------------------------------
# 6. Critical regression: the full variant must remove the ruled lines
# ---------------------------------------------------------------------------


class TestFullVariantRemovesRuledLines:
    def test_full_removes_pauta_but_keeps_handwriting(self) -> None:
        """REGRESSION GUARD: this test fails if the full variant stops removing
        the ruled lines. The known line rows must lose their dark-line
        signature, while the handwriting strokes between the lines survive and
        the ``none`` variant leaves the page untouched."""
        from htrbench.preprocess import preprocess_image

        image = build_ruled_page(seed=12)

        lines_before = ink_fraction(image, LINE_BAND)
        strokes_before = ink_fraction(image, STROKE_ROWS)
        assert lines_before > 0.35, "fixture is broken: ruled lines are not dark"
        assert strokes_before > 0.2, "fixture is broken: handwriting strokes are not dark"

        # Control: `none` leaves the ruled lines exactly as they were.
        untouched = preprocess_image(image, "none")
        assert np.array_equal(untouched, image)
        assert ink_fraction(untouched, LINE_BAND) == lines_before

        processed = preprocess_image(image, "full")
        assert processed.dtype == np.uint8

        lines_after = ink_fraction(processed, LINE_BAND)
        strokes_after = ink_fraction(processed, STROKE_ROWS)

        assert lines_after <= 0.4 * lines_before, (
            f"REGRESSION GUARD: the full variant did not remove the ruled lines — "
            f"dark fraction on line rows went from {lines_before:.3f} to {lines_after:.3f}"
        )
        assert lines_after < 0.15, (
            f"REGRESSION GUARD: line rows are still visibly dark after 'full' "
            f"(dark fraction {lines_after:.3f})"
        )
        assert strokes_after > 0.05, (
            "the full variant erased the handwriting strokes along with the lines"
        )
