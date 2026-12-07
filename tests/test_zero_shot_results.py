"""Tests over the versioned zero-shot artifacts (``results/zero-shot/``).

These tests pin the published aggregate of issue #12 plus the issue #38
protocol change: PaddleOCR and TrOCR paragraph cells must be real pipeline
results (never ``N/A``), the summary gains a ``mode`` column, the Qwen
paragraph cells are re-scored with the paragraph normalization, and the
already published word/line numbers must stay exactly as they were.

They run against files committed in the repository, so they fail while the
new paragraph runs have not been generated and the aggregate has not been
regenerated — that is the expected failure for this phase.
"""

import csv
import json
import math
import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results" / "zero-shot"

METRIC_KEYS = ("em", "em80", "cer", "wer", "levenshtein", "similarity")
MODEL_ORDER = ("paddleocr", "trocr", "qwen-4b", "qwen-8b")
LEVEL_ORDER = ("words", "lines", "paragraphs")

# Already published zero-shot word/line results (issue #12). The issue #38
# regeneration must preserve them exactly.
PUBLISHED_WORDS_LINES = {
    ("paddleocr", "words", "em"): 0.241,
    ("paddleocr", "lines", "em80"): 0.346,
    ("trocr", "words", "em"): 0.046,
    ("trocr", "lines", "em80"): 0.001,
    ("qwen-4b", "words", "em"): 0.103,
    ("qwen-4b", "lines", "em80"): 0.378,
    ("qwen-8b", "words", "em"): 0.128,
    ("qwen-8b", "lines", "em80"): 0.514,
}

MAIN_PARAGRAPH_SAMPLES = 400


def read_summary() -> tuple[list[str], list[dict[str, str]]]:
    path = RESULTS_DIR / "summary.csv"
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def read_manifest() -> dict:
    return json.loads((RESULTS_DIR / "manifest.json").read_text(encoding="utf-8"))


def is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def summary_row(rows: list[dict[str, str]], model: str, level: str) -> dict[str, str]:
    matches = [row for row in rows if row["model"] == model and row["level"] == level]
    assert len(matches) == 1, f"expected exactly one {model}/{level} row, got {matches!r}"
    return matches[0]


class TestSummaryCsvArtifacts:
    def test_summary_file_exists(self) -> None:
        assert (RESULTS_DIR / "summary.csv").is_file()

    def test_summary_header_has_the_mode_column_after_level(self) -> None:
        header, _rows = read_summary()

        assert header[0] == "model"
        assert header[1] == "level"
        assert header[2] == "mode", "summary.csv must gain the 'mode' column after 'level'"
        assert header[3] == "samples"

    def test_paragraph_cells_for_paddle_and_trocr_are_real_pipeline_results(self) -> None:
        header, rows = read_summary()

        for model in ("paddleocr", "trocr"):
            row = summary_row(rows, model, "paragraphs")
            assert row["samples"] == str(MAIN_PARAGRAPH_SAMPLES)
            assert row["mode"] == "pipeline"
            for metric in METRIC_KEYS:
                assert is_number(float(row[metric])), (
                    f"{model}/paragraphs/{metric} must be a real number, got {row[metric]!r}"
                )
                assert is_number(float(row[f"{metric}_ci_low"]))
                assert is_number(float(row[f"{metric}_ci_high"]))

    def test_qwen_paragraph_cells_are_labelled_isolated(self) -> None:
        _header, rows = read_summary()

        for model in ("qwen-4b", "qwen-8b"):
            row = summary_row(rows, model, "paragraphs")
            assert row["mode"] == "isolated"
            assert row["samples"] == str(MAIN_PARAGRAPH_SAMPLES)
            for metric in METRIC_KEYS:
                assert is_number(float(row[metric]))

    def test_word_and_line_cells_keep_the_published_results(self) -> None:
        _header, rows = read_summary()

        for (model, level, metric), published in PUBLISHED_WORDS_LINES.items():
            row = summary_row(rows, model, level)
            assert float(row[metric]) == pytest.approx(published), (
                f"the published {model}/{level}/{metric} must be preserved, got {row[metric]!r}"
            )

    def test_word_and_line_cells_are_labelled_isolated(self) -> None:
        _header, rows = read_summary()

        for model in MODEL_ORDER:
            for level in ("words", "lines"):
                assert summary_row(rows, model, level)["mode"] == "isolated"


class TestManifestArtifacts:
    def test_manifest_file_exists(self) -> None:
        assert (RESULTS_DIR / "manifest.json").is_file()

    def test_paragraph_cells_are_not_na_and_carry_mode(self) -> None:
        manifest = read_manifest()

        for model in MODEL_ORDER:
            levels = manifest["models"][model]["levels"]
            entry = levels["paragraphs"]
            assert entry != "N/A", f"{model}/paragraphs must not remain N/A"
            assert entry["mode"] == ("pipeline" if model in ("paddleocr", "trocr") else "isolated")
            assert entry["samples"] == MAIN_PARAGRAPH_SAMPLES
            for metric in METRIC_KEYS:
                block = entry["metrics"][metric]
                assert is_number(block["estimate"])
                assert len(block["ci95"]) == 2
                assert all(is_number(bound) for bound in block["ci95"])

    def test_word_and_line_cells_still_carry_numeric_metrics(self) -> None:
        manifest = read_manifest()

        for model in MODEL_ORDER:
            levels = manifest["models"][model]["levels"]
            for level in ("words", "lines"):
                entry = levels[level]
                assert entry["mode"] == "isolated"
                assert entry["samples"] == 1000
                for metric in METRIC_KEYS:
                    assert is_number(entry["metrics"][metric]["estimate"])

    def test_paragraph_paired_comparisons_cover_the_six_pairs(self) -> None:
        manifest = read_manifest()

        paired = manifest["paired"]
        paragraph_pairs = {
            frozenset((entry["a"], entry["b"]))
            for entry in paired
            if entry["level"] == "paragraphs"
        }
        expected = {
            frozenset(pair)
            for i, first in enumerate(MODEL_ORDER)
            for pair in ((first, second) for second in MODEL_ORDER[i + 1 :])
        }
        assert paragraph_pairs == expected, (
            f"paragraph comparisons must cover the six model pairs, got {paragraph_pairs!r}"
        )
        for entry in paired:
            if entry["level"] == "paragraphs":
                assert is_number(entry["estimate"])
                assert all(is_number(bound) for bound in entry["ci95"])

    def test_paragraph_cells_record_the_raw_sensitivity(self) -> None:
        manifest = read_manifest()

        for model in MODEL_ORDER:
            entry = manifest["models"][model]["levels"]["paragraphs"]
            raw = entry.get("raw") or entry.get("sensitivity")
            assert isinstance(raw, dict) and raw, (
                f"{model}/paragraphs must record the raw/un-normalized sensitivity"
            )
            for metric in METRIC_KEYS:
                assert is_number(raw[metric]["estimate"]), f"{model}/raw/{metric}"

    def test_paragraph_runs_point_to_pipeline_manifests_with_provenance(self) -> None:
        manifest = read_manifest()

        for model in ("paddleocr", "trocr"):
            paragraph_runs = [
                run
                for run in manifest["models"][model]["runs"]
                if run["config"].get("level") == "paragraphs"
            ]
            assert paragraph_runs, f"{model} must list a paragraphs run"
            for run in paragraph_runs:
                assert re.fullmatch(r"[0-9a-f]{40}", str(run["commit"]))
                assert run["seed"] == 42
                assert isinstance(run["config"], dict) and run["config"]
                assert isinstance(run["hardware"], dict) and run["hardware"]

                run_manifest_path = REPO_ROOT / run["manifest"]
                assert run_manifest_path.is_file(), (
                    f"the run manifest must exist on disk: {run_manifest_path}"
                )
                run_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8"))
                assert run_manifest["mode"] == "pipeline"
                assert run_manifest["level"] == "paragraphs"

                if model == "trocr":
                    pipeline_block = run_manifest.get("pipeline")
                    assert isinstance(pipeline_block, dict)
                    assert pipeline_block.get("detector"), (
                        "the TrOCR paragraph manifest must register the detector"
                    )
                    assert "segmentation" in pipeline_block, (
                        "the TrOCR paragraph manifest must register the segmentation"
                    )
