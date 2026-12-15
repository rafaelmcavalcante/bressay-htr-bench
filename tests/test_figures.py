"""Unit tests for the paper table and figure generator (issue #20)."""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml

from htrbench.figures import (
    LEVELS,
    PREPROCESS_VARIANTS,
    RESOLUTION_LEVELS,
    ZERO_SHOT_MODELS,
    FiguresError,
    build_artifacts,
    load_catalog,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
TRAINING_RUNS = (
    "ft-paddle-rec",
    "ft-qwen-4b-controlada-freeze_vit",
    "ft-qwen-4b-controlada-lora_llm",
    "ft-qwen-8b-controlada-freeze_vit",
    "ft-qwen-8b-melhor-esforco-freeze_vit",
)
QWEN_ADAPTED = (
    (
        "qwen-4b",
        "lines",
        "ft-qwen-4b-controlada-freeze_vit-eval-lines",
        "ft-qwen-4b-controlada-freeze_vit-eval-metrics",
    ),
    (
        "qwen-8b",
        "lines",
        "ft-qwen-8b-controlada-freeze_vit-eval-lines",
        "ft-qwen-8b-controlada-freeze_vit-eval-metrics",
    ),
    (
        "qwen-8b",
        "words",
        "ft-qwen-8b-melhor-esforco-freeze_vit-eval-words",
        "ft-qwen-8b-melhor-esforco-freeze_vit-eval-words-metrics",
    ),
    (
        "qwen-8b",
        "lines",
        "ft-qwen-8b-melhor-esforco-freeze_vit-eval-lines",
        "ft-qwen-8b-melhor-esforco-freeze_vit-eval-lines-metrics",
    ),
    (
        "qwen-8b",
        "paragraphs",
        "ft-qwen-8b-melhor-esforco-freeze_vit-eval-paragraphs",
        "ft-qwen-8b-melhor-esforco-freeze_vit-eval-paragraphs-metrics",
    ),
)
METRIC_NAMES = ("em", "em80", "cer", "wer", "levenshtein", "similarity")


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def metrics_map(base: float) -> dict[str, dict[str, Any]]:
    return {
        name: {
            "estimate": base + index * 0.01,
            "ci95": [base + index * 0.01 - 0.01, base + index * 0.01 + 0.01],
        }
        for index, name in enumerate(METRIC_NAMES)
    }


def make_results(tmp_path: Path) -> Path:
    results = tmp_path / "results"
    results.mkdir()
    models: dict[str, Any] = {}
    for model_index, model in enumerate(ZERO_SHOT_MODELS):
        entry: dict[str, Any] = {"checkpoint": model, "levels": {}, "runs": []}
        for level_index, level in enumerate(LEVELS):
            base = 0.2 + model_index * 0.1 + level_index * 0.03
            entry["levels"][level] = {
                "devices": {
                    "gpu": {
                        "mode": "isolated",
                        "discarded": 0,
                        "strata": {
                            "all": {
                                "samples": 100 + level_index,
                                "metrics": metrics_map(base),
                            }
                        },
                    }
                }
            }
            run_id = f"zs-v2-{model}-{level}-gpu"
            entry["runs"].append(
                {
                    "path": f"results/{run_id}",
                    "manifest": f"results/{run_id}/manifest.json",
                    "device": "gpu",
                    "config": {"level": level},
                }
            )
            write_json(
                results / run_id / "manifest.json",
                {
                    "command": "benchmark",
                    "model": model,
                    "level": level,
                    "per_1000_pages": {"usd": 1.5 + model_index + level_index * 2.0},
                },
            )
        models[model] = entry
    write_json(
        results / "zero-shot-v2" / "manifest.json",
        {"command": "evaluate", "experiment": "zero-shot", "models": models},
    )

    preprocessing = {
        "checkpoints": ["paddleocr", "qwen-4b", "qwen-8b"],
        "variants": list(PREPROCESS_VARIANTS),
        "applicable_levels": {
            "paddleocr": ["words", "lines", "paragraphs"],
            "qwen-4b": ["words", "lines"],
            "qwen-8b": ["words", "lines", "paragraphs"],
        },
        "cells": {},
    }
    for cp_index, cp in enumerate(("paddleocr", "qwen-4b", "qwen-8b")):
        cells: dict[str, Any] = {}
        for variant_index, variant in enumerate(PREPROCESS_VARIANTS):
            levels: dict[str, Any] = {}
            for level_index, level in enumerate(preprocessing["applicable_levels"][cp]):
                rel = f"ablation-runs/preprocessing/{cp}/{variant}/{level}"
                write_json(
                    results / rel / "manifest.json",
                    {"command": "benchmark", "model": cp, "level": level},
                )
                base = 0.3 + cp_index * 0.05 + variant_index * 0.04 + level_index * 0.02
                levels[level] = {
                    "manifest": f"results/{rel}/manifest.json",
                    "samples": 300 + level_index,
                    "metrics": metrics_map(base),
                    "cost_per_1000_pages": {"usd": 1.0 + cp_index + variant_index},
                }
            cells[variant] = {"checkpoint": cp, "levels": levels}
        preprocessing["cells"][cp] = cells

    resolution = {
        "checkpoints": ["qwen-4b", "qwen-8b"],
        "resolution_levels": list(RESOLUTION_LEVELS),
        "applicable_levels": {
            "qwen-4b": ["words", "lines"],
            "qwen-8b": ["words", "lines", "paragraphs"],
        },
        "cells": {},
    }
    for cp_index, cp in enumerate(("qwen-4b", "qwen-8b")):
        cells = {}
        for res_index, resolution_level in enumerate(RESOLUTION_LEVELS):
            levels = {}
            for level_index, level in enumerate(resolution["applicable_levels"][cp]):
                rel = f"ablation-runs/resolution/{cp}/{resolution_level}/{level}"
                write_json(
                    results / rel / "manifest.json",
                    {"command": "benchmark", "model": cp, "level": level},
                )
                base = 0.4 + cp_index * 0.06 + res_index * 0.05 + level_index * 0.02
                levels[level] = {
                    "manifest": f"results/{rel}/manifest.json",
                    "samples": 300 + level_index,
                    "metrics": metrics_map(base),
                    "cost_per_1000_pages": {"usd": 2.0 + res_index + cp_index},
                }
            cells[resolution_level] = {"checkpoint": cp, "levels": levels}
        resolution["cells"][cp] = cells

    points = []
    for index, (axis, cp, variant) in enumerate(
        (
            ("preprocessing", "paddleocr", "none"),
            ("preprocessing", "paddleocr", "basic"),
            ("resolution", "qwen-8b", "low"),
            ("resolution", "qwen-8b", "high"),
        )
    ):
        points.append(
            {
                "axis": axis,
                "checkpoint": cp,
                "variant": variant if axis == "preprocessing" else None,
                "resolution": variant if axis == "resolution" else None,
                "level": "words",
                "samples": 333,
                "metrics": metrics_map(0.35 + index * 0.07),
                "cost_per_1000_pages": {"usd": 1.2 + index * 3.0},
            }
        )
    write_json(
        results / "ablation-matrix" / "manifest.json",
        {
            "command": "matrix",
            "preprocessing": preprocessing,
            "resolution": resolution,
            "tradeoff": {"points": points},
        },
    )

    for index, run in enumerate(TRAINING_RUNS):
        write_json(
            results / run / "manifest.json",
            {
                "command": "train",
                "run_id": run,
                "model": "paddleocr" if "paddle" in run else "qwen",
                "checkpoint": "PP-OCRv6_medium_rec" if "paddle" in run else "Qwen/test",
            },
        )
        history = [
            {
                "epoch": epoch,
                "train_loss": 2.0 - epoch * 0.1 + index * 0.01,
                "val_loss": 1.5 - epoch * 0.05 + index * 0.01,
                "val_cer": 0.6 - epoch * 0.1 + index * 0.005,
            }
            for epoch in (1, 2)
        ]
        (results / run / "history.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in history), encoding="utf-8"
        )

    for level, aggregate in (
        ("lines", "ft-paddle-compare"),
        ("paragraphs", "ft-paddle-compare-paragraphs"),
    ):
        bench = f"ft-paddle-eval-{level}" + ("-bench" if level == "lines" else "")
        write_json(results / bench / "manifest.json", {"command": "benchmark"})
        write_json(
            results / aggregate / "manifest.json",
            {
                "command": "evaluate",
                "models": {
                    "paddleocr": {
                        "runs": [{"path": f"results/{bench}"}],
                        "levels": {
                            level: {
                                "devices": {
                                    "gpu": {
                                        "strata": {
                                            "all": {
                                                "samples": 120,
                                                "metrics": metrics_map(0.18),
                                            }
                                        }
                                    }
                                }
                            }
                        },
                    }
                },
            },
        )

    for _cp, level, run, metrics_run in QWEN_ADAPTED:
        write_json(
            results / run / "manifest.json",
            {"command": "benchmark", "model": "qwen", "level": level},
        )
        write_json(
            results / metrics_run / "manifest.json",
            {
                "command": "metrics",
                "level": level,
                "counts": {"evaluated": 100},
                "metrics": metrics_map(0.15),
            },
        )
    return results


def catalog_data() -> dict[str, Any]:
    figures = [
        {
            "id": "training-paddle",
            "title": "Treino Paddle",
            "kind": "training_curve",
            "runs": ["ft-paddle-rec"],
        },
        {
            "id": "general-metrics",
            "title": "Métricas gerais",
            "kind": "general_metrics",
            "runs": ["zero-shot-v2"],
        },
        {
            "id": "accuracy-cost",
            "title": "Acurácia x custo",
            "kind": "accuracy_cost",
            "runs": ["zero-shot-v2", "ablation-matrix"],
        },
        {
            "id": "preprocessing-effect",
            "title": "Pré-processamento",
            "kind": "preprocessing_effect",
            "runs": ["ablation-matrix"],
        },
        {
            "id": "resolution-effect",
            "title": "Resolução",
            "kind": "resolution_effect",
            "runs": ["ablation-matrix"],
        },
        {
            "id": "zero-shot-vs-adapted",
            "title": "Zero-shot x adaptado",
            "kind": "zero_shot_vs_adapted",
            "runs": ["zero-shot-v2"],
        },
    ]
    tables = [
        {
            "id": f"{figure['id']}-table",
            "title": figure["title"],
            "kind": figure["kind"],
            "runs": list(figure["runs"]),
        }
        for figure in figures
        if figure["kind"] != "training_curve"
    ]
    return {"version": 1, "figures": figures, "tables": tables}


def write_catalog(path: Path, data: dict[str, Any]) -> Path:
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


@pytest.fixture
def fixture(tmp_path: Path) -> tuple[Path, Path, Path]:
    results = make_results(tmp_path)
    catalog = write_catalog(tmp_path / "figures.yaml", catalog_data())
    return tmp_path, results, catalog


def render_pdf_differences(
    tmp_path: Path,
    results: Path,
    catalog: Path,
    mutate: Callable[[Path], None],
    *,
    figure_id: str,
    table_id: str | None,
) -> None:
    before = tmp_path / "before"
    build_artifacts(catalog, results, before)
    mutate(results)
    after = tmp_path / "after"
    build_artifacts(catalog, results, after)
    assert (before / "figures" / f"{figure_id}.pdf").read_bytes() != (
        after / "figures" / f"{figure_id}.pdf"
    ).read_bytes(), f"figure '{figure_id}' did not change when its source result changed"
    if table_id is not None:
        assert (before / "tables" / f"{table_id}.tex").read_bytes() != (
            after / "tables" / f"{table_id}.tex"
        ).read_bytes(), f"table '{table_id}' did not change when its source result changed"


def test_build_writes_every_catalog_artifact_and_provenance(
    fixture: tuple[Path, Path, Path],
) -> None:
    tmp_path, results, catalog = fixture
    output = tmp_path / "out"
    result = build_artifacts(catalog, results, output)

    assert result.figures == 6
    assert result.tables == 5
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["catalog"] == "figures.yaml"
    entries = {(item["type"], item["id"]): item for item in manifest["artifacts"]}
    assert ("figure", "training-paddle") in entries
    assert ("table", "general-metrics-table") in entries
    for spec in catalog_data()["figures"]:
        pdf = output / "figures" / f"{spec['id']}.pdf"
        wrapper = output / "figures" / f"{spec['id']}.tex"
        assert pdf.read_bytes().startswith(b"%PDF-1.4")
        wrapper_text = wrapper.read_text(encoding="utf-8")
        assert "% source-runs:" in wrapper_text
        for run in entries[("figure", spec["id"])]["source_runs"]:
            assert run in wrapper_text
        decoded_pdf = pdf.read_bytes().decode("latin-1")
        assert "source-runs:" in decoded_pdf
    for spec in catalog_data()["tables"]:
        tex = (output / "tables" / f"{spec['id']}.tex").read_text(encoding="utf-8")
        assert "% source-runs:" in tex
        assert "% Generated by" in tex


def test_two_runs_with_same_results_are_identical(
    fixture: tuple[Path, Path, Path], tmp_path: Path
) -> None:
    _, results, catalog = fixture
    first = tmp_path / "first"
    second = tmp_path / "second"
    build_artifacts(catalog, results, first)
    build_artifacts(catalog, results, second)
    first_files = sorted(path.relative_to(first) for path in first.rglob("*") if path.is_file())
    second_files = sorted(path.relative_to(second) for path in second.rglob("*") if path.is_file())
    assert first_files == second_files
    for relative in first_files:
        assert (first / relative).read_bytes() == (second / relative).read_bytes()


def test_catalog_figure_without_runs_fails(tmp_path: Path) -> None:
    data = catalog_data()
    data["figures"][1]["runs"] = []
    catalog = write_catalog(tmp_path / "figures.yaml", data)
    with pytest.raises(FiguresError, match="general-metrics.*runs"):
        load_catalog(catalog)


def test_missing_catalog_source_run_names_figure_and_run(
    fixture: tuple[Path, Path, Path],
) -> None:
    tmp_path, results, catalog = fixture
    data = catalog_data()
    data["figures"][1]["runs"] = ["missing-experiment"]
    bad_catalog = write_catalog(tmp_path / "bad.yaml", data)
    with pytest.raises(FiguresError) as error:
        build_artifacts(bad_catalog, results, tmp_path / "out")
    message = str(error.value)
    assert "general-metrics" in message
    assert "missing-experiment" in message


def test_missing_baseline_v2_fails_naming_result(
    fixture: tuple[Path, Path, Path],
) -> None:
    tmp_path, results, catalog = fixture
    (results / "zero-shot-v2" / "manifest.json").unlink()
    with pytest.raises(FiguresError) as error:
        build_artifacts(catalog, results, tmp_path / "out")
    message = str(error.value)
    assert "general-metrics" in message
    assert "zero-shot-v2" in message
    assert not (tmp_path / "out" / "figures").exists()


def test_missing_expected_internal_run_fails_without_partial_output(
    fixture: tuple[Path, Path, Path],
) -> None:
    tmp_path, results, catalog = fixture
    data = catalog_data()
    data["figures"] = [
        figure for figure in data["figures"] if figure["kind"] == "preprocessing_effect"
    ]
    data["tables"] = []
    subset_catalog = write_catalog(tmp_path / "subset.yaml", data)
    missing = results / "ablation-runs" / "preprocessing" / "paddleocr" / "none" / "words"
    (missing / "manifest.json").unlink()
    with pytest.raises(FiguresError) as error:
        build_artifacts(subset_catalog, results, tmp_path / "out")
    message = str(error.value)
    assert "preprocessing-effect" in message
    assert "ablation-runs/preprocessing/paddleocr/none/words" in message
    assert not (tmp_path / "out" / "figures").exists()


def test_training_curve_for_trocr_is_rejected(tmp_path: Path) -> None:
    results = make_results(tmp_path)
    data = catalog_data()
    data["figures"] = [
        {
            "id": "training-trocr",
            "title": "Treino TrOCR",
            "kind": "training_curve",
            "runs": ["ft-trocr"],
        }
    ]
    data["tables"] = []
    catalog = write_catalog(tmp_path / "figures.yaml", data)
    with pytest.raises(FiguresError) as error:
        build_artifacts(catalog, results, tmp_path / "out")
    message = str(error.value)
    assert "training-trocr" in message
    assert "TrOCR" in message
    assert "no training run" in message


def test_general_metrics_figure_uses_results_not_hardcoded_numbers(
    fixture: tuple[Path, Path, Path],
) -> None:
    tmp_path, results, catalog = fixture

    def mutate(root: Path) -> None:
        path = root / "zero-shot-v2" / "manifest.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        data["models"]["paddleocr"]["levels"]["words"]["devices"]["gpu"]["strata"]["all"][
            "metrics"
        ]["cer"]["estimate"] = 0.987
        write_json(path, data)

    render_pdf_differences(
        tmp_path,
        results,
        catalog,
        mutate,
        figure_id="general-metrics",
        table_id="general-metrics-table",
    )


def test_accuracy_cost_figure_uses_results_not_hardcoded_numbers(
    fixture: tuple[Path, Path, Path],
) -> None:
    tmp_path, results, catalog = fixture

    def mutate(root: Path) -> None:
        path = root / "zs-v2-paddleocr-words-gpu" / "manifest.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        data["per_1000_pages"]["usd"] = 99.0
        write_json(path, data)

    render_pdf_differences(
        tmp_path,
        results,
        catalog,
        mutate,
        figure_id="accuracy-cost",
        table_id="accuracy-cost-table",
    )


def test_preprocessing_figure_uses_results_not_hardcoded_numbers(
    fixture: tuple[Path, Path, Path],
) -> None:
    tmp_path, results, catalog = fixture

    def mutate(root: Path) -> None:
        path = root / "ablation-matrix" / "manifest.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        data["preprocessing"]["cells"]["paddleocr"]["none"]["levels"]["words"]["metrics"]["cer"][
            "estimate"
        ] = 0.987
        write_json(path, data)

    render_pdf_differences(
        tmp_path,
        results,
        catalog,
        mutate,
        figure_id="preprocessing-effect",
        table_id="preprocessing-effect-table",
    )


def test_resolution_figure_uses_results_not_hardcoded_numbers(
    fixture: tuple[Path, Path, Path],
) -> None:
    tmp_path, results, catalog = fixture

    def mutate(root: Path) -> None:
        path = root / "ablation-matrix" / "manifest.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        data["resolution"]["cells"]["qwen-4b"]["default"]["levels"]["lines"]["metrics"]["em80"][
            "estimate"
        ] = 0.987
        write_json(path, data)

    render_pdf_differences(
        tmp_path,
        results,
        catalog,
        mutate,
        figure_id="resolution-effect",
        table_id="resolution-effect-table",
    )


def test_zero_shot_vs_adapted_figure_uses_results_not_hardcoded_numbers(
    fixture: tuple[Path, Path, Path],
) -> None:
    tmp_path, results, catalog = fixture

    def mutate(root: Path) -> None:
        path = root / "ft-qwen-4b-controlada-freeze_vit-eval-metrics" / "manifest.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        data["metrics"]["cer"]["estimate"] = 0.987
        write_json(path, data)

    render_pdf_differences(
        tmp_path,
        results,
        catalog,
        mutate,
        figure_id="zero-shot-vs-adapted",
        table_id="zero-shot-vs-adapted-table",
    )


def test_training_curve_uses_history_jsonl_not_hardcoded_numbers(
    fixture: tuple[Path, Path, Path],
) -> None:
    tmp_path, results, catalog = fixture

    def mutate(root: Path) -> None:
        path = root / "ft-paddle-rec" / "history.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        rows[0]["val_cer"] = 0.987
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    render_pdf_differences(
        tmp_path,
        results,
        catalog,
        mutate,
        figure_id="training-paddle",
        table_id=None,
    )


def test_provenance_lists_every_source_run_in_text_and_manifest(
    fixture: tuple[Path, Path, Path],
) -> None:
    tmp_path, results, catalog = fixture
    output = tmp_path / "out"
    build_artifacts(catalog, results, output)
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    entry = next(item for item in manifest["artifacts"] if item["id"] == "zero-shot-vs-adapted")
    assert "zero-shot-v2" in entry["source_runs"]
    assert "ft-paddle-compare" in entry["source_runs"]
    assert "ft-qwen-4b-controlada-freeze_vit-eval-lines" in entry["source_runs"]
    assert "zs-v2-paddleocr-words-gpu" in entry["source_runs"]
    pdf_text = (output / "figures" / "zero-shot-vs-adapted.pdf").read_bytes().decode("latin-1")
    wrapper = (output / "figures" / "zero-shot-vs-adapted.tex").read_text(encoding="utf-8")
    for run in entry["source_runs"]:
        assert run in wrapper
        assert run in pdf_text


def test_cli_build_and_error_path(
    fixture: tuple[Path, Path, Path],
) -> None:
    tmp_path, results, catalog = fixture
    output = tmp_path / "cli-out"
    success = subprocess.run(
        [
            sys.executable,
            "-m",
            "htrbench",
            "figures",
            "build",
            "--catalog",
            str(catalog),
            "--results",
            str(results),
            "--output",
            str(output),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert success.returncode == 0, success.stderr
    assert "6 figures" in success.stdout
    assert "5 tables" in success.stdout

    failure = subprocess.run(
        [
            sys.executable,
            "-m",
            "htrbench",
            "figures",
            "build",
            "--catalog",
            str(tmp_path / "missing.yaml"),
            "--results",
            str(results),
            "--output",
            str(output),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert failure.returncode == 1
    assert "catalog not found" in failure.stderr
    assert "Traceback" not in failure.stderr


def test_cli_help_lists_figures_and_paper_build() -> None:
    root = subprocess.run(
        [sys.executable, "-m", "htrbench", "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert root.returncode == 0
    assert "figures" in root.stdout
    assert "paper" in root.stdout
    build_help = subprocess.run(
        [sys.executable, "-m", "htrbench", "figures", "build", "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert build_help.returncode == 0
    for flag in ("--catalog", "--results", "--output"):
        assert flag in build_help.stdout
