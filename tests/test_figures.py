"""Unit tests for the paper table and figure generator (issue #20)."""

from __future__ import annotations

import json
import re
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


# ---------------------------------------------------------------------------
# Print legibility contract (issue #78)
# ---------------------------------------------------------------------------


def _decode_pdf_text(raw: str) -> str:
    out = bytearray()
    index = 0
    while index < len(raw):
        char = raw[index]
        if char != "\\":
            out.extend(char.encode("latin-1"))
            index += 1
            continue
        index += 1
        if index >= len(raw):
            break
        nxt = raw[index]
        if nxt in "01234567":
            end = index + 1
            while end < len(raw) and end < index + 3 and raw[end] in "01234567":
                end += 1
            out.append(int(raw[index:end], 8))
            index = end
        elif nxt in "()\\":
            out.extend(nxt.encode("latin-1"))
            index += 1
        else:
            out.extend(nxt.encode("latin-1"))
            index += 1
    return out.decode("cp1252")


def _visible_text(pdf: bytes) -> str:
    return " ".join(text for text, *_ in _pdf_content_with_stream(pdf)[2])


def _strip_tex_comments(text: str) -> str:
    lines: list[str] = []
    for line in text.splitlines():
        match = re.search(r"(?<!\\)%", line)
        if match is not None:
            line = line[: match.start()]
        if line.strip():
            lines.append(line)
    return "\n".join(lines)


def _printable_table(visible: str) -> str:
    stripped = re.sub(r"\\setlength\{[^}]*\}\{[^}]*\}", "", visible)
    stripped = re.sub(r"\\(?:label|begin|end)\{[^}]*\}", "", stripped)
    return stripped.replace("\\%", "%")


def _caption_from_tex(text: str) -> str:
    match = re.search(r"\\caption\{([^\n]*)\}", text)
    assert match is not None, "generated artifact has no caption"
    return match.group(1)


def test_figures_have_print_legible_fonts_and_wide_panels_use_figure_star(
    fixture: tuple[Path, Path, Path],
) -> None:
    tmp_path, results, catalog = fixture
    output = tmp_path / "out"
    build_artifacts(catalog, results, output)
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    entries = {item["id"]: item for item in manifest["artifacts"]}

    for spec in catalog_data()["figures"]:
        pdf_bytes = (output / "figures" / f"{spec['id']}.pdf").read_bytes()
        wrapper = (output / "figures" / f"{spec['id']}.tex").read_text(encoding="utf-8")
        wide = spec["kind"] != "training_curve"
        if wide:
            assert "\\begin{figure*}" in wrapper
            assert "\\textwidth" in wrapper
            expected_width = 516.0
        else:
            assert "\\begin{figure}" in wrapper
            assert "\\begin{figure*}" not in wrapper
            expected_width = 252.0

        width, height, items, _ = _pdf_content_with_stream(pdf_bytes)
        assert width == expected_width
        assert items, f"figure '{spec['id']}' has no visible text"
        for _text, x, y, size, _bold in items:
            assert size >= 7.0, f"figure '{spec['id']}' has a {size} pt font"
            assert x >= 0 and y >= 0
        visible = _visible_text(pdf_bytes)
        assert "Fontes:" not in visible
        assert "source-runs" not in visible
        assert spec["title"] not in visible
        assert "%" in visible
        assert re.search(r"\d,\d", visible) or spec["kind"] == "training_curve"
        assert not re.search(r"\d+\.\d(?!\d)", visible), (
            f"figure '{spec['id']}' has a dot decimal in visible text: {visible}"
        )
        for forbidden in (
            r"\bw\b",
            r"\bl\b",
            r"\bp\b",
            r"\bzs\b",
            r"\bPad\b",
            r"\bQ4B\b",
            r"\bQ8B\w*\b",
            r"train_loss",
            r"val_loss",
        ):
            assert not re.search(forbidden, visible), (
                f"figure '{spec['id']}' leaks internal code {forbidden}: {visible}"
            )
        for run in entries[spec["id"]]["source_runs"]:
            assert run not in visible, f"figure '{spec['id']}' shows run '{run}'"

        boxes: list[tuple[str, float, float, float, float]] = []
        for text, x, y, size, bold in items:
            text_width = len(text) * size * (0.53 if bold else 0.5)
            assert x + text_width <= width + 0.01, (
                f"figure '{spec['id']}' text '{text}' overflows the page"
            )
            assert y + size <= height + 0.01, (
                f"figure '{spec['id']}' text '{text}' overflows the top"
            )
            boxes.append((text, x, y, x + text_width, y + size))
        for index, (text_a, left_a, bottom_a, right_a, top_a) in enumerate(boxes):
            for text_b, left_b, bottom_b, right_b, top_b in boxes[index + 1 :]:
                overlap_x = min(right_a, right_b) - max(left_a, left_b)
                overlap_y = min(top_a, top_b) - max(bottom_a, bottom_b)
                assert not (overlap_x > 0.5 and overlap_y > 0.5), (
                    f"figure '{spec['id']}' overlaps '{text_a}' and '{text_b}'"
                )


def _pdf_content_with_stream(
    pdf: bytes,
) -> tuple[float, float, list[tuple[str, float, float, float, bool]], str]:
    decoded = pdf.decode("latin-1")
    media = re.search(r"/MediaBox \[0 0 ([\d.]+) ([\d.]+)\]", decoded)
    assert media is not None
    stream_match = re.search(r"stream\n(.*?)\nendstream", decoded, re.S)
    assert stream_match is not None
    stream = stream_match.group(1)
    pattern = re.compile(
        r"BT /(F\d) ([\d.]+) Tf ([\d.-]+) ([\d.-]+) Td \(((?:\\.|[^\\)])*)\) Tj ET"
    )
    items: list[tuple[str, float, float, float, bool]] = []
    for match in pattern.finditer(stream):
        font, size, x, y, raw = match.groups()
        items.append((_decode_pdf_text(raw), float(x), float(y), float(size), font == "F2"))
    return float(media.group(1)), float(media.group(2)), items, stream


def test_generated_captions_are_self_contained_and_avoid_issue_numbers(
    fixture: tuple[Path, Path, Path],
) -> None:
    tmp_path, results, catalog = fixture
    data = catalog_data()
    data["figures"][0]["title"] = "Curva de treino — PaddleOCR recognizer (#13)"
    data["tables"][0]["title"] = "Métricas gerais zero-shot v2 (#20)"
    bad_catalog = write_catalog(tmp_path / "captions.yaml", data)
    output = tmp_path / "out"
    build_artifacts(bad_catalog, results, output)
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    entries = {item["id"]: item for item in manifest["artifacts"]}

    for spec in data["figures"]:
        text = (output / "figures" / f"{spec['id']}.tex").read_text(encoding="utf-8")
        caption = _caption_from_tex(text).replace("\\%", "%")
        assert not re.search(r"\\?#\d+", caption), caption
        assert "IC 95%" in caption
        assert re.search(r"\bn = ", caption), caption
        for run in entries[spec["id"]]["source_runs"]:
            assert run not in caption

    for spec in data["tables"]:
        text = (output / "tables" / f"{spec['id']}.tex").read_text(encoding="utf-8")
        caption = _caption_from_tex(text).replace("\\%", "%")
        assert not re.search(r"\\?#\d+", caption), caption
        assert "IC 95%" in caption
        assert re.search(r"\bn = ", caption), caption
        for run in entries[spec["id"]]["source_runs"]:
            assert run not in caption


def test_tables_drop_execution_column_and_use_brazilian_formatting(
    fixture: tuple[Path, Path, Path],
) -> None:
    tmp_path, results, catalog = fixture
    output = tmp_path / "out"
    build_artifacts(catalog, results, output)
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    entries = {item["id"]: item for item in manifest["artifacts"]}

    for spec in catalog_data()["tables"]:
        raw = (output / "tables" / f"{spec['id']}.tex").read_text(encoding="utf-8")
        visible = _strip_tex_comments(raw)
        printable = _printable_table(visible)
        assert "Execução" not in printable
        assert "\\texttt{" not in printable
        assert not re.search(r"\d+\.\d(?!\d)", printable), printable
        assert re.search(r"\d,\d", printable), printable
        assert "%" in printable, printable
        for run in entries[spec["id"]]["source_runs"]:
            assert run not in visible
        for code in (
            "paddleocr",
            "qwen-4b",
            "qwen-8b",
            "words",
            "lines",
            "paragraphs",
            "preprocessing",
            "resolution",
            "none",
            "basic",
            "complete",
            "low",
            "default",
            "high",
            "zs",
        ):
            assert not re.search(rf"(?<![A-Za-z0-9]){re.escape(code)}(?![A-Za-z0-9])", printable), (
                f"table '{spec['id']}' leaks internal code '{code}'"
            )


def test_na_zero_and_wer_above_100_are_rendered_without_clamping(
    fixture: tuple[Path, Path, Path],
) -> None:
    tmp_path, results, catalog = fixture
    zero_shot_path = results / "zero-shot-v2" / "manifest.json"
    zero_shot = json.loads(zero_shot_path.read_text(encoding="utf-8"))
    paddle_metrics = zero_shot["models"]["paddleocr"]["levels"]["words"]["devices"]["gpu"][
        "strata"
    ]["all"]["metrics"]
    paddle_metrics["wer"] = {"estimate": 1.576, "ci95": [1.534, 1.616]}
    trocr_metrics = zero_shot["models"]["trocr"]["levels"]["words"]["devices"]["gpu"]["strata"][
        "all"
    ]["metrics"]
    trocr_metrics["em"] = {"estimate": 0.0, "ci95": [0.0, 0.0]}
    write_json(zero_shot_path, zero_shot)

    na_cost = results / "zs-v2-paddleocr-words-gpu" / "manifest.json"
    na_data = json.loads(na_cost.read_text(encoding="utf-8"))
    na_data["per_1000_pages"]["usd"] = "N/A"
    write_json(na_cost, na_data)
    zero_cost = results / "zs-v2-trocr-words-gpu" / "manifest.json"
    zero_data = json.loads(zero_cost.read_text(encoding="utf-8"))
    zero_data["per_1000_pages"]["usd"] = 0.0
    write_json(zero_cost, zero_data)

    output = tmp_path / "out"
    build_artifacts(catalog, results, output)

    general = _strip_tex_comments(
        (output / "tables" / "general-metrics-table.tex").read_text(encoding="utf-8")
    ).replace("\\%", "%")
    paddle_row = next(
        line for line in general.splitlines() if line.startswith("PaddleOCR & palavras")
    )
    assert "157,6%" in paddle_row
    assert "153,4–161,6%" in paddle_row
    trocr_row = next(line for line in general.splitlines() if line.startswith("TrOCR & palavras"))
    assert "0,0% (0,0–0,0%)" in trocr_row
    general_figure = _visible_text((output / "figures" / "general-metrics.pdf").read_bytes())
    assert "TrOCR" in general_figure
    assert "WER" in general_figure

    zero_shot_table = _strip_tex_comments(
        (output / "tables" / "zero-shot-vs-adapted-table.tex").read_text(encoding="utf-8")
    )
    trocr_adapted = next(
        line for line in zero_shot_table.splitlines() if "TrOCR" in line and "palavras" in line
    )
    assert "--" in trocr_adapted
    zero_shot_figure = _visible_text((output / "figures" / "zero-shot-vs-adapted.pdf").read_bytes())
    assert "N/A" in zero_shot_figure
    assert "TrOCR" in zero_shot_figure

    cost_table = _strip_tex_comments(
        (output / "tables" / "accuracy-cost-table.tex").read_text(encoding="utf-8")
    )
    assert "N/A" in cost_table
    cost_figure = _visible_text((output / "figures" / "accuracy-cost.pdf").read_bytes())
    assert "N/A" in cost_figure
    assert "2 pontos" in cost_figure
    assert "omitid" in cost_figure


def test_duplicate_catalog_id_and_missing_history_fail_explicitly(
    fixture: tuple[Path, Path, Path],
) -> None:
    tmp_path, results, catalog = fixture
    data = catalog_data()
    data["tables"][0]["id"] = data["figures"][0]["id"]
    duplicate = write_catalog(tmp_path / "duplicate.yaml", data)
    with pytest.raises(FiguresError, match="duplicate id"):
        load_catalog(duplicate)

    data = catalog_data()
    data["figures"] = [
        {
            "id": "training-paddle",
            "title": "Treino Paddle",
            "kind": "training_curve",
            "runs": ["ft-paddle-rec"],
        }
    ]
    data["tables"] = []
    training_only = write_catalog(tmp_path / "training-only.yaml", data)
    (results / "ft-paddle-rec" / "history.jsonl").unlink()
    output = tmp_path / "missing-output"
    with pytest.raises(FiguresError) as error:
        build_artifacts(training_only, results, output)
    message = str(error.value)
    assert "training-paddle" in message
    assert "ft-paddle-rec" in message
    assert not output.exists()
