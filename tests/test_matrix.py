"""Black-box tests for the ``htrbench.matrix`` seam (issue #18).

The results matrix crosses the 3 preprocessing variants (none/basic/complete)
with the 3 adapted checkpoints (Paddle-rec, Qwen 4B controlada, Qwen 8B
melhor-esforço) and the 3 resolution levels with the 2 adapted Qwen
checkpoints, all on the 800-sample ablation subsample (333 words, 333 lines,
134 paragraphs). All tests here run against small synthetic fixtures built at
runtime in ``tmp_path``; the committed real artifacts are audited separately
in ``tests/test_matrix_artifacts.py``.

Layers exercised:

- the public constants of ``htrbench.matrix``;
- ``aggregate_matrix`` on the synthetic fixture: the 9 preprocessing cells,
  the 6 resolution cells, metrics with cluster-page CIs, costs per 1,000
  pages, the trade-off curve, the same-input vs best-per-family comparison,
  and every error path (missing cells naming checkpoint+variant/level,
  Paddle paragraph mode, Qwen 4B paragraphs N/A, missing variants,
  duplicates, sample ids outside the 800, cost and provenance violations);
- the ``htrbench matrix aggregate`` CLI (help, success and error paths).
"""

from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from test_cli import run_module

PREPROCESS_VARIANTS = ("none", "basic", "complete")
RESOLUTION_LEVELS = ("low", "default", "high")
LEVELS = ("words", "lines", "paragraphs")
MODELS = ("paddleocr", "qwen-4b", "qwen-8b")
RESOLUTION_MODELS = ("qwen-4b", "qwen-8b")
APPLICABLE = {
    "paddleocr": ("words", "lines", "paragraphs"),
    "qwen-4b": ("words", "lines"),
    "qwen-8b": ("words", "lines", "paragraphs"),
}
CHECKPOINTS = {
    "paddleocr": "PP-OCRv6_medium_rec",
    "qwen-4b": "ramorca/qwen3-vl-4b-bressay-freeze_vit",
    "qwen-8b": "ramorca/qwen3-vl-8b-bressay-melhor-esforco-freeze_vit",
}
COUNTS = {"words": 333, "lines": 333, "paragraphs": 134}
TOTAL = 800

TRAIN_RUN_ID = "ft-paddle-rec"
TRAIN_SHA = "ab" * 32
COMMIT = "c1" * 20
PRICE = 2.19
BASE_SECONDS = {"paddleocr": 300.0, "qwen-4b": 900.0, "qwen-8b": 1800.0}
RES_SCALE = {"low": 0.5, "default": 1.0, "high": 2.0}
PAGES = tuple(f"page-{i:02d}" for i in range(25))

METRIC_KEYS = ("em", "em80", "cer", "wer", "levenshtein", "similarity")
TRADEOFF_HEADER = (
    "axis,checkpoint,variant,resolution,level,samples,"
    "em,em_ci_low,em_ci_high,em80,em80_ci_low,em80_ci_high,"
    "cer,cer_ci_low,cer_ci_high,wer,wer_ci_low,wer_ci_high,"
    "levenshtein,levenshtein_ci_low,levenshtein_ci_high,"
    "similarity,similarity_ci_low,similarity_ci_high,"
    "seconds_per_1000_pages,usd_per_1000_pages,energy_joules_per_1000_pages"
)
SAME_INPUT_HEADER = (
    "variant,level,checkpoint,mode,samples,discarded,"
    "em,em_ci_low,em_ci_high,em80,em80_ci_low,em80_ci_high,"
    "cer,cer_ci_low,cer_ci_high,wer,wer_ci_low,wer_ci_high,"
    "levenshtein,levenshtein_ci_low,levenshtein_ci_high,"
    "similarity,similarity_ci_low,similarity_ci_high,"
    "seconds_per_1000_pages,usd_per_1000_pages,energy_joules_per_1000_pages"
)
BEST_PREPROCESSING_HEADER = "family,checkpoints,best_variant,best_macro_cer,best_macro_em80"

PREDICTION_SCHEMA = pa.schema(
    [
        ("sample_id", pa.string()),
        ("page", pa.string()),
        ("level", pa.string()),
        ("split", pa.string()),
        ("reference", pa.string()),
        ("prediction", pa.string()),
        ("status", pa.string()),
    ]
)


# ---------------------------------------------------------------------------
# Synthetic fixture
# ---------------------------------------------------------------------------


def sample_entries() -> list[dict]:
    """The 800-sample ablation subsample: 333 words, 333 lines, 134 paragraphs."""
    entries: list[dict] = []

    def add(level: str, index: int, text: str) -> None:
        entries.append(
            {
                "sample_id": f"{level}-{index:03d}",
                "page": PAGES[index % len(PAGES)],
                "level": level,
                "split": "test",
                "image": f"data/{level}/{index:03d}.png",
                "text": text,
            }
        )

    for i in range(333):
        text = f"palavra referência {i:03d}"
        if i == 5:
            text = ""  # empty reference: discarded
        elif i % 40 == 11:
            text += " @@?@@"
        add("words", i, text)
    for i in range(333):
        text = f"linha de referência {i:03d} com texto manuscrito"
        if i == 7:
            text = ""  # empty reference: discarded
        elif i % 40 == 11:
            text += " @@?@@"
        add("lines", i, text)
    for i in range(134):
        if i == 0:
            text = "texto am-\nplamente publicado"  # hyphen break
        elif i == 3:
            text = ""  # empty reference: discarded
        else:
            text = f"parágrafo de referência {i:03d} com várias palavras escritas à mão"
            if i % 30 == 11:
                text += " @@?@@"
        add("paragraphs", i, text)
    return entries


SAMPLES = sample_entries()


def prediction_for(entry: dict, variant: str) -> str:
    """Deterministic prediction per variant so `none` has the lowest CER."""
    index = int(entry["sample_id"].rsplit("-", 1)[-1])
    if entry["level"] == "paragraphs" and index == 0:
        # perfect only under the paragraph dehyphenation rule
        base = "texto amplamente publicado"
    else:
        base = entry["text"]
    if variant == "basic" and index % 11 == 0:
        base = base + " extra"
    elif variant == "complete":
        if index % 11 == 0:
            base = base + " extra extra"
        elif index % 7 == 0:
            base = base + " mais"
    return base


def cost_for(model: str, resolution: str, *, energy_na: bool = False) -> dict:
    seconds = BASE_SECONDS[model] * RES_SCALE[resolution]
    return {
        "seconds": seconds,
        "usd": seconds * PRICE / 3600.0,
        "energy_joules": "N/A" if energy_na else seconds * 100.0,
    }


def write_matrix_run(
    path: Path,
    *,
    model: str,
    level: str,
    variant: str = "none",
    resolution: str = "default",
    energy_na: bool = False,
) -> Path:
    """One matrix run directory (manifest.json + predictions.parquet)."""
    path.mkdir(parents=True, exist_ok=True)
    entries = [entry for entry in SAMPLES if entry["level"] == level]
    is_paddle = model == "paddleocr"
    checkpoint = CHECKPOINTS[model]
    mode = "pipeline" if is_paddle and level == "paragraphs" else ("rec" if is_paddle else "vlm")
    rows = [
        {
            "sample_id": entry["sample_id"],
            "page": entry["page"],
            "level": entry["level"],
            "split": "test",
            "reference": entry["text"],
            "prediction": prediction_for(entry, variant),
            "status": "ok",
        }
        for entry in entries
    ]
    pq.write_table(
        pa.Table.from_pylist(rows, schema=PREDICTION_SCHEMA), path / "predictions.parquet"
    )
    manifest: dict = {
        "command": "benchmark",
        "model": "paddleocr" if is_paddle else "qwen",
        "checkpoint": checkpoint,
        "mode": mode,
        "level": level,
        "split": "test",
        "seed": 42,
        "commit": COMMIT,
        "samples": len(entries),
        "counts": {"total": len(entries), "ok": len(entries), "errors": 0},
        "config": {
            "checkpoint": checkpoint,
            "level": level,
            "split": "test",
            "seed": 42,
            "sample_file": "results/zero-shot/ablation.jsonl",
        },
        "hardware": {"kind": "gpu", "name": "test-gpu", "cpu_count": 8},
        "per_1000_pages": cost_for(model, resolution, energy_na=energy_na),
        "preprocess": {"variant": variant, "application_level": level},
    }
    if model == "qwen-4b" or model == "qwen-8b":
        manifest["resolution"] = {"level": resolution}
    if is_paddle:
        manifest["weights"] = {
            "sha256": TRAIN_SHA,
            "base_checkpoint": CHECKPOINTS["paddleocr"],
            "path": "results/ft-paddle-rec/export",
        }
        manifest["adaptation"] = {
            "run_id": TRAIN_RUN_ID,
            "base_checkpoint": CHECKPOINTS["paddleocr"],
            "method": "full",
            "seed": 42,
        }
    if mode == "pipeline":
        manifest["pipeline"] = {"detector": True, "recognizer": True}
    (path / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )
    return path


def write_jsonl(path: Path, entries: list[dict]) -> Path:
    path.write_text(
        "\n".join(json.dumps(entry, ensure_ascii=False) for entry in entries) + "\n",
        encoding="utf-8",
    )
    return path


def build_fixture(tmp_path: Path) -> dict:
    """Build every input ``aggregate_matrix`` needs; return its paths."""
    samples = write_jsonl(tmp_path / "ablation.jsonl", SAMPLES)
    preprocessing_root = tmp_path / "ablation-runs" / "preprocessing"
    resolution_root = tmp_path / "ablation-runs" / "resolution"
    for model in MODELS:
        for variant in PREPROCESS_VARIANTS:
            for level in APPLICABLE[model]:
                write_matrix_run(
                    preprocessing_root / model / variant / level,
                    model=model,
                    level=level,
                    variant=variant,
                )
    for model in RESOLUTION_MODELS:
        for resolution in RESOLUTION_LEVELS:
            for level in APPLICABLE[model]:
                write_matrix_run(
                    resolution_root / model / resolution / level,
                    model=model,
                    level=level,
                    variant="none",
                    resolution=resolution,
                )
    # one run with energy unavailable proves the aggregate tolerates "N/A"
    write_matrix_run(
        preprocessing_root / "paddleocr" / "none" / "words",
        model="paddleocr",
        level="words",
        variant="none",
        energy_na=True,
    )
    return {
        "samples": samples,
        "preprocessing_root": preprocessing_root,
        "resolution_root": resolution_root,
    }


def aggregate_into(fx: dict, output: Path, **kwargs):
    from htrbench.matrix import aggregate_matrix

    return aggregate_matrix(
        [fx["preprocessing_root"]],
        [fx["resolution_root"]],
        fx["samples"],
        output,
        **kwargs,
    )


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> tuple[list[str], list[list[str]]]:
    rows = list(csv.reader(path.read_text(encoding="utf-8").splitlines()))
    return rows[0], rows[1:]


def is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


@pytest.fixture(scope="module")
def aggregated(tmp_path_factory) -> dict:
    """One aggregate over the shared synthetic fixture, built once."""
    tmp = tmp_path_factory.mktemp("matrix-aggregate")
    fx = build_fixture(tmp)
    output = tmp / "ablation-matrix"
    result = aggregate_into(fx, output, resamples=50)
    return {
        "fx": fx,
        "result": result,
        "output": output,
        "manifest": read_json(output / "manifest.json"),
    }


# ---------------------------------------------------------------------------
# 1. Constants
# ---------------------------------------------------------------------------


class TestConstants:
    def test_public_constants_pin_the_matrix_plan(self) -> None:
        from htrbench.matrix import (
            APPLICABLE_LEVELS,
            MATRIX_CHECKPOINTS,
            MATRIX_LEVELS,
            MATRIX_MODELS,
            RESOLUTION_MODELS,
            SAMPLE_COUNTS,
            SAMPLE_TOTAL,
        )
        from htrbench.matrix import (
            PREPROCESS_VARIANTS as MODULE_VARIANTS,
        )
        from htrbench.matrix import (
            RESOLUTION_LEVELS as MODULE_RESOLUTIONS,
        )

        assert MODULE_VARIANTS == ("none", "basic", "complete")
        assert MODULE_RESOLUTIONS == ("low", "default", "high")
        assert MATRIX_LEVELS == ("words", "lines", "paragraphs")
        assert MATRIX_MODELS == ("paddleocr", "qwen-4b", "qwen-8b")
        assert RESOLUTION_MODELS == ("qwen-4b", "qwen-8b")
        assert APPLICABLE_LEVELS == {
            "paddleocr": ("words", "lines", "paragraphs"),
            "qwen-4b": ("words", "lines"),
            "qwen-8b": ("words", "lines", "paragraphs"),
        }
        assert SAMPLE_COUNTS == {"words": 333, "lines": 333, "paragraphs": 134}
        assert SAMPLE_TOTAL == 800
        assert MATRIX_CHECKPOINTS == CHECKPOINTS


# ---------------------------------------------------------------------------
# 2. aggregate_matrix — result and outputs
# ---------------------------------------------------------------------------


class TestAggregateOutputs:
    def test_result_reports_nine_and_six_cells_over_800_samples(self, aggregated) -> None:
        from htrbench.matrix import MatrixResult

        result = aggregated["result"]
        output = aggregated["output"]

        assert isinstance(result, MatrixResult)
        assert result.preprocessing_cells == 9
        assert result.resolution_cells == 6
        assert result.samples == 800
        assert result.output == output
        for name in ("manifest", "tradeoff", "same_input", "best_preprocessing"):
            path = getattr(result, name)
            assert path.is_file(), f"result.{name} must point to an existing artifact, got {path}"

    def test_all_output_artifacts_are_written(self, aggregated) -> None:
        output = aggregated["output"]

        for name in (
            "manifest.json",
            "tradeoff.csv",
            "same_input.csv",
            "best_preprocessing.csv",
        ):
            assert (output / name).is_file(), f"missing output artifact: {output / name}"

    def test_manifest_records_provenance_samples_and_expected_counts(self, aggregated) -> None:
        manifest = aggregated["manifest"]
        fx = aggregated["fx"]

        assert manifest["command"] == "matrix"
        assert re.fullmatch(r"[0-9a-f]{40}", str(manifest["commit"]))
        assert manifest["seed"] == 42
        assert manifest["resamples"] == 50
        assert manifest["bootstrap"] == "cluster_page"
        assert manifest["confidence"] == 0.95
        assert manifest["samples"]["count"] == 800
        assert manifest["samples"]["counts"] == COUNTS
        assert str(manifest["samples"]["path"]).endswith("ablation.jsonl")
        assert Path(str(manifest["samples"]["path"])).resolve() == fx["samples"].resolve()
        assert manifest["expected"]["counts"] == COUNTS
        assert manifest["expected"]["total"] == 800

    def test_manifest_is_json_safe_without_nan(self, aggregated) -> None:
        json.dumps(aggregated["manifest"], allow_nan=False)


class TestPreprocessingCells:
    def test_all_nine_cells_exist_covering_all_three_levels(self, aggregated) -> None:
        from htrbench.matrix import MATRIX_LEVELS

        manifest = aggregated["manifest"]

        preprocessing = manifest["preprocessing"]
        assert set(preprocessing["variants"]) == set(PREPROCESS_VARIANTS)
        assert set(preprocessing["checkpoints"]) == set(MODELS)
        cells = preprocessing["cells"]
        assert set(cells) == set(MODELS)
        for model in MODELS:
            assert set(cells[model]) == set(PREPROCESS_VARIANTS), (
                f"checkpoint {model} must have all 3 variant cells"
            )
            for variant in PREPROCESS_VARIANTS:
                cell = cells[model][variant]
                assert cell["checkpoint"] == model
                assert cell["variant"] == variant
                assert set(cell["levels"]) == set(MATRIX_LEVELS), (
                    f"cell {model}/{variant} must carry all three dataset level keys"
                )
                for level in APPLICABLE[model]:
                    assert isinstance(cell["levels"][level], dict), (
                        f"cell {model}/{variant} level '{level}' must be a level block"
                    )
                if model == "qwen-4b":
                    assert cell["levels"]["paragraphs"] == "N/A", (
                        "the controlled Qwen 4B paragraph cell must be 'N/A'"
                    )

    def test_qwen_4b_paragraphs_is_na_in_every_preprocessing_cell(self, aggregated) -> None:
        manifest = aggregated["manifest"]

        for variant in PREPROCESS_VARIANTS:
            cell = manifest["preprocessing"]["cells"]["qwen-4b"][variant]
            assert cell["levels"]["paragraphs"] == "N/A", (
                "the controlled Qwen 4B must never receive a paragraph cell"
            )
            for level in ("words", "lines"):
                assert isinstance(cell["levels"][level], dict)

    def test_paddle_paragraph_cells_come_from_the_adapted_pipeline(self, aggregated) -> None:
        manifest = aggregated["manifest"]

        for variant in PREPROCESS_VARIANTS:
            block = manifest["preprocessing"]["cells"]["paddleocr"][variant]["levels"]["paragraphs"]
            assert block["mode"] == "pipeline", (
                "the Paddle paragraph cell must come from the adapted pipeline of #40"
            )

    def test_level_blocks_carry_metrics_ci_cost_and_provenance(self, aggregated) -> None:
        manifest = aggregated["manifest"]

        for model in MODELS:
            for variant in PREPROCESS_VARIANTS:
                for level, block in manifest["preprocessing"]["cells"][model][variant][
                    "levels"
                ].items():
                    if not isinstance(block, dict):
                        continue
                    assert block["mode"] in ("rec", "vlm", "pipeline"), (
                        f"{model}/{variant}/{level}: mode must be recorded"
                    )
                    assert block["samples"] == COUNTS[level]
                    assert isinstance(block["discarded"], int)
                    assert set(block["metrics"]) == set(METRIC_KEYS)
                    for metric, values in block["metrics"].items():
                        assert is_number(values["estimate"]), (
                            f"{model}/{variant}/{level}/{metric}: estimate must be numeric"
                        )
                        assert len(values["ci95"]) == 2
                        assert all(is_number(v) for v in values["ci95"])
                        assert values["ci95"][0] <= values["estimate"] <= values["ci95"][1], (
                            f"{model}/{variant}/{level}/{metric}: CI must bracket the estimate"
                        )
                    cost = block["cost_per_1000_pages"]
                    assert is_number(cost["seconds"]) and is_number(cost["usd"]), (
                        f"{model}/{variant}/{level}: cost must be numeric, never hand-filled"
                    )
                    assert is_number(cost["energy_joules"]) or cost["energy_joules"] == "N/A"
                    assert block["commit"] and block["seed"] == 42
                    assert block["config"] and block["hardware"]
                    assert block["run"] and block["manifest"]

    def test_metrics_are_recomputed_from_the_run_parquet(self, aggregated) -> None:
        from htrbench.metrics import score

        manifest = aggregated["manifest"]
        fx = aggregated["fx"]

        run_dir = fx["preprocessing_root"] / "paddleocr" / "none" / "words"
        rows = pq.read_table(run_dir / "predictions.parquet").to_pylist()
        evaluable = [row for row in rows if row["reference"].strip()]
        em = sum(score(row["reference"], row["prediction"]).em for row in evaluable) / len(
            evaluable
        )
        cer = sum(score(row["reference"], row["prediction"]).cer for row in evaluable) / len(
            evaluable
        )
        block = manifest["preprocessing"]["cells"]["paddleocr"]["none"]["levels"]["words"]
        assert block["metrics"]["em"]["estimate"] == pytest.approx(em)
        assert block["metrics"]["cer"]["estimate"] == pytest.approx(cer)
        assert block["discarded"] == 1, "words-005 has an empty reference and is discarded"

    def test_paragraph_scoring_uses_the_dehyphenation_rule(self, aggregated) -> None:
        from htrbench.metrics import score

        manifest = aggregated["manifest"]

        block = manifest["preprocessing"]["cells"]["paddleocr"]["none"]["levels"]["paragraphs"]
        plain = score(
            "texto am-\nplamente publicado", "texto amplamente publicado", paragraph=False
        )
        assert plain.em == 0.0, "sanity: without the paragraph rule the hyphen breaks the match"
        assert block["metrics"]["em"]["estimate"] == pytest.approx(1.0), (
            "the dehyphenated paragraph must be an exact match under the paragraph rule"
        )

    def test_variant_quality_orders_the_preprocessing_variants(self, aggregated) -> None:
        manifest = aggregated["manifest"]

        cells = manifest["preprocessing"]["cells"]["qwen-8b"]
        assert cells["none"]["levels"]["words"]["metrics"]["cer"]["estimate"] == pytest.approx(0.0)
        assert cells["basic"]["levels"]["words"]["metrics"]["cer"]["estimate"] > 0.0, (
            "the basic fixture predictions must be imperfect so the comparison is non-trivial"
        )
        assert (
            cells["complete"]["levels"]["words"]["metrics"]["cer"]["estimate"]
            > cells["basic"]["levels"]["words"]["metrics"]["cer"]["estimate"]
        )


class TestResolutionCells:
    def test_all_six_cells_exist_covering_all_three_levels(self, aggregated) -> None:
        from htrbench.matrix import MATRIX_LEVELS

        manifest = aggregated["manifest"]

        resolution = manifest["resolution"]
        assert set(resolution["resolution_levels"]) == set(RESOLUTION_LEVELS)
        assert set(resolution["checkpoints"]) == set(RESOLUTION_MODELS)
        cells = resolution["cells"]
        assert set(cells) == set(RESOLUTION_MODELS)
        for model in RESOLUTION_MODELS:
            assert set(cells[model]) == set(RESOLUTION_LEVELS), (
                f"checkpoint {model} must have all 3 resolution cells"
            )
            for res in RESOLUTION_LEVELS:
                cell = cells[model][res]
                assert cell["checkpoint"] == model
                assert cell["resolution"] == res
                assert set(cell["levels"]) == set(MATRIX_LEVELS), (
                    f"cell {model}/{res} must carry all three dataset level keys"
                )
                for level in APPLICABLE[model]:
                    assert isinstance(cell["levels"][level], dict), (
                        f"cell {model}/{res} level '{level}' must be a level block"
                    )
                if model == "qwen-4b":
                    assert cell["levels"]["paragraphs"] == "N/A", (
                        "the controlled Qwen 4B paragraph cell must be 'N/A'"
                    )

    def test_resolution_cells_carry_the_cost_per_level(self, aggregated) -> None:
        manifest = aggregated["manifest"]

        for model in RESOLUTION_MODELS:
            for res in RESOLUTION_LEVELS:
                for level, block in manifest["resolution"]["cells"][model][res]["levels"].items():
                    if not isinstance(block, dict):
                        continue
                    cost = block["cost_per_1000_pages"]
                    assert cost["seconds"] == pytest.approx(BASE_SECONDS[model] * RES_SCALE[res]), (
                        f"{model}/{res}/{level}: cost must come from the run manifest"
                    )
                    assert cost["usd"] == pytest.approx(
                        BASE_SECONDS[model] * RES_SCALE[res] * PRICE / 3600.0
                    )

    def test_qwen_4b_resolution_paragraphs_is_na(self, aggregated) -> None:
        manifest = aggregated["manifest"]

        for res in RESOLUTION_LEVELS:
            cell = manifest["resolution"]["cells"]["qwen-4b"][res]
            assert cell["levels"]["paragraphs"] == "N/A"


# ---------------------------------------------------------------------------
# 3. trade-off curve, same-input and best-per-family
# ---------------------------------------------------------------------------


class TestTradeoff:
    def test_tradeoff_has_39_points_from_both_axes(self, aggregated) -> None:
        manifest = aggregated["manifest"]

        points = manifest["tradeoff"]["points"]
        assert len(points) == 39, (
            "24 preprocessing points + 15 resolution points must form the trade-off curve"
        )
        axes = [point["axis"] for point in points]
        assert axes.count("preprocessing") == 24
        assert axes.count("resolution") == 15

    def test_tradeoff_points_carry_metrics_and_cost(self, aggregated) -> None:
        manifest = aggregated["manifest"]

        for point in manifest["tradeoff"]["points"]:
            assert set(point) >= {
                "axis",
                "checkpoint",
                "variant",
                "resolution",
                "level",
                "mode",
                "samples",
                "metrics",
                "cost_per_1000_pages",
            }
            assert set(point["metrics"]) == set(METRIC_KEYS)
            for values in point["metrics"].values():
                assert is_number(values["estimate"])
                assert all(is_number(v) for v in values["ci95"])
            assert is_number(point["cost_per_1000_pages"]["seconds"])
            assert is_number(point["cost_per_1000_pages"]["usd"])

    def test_tradeoff_points_identify_their_cell(self, aggregated) -> None:
        manifest = aggregated["manifest"]

        for point in manifest["tradeoff"]["points"]:
            if point["axis"] == "preprocessing":
                assert point["variant"] in PREPROCESS_VARIANTS
                assert point["resolution"] is None
            else:
                assert point["resolution"] in RESOLUTION_LEVELS
                assert point["variant"] is None

    def test_accuracy_cost_tradeoff_is_visible_in_the_curve(self, aggregated) -> None:
        manifest = aggregated["manifest"]

        by_res = {}
        for point in manifest["tradeoff"]["points"]:
            if point["axis"] == "resolution" and point["checkpoint"] == "qwen-8b":
                by_res[point["resolution"]] = point["cost_per_1000_pages"]["seconds"]
        assert by_res["low"] < by_res["default"] < by_res["high"], (
            "higher resolution must cost more per 1,000 pages so the trade-off curve exists"
        )

    def test_tradeoff_csv_has_the_exact_header_and_ordered_rows(self, aggregated) -> None:
        header, rows = read_csv(aggregated["output"] / "tradeoff.csv")

        assert ",".join(header) == TRADEOFF_HEADER
        assert len(rows) == 39
        expected_keys = []
        for model in MODELS:
            for variant in PREPROCESS_VARIANTS:
                for level in APPLICABLE[model]:
                    expected_keys.append(("preprocessing", model, variant, "", level))
        for model in RESOLUTION_MODELS:
            for res in RESOLUTION_LEVELS:
                for level in APPLICABLE[model]:
                    expected_keys.append(("resolution", model, "", res, level))
        assert [(row[0], row[1], row[2], row[3], row[4]) for row in rows] == expected_keys, (
            "tradeoff.csv must follow the checkpoint x variant/resolution x level order"
        )

    def test_tradeoff_csv_values_match_the_manifest(self, aggregated) -> None:
        header, rows = read_csv(aggregated["output"] / "tradeoff.csv")
        manifest = aggregated["manifest"]

        points = {
            (
                point["axis"],
                point["checkpoint"],
                point["variant"] or "",
                point["resolution"] or "",
                point["level"],
            ): point
            for point in manifest["tradeoff"]["points"]
        }
        for row in rows:
            key = (row[0], row[1], row[2], row[3], row[4])
            point = points[key]
            assert row[5] == str(point["samples"])
            for offset, metric in enumerate(METRIC_KEYS):
                values = point["metrics"][metric]
                assert float(row[6 + offset * 3]) == pytest.approx(values["estimate"]), (
                    f"tradeoff.csv {key} {metric} must match the manifest"
                )
                assert float(row[7 + offset * 3]) == pytest.approx(values["ci95"][0])
                assert float(row[8 + offset * 3]) == pytest.approx(values["ci95"][1])
            cost = point["cost_per_1000_pages"]
            assert float(row[24]) == pytest.approx(cost["seconds"])
            assert float(row[25]) == pytest.approx(cost["usd"])
            energy = row[26]
            if cost["energy_joules"] == "N/A":
                assert energy == "N/A"
            else:
                assert float(energy) == pytest.approx(cost["energy_joules"])

    def test_tradeoff_csv_marks_unavailable_energy_as_na(self, aggregated) -> None:
        _header, rows = read_csv(aggregated["output"] / "tradeoff.csv")

        row = next(
            row for row in rows if row[:5] == ["preprocessing", "paddleocr", "none", "", "words"]
        )
        assert row[26] == "N/A", "the fixture words run has no energy: the CSV must say N/A"


class TestSameInput:
    def test_same_input_covers_all_variants_and_checkpoints_separately(self, aggregated) -> None:
        manifest = aggregated["manifest"]

        same_input = manifest["same_input"]
        assert isinstance(same_input["description"], str) and same_input["description"].strip()
        assert set(same_input["variants"]) == set(PREPROCESS_VARIANTS)
        for variant in PREPROCESS_VARIANTS:
            levels = same_input["variants"][variant]["levels"]
            assert set(levels) == set(LEVELS)
            for level in LEVELS:
                entries = levels[level]
                assert set(entries) == set(MODELS), (
                    f"same input {variant}/{level} must compare all three checkpoints"
                )
                for model in MODELS:
                    if model == "qwen-4b" and level == "paragraphs":
                        assert entries[model] == "N/A"
                    else:
                        assert isinstance(entries[model], dict)

    def test_same_input_csv_matches_the_manifest_without_qwen4b_paragraphs(
        self, aggregated
    ) -> None:
        header, rows = read_csv(aggregated["output"] / "same_input.csv")
        manifest = aggregated["manifest"]

        assert ",".join(header) == SAME_INPUT_HEADER
        expected_keys = [
            (variant, level, model)
            for variant in PREPROCESS_VARIANTS
            for level in LEVELS
            for model in MODELS
            if not (model == "qwen-4b" and level == "paragraphs")
        ]
        assert len(rows) == len(expected_keys) == 24
        assert [(row[0], row[1], row[2]) for row in rows] == expected_keys
        for row in rows:
            variant, level, model = row[0], row[1], row[2]
            block = manifest["same_input"]["variants"][variant]["levels"][level][model]
            assert row[3] == block["mode"]
            assert row[4] == str(block["samples"])


class TestBestPreprocessing:
    def test_best_preprocessing_is_reported_per_family(self, aggregated) -> None:
        manifest = aggregated["manifest"]

        best = manifest["best_preprocessing"]
        assert best["selection_metric"] == "cer_macro"
        assert best["tie_break"] == "em80_macro"
        assert set(best["families"]) == {"paddleocr", "qwen"}
        paddle = best["families"]["paddleocr"]
        assert paddle["family"] == "paddleocr"
        assert paddle["checkpoints"] == ["paddleocr"]
        qwen = best["families"]["qwen"]
        assert qwen["family"] == "qwen"
        assert qwen["checkpoints"] == ["qwen-4b", "qwen-8b"]

    def test_best_variant_is_the_lowest_macro_cer(self, aggregated) -> None:
        manifest = aggregated["manifest"]

        for family in ("paddleocr", "qwen"):
            entry = manifest["best_preprocessing"]["families"][family]
            assert entry["best_variant"] == "none", (
                "the fixture makes `none` perfect: it must win the macro-CER selection"
            )
            assert entry["macro_cer"] == pytest.approx(0.0)
            assert entry["macro_em80"] == pytest.approx(1.0)
            assert set(entry["by_variant"]) == set(PREPROCESS_VARIANTS)
            macro_cers = {
                variant: entry["by_variant"][variant]["macro_cer"]
                for variant in PREPROCESS_VARIANTS
            }
            assert macro_cers["complete"] > macro_cers["basic"] > macro_cers["none"] >= 0.0

    def test_best_preprocessing_csv_matches_the_manifest(self, aggregated) -> None:
        header, rows = read_csv(aggregated["output"] / "best_preprocessing.csv")
        manifest = aggregated["manifest"]

        assert ",".join(header) == BEST_PREPROCESSING_HEADER
        assert len(rows) == 2
        assert [row[0] for row in rows] == ["paddleocr", "qwen"]
        for row in rows:
            family = manifest["best_preprocessing"]["families"][row[0]]
            assert row[1] == "|".join(family["checkpoints"])
            assert row[2] == family["best_variant"]
            assert float(row[3]) == pytest.approx(family["macro_cer"])
            assert float(row[4]) == pytest.approx(family["macro_em80"])

    def test_manifest_lists_existing_artifact_files(self, aggregated) -> None:
        artifacts = aggregated["manifest"]["artifacts"]

        for name in ("manifest", "tradeoff", "same_input", "best_preprocessing"):
            filename = artifacts[name]
            assert isinstance(filename, str) and filename.strip(), (
                f"artifacts.{name} must record a filename"
            )
            assert (aggregated["output"] / filename).is_file(), (
                f"artifacts.{name} points to {filename}, which is not in the output dir"
            )


# ---------------------------------------------------------------------------
# 4. aggregate_matrix — error paths
# ---------------------------------------------------------------------------


class TestAggregateErrors:
    def test_missing_preprocessing_cell_names_checkpoint_and_variant(self, tmp_path: Path) -> None:
        from htrbench.matrix import MatrixError

        fx = build_fixture(tmp_path)
        missing = fx["preprocessing_root"] / "qwen-4b" / "basic" / "words"
        for artifact in ("manifest.json", "predictions.parquet"):
            (missing / artifact).unlink()
        missing.rmdir()

        with pytest.raises(MatrixError) as excinfo:
            aggregate_into(fx, tmp_path / "out")

        message = str(excinfo.value)
        assert "qwen-4b" in message and "basic" in message, (
            f"the error must name the checkpoint and variant, got: {message!r}"
        )
        assert "missing" in message.lower()

    def test_missing_resolution_cell_names_checkpoint_and_level(self, tmp_path: Path) -> None:
        from htrbench.matrix import MatrixError

        fx = build_fixture(tmp_path)
        missing = fx["resolution_root"] / "qwen-4b" / "high" / "words"
        for artifact in ("manifest.json", "predictions.parquet"):
            (missing / artifact).unlink()
        missing.rmdir()

        with pytest.raises(MatrixError) as excinfo:
            aggregate_into(fx, tmp_path / "out")

        message = str(excinfo.value)
        assert "qwen-4b" in message and "high" in message, (
            f"the error must name the checkpoint and resolution level, got: {message!r}"
        )
        assert "missing" in message.lower()

    def test_paddle_paragraph_without_pipeline_mode_is_rejected(self, tmp_path: Path) -> None:
        from htrbench.matrix import MatrixError

        fx = build_fixture(tmp_path)
        run_dir = fx["preprocessing_root"] / "paddleocr" / "none" / "paragraphs"
        manifest = read_json(run_dir / "manifest.json")
        manifest["mode"] = "rec"
        (run_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

        with pytest.raises(MatrixError) as excinfo:
            aggregate_into(fx, tmp_path / "out")

        message = str(excinfo.value)
        assert "pipeline" in message and "mode" in message, (
            f"the error must name mode/pipeline, got: {message!r}"
        )
        assert "paragraphs" in message

    def test_paddle_paragraph_pipeline_without_detector_is_rejected(self, tmp_path: Path) -> None:
        from htrbench.matrix import MatrixError

        fx = build_fixture(tmp_path)
        run_dir = fx["preprocessing_root"] / "paddleocr" / "none" / "paragraphs"
        manifest = read_json(run_dir / "manifest.json")
        manifest["pipeline"]["detector"] = False
        (run_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

        with pytest.raises(MatrixError):
            aggregate_into(fx, tmp_path / "out")

    def test_qwen_4b_paragraph_run_is_rejected_as_not_applicable(self, tmp_path: Path) -> None:
        from htrbench.matrix import MatrixError

        fx = build_fixture(tmp_path)
        write_matrix_run(
            fx["preprocessing_root"] / "qwen-4b" / "none" / "paragraphs",
            model="qwen-4b",
            level="paragraphs",
            variant="none",
        )

        with pytest.raises(MatrixError) as excinfo:
            aggregate_into(fx, tmp_path / "out")

        message = str(excinfo.value)
        assert "qwen-4b" in message and "paragraphs" in message, (
            f"the error must name the checkpoint and level, got: {message!r}"
        )
        assert "N/A" in message or "not applicable" in message.lower(), (
            f"the error must say the cell is N/A, got: {message!r}"
        )

    @pytest.mark.parametrize("mutation", ["missing", "invalid"])
    def test_preprocessing_variant_violations_name_the_run(
        self, tmp_path: Path, mutation: str
    ) -> None:
        from htrbench.matrix import MatrixError

        fx = build_fixture(tmp_path)
        run_dir = fx["preprocessing_root"] / "qwen-8b" / "complete" / "lines"
        manifest = read_json(run_dir / "manifest.json")
        if mutation == "missing":
            del manifest["preprocess"]
        else:
            manifest["preprocess"]["variant"] = "sepiatone"
        (run_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

        with pytest.raises(MatrixError) as excinfo:
            aggregate_into(fx, tmp_path / "out")

        message = str(excinfo.value)
        assert "qwen-8b" in message and "lines" in message, (
            f"the error must name the run, got: {message!r}"
        )
        if mutation == "invalid":
            assert "sepiatone" in message

    def test_duplicate_preprocessing_run_names_both_paths(self, tmp_path: Path) -> None:
        from htrbench.matrix import MatrixError

        fx = build_fixture(tmp_path)
        original = fx["preprocessing_root"] / "qwen-8b" / "none" / "words"
        duplicate = fx["preprocessing_root"] / "qwen-8b" / "none" / "words-copy"
        duplicate.mkdir(parents=True)
        for artifact in ("manifest.json", "predictions.parquet"):
            (duplicate / artifact).write_bytes((original / artifact).read_bytes())

        with pytest.raises(MatrixError) as excinfo:
            aggregate_into(fx, tmp_path / "out")

        message = str(excinfo.value)
        assert "duplicate" in message.lower()
        assert "qwen-8b" in message and "none" in message, (
            f"the error must name the checkpoint and variant, got: {message!r}"
        )
        assert str(original) in message and str(duplicate) in message, (
            f"the error must name both run paths, got: {message!r}"
        )

    def test_duplicate_resolution_run_names_both_paths(self, tmp_path: Path) -> None:
        from htrbench.matrix import MatrixError

        fx = build_fixture(tmp_path)
        original = fx["resolution_root"] / "qwen-4b" / "low" / "lines"
        duplicate = fx["resolution_root"] / "qwen-4b" / "low" / "lines-copy"
        duplicate.mkdir(parents=True)
        for artifact in ("manifest.json", "predictions.parquet"):
            (duplicate / artifact).write_bytes((original / artifact).read_bytes())

        with pytest.raises(MatrixError) as excinfo:
            aggregate_into(fx, tmp_path / "out")

        message = str(excinfo.value)
        assert "duplicate" in message.lower()
        assert "qwen-4b" in message and "low" in message, (
            f"the error must name the checkpoint and resolution, got: {message!r}"
        )
        assert str(original) in message and str(duplicate) in message

    def test_sample_id_outside_the_800_is_rejected_naming_it(self, tmp_path: Path) -> None:
        from htrbench.matrix import MatrixError

        fx = build_fixture(tmp_path)
        run_dir = fx["preprocessing_root"] / "qwen-4b" / "none" / "words"
        table = pq.read_table(run_dir / "predictions.parquet")
        rows = table.to_pylist()
        rows.append(
            {
                "sample_id": "words-999",
                "page": "page-00",
                "level": "words",
                "split": "test",
                "reference": "fora da subamostra",
                "prediction": "fora da subamostra",
                "status": "ok",
            }
        )
        pq.write_table(
            pa.Table.from_pylist(rows, schema=PREDICTION_SCHEMA),
            run_dir / "predictions.parquet",
        )

        with pytest.raises(MatrixError) as excinfo:
            aggregate_into(fx, tmp_path / "out")

        message = str(excinfo.value)
        assert "1" in message and "words-999" in message, (
            f"the error must name the extra id count and first id, got: {message!r}"
        )

    def test_missing_sample_id_is_rejected_naming_count_and_first_id(self, tmp_path: Path) -> None:
        from htrbench.matrix import MatrixError

        fx = build_fixture(tmp_path)
        run_dir = fx["preprocessing_root"] / "qwen-4b" / "none" / "words"
        table = pq.read_table(run_dir / "predictions.parquet")
        victim = "words-010"
        rows = [row for row in table.to_pylist() if row["sample_id"] != victim]
        pq.write_table(
            pa.Table.from_pylist(rows, schema=PREDICTION_SCHEMA),
            run_dir / "predictions.parquet",
        )

        with pytest.raises(MatrixError) as excinfo:
            aggregate_into(fx, tmp_path / "out")

        message = str(excinfo.value)
        assert victim in message, f"the error must name the first missing id, got: {message!r}"
        assert "1" in message

    def test_prediction_page_mismatch_with_the_sample_file_is_rejected(
        self, tmp_path: Path
    ) -> None:
        from htrbench.matrix import MatrixError

        fx = build_fixture(tmp_path)
        run_dir = fx["preprocessing_root"] / "qwen-4b" / "none" / "words"
        table = pq.read_table(run_dir / "predictions.parquet")
        rows = table.to_pylist()
        victim = rows[0]["sample_id"]
        rows[0]["page"] = "page-99"
        pq.write_table(
            pa.Table.from_pylist(rows, schema=PREDICTION_SCHEMA),
            run_dir / "predictions.parquet",
        )

        with pytest.raises(MatrixError) as excinfo:
            aggregate_into(fx, tmp_path / "out")

        message = str(excinfo.value)
        assert victim in message, f"the error must name the offending sample_id, got: {message!r}"
        assert str(run_dir) in message or run_dir.name in message, (
            f"the error must name the run, got: {message!r}"
        )

    def test_prediction_reference_mismatch_with_the_sample_file_is_rejected(
        self, tmp_path: Path
    ) -> None:
        from htrbench.matrix import MatrixError

        fx = build_fixture(tmp_path)
        run_dir = fx["preprocessing_root"] / "qwen-4b" / "none" / "words"
        table = pq.read_table(run_dir / "predictions.parquet")
        rows = table.to_pylist()
        victim = rows[0]["sample_id"]
        rows[0]["reference"] = "texto diferente do gabarito da subamostra"
        pq.write_table(
            pa.Table.from_pylist(rows, schema=PREDICTION_SCHEMA),
            run_dir / "predictions.parquet",
        )

        with pytest.raises(MatrixError) as excinfo:
            aggregate_into(fx, tmp_path / "out")

        message = str(excinfo.value)
        assert victim in message, f"the error must name the offending sample_id, got: {message!r}"
        assert str(run_dir) in message or run_dir.name in message, (
            f"the error must name the run, got: {message!r}"
        )

    def test_non_ok_status_is_rejected_naming_the_id(self, tmp_path: Path) -> None:
        from htrbench.matrix import MatrixError

        fx = build_fixture(tmp_path)
        run_dir = fx["preprocessing_root"] / "paddleocr" / "basic" / "lines"
        table = pq.read_table(run_dir / "predictions.parquet")
        rows = table.to_pylist()
        rows[3]["status"] = "error"
        pq.write_table(
            pa.Table.from_pylist(rows, schema=PREDICTION_SCHEMA),
            run_dir / "predictions.parquet",
        )

        with pytest.raises(MatrixError) as excinfo:
            aggregate_into(fx, tmp_path / "out")

        assert rows[3]["sample_id"] in str(excinfo.value), (
            f"the error must name the failing id, got: {excinfo.value!r}"
        )

    def test_duplicate_ids_in_the_parquet_are_rejected(self, tmp_path: Path) -> None:
        from htrbench.matrix import MatrixError

        fx = build_fixture(tmp_path)
        run_dir = fx["preprocessing_root"] / "paddleocr" / "basic" / "lines"
        table = pq.read_table(run_dir / "predictions.parquet")
        rows = table.to_pylist()
        rows.append(dict(rows[0]))
        pq.write_table(
            pa.Table.from_pylist(rows, schema=PREDICTION_SCHEMA),
            run_dir / "predictions.parquet",
        )

        with pytest.raises(MatrixError) as excinfo:
            aggregate_into(fx, tmp_path / "out")

        message = str(excinfo.value)
        assert "duplicate" in message.lower() or "duplicat" in message.lower()
        assert rows[0]["sample_id"] in message

    def test_non_numeric_cost_is_rejected_naming_the_run(self, tmp_path: Path) -> None:
        from htrbench.matrix import MatrixError

        fx = build_fixture(tmp_path)
        run_dir = fx["resolution_root"] / "qwen-8b" / "default" / "paragraphs"
        manifest = read_json(run_dir / "manifest.json")
        manifest["per_1000_pages"]["usd"] = "N/A"
        (run_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

        with pytest.raises(MatrixError) as excinfo:
            aggregate_into(fx, tmp_path / "out")

        message = str(excinfo.value)
        assert "qwen-8b" in message and "paragraphs" in message, (
            f"the error must name the run, got: {message!r}"
        )

    @pytest.mark.parametrize("mutation", ["drop-weights", "wrong-adaptation"])
    def test_paddle_adaptation_contract_violations_are_rejected(
        self, tmp_path: Path, mutation: str
    ) -> None:
        from htrbench.matrix import MatrixError

        fx = build_fixture(tmp_path)
        run_dir = fx["preprocessing_root"] / "paddleocr" / "complete" / "words"
        manifest = read_json(run_dir / "manifest.json")
        if mutation == "drop-weights":
            del manifest["weights"]
        else:
            manifest["adaptation"]["run_id"] = "some-other-training-run"
        (run_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

        with pytest.raises(MatrixError) as excinfo:
            aggregate_into(fx, tmp_path / "out")

        assert "paddleocr" in str(excinfo.value), (
            f"the error must name the offending run, got: {excinfo.value!r}"
        )

    def test_base_qwen_checkpoint_is_rejected_naming_the_run(self, tmp_path: Path) -> None:
        from htrbench.matrix import MatrixError

        fx = build_fixture(tmp_path)
        run_dir = fx["preprocessing_root"] / "qwen-4b" / "basic" / "lines"
        manifest = read_json(run_dir / "manifest.json")
        manifest["checkpoint"] = "Qwen/Qwen3-VL-4B-Instruct"
        (run_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

        with pytest.raises(MatrixError) as excinfo:
            aggregate_into(fx, tmp_path / "out")

        message = str(excinfo.value)
        assert "Qwen/Qwen3-VL-4B-Instruct" in message or "qwen-4b" in message, (
            f"the error must name the run, got: {message!r}"
        )

    def test_qwen_preprocessing_run_off_default_resolution_is_rejected(
        self, tmp_path: Path
    ) -> None:
        from htrbench.matrix import MatrixError

        fx = build_fixture(tmp_path)
        run_dir = fx["preprocessing_root"] / "qwen-4b" / "none" / "lines"
        manifest = read_json(run_dir / "manifest.json")
        manifest["resolution"]["level"] = "high"
        (run_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

        with pytest.raises(MatrixError):
            aggregate_into(fx, tmp_path / "out")

    def test_paddle_run_in_the_resolution_axis_is_rejected(self, tmp_path: Path) -> None:
        from htrbench.matrix import MatrixError

        fx = build_fixture(tmp_path)
        source = fx["preprocessing_root"] / "paddleocr" / "none" / "words"
        target = fx["resolution_root"] / "paddleocr" / "default" / "words"
        target.mkdir(parents=True)
        for artifact in ("manifest.json", "predictions.parquet"):
            (target / artifact).write_bytes((source / artifact).read_bytes())

        with pytest.raises(MatrixError) as excinfo:
            aggregate_into(fx, tmp_path / "out")

        assert "paddleocr" in str(excinfo.value), (
            f"the error must name the paddle run, got: {excinfo.value!r}"
        )

    def test_resolution_run_missing_resolution_level_is_rejected(self, tmp_path: Path) -> None:
        from htrbench.matrix import MatrixError

        fx = build_fixture(tmp_path)
        run_dir = fx["resolution_root"] / "qwen-8b" / "high" / "words"
        manifest = read_json(run_dir / "manifest.json")
        del manifest["resolution"]
        (run_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

        with pytest.raises(MatrixError) as excinfo:
            aggregate_into(fx, tmp_path / "out")

        assert "qwen-8b" in str(excinfo.value) and "high" in str(excinfo.value), (
            f"the error must name the run, got: {excinfo.value!r}"
        )

    def test_resolution_run_with_non_none_variant_is_rejected(self, tmp_path: Path) -> None:
        from htrbench.matrix import MatrixError

        fx = build_fixture(tmp_path)
        run_dir = fx["resolution_root"] / "qwen-8b" / "high" / "words"
        manifest = read_json(run_dir / "manifest.json")
        manifest["preprocess"]["variant"] = "basic"
        (run_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

        with pytest.raises(MatrixError):
            aggregate_into(fx, tmp_path / "out")

    def test_missing_run_path_raises(self, tmp_path: Path) -> None:
        from htrbench.matrix import MatrixError

        fx = build_fixture(tmp_path)

        with pytest.raises(MatrixError):
            aggregate_into(
                {**fx, "preprocessing_root": tmp_path / "no-such-runs"},
                tmp_path / "out",
            )

    def test_non_positive_resamples_raises(self, tmp_path: Path) -> None:
        from htrbench.matrix import MatrixError

        fx = build_fixture(tmp_path)

        with pytest.raises(MatrixError):
            aggregate_into(fx, tmp_path / "out", resamples=0)

    @pytest.mark.parametrize("mutation", ["counts", "split", "field"])
    def test_invalid_sample_file_raises(self, tmp_path: Path, mutation: str) -> None:
        from htrbench.matrix import MatrixError

        fx = build_fixture(tmp_path)
        entries = [dict(entry) for entry in SAMPLES]
        if mutation == "counts":
            entries = entries[:-1]  # 799 samples
        elif mutation == "split":
            entries[0]["split"] = "training"
        else:
            del entries[0]["text"]
        broken = write_jsonl(tmp_path / "broken.jsonl", entries)

        with pytest.raises(MatrixError):
            from htrbench.matrix import aggregate_matrix

            aggregate_matrix(
                [fx["preprocessing_root"]],
                [fx["resolution_root"]],
                broken,
                tmp_path / "out",
            )


# ---------------------------------------------------------------------------
# 5. CLI
# ---------------------------------------------------------------------------


class TestMatrixCli:
    def test_help_lists_the_aggregate_subcommand(self) -> None:
        result = run_module("matrix", "--help")

        assert result.returncode == 0, result.stderr
        assert "aggregate" in result.stdout
        assert "Traceback" not in result.stdout + result.stderr

    def test_aggregate_help_lists_the_required_options(self) -> None:
        result = run_module("matrix", "aggregate", "--help")

        assert result.returncode == 0, result.stderr
        for option in (
            "--preprocess-run",
            "--resolution-run",
            "--samples",
            "--output",
            "--seed",
            "--resamples",
        ):
            assert option in result.stdout, f"aggregate --help must list {option}"

    def test_aggregate_success_exits_zero_and_prints_the_header(self, tmp_path: Path) -> None:
        fx = build_fixture(tmp_path)

        result = run_module(
            "matrix",
            "aggregate",
            "--preprocess-run",
            str(fx["preprocessing_root"]),
            "--resolution-run",
            str(fx["resolution_root"]),
            "--samples",
            str(fx["samples"]),
            "--output",
            str(tmp_path / "cli-out"),
            "--resamples",
            "30",
        )

        assert result.returncode == 0, result.stderr
        assert result.stdout.startswith("htrbench matrix aggregate: ")
        assert (tmp_path / "cli-out" / "manifest.json").is_file()

    def test_aggregate_error_path_exits_one_without_traceback(self, tmp_path: Path) -> None:
        result = run_module(
            "matrix",
            "aggregate",
            "--preprocess-run",
            str(tmp_path / "no-such-runs"),
            "--resolution-run",
            str(tmp_path / "no-such-runs"),
            "--samples",
            str(tmp_path / "no-samples.jsonl"),
            "--output",
            str(tmp_path / "out"),
        )

        assert result.returncode == 1
        combined = result.stdout + result.stderr
        assert "Traceback" not in combined, "MatrixError must not surface a traceback"
        assert result.stderr.startswith("htrbench matrix aggregate: "), (
            "the error must be printed as 'htrbench matrix aggregate: <error>'"
        )
