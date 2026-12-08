"""Black-box tests for the zero-shot evaluation (issue #12).

Three layers are exercised:

- The ``htrbench.evaluate`` public seam (``EvaluateError``, ``EvaluateResult``,
  ``REQUIRED_MODELS``, ``APPLICABLE_LEVELS``, ``evaluate``) against small
  synthetic fixtures built at runtime in ``tmp_path``: a samples JSONL with
  words/lines/paragraphs ids and run directories (``predictions.parquet`` +
  ``manifest.json``) for the four models — since issue #38, paddle/trocr
  paragraph runs use ``mode=pipeline`` and every model covers all three levels.
- The ``htrbench evaluate`` CLI subcommand, run as ``python -m htrbench`` with
  the same subprocess harness as ``test_cli.py``.
- The benchmark ``--sample-file`` / ``samples_file`` support and the
  provenance helper ``htrbench.provenance.current_commit``, tested through the
  injected-transcriber paths of the three benchmark modules.

The evaluation only needs ``htrbench.metrics`` (score, cluster_bootstrap_ci,
paired_bootstrap); the tests recompute expected aggregates with those public
functions instead of reimplementing formulas.
"""

import csv
import json
import math
import re
from collections.abc import Sequence
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from test_cli import run_module
from test_paddle import FakeTranscriber, build_index, write_cost_config

REPO_ROOT = Path(__file__).resolve().parent.parent

CHECKPOINTS = {
    "paddleocr": "PP-OCRv6_medium_rec",
    "trocr": "microsoft/trocr-large-handwritten",
    "qwen-4b": "Qwen/Qwen3-VL-4B-Instruct",
    "qwen-8b": "Qwen/Qwen3-VL-8B-Instruct",
}

MODEL_LEVELS = {
    "paddleocr": ("words", "lines", "paragraphs"),
    "trocr": ("words", "lines", "paragraphs"),
    "qwen-4b": ("words", "lines", "paragraphs"),
    "qwen-8b": ("words", "lines", "paragraphs"),
}

SAMPLE_COUNTS = {"words": 3, "lines": 3, "paragraphs": 2}
TOTAL_SAMPLES = sum(SAMPLE_COUNTS.values())
LEVEL_ORDER = ("words", "lines", "paragraphs")
MODEL_ORDER = ("paddleocr", "trocr", "qwen-4b", "qwen-8b")

METRIC_KEYS = ("em", "em80", "cer", "wer", "levenshtein", "similarity")

SUMMARY_HEADER = (
    "model,level,mode,samples,em,em_ci_low,em_ci_high,em80,em80_ci_low,em80_ci_high,"
    "cer,cer_ci_low,cer_ci_high,wer,wer_ci_low,wer_ci_high,"
    "levenshtein,levenshtein_ci_low,levenshtein_ci_high,"
    "similarity,similarity_ci_low,similarity_ci_high"
)

PREDICTION_SCHEMA = pa.schema(
    [
        ("sample_id", pa.string()),
        ("page", pa.string()),
        ("level", pa.string()),
        ("split", pa.string()),
        ("reference", pa.string()),
        ("prediction", pa.string()),
    ]
)

# The paddleocr lines run carries one imperfect prediction so the aggregate is
# not trivially 1.0 everywhere.
IMPERFECT_SAMPLE = "lines-002"
IMPERFECT_PREDICTION = "texto de referência lines-002 extra"

# Paragraph reference with a hyphen + line break, the BRESSAY dehyphenation
# case (issue #38): scoring it with paragraph=True against a dehyphenated
# prediction must give EM 1, while the plain word/line score gives 0.
HYPHEN_REFERENCE = "texto am-\nplamente publicado"
HYPHEN_SAMPLE = "paragraphs-001"

# Plain (un-dehyphenated) scoring of the paragraph cells: the hyphen sample
# misses under the raw rule for every model, the other sample matches.
RAW_PARAGRAPH_EM = 0.5

PARAGRAPH_PREDICTIONS: dict[str, dict[str, str]] = {
    "paddleocr": {HYPHEN_SAMPLE: "texto amplamente publicado"},
    "qwen-4b": {HYPHEN_SAMPLE: "texto amplamente publicado"},
    "qwen-8b": {HYPHEN_SAMPLE: "texto amplamente publicado"},
    # TrOCR misrecognizes the dehyphenated word, so its normalized paragraph EM
    # differs from the other models and the paired comparison is non-trivial.
    "trocr": {HYPHEN_SAMPLE: "texto amplamentemente publicado"},
}


# ---------------------------------------------------------------------------
# Synthetic fixtures: samples JSONL and run directories
# ---------------------------------------------------------------------------


def write_samples_jsonl(tmp_path: Path) -> tuple[Path, list[dict]]:
    """Write the synthetic main sample set; return (path, entries)."""
    entries: list[dict] = []
    for level in LEVEL_ORDER:
        for i in range(1, SAMPLE_COUNTS[level] + 1):
            sample_id = f"{level}-{i:03d}"
            text = (
                HYPHEN_REFERENCE
                if sample_id == HYPHEN_SAMPLE
                else f"texto de referência {sample_id}"
            )
            entries.append(
                {
                    "sample_id": sample_id,
                    "level": level,
                    "page": f"page{(i - 1) // 2 + 1:02d}",
                    "split": "test",
                    "text": text,
                }
            )
    path = tmp_path / "main-samples.jsonl"
    path.write_text("\n".join(json.dumps(entry) for entry in entries) + "\n", encoding="utf-8")
    return path, entries


def default_run_mode(model: str, level: str) -> str:
    """The mode a real benchmark manifest would carry for this cell."""
    if level == "paragraphs":
        return "pipeline" if model in ("paddleocr", "trocr") else "vlm"
    return {"paddleocr": "rec", "trocr": "line"}.get(model, "vlm")


def write_run_dir(
    path: Path,
    model: str,
    level: str,
    entries: Sequence[dict],
    *,
    checkpoint: str | None = None,
    prediction_for: dict[str, str] | None = None,
    manifest_overrides: dict | None = None,
    drop_fields: Sequence[str] = (),
    mode: str | None = None,
) -> Path:
    """Write one run directory (predictions.parquet + manifest.json)."""
    path.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "sample_id": entry["sample_id"],
            "page": entry["page"],
            "level": entry["level"],
            "split": entry["split"],
            "reference": entry["text"],
            "prediction": (prediction_for or {}).get(entry["sample_id"], entry["text"]),
        }
        for entry in entries
    ]
    pq.write_table(
        pa.Table.from_pylist(rows, schema=PREDICTION_SCHEMA), path / "predictions.parquet"
    )

    manifest: dict = {
        "model": model,
        "checkpoint": checkpoint if checkpoint is not None else CHECKPOINTS[model],
        "mode": mode if mode is not None else default_run_mode(model, level),
        "level": level,
        "split": "test",
        "seed": 42,
        "commit": "f" * 40,
        "config": {
            "cost_config": "configs/custo.yaml",
            "checkpoint": checkpoint if checkpoint is not None else CHECKPOINTS[model],
            "level": level,
            "split": "test",
            "seed": 42,
        },
        "hardware": {"kind": "cpu", "name": "test-cpu", "cpu_count": 4},
    }
    manifest.update(manifest_overrides or {})
    for field in drop_fields:
        manifest.pop(field, None)
    (path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return path


def build_full_fixture(tmp_path: Path) -> tuple[Path, list[dict], dict[str, Path]]:
    """Build the samples file plus run trees for all four models.

    Returns (samples path, entries, mapping of canonical model id to its run
    parent directory, whose subdirectories hold one run per level).
    """
    samples_path, entries = write_samples_jsonl(tmp_path)
    by_level = {level: [e for e in entries if e["level"] == level] for level in SAMPLE_COUNTS}
    runs_root = tmp_path / "runs"
    run_paths: dict[str, Path] = {}
    for model, levels in MODEL_LEVELS.items():
        run_paths[model] = runs_root / model
        for level in levels:
            prediction_for: dict[str, str] = {}
            if model == "paddleocr" and level == "lines":
                prediction_for[IMPERFECT_SAMPLE] = IMPERFECT_PREDICTION
            if level == "paragraphs":
                prediction_for.update(PARAGRAPH_PREDICTIONS[model])
            write_run_dir(
                runs_root / model / level,
                model,
                level,
                by_level[level],
                prediction_for=prediction_for,
            )
    return samples_path, entries, run_paths


def run_manifest(path: Path) -> dict:
    return json.loads((path / "manifest.json").read_text(encoding="utf-8"))


def run_rows(path: Path) -> dict[str, dict]:
    """Return the run's parquet rows keyed by sample_id."""
    table = pq.read_table(path / "predictions.parquet")
    return {row["sample_id"]: row for row in table.to_pylist()}


def read_summary(path: Path) -> tuple[list[str], list[list[str]]]:
    reader = list(csv.reader(path.read_text(encoding="utf-8").splitlines()))
    return reader[0], reader[1:]


def is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


# ---------------------------------------------------------------------------
# 1. Public seam constants
# ---------------------------------------------------------------------------


class TestSeamConstants:
    def test_required_models_maps_the_four_canonical_ids_to_their_checkpoints(self) -> None:
        from htrbench.evaluate import REQUIRED_MODELS

        assert REQUIRED_MODELS == CHECKPOINTS

    def test_applicable_levels_matches_model_granularity(self) -> None:
        from htrbench.evaluate import APPLICABLE_LEVELS

        assert APPLICABLE_LEVELS == MODEL_LEVELS

    def test_evaluate_error_is_an_exception(self) -> None:
        from htrbench.evaluate import EvaluateError

        assert issubclass(EvaluateError, Exception)


# ---------------------------------------------------------------------------
# 2. Successful aggregation of four complete model result sets
# ---------------------------------------------------------------------------


class TestEvaluateSuccess:
    def test_result_fields_and_output_files(self, tmp_path: Path) -> None:
        from htrbench.evaluate import EvaluateResult, evaluate

        samples_path, _, run_paths = build_full_fixture(tmp_path)
        output = tmp_path / "eval-out"

        result = evaluate(
            {model: [path] for model, path in run_paths.items()},
            samples_path,
            output,
        )

        assert isinstance(result, EvaluateResult)
        assert result.models == 4
        assert result.samples == TOTAL_SAMPLES
        assert Path(result.output) == output
        assert Path(result.summary) == output / "summary.csv"
        assert (output / "manifest.json").exists()
        assert (output / "summary.csv").exists()

    def test_aggregate_manifest_records_provenance_and_sample_set(self, tmp_path: Path) -> None:
        from htrbench.evaluate import evaluate

        samples_path, _, run_paths = build_full_fixture(tmp_path)

        result = evaluate(
            {model: [path] for model, path in run_paths.items()},
            samples_path,
            tmp_path / "eval-out",
        )

        manifest = json.loads((result.output / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["command"] == "evaluate"
        assert manifest["experiment"] == "zero-shot"
        assert manifest["seed"] == 42
        assert manifest["resamples"] == 2000
        assert manifest["bootstrap"] == "cluster_page"
        assert manifest["samples"]["count"] == TOTAL_SAMPLES
        assert manifest["samples"]["levels"] == SAMPLE_COUNTS
        assert "main-samples.jsonl" in manifest["samples"]["path"]

    def test_aggregate_manifest_models_carry_source_manifest_provenance(
        self, tmp_path: Path
    ) -> None:
        from htrbench.evaluate import evaluate

        samples_path, _, run_paths = build_full_fixture(tmp_path)

        result = evaluate(
            {model: [path] for model, path in run_paths.items()},
            samples_path,
            tmp_path / "eval-out",
        )

        manifest = json.loads((result.output / "manifest.json").read_text(encoding="utf-8"))
        assert set(manifest["models"]) == set(CHECKPOINTS)
        paddle = manifest["models"]["paddleocr"]
        assert paddle["checkpoint"] == CHECKPOINTS["paddleocr"]
        run_entry = paddle["runs"][0]
        for key in ("path", "manifest", "commit", "seed", "config", "hardware"):
            assert key in run_entry, f"run entry must carry {key!r} from the source manifest"
        assert run_entry["commit"] == "f" * 40
        assert run_entry["seed"] == 42
        assert run_entry["config"]["cost_config"] == "configs/custo.yaml"
        assert run_entry["hardware"]["kind"] == "cpu"

    def test_aggregate_levels_have_all_six_metrics_with_ci_for_every_model_level(
        self, tmp_path: Path
    ) -> None:
        from htrbench.evaluate import evaluate

        samples_path, _, run_paths = build_full_fixture(tmp_path)

        result = evaluate(
            {model: [path] for model, path in run_paths.items()},
            samples_path,
            tmp_path / "eval-out",
        )

        manifest = json.loads((result.output / "manifest.json").read_text(encoding="utf-8"))
        for model, levels in MODEL_LEVELS.items():
            model_entry = manifest["models"][model]
            for level in ("words", "lines", "paragraphs"):
                assert level in levels, (
                    f"since issue #38 every model covers {level}; {model} must not be N/A"
                )
                level_entry = model_entry["levels"][level]
                assert level_entry["samples"] == SAMPLE_COUNTS[level]
                assert set(level_entry["metrics"]) == set(METRIC_KEYS)
                for metric in METRIC_KEYS:
                    block = level_entry["metrics"][metric]
                    assert is_number(block["estimate"])
                    assert len(block["ci95"]) == 2
                    assert all(is_number(bound) for bound in block["ci95"])
                    assert (
                        block["ci95"][0] <= block["estimate"] <= block["ci95"][1]
                        or block["ci95"][0] == block["ci95"][1]
                    ), f"{model}/{level}/{metric}: CI must bracket the estimate or degenerate"

    def test_metrics_are_recomputed_from_reference_and_prediction(self, tmp_path: Path) -> None:
        from htrbench.evaluate import evaluate
        from htrbench.metrics import cluster_bootstrap_ci, score

        samples_path, _, run_paths = build_full_fixture(tmp_path)
        seed, resamples = 42, 2000

        result = evaluate(
            {model: [path] for model, path in run_paths.items()},
            samples_path,
            tmp_path / "eval-out",
            seed=seed,
            resamples=resamples,
        )

        manifest = json.loads((result.output / "manifest.json").read_text(encoding="utf-8"))

        trocr_rows = run_rows(run_paths["trocr"] / "lines")
        trocr_lines = manifest["models"]["trocr"]["levels"]["lines"]
        em_values = [score(row["reference"], row["prediction"]).em for row in trocr_rows.values()]
        pages = [row["page"] for row in trocr_rows.values()]
        assert trocr_lines["metrics"]["em"]["estimate"] == pytest.approx(
            sum(em_values) / len(em_values)
        )
        low, high = cluster_bootstrap_ci(
            em_values, pages, seed=seed, resamples=resamples, confidence=0.95
        )
        assert trocr_lines["metrics"]["em"]["ci95"] == pytest.approx([low, high])

        paddle_rows = run_rows(run_paths["paddleocr"] / "lines")
        paddle_lines = manifest["models"]["paddleocr"]["levels"]["lines"]
        paddle_em = [score(row["reference"], row["prediction"]).em for row in paddle_rows.values()]
        assert paddle_lines["metrics"]["em"]["estimate"] == pytest.approx(
            sum(paddle_em) / len(paddle_em)
        )
        assert paddle_lines["metrics"]["em"]["estimate"] < 1.0, (
            "the imperfect prediction must lower the aggregate EM"
        )

    def test_paired_comparisons_cover_every_comparable_pair(self, tmp_path: Path) -> None:
        from htrbench.evaluate import evaluate
        from htrbench.metrics import paired_bootstrap, score

        samples_path, _, run_paths = build_full_fixture(tmp_path)
        seed, resamples = 42, 2000

        result = evaluate(
            {model: [path] for model, path in run_paths.items()},
            samples_path,
            tmp_path / "eval-out",
            seed=seed,
            resamples=resamples,
        )

        manifest = json.loads((result.output / "manifest.json").read_text(encoding="utf-8"))
        paired = manifest["paired"]
        found = {(entry["level"], frozenset((entry["a"], entry["b"]))) for entry in paired}
        expected: set[tuple[str, frozenset[str]]] = set()
        for level in LEVEL_ORDER:
            applicable = [model for model in MODEL_ORDER if level in MODEL_LEVELS[model]]
            for i, a in enumerate(applicable):
                for b in applicable[i + 1 :]:
                    expected.add((level, frozenset((a, b))))
        assert found == expected, "every applicable model pair needs a paired test per level"

        for entry in paired:
            assert entry["metric"] == "em"
            assert entry["samples"] == SAMPLE_COUNTS[entry["level"]]
            assert is_number(entry["estimate"])
            assert len(entry["ci95"]) == 2
            assert all(is_number(bound) for bound in entry["ci95"])
            assert is_number(entry["p_value"])
            assert isinstance(entry["indistinguishable"], bool)

        comparison = next(
            entry
            for entry in paired
            if entry["level"] == "lines" and {entry["a"], entry["b"]} == {"paddleocr", "trocr"}
        )
        rows_a = run_rows(run_paths[comparison["a"]] / "lines")
        rows_b = run_rows(run_paths[comparison["b"]] / "lines")
        differences = [
            score(rows_b[sample_id]["reference"], rows_b[sample_id]["prediction"]).em
            - score(rows_a[sample_id]["reference"], rows_a[sample_id]["prediction"]).em
            for sample_id in rows_a
        ]
        expected_result = paired_bootstrap(differences, seed=seed, resamples=resamples)
        assert comparison["estimate"] == pytest.approx(expected_result.estimate)
        assert comparison["ci95"] == pytest.approx(
            [expected_result.ci_low, expected_result.ci_high]
        )
        assert comparison["p_value"] == pytest.approx(expected_result.p_value)
        assert comparison["indistinguishable"] == expected_result.indistinguishable

        paragraph_comparison = next(
            entry
            for entry in paired
            if entry["level"] == "paragraphs" and {entry["a"], entry["b"]} == {"paddleocr", "trocr"}
        )
        rows_a = run_rows(run_paths[paragraph_comparison["a"]] / "paragraphs")
        rows_b = run_rows(run_paths[paragraph_comparison["b"]] / "paragraphs")
        differences = [
            score(
                rows_b[sample_id]["reference"],
                rows_b[sample_id]["prediction"],
                paragraph=True,
            ).em
            - score(
                rows_a[sample_id]["reference"],
                rows_a[sample_id]["prediction"],
                paragraph=True,
            ).em
            for sample_id in rows_a
        ]
        expected_result = paired_bootstrap(differences, seed=seed, resamples=resamples)
        assert paragraph_comparison["estimate"] == pytest.approx(expected_result.estimate), (
            "paragraph paired comparisons must score both sides with paragraph=True "
            "(dehyphenation); a plain-scored implementation would differ here"
        )
        assert paragraph_comparison["ci95"] == pytest.approx(
            [expected_result.ci_low, expected_result.ci_high]
        )
        assert paragraph_comparison["p_value"] == pytest.approx(expected_result.p_value)
        assert paragraph_comparison["indistinguishable"] == expected_result.indistinguishable


# ---------------------------------------------------------------------------
# 3. summary.csv
# ---------------------------------------------------------------------------


class TestSummaryCsv:
    def test_header_and_one_row_per_model_and_level_in_order(self, tmp_path: Path) -> None:
        from htrbench.evaluate import evaluate

        samples_path, _, run_paths = build_full_fixture(tmp_path)

        result = evaluate(
            {model: [path] for model, path in run_paths.items()},
            samples_path,
            tmp_path / "eval-out",
        )

        header, rows = read_summary(result.summary)
        assert header == SUMMARY_HEADER.split(","), (
            "the summary header must be exactly the agreed column list, with 'mode' "
            "right after 'level'"
        )
        assert [(row[0], row[1]) for row in rows] == [
            (model, level) for model in MODEL_ORDER for level in LEVEL_ORDER
        ]

    def test_mode_column_distinguishes_isolated_from_pipeline(self, tmp_path: Path) -> None:
        from htrbench.evaluate import evaluate

        samples_path, _, run_paths = build_full_fixture(tmp_path)

        result = evaluate(
            {model: [path] for model, path in run_paths.items()},
            samples_path,
            tmp_path / "eval-out",
        )

        header, rows = read_summary(result.summary)
        assert header[2] == "mode"
        mode_by_key = {(row[0], row[1]): row[2] for row in rows}
        for model in ("paddleocr", "trocr"):
            assert mode_by_key[(model, "paragraphs")] == "pipeline", (
                f"{model} paragraphs must be labelled mode=pipeline"
            )
            assert mode_by_key[(model, "words")] == "isolated"
            assert mode_by_key[(model, "lines")] == "isolated"
        for model in ("qwen-4b", "qwen-8b"):
            assert mode_by_key[(model, "paragraphs")] == "isolated", (
                f"{model} paragraphs stay isolated (vlm), never pipeline"
            )
            assert mode_by_key[(model, "words")] == "isolated"
            assert mode_by_key[(model, "lines")] == "isolated"

    def test_no_na_cells_remain(self, tmp_path: Path) -> None:
        from htrbench.evaluate import evaluate

        samples_path, _, run_paths = build_full_fixture(tmp_path)

        result = evaluate(
            {model: [path] for model, path in run_paths.items()},
            samples_path,
            tmp_path / "eval-out",
        )

        _, rows = read_summary(result.summary)
        for row in rows:
            assert "N/A" not in row, (
                f"no cell may remain N/A now that paragraphs are covered: {row!r}"
            )

    def test_paragraph_cells_are_numeric(self, tmp_path: Path) -> None:
        from htrbench.evaluate import evaluate

        samples_path, _, run_paths = build_full_fixture(tmp_path)

        result = evaluate(
            {model: [path] for model, path in run_paths.items()},
            samples_path,
            tmp_path / "eval-out",
        )

        _, rows = read_summary(result.summary)
        by_key = {(row[0], row[1]): row for row in rows}
        for model in MODEL_ORDER:
            row = by_key[(model, "paragraphs")]
            assert row[3] == str(SAMPLE_COUNTS["paragraphs"])
            # Metric estimates sit at every third cell starting at index 4.
            for index in (4, 7, 10, 13, 16, 19):
                assert is_number(float(row[index])), (
                    f"{model} paragraphs metric cell {header_name(index)} must be numeric"
                )
                assert is_number(float(row[index + 1])), "CI low must be numeric"
                assert is_number(float(row[index + 2])), "CI high must be numeric"

    def test_numeric_cells_match_the_aggregated_metrics(self, tmp_path: Path) -> None:
        from htrbench.evaluate import evaluate

        samples_path, _, run_paths = build_full_fixture(tmp_path)

        result = evaluate(
            {model: [path] for model, path in run_paths.items()},
            samples_path,
            tmp_path / "eval-out",
        )

        _, rows = read_summary(result.summary)
        by_key = {(row[0], row[1]): row for row in rows}

        trocr_words = by_key[("trocr", "words")]
        assert trocr_words[3] == str(SAMPLE_COUNTS["words"])
        assert float(trocr_words[4]) == 1.0, "trocr words predictions are exact matches"
        for cell in trocr_words[4:6]:
            assert is_number(float(cell))

        paddle_lines = by_key[("paddleocr", "lines")]
        assert float(paddle_lines[4]) == pytest.approx(2.0 / 3.0), (
            "one imperfect prediction among three must give EM 2/3"
        )
        for index in (4, 7, 10, 13, 16, 19):
            assert is_number(float(paddle_lines[index])), (
                "every metric estimate cell must be a number"
            )
            assert is_number(float(paddle_lines[index + 1]))
            assert is_number(float(paddle_lines[index + 2]))


def header_name(index: int) -> str:
    return SUMMARY_HEADER.split(",")[index]


# ---------------------------------------------------------------------------
# 3b. Paragraph scoring, raw sensitivity and mode validation (issue #38)
# ---------------------------------------------------------------------------


class TestParagraphScoring:
    def test_paddle_and_trocr_paragraph_metrics_use_dehyphenation(self, tmp_path: Path) -> None:
        from htrbench.evaluate import evaluate

        samples_path, _, run_paths = build_full_fixture(tmp_path)

        result = evaluate(
            {model: [path] for model, path in run_paths.items()},
            samples_path,
            tmp_path / "eval-out",
        )

        manifest = json.loads((result.output / "manifest.json").read_text(encoding="utf-8"))
        # PaddleOCR's paragraph prediction for the hyphen sample is the exact
        # dehyphenated reference, so paragraph=True gives EM 1.0. TrOCR's
        # fixture prediction mis-spells the dehyphenated word ("amplamentemente"),
        # so only the other paragraph sample matches and paragraph=True gives
        # EM 0.5 — which also keeps the paired comparison non-trivial.
        paddle_em = manifest["models"]["paddleocr"]["levels"]["paragraphs"]["metrics"]["em"]
        assert paddle_em["estimate"] == pytest.approx(1.0), (
            "paddleocr paragraph EM must be computed with paragraph=True "
            f"(dehyphenation), got {paddle_em['estimate']!r}"
        )
        trocr_em = manifest["models"]["trocr"]["levels"]["paragraphs"]["metrics"]["em"]
        assert trocr_em["estimate"] == pytest.approx(0.5), (
            "trocr paragraph EM must be computed with paragraph=True: the dehyphenated "
            f"reference matches only one of two samples, got {trocr_em['estimate']!r}"
        )

    def test_qwen_paragraph_cells_are_rescored_with_paragraph_normalization(
        self, tmp_path: Path
    ) -> None:
        from htrbench.evaluate import evaluate

        samples_path, _, run_paths = build_full_fixture(tmp_path)

        result = evaluate(
            {model: [path] for model, path in run_paths.items()},
            samples_path,
            tmp_path / "eval-out",
        )

        manifest = json.loads((result.output / "manifest.json").read_text(encoding="utf-8"))
        for model in ("qwen-4b", "qwen-8b"):
            em = manifest["models"][model]["levels"]["paragraphs"]["metrics"]["em"]
            assert em["estimate"] == pytest.approx(1.0), (
                f"{model} paragraph cells must be re-scored with paragraph=True, "
                f"got {em['estimate']!r}"
            )

    def test_paragraph_cells_record_the_raw_unnormalized_scores(self, tmp_path: Path) -> None:
        from htrbench.evaluate import evaluate

        samples_path, _, run_paths = build_full_fixture(tmp_path)

        result = evaluate(
            {model: [path] for model, path in run_paths.items()},
            samples_path,
            tmp_path / "eval-out",
        )

        manifest = json.loads((result.output / "manifest.json").read_text(encoding="utf-8"))
        for model in MODEL_ORDER:
            level_entry = manifest["models"][model]["levels"]["paragraphs"]
            raw = level_entry.get("raw") or level_entry.get("sensitivity")
            assert isinstance(raw, dict) and raw, (
                f"{model} paragraph cell must record the raw/un-normalized scores"
            )
            raw_em = raw["em"]
            assert raw_em["estimate"] == pytest.approx(RAW_PARAGRAPH_EM), (
                f"{model} raw paragraph EM must reflect the plain (un-dehyphenated) "
                f"scoring ({RAW_PARAGRAPH_EM}), got {raw_em['estimate']!r}"
            )
            assert len(raw_em["ci95"]) == 2
            assert all(is_number(bound) for bound in raw_em["ci95"])

    def test_word_and_line_cells_keep_the_plain_scoring(self, tmp_path: Path) -> None:
        from htrbench.evaluate import evaluate

        samples_path, _, run_paths = build_full_fixture(tmp_path)

        result = evaluate(
            {model: [path] for model, path in run_paths.items()},
            samples_path,
            tmp_path / "eval-out",
        )

        manifest = json.loads((result.output / "manifest.json").read_text(encoding="utf-8"))
        paddle_lines = manifest["models"]["paddleocr"]["levels"]["lines"]["metrics"]
        assert paddle_lines["em"]["estimate"] == pytest.approx(2.0 / 3.0), (
            "word/line cells must keep the plain word/line scoring"
        )


class TestAggregateMode:
    def test_aggregate_manifest_records_mode_per_cell(self, tmp_path: Path) -> None:
        from htrbench.evaluate import evaluate

        samples_path, _, run_paths = build_full_fixture(tmp_path)

        result = evaluate(
            {model: [path] for model, path in run_paths.items()},
            samples_path,
            tmp_path / "eval-out",
        )

        manifest = json.loads((result.output / "manifest.json").read_text(encoding="utf-8"))
        for model in ("paddleocr", "trocr"):
            levels = manifest["models"][model]["levels"]
            assert levels["paragraphs"]["mode"] == "pipeline"
            assert levels["words"]["mode"] == "isolated"
            assert levels["lines"]["mode"] == "isolated"
        for model in ("qwen-4b", "qwen-8b"):
            levels = manifest["models"][model]["levels"]
            assert levels["paragraphs"]["mode"] == "isolated"
            assert levels["words"]["mode"] == "isolated"


class TestParagraphModeValidation:
    @pytest.mark.parametrize("bad_mode", ["rec", "line", "vlm"])
    def test_paragraph_run_with_a_recognizer_mode_is_rejected(
        self, tmp_path: Path, bad_mode: str
    ) -> None:
        from htrbench.evaluate import EvaluateError, evaluate

        samples_path, entries, run_paths = build_full_fixture(tmp_path)
        paragraphs = [entry for entry in entries if entry["level"] == "paragraphs"]
        write_run_dir(
            run_paths["paddleocr"] / "paragraphs",
            "paddleocr",
            "paragraphs",
            paragraphs,
            mode=bad_mode,
        )

        with pytest.raises(EvaluateError) as excinfo:
            evaluate(
                {model: [path] for model, path in run_paths.items()},
                samples_path,
                tmp_path / "eval-out",
                resamples=10,
            )

        message = str(excinfo.value).lower()
        assert "paddleocr" in message
        assert "paragraph" in message
        assert "pipeline" in message, (
            f"the error must say the paragraph run needs mode=pipeline, got: {excinfo.value}"
        )

    @pytest.mark.parametrize("bad_mode", ["pipeline", "rec", "line"])
    def test_qwen_paragraph_run_with_a_non_vlm_mode_is_rejected(
        self, tmp_path: Path, bad_mode: str
    ) -> None:
        from htrbench.evaluate import EvaluateError, evaluate

        samples_path, entries, run_paths = build_full_fixture(tmp_path)
        paragraphs = [entry for entry in entries if entry["level"] == "paragraphs"]
        write_run_dir(
            run_paths["qwen-4b"] / "paragraphs",
            "qwen-4b",
            "paragraphs",
            paragraphs,
            mode=bad_mode,
        )

        with pytest.raises(EvaluateError) as excinfo:
            evaluate(
                {model: [path] for model, path in run_paths.items()},
                samples_path,
                tmp_path / "eval-out",
                resamples=10,
            )

        message = str(excinfo.value).lower()
        assert "qwen-4b" in message
        assert bad_mode in message

    def test_run_without_mode_is_rejected(self, tmp_path: Path) -> None:
        from htrbench.evaluate import EvaluateError, evaluate

        samples_path, _, run_paths = build_full_fixture(tmp_path)
        all_entries = [
            json.loads(line)
            for line in samples_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        paragraph_entries = [entry for entry in all_entries if entry["level"] == "paragraphs"]
        write_run_dir(
            run_paths["paddleocr"] / "paragraphs",
            "paddleocr",
            "paragraphs",
            paragraph_entries,
            drop_fields=("mode",),
        )

        with pytest.raises(EvaluateError) as excinfo:
            evaluate(
                {model: [path] for model, path in run_paths.items()},
                samples_path,
                tmp_path / "eval-out",
                resamples=10,
            )

        assert "mode" in str(excinfo.value).lower()

    @pytest.mark.parametrize(
        ("model", "level"), [("paddleocr", "words"), ("paddleocr", "lines"), ("trocr", "lines")]
    )
    def test_word_or_line_run_with_pipeline_mode_is_rejected(
        self, tmp_path: Path, model: str, level: str
    ) -> None:
        from htrbench.evaluate import EvaluateError, evaluate

        samples_path, entries, run_paths = build_full_fixture(tmp_path)
        level_entries = [entry for entry in entries if entry["level"] == level]
        write_run_dir(
            run_paths[model] / level,
            model,
            level,
            level_entries,
            mode="pipeline",
        )

        with pytest.raises(EvaluateError) as excinfo:
            evaluate(
                {model_name: [path] for model_name, path in run_paths.items()},
                samples_path,
                tmp_path / "eval-out",
                resamples=10,
            )

        message = str(excinfo.value).lower()
        assert model in message
        assert level in message
        assert "pipeline" in message, (
            "the error must say the pipeline mode is invalid at word/line level"
        )


# ---------------------------------------------------------------------------
# 4. Validation errors
# ---------------------------------------------------------------------------


class TestMissingModel:
    @pytest.mark.parametrize("model", MODEL_ORDER)
    def test_missing_canonical_model_raises_naming_it(self, tmp_path: Path, model: str) -> None:
        from htrbench.evaluate import EvaluateError, evaluate

        samples_path, _, run_paths = build_full_fixture(tmp_path)
        runs = {m: [path] for m, path in run_paths.items() if m != model}

        with pytest.raises(EvaluateError) as excinfo:
            evaluate(runs, samples_path, tmp_path / "eval-out", resamples=10)

        assert model in str(excinfo.value)


class TestCoverageHole:
    def test_missing_sample_in_a_model_level_raises_naming_model_level_and_count(
        self, tmp_path: Path
    ) -> None:
        from htrbench.evaluate import EvaluateError, evaluate

        samples_path, entries, run_paths = build_full_fixture(tmp_path)
        words = [entry for entry in entries if entry["level"] == "words"]
        write_run_dir(
            run_paths["paddleocr"] / "words",
            "paddleocr",
            "words",
            words[:-1],
        )

        with pytest.raises(EvaluateError) as excinfo:
            evaluate(
                {model: [path] for model, path in run_paths.items()},
                samples_path,
                tmp_path / "eval-out",
                resamples=10,
            )

        message = str(excinfo.value)
        assert "paddleocr" in message
        assert "words" in message
        assert "1" in message, "the error must report the number of missing samples"

    def test_extra_sample_in_a_model_level_raises(self, tmp_path: Path) -> None:
        from htrbench.evaluate import EvaluateError, evaluate

        samples_path, entries, run_paths = build_full_fixture(tmp_path)
        words = [entry for entry in entries if entry["level"] == "words"]
        extra = dict(words[0], sample_id="words-999", text="texto extra")
        write_run_dir(
            run_paths["paddleocr"] / "words",
            "paddleocr",
            "words",
            [*words, extra],
        )

        with pytest.raises(EvaluateError) as excinfo:
            evaluate(
                {model: [path] for model, path in run_paths.items()},
                samples_path,
                tmp_path / "eval-out",
                resamples=10,
            )

        message = str(excinfo.value)
        assert "paddleocr" in message
        assert "words" in message


class TestDuplicateSampleId:
    def test_duplicate_sample_id_across_a_models_runs_raises(self, tmp_path: Path) -> None:
        from htrbench.evaluate import EvaluateError, evaluate

        samples_path, entries, run_paths = build_full_fixture(tmp_path)
        words = [entry for entry in entries if entry["level"] == "words"]
        repeated = write_run_dir(
            tmp_path / "runs" / "paddleocr-words-repeat",
            "paddleocr",
            "words",
            words,
        )

        with pytest.raises(EvaluateError) as excinfo:
            evaluate(
                {"paddleocr": [run_paths["paddleocr"], repeated]}
                | {model: [path] for model, path in run_paths.items() if model != "paddleocr"},
                samples_path,
                tmp_path / "eval-out",
                resamples=10,
            )

        assert "duplicate" in str(excinfo.value).lower()


class TestSourceManifestFields:
    @pytest.mark.parametrize("field", ("commit", "seed", "config", "hardware"))
    def test_missing_or_empty_source_manifest_field_raises_naming_field_and_file(
        self, tmp_path: Path, field: str
    ) -> None:
        from htrbench.evaluate import EvaluateError, evaluate

        samples_path, entries, run_paths = build_full_fixture(tmp_path)
        words = [entry for entry in entries if entry["level"] == "words"]
        write_run_dir(
            run_paths["qwen-4b"] / "words",
            "qwen-4b",
            "words",
            words,
            drop_fields=(field,),
        )

        with pytest.raises(EvaluateError) as excinfo:
            evaluate(
                {model: [path] for model, path in run_paths.items()},
                samples_path,
                tmp_path / "eval-out",
                resamples=10,
            )

        message = str(excinfo.value)
        assert field in message, "the error must name the offending field"
        assert "manifest.json" in message, "the error must name the offending file"


class TestCheckpointMismatch:
    def test_run_with_wrong_checkpoint_raises(self, tmp_path: Path) -> None:
        from htrbench.evaluate import EvaluateError, evaluate

        samples_path, entries, run_paths = build_full_fixture(tmp_path)
        words = [entry for entry in entries if entry["level"] == "words"]
        write_run_dir(
            run_paths["qwen-4b"] / "words",
            "qwen-4b",
            "words",
            words,
            checkpoint=CHECKPOINTS["qwen-8b"],
        )

        with pytest.raises(EvaluateError) as excinfo:
            evaluate(
                {model: [path] for model, path in run_paths.items()},
                samples_path,
                tmp_path / "eval-out",
                resamples=10,
            )

        assert CHECKPOINTS["qwen-4b"] in str(excinfo.value)


# ---------------------------------------------------------------------------
# 5. CLI: htrbench evaluate
# ---------------------------------------------------------------------------


class TestCliEvaluate:
    def test_help_lists_evaluate(self) -> None:
        result = run_module("--help")

        assert result.returncode == 0, result.stderr
        assert "evaluate" in result.stdout

    def test_full_evaluation_exits_zero_and_prints_model_and_sample_counts(
        self, tmp_path: Path
    ) -> None:
        from htrbench.evaluate import evaluate as _evaluate  # noqa: F401

        samples_path, _, run_paths = build_full_fixture(tmp_path)
        output = tmp_path / "eval-out"

        result = run_module(
            "evaluate",
            "--samples",
            str(samples_path),
            "--output",
            str(output),
            "--run",
            f"paddleocr={run_paths['paddleocr']}",
            "--run",
            f"trocr={run_paths['trocr']}",
            "--run",
            f"qwen-4b={run_paths['qwen-4b']}",
            "--run",
            f"qwen-8b={run_paths['qwen-8b']}",
        )

        assert result.returncode == 0, result.stderr
        combined = result.stdout + result.stderr
        assert "Traceback" not in combined
        assert re.search(r"\b4\b", result.stdout), "the summary must print the model count"
        assert re.search(r"\b8\b", result.stdout), "the summary must print the sample count"
        assert (output / "manifest.json").exists()
        assert (output / "summary.csv").exists()

    def test_missing_model_exits_one_naming_it_without_traceback(self, tmp_path: Path) -> None:
        samples_path, _, run_paths = build_full_fixture(tmp_path)

        result = run_module(
            "evaluate",
            "--samples",
            str(samples_path),
            "--output",
            str(tmp_path / "eval-out"),
            "--run",
            f"paddleocr={run_paths['paddleocr']}",
            "--run",
            f"trocr={run_paths['trocr']}",
            "--run",
            f"qwen-4b={run_paths['qwen-4b']}",
        )

        assert result.returncode == 1
        assert "qwen-8b" in result.stderr
        assert "Traceback" not in result.stdout + result.stderr

    def test_invalid_run_syntax_exits_non_zero_naming_run_without_traceback(
        self, tmp_path: Path
    ) -> None:
        samples_path, _, run_paths = build_full_fixture(tmp_path)

        result = run_module(
            "evaluate",
            "--samples",
            str(samples_path),
            "--output",
            str(tmp_path / "eval-out"),
            "--run",
            f"paddleocr={run_paths['paddleocr']}",
            "--run",
            str(run_paths["trocr"]),
        )

        assert result.returncode != 0
        combined = result.stdout + result.stderr
        assert "--run" in combined, "the error must name the offending option"
        assert "Traceback" not in combined


# ---------------------------------------------------------------------------
# 6. Benchmark --sample-file / samples_file support
# ---------------------------------------------------------------------------


def write_sample_file(path: Path, entries: Sequence[dict], indices: Sequence[int]) -> list[dict]:
    chosen = [entries[index] for index in indices]
    path.write_text("\n".join(json.dumps(entry) for entry in chosen) + "\n", encoding="utf-8")
    return chosen


class TestPaddleSampleFile:
    def test_samples_file_selects_file_entries_in_order_and_ignores_samples(
        self, tmp_path: Path
    ) -> None:
        from htrbench.paddle import run_benchmark

        index, root, entries = build_index(tmp_path, n=30, extras=True)
        cost_path = write_cost_config(tmp_path / "custo.yaml")
        chosen = write_sample_file(tmp_path / "picked.jsonl", entries, (5, 1, 9, 3, 7, 31))
        assert chosen[-1]["split"] == "training", (
            "the fixture must include a non-matching split entry to prove filtering"
        )

        result = run_benchmark(
            index,
            root,
            tmp_path / "out",
            level="lines",
            samples=20,
            seed=42,
            device="cpu",
            cost_config=cost_path,
            transcriber=FakeTranscriber(),
            samples_file=tmp_path / "picked.jsonl",
        )

        assert result.images == 5, "--samples must be ignored in favor of the sample file"
        table = pq.read_table(tmp_path / "out" / "predictions.parquet")
        ids = table.column("sample_id").to_pylist()
        assert ids == [entry["sample_id"] for entry in chosen if entry["split"] == "test"]

        manifest = run_manifest(tmp_path / "out")
        assert str(manifest["config"]["sample_file"]) == str(tmp_path / "picked.jsonl")
        assert manifest["config"]["samples"] == 5, (
            "the config must record the number of selected samples, not the --samples default"
        )

    def test_sample_file_without_matching_entries_raises_benchmark_error(
        self, tmp_path: Path
    ) -> None:
        from htrbench.paddle import BenchmarkError, run_benchmark

        index, root, entries = build_index(tmp_path, n=5)
        cost_path = write_cost_config(tmp_path / "custo.yaml")
        chosen = [entry for entry in entries if entry["level"] == "words"]
        sample_file = tmp_path / "wrong-level.jsonl"
        sample_file.write_text(
            "\n".join(json.dumps(entry) for entry in chosen) + "\n", encoding="utf-8"
        )

        with pytest.raises(BenchmarkError) as excinfo:
            run_benchmark(
                index,
                root,
                tmp_path / "out",
                level="lines",
                samples=5,
                seed=42,
                device="cpu",
                cost_config=cost_path,
                transcriber=FakeTranscriber(),
                samples_file=sample_file,
            )

        assert "picked" in str(excinfo.value) or "sample file" in str(excinfo.value).lower()


class TestTrocrSampleFile:
    def test_samples_file_selects_file_entries_in_order_and_records_it_in_config(
        self, tmp_path: Path
    ) -> None:
        from htrbench.trocr import run_benchmark

        index, root, entries = build_index(tmp_path, n=10)
        cost_path = write_cost_config(tmp_path / "custo.yaml")
        chosen = write_sample_file(tmp_path / "picked.jsonl", entries, (7, 2, 4))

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
            samples_file=tmp_path / "picked.jsonl",
        )

        ids = (
            pq.read_table(tmp_path / "out" / "predictions.parquet").column("sample_id").to_pylist()
        )
        assert ids == [entry["sample_id"] for entry in chosen]
        manifest = run_manifest(tmp_path / "out")
        assert str(manifest["config"]["sample_file"]) == str(tmp_path / "picked.jsonl")
        assert manifest["config"]["samples"] == 3, (
            "the config must record the number of selected samples, not the --samples default"
        )


class TestQwenSampleFile:
    def test_samples_file_selects_file_entries_in_order_and_records_it_in_config(
        self, tmp_path: Path
    ) -> None:
        from htrbench.qwen import run_benchmark

        index, root, entries = build_index(tmp_path, n=10)
        cost_path = write_cost_config(tmp_path / "custo.yaml")
        chosen = write_sample_file(tmp_path / "picked.jsonl", entries, (4, 0, 8))

        run_benchmark(
            index,
            root,
            tmp_path / "out",
            level="lines",
            samples=20,
            seed=42,
            device="cpu",
            allow_cpu=True,
            cost_config=cost_path,
            transcriber=FakeTranscriber(),
            samples_file=tmp_path / "picked.jsonl",
        )

        ids = (
            pq.read_table(tmp_path / "out" / "predictions.parquet").column("sample_id").to_pylist()
        )
        assert ids == [entry["sample_id"] for entry in chosen]
        manifest = run_manifest(tmp_path / "out")
        assert str(manifest["config"]["sample_file"]) == str(tmp_path / "picked.jsonl")
        assert manifest["config"]["samples"] == 3, (
            "the config must record the number of selected samples, not the --samples default"
        )


# ---------------------------------------------------------------------------
# 7. Provenance: current_commit and manifest provenance
# ---------------------------------------------------------------------------


class TestProvenance:
    def test_current_commit_returns_a_40_hex_sha_inside_this_repo(self) -> None:
        from htrbench.provenance import current_commit

        commit = current_commit()

        assert isinstance(commit, str)
        assert re.fullmatch(r"[0-9a-f]{40}", commit), (
            f"current_commit must return the 40-char HEAD sha, got {commit!r}"
        )

    def test_benchmark_manifests_record_commit_and_config(self, tmp_path: Path) -> None:
        import htrbench.paddle as paddle_module
        import htrbench.qwen as qwen_module
        import htrbench.trocr as trocr_module
        from htrbench.provenance import current_commit

        index, root, _ = build_index(tmp_path, n=3)
        cost_path = write_cost_config(tmp_path / "custo.yaml")

        paddle_module.run_benchmark(
            index,
            root,
            tmp_path / "out-paddle",
            level="lines",
            samples=3,
            seed=42,
            device="cpu",
            cost_config=cost_path,
            transcriber=FakeTranscriber(),
        )
        trocr_module.run_benchmark(
            index,
            root,
            tmp_path / "out-trocr",
            level="lines",
            samples=3,
            seed=42,
            device="cpu",
            cost_config=cost_path,
            transcriber=FakeTranscriber(),
        )
        qwen_module.run_benchmark(
            index,
            root,
            tmp_path / "out-qwen",
            level="lines",
            samples=3,
            seed=42,
            device="cpu",
            allow_cpu=True,
            cost_config=cost_path,
            transcriber=FakeTranscriber(),
        )

        for name, checkpoint in (
            ("out-paddle", paddle_module._REC_CHECKPOINT),
            ("out-trocr", trocr_module.TROCR_CHECKPOINT),
            ("out-qwen", qwen_module.QWEN_CHECKPOINT),
        ):
            manifest = run_manifest(tmp_path / name)
            assert manifest["commit"] == current_commit(), (
                f"{name} manifest must record the current commit"
            )
            config = manifest["config"]
            assert isinstance(config, dict) and config, "config must be a non-empty dict"
            assert str(config["cost_config"]) == str(cost_path), (
                "config must record the cost config argument as given"
            )
            assert str(config["checkpoint"]) == checkpoint
            assert config["level"] == "lines"
            assert config["split"] == "test"
            assert config["seed"] == 42
