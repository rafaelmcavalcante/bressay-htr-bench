"""Black-box tests for metrics, confidence intervals and paired comparison (issue #6).

Two layers are exercised:

- Unit tests against the ``htrbench.metrics`` public seam (``score``,
  ``normalize_text``, ``cluster_bootstrap_ci``, ``naive_bootstrap_ci``,
  ``paired_bootstrap``). These fail with ``ModuleNotFoundError`` while the
  module does not exist — the expected failure for this phase.
- CLI tests running ``python -m htrbench metrics`` as a subprocess (same
  harness as ``test_cli.py``), against the versioned legacy fixtures in
  ``tests/fixtures/legacy/`` and small synthetic CSVs built in ``tmp_path``.

Expected values are never reimplemented: the legacy CSVs carry the prior
published per-sample metrics, and the tests require the new implementation
to reproduce them within 1e-9.
"""

import csv
import json
import math
import random
import re
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from test_cli import REPO_ROOT, run_module

LEGACY_DIR = REPO_ROOT / "tests" / "fixtures" / "legacy"
LEGACY_MODELS = (
    "paddle_cpu",
    "paddle_gpu",
    "trocr_cpu",
    "trocr_gpu",
    "qwen_gpu",
    "qwen_ft_gpu",
)

# manifest metric -> column of the legacy CSVs holding the published value.
LEGACY_COLUMN = {
    "em": "Accuracy",
    "em80": "Accuracy80",
    "cer": "CER",
    "wer": "WER",
    "levenshtein": "Levenshtein",
    "similarity": "Similaridade",
}

METRIC_KEYS = ("em", "em80", "cer", "wer", "levenshtein", "similarity")

TOLERANCE = 1e-9


def read_legacy(model: str) -> list[dict[str, str]]:
    path = LEGACY_DIR / f"resultados_{model}_bressay.csv"
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def assert_within_1e9(actual: float, published: float, context: str) -> None:
    assert abs(actual - published) <= TOLERANCE, (
        f"{context}: got {actual!r}, published {published!r}"
    )


def write_predictions(path: Path, header: list[str], rows: list[list[str]]) -> Path:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)
    return path


def write_predictions_parquet(path: Path, columns: list[str], rows: list[list[str]]) -> Path:
    table = pa.table({column: [row[i] for row in rows] for i, column in enumerate(columns)})
    pq.write_table(table, path)
    return path


def run_metrics(
    predictions: Path, output: Path, *, compare: Path | None = None, **flags: int
) -> Any:
    args = ["metrics", "--predictions", str(predictions), "--output", str(output)]
    if compare is not None:
        args += ["--compare", str(compare)]
    for name, value in flags.items():
        args += [f"--{name.replace('_', '-')}", str(value)]
    return run_module(*args)


def read_manifest(output: Path) -> dict:
    return json.loads((output / "manifest.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# 1. Reproduces the published per-sample metrics of the prior work
# ---------------------------------------------------------------------------


class TestLegacyPerSampleReproduction:
    @pytest.mark.parametrize("model", LEGACY_MODELS)
    def test_score_reproduces_every_published_row_within_1e9(self, model: str) -> None:
        from htrbench.metrics import score

        rows = read_legacy(model)
        assert len(rows) == 498, f"{model}: expected 498 published rows"

        for i, row in enumerate(rows):
            metrics = score(row["Gabarito"], row["Predicao"])
            context = f"{model} row {i} ({row['Arquivo']})"
            assert_within_1e9(metrics.em, float(row["Accuracy"]), f"em {context}")
            assert_within_1e9(metrics.em80, float(row["Accuracy80"]), f"em80 {context}")
            assert_within_1e9(metrics.cer, float(row["CER"]), f"cer {context}")
            assert_within_1e9(metrics.wer, float(row["WER"]), f"wer {context}")
            assert metrics.levenshtein == int(row["Levenshtein"]), f"levenshtein {context}"
            assert_within_1e9(
                metrics.similarity, float(row["Similaridade"]), f"similarity {context}"
            )


class TestLegacyAggregateReproduction:
    @pytest.mark.parametrize("model", LEGACY_MODELS)
    def test_cli_estimates_equal_the_mean_of_each_published_column(
        self, model: str, tmp_path: Path
    ) -> None:
        predictions = LEGACY_DIR / f"resultados_{model}_bressay.csv"
        output = tmp_path / f"out-{model}"

        result = run_metrics(predictions, output, resamples=200, seed=42)

        assert result.returncode == 0, result.stderr
        assert "Traceback" not in result.stdout + result.stderr
        manifest = read_manifest(output)

        rows = read_legacy(model)
        assert manifest["counts"]["total"] == 498
        assert manifest["counts"]["evaluated"] == 498
        assert manifest["counts"]["discarded_empty_reference"] == 0

        for metric, column in LEGACY_COLUMN.items():
            published_mean = sum(float(row[column]) for row in rows) / len(rows)
            estimate = manifest["metrics"][metric]["estimate"]
            assert_within_1e9(
                estimate, published_mean, f"{model} aggregate {metric} vs mean({column})"
            )


# ---------------------------------------------------------------------------
# 2. Cluster bootstrap resamples pages, not samples
# ---------------------------------------------------------------------------


class TestClusterBootstrap:
    def test_cluster_ci_of_two_values_on_one_page_is_degenerate(self) -> None:
        # Both values belong to the same page, so every page resample draws
        # the whole page and every replicate mean is 0.5. A naive (sample)
        # bootstrap would instead span the full [0, 1] range.
        from htrbench.metrics import cluster_bootstrap_ci, naive_bootstrap_ci

        cluster = cluster_bootstrap_ci([0.0, 1.0], ["0558-005", "0558-005"], seed=42, resamples=500)
        naive = naive_bootstrap_ci([0.0, 1.0], seed=42, resamples=500)

        assert cluster == (0.5, 0.5)
        assert naive == (0.0, 1.0)

    def test_cluster_ci_is_wider_than_naive_for_page_correlated_data(self) -> None:
        # Synthetic page-level correlation: each page carries a large offset
        # shared by all of its samples, plus small within-page noise. The
        # cluster bootstrap must propagate that correlation into a wider CI.
        from htrbench.metrics import cluster_bootstrap_ci, naive_bootstrap_ci

        rng = random.Random(123)
        values: list[float] = []
        pages: list[str] = []
        for page in range(80):
            offset = rng.gauss(0.0, 1.0)
            for _sample in range(6):
                values.append(offset + rng.gauss(0.0, 0.1))
                pages.append(f"page-{page:03d}")

        cluster_low, cluster_high = cluster_bootstrap_ci(values, pages, seed=42, resamples=500)
        naive_low, naive_high = naive_bootstrap_ci(values, seed=42, resamples=500)

        cluster_width = cluster_high - cluster_low
        naive_width = naive_high - naive_low
        assert cluster_width > naive_width, (
            f"cluster CI width {cluster_width} should exceed naive width {naive_width} "
            "for page-correlated data"
        )

    def test_same_seed_reproduces_the_same_interval(self) -> None:
        from htrbench.metrics import cluster_bootstrap_ci, naive_bootstrap_ci

        values = [0.1, 0.4, 0.35, 0.8, 0.65]
        pages = ["a", "a", "b", "b", "c"]

        assert cluster_bootstrap_ci(values, pages, seed=7, resamples=300) == cluster_bootstrap_ci(
            values, pages, seed=7, resamples=300
        )
        assert naive_bootstrap_ci(values, seed=7, resamples=300) == naive_bootstrap_ci(
            values, seed=7, resamples=300
        )

    def test_cli_derives_page_from_arquivo_sample_id(self, tmp_path: Path) -> None:
        # Without a page column the page must be derived from the sample id:
        # strip the extension, keep the first two hyphen components
        # ("0558-005-02-03-02.png" -> "0558-005"). Both rows below share that
        # page, so the cluster CI for EM degenerates to [0.5, 0.5]; a wrong
        # derivation (per-sample or three components) would yield [0.0, 1.0].
        predictions = write_predictions(
            tmp_path / "preds.csv",
            ["Arquivo", "Gabarito", "Predicao"],
            [
                ["0558-005-02-03-02.png", "a b", "a x"],
                ["0558-005-07-01-01.png", "a b", "a b"],
            ],
        )
        output = tmp_path / "out"

        result = run_metrics(predictions, output, resamples=200, seed=42)

        assert result.returncode == 0, result.stderr
        em = read_manifest(output)["metrics"]["em"]
        assert em["ci95"] == [0.5, 0.5]


# ---------------------------------------------------------------------------
# 3. Paired comparison between two prediction sets
# ---------------------------------------------------------------------------


class TestPairedBootstrap:
    def test_identical_predictions_are_indistinguishable_with_p_value_one(self) -> None:
        from htrbench.metrics import paired_bootstrap

        result = paired_bootstrap([0.0] * 10, seed=42, resamples=500, alpha=0.05)

        assert result.estimate == 0.0
        assert result.ci_low == 0.0
        assert result.ci_high == 0.0
        assert result.p_value == 1.0
        assert result.indistinguishable is True

    def test_consistently_positive_differences_are_distinguishable(self) -> None:
        from htrbench.metrics import paired_bootstrap

        result = paired_bootstrap([1.0] * 10, seed=42, resamples=500, alpha=0.05)

        assert result.estimate == 1.0
        assert result.p_value == 0.0
        assert result.indistinguishable is False
        assert result.ci_low <= result.ci_high

    def test_estimate_is_the_mean_observed_difference(self) -> None:
        from htrbench.metrics import paired_bootstrap

        differences = [1.0, 2.0, 3.0, -1.5]
        result = paired_bootstrap(differences, seed=1, resamples=200)

        assert result.estimate == sum(differences) / len(differences)
        assert result.ci_low <= result.ci_high

    def test_cli_identical_files_produce_paired_p_value_one(self, tmp_path: Path) -> None:
        predictions = write_predictions(
            tmp_path / "preds.csv",
            ["Arquivo", "Gabarito", "Predicao", "Pagina"],
            [
                ["0101-01.png", "casa amarela", "casa amarela", "0101"],
                ["0102-01.png", "bola azul", "bola vermelha", "0102"],
            ],
        )
        output = tmp_path / "out"

        result = run_metrics(predictions, output, compare=predictions, resamples=200, seed=42)

        assert result.returncode == 0, result.stderr
        paired = read_manifest(output)["paired"]
        assert paired is not None
        assert paired["metric"] == "em"
        assert paired["samples"] == 2
        assert paired["estimate"] == 0.0
        assert paired["ci95"] == [0.0, 0.0]
        assert paired["p_value"] == 1.0
        assert paired["indistinguishable"] is True

    def test_cli_aligns_the_two_files_by_sample_id_not_by_row_order(self, tmp_path: Path) -> None:
        # File B holds the exact same prediction for every sample id as file
        # A, but its rows are listed in a different order. Aligned by id,
        # every per-sample EM difference is 0, so the paired bootstrap is
        # degenerate: estimate 0.0, ci95 [0.0, 0.0], p-value 1.0.
        # A positional implementation would pair row i of A with row i of B
        # — unrelated rows, since B is reordered — and get the nonzero
        # differences [0, -1, +1, 0] for this data (e.g. pairing
        # "bola azul"/"bola vermelha" with "casa amarela"/"casa amarela").
        # Those nonzero differences yield a percentile CI that is not
        # degenerate, so the ci95 == [0.0, 0.0] assertion is what fails.
        header = ["Arquivo", "Gabarito", "Predicao", "Pagina"]
        rows_a = [
            ["0101-01.png", "casa amarela", "casa amarela", "0101"],
            ["0102-01.png", "bola azul", "bola vermelha", "0102"],
            ["0103-01.png", "gato preto", "gato preto", "0103"],
            ["0104-01.png", "dia claro", "noite escura", "0104"],
        ]
        rows_b = [
            ["0103-01.png", "gato preto", "gato preto", "0103"],
            ["0101-01.png", "casa amarela", "casa amarela", "0101"],
            ["0104-01.png", "dia claro", "noite escura", "0104"],
            ["0102-01.png", "bola azul", "bola vermelha", "0102"],
        ]
        predictions_a = write_predictions(tmp_path / "a.csv", header, rows_a)
        predictions_b = write_predictions(tmp_path / "b.csv", header, rows_b)
        output = tmp_path / "out"

        result = run_metrics(predictions_a, output, compare=predictions_b, resamples=200, seed=42)

        assert result.returncode == 0, result.stderr
        paired = read_manifest(output)["paired"]
        assert paired["estimate"] == 0.0
        assert paired["ci95"] == [0.0, 0.0]
        assert paired["p_value"] == 1.0
        assert paired["indistinguishable"] is True


# ---------------------------------------------------------------------------
# 4. Empty references after annotation cleanup are discarded
# ---------------------------------------------------------------------------


class TestAnnotationCleanupAndDiscard:
    def test_normalize_text_strips_bressay_annotations(self) -> None:
        from htrbench.metrics import normalize_text

        assert normalize_text("@@???@@") == ""
        assert normalize_text("--texto--") == ""
        assert normalize_text("##@@???@@##") == ""
        assert normalize_text("$$@@???@@$$") == ""
        assert normalize_text("##Palavra##") == "palavra"
        assert normalize_text("  Olá   MUNDO  ") == "olá mundo"

    def test_normalize_text_is_idempotent(self) -> None:
        from htrbench.metrics import normalize_text

        marked = "@@???@@ ##trecho## --riscado-- texto $$sub$$ normal"
        once = normalize_text(marked)
        assert normalize_text(once) == once

    def test_score_applies_the_cleanup_before_measuring(self) -> None:
        from htrbench.metrics import score

        metrics = score("##diagnóstico##", "diagnóstico")
        assert metrics.em == 1.0
        assert metrics.levenshtein == 0

    def test_cli_discards_empty_references_and_keeps_counts_finite(self, tmp_path: Path) -> None:
        # Three references clean to empty (@@???@@, --texto--, ##@@???@@##);
        # a fourth has an empty prediction after cleanup and must be evaluated
        # without division by zero.
        predictions = write_predictions(
            tmp_path / "preds.csv",
            ["Arquivo", "Gabarito", "Predicao"],
            [
                ["0101-01.png", "@@???@@", "qualquer coisa"],
                ["0102-01.png", "--texto--", "texto"],
                ["0103-01.png", "##@@???@@##", "x"],
                ["0104-01.png", "ok texto", "ok texto"],
                ["0105-01.png", "texto", "@@???@@"],
            ],
        )
        output = tmp_path / "out"

        result = run_metrics(predictions, output, resamples=200, seed=42)

        assert result.returncode == 0, result.stderr
        assert "Traceback" not in result.stdout + result.stderr
        manifest = read_manifest(output)

        assert manifest["counts"]["total"] == 5
        assert manifest["counts"]["evaluated"] == 2
        assert manifest["counts"]["discarded_empty_reference"] == 3

        expected = {
            "em": 0.5,  # (1 + 0) / 2
            "em80": 0.5,
            "cer": 0.5,  # (0 + 1) / 2
            "wer": 0.5,
            "levenshtein": 2.5,  # (0 + len("texto")) / 2
            "similarity": 0.5,  # (1 + 0) / 2
        }
        for metric, value in expected.items():
            estimate = manifest["metrics"][metric]["estimate"]
            assert_within_1e9(estimate, value, f"discard test {metric}")
            low, high = manifest["metrics"][metric]["ci95"]
            assert math.isfinite(low) and math.isfinite(high), metric

        raw = (output / "manifest.json").read_text(encoding="utf-8")
        assert "NaN" not in raw
        assert "Infinity" not in raw


# ---------------------------------------------------------------------------
# 5. EM is exact match, not 1 - WER
# ---------------------------------------------------------------------------


class TestEmIsExactMatch:
    def test_em_is_zero_when_one_minus_wer_is_positive(self) -> None:
        from htrbench.metrics import score

        metrics = score("a b c d", "a b c x")

        assert metrics.em == 0.0
        assert metrics.wer == pytest.approx(0.25)
        # A regression that redefines EM as 1 - WER would yield 0.75 here.
        assert metrics.em != 1 - metrics.wer

    def test_cli_em_estimate_is_exact_match_not_one_minus_wer(self, tmp_path: Path) -> None:
        predictions = write_predictions(
            tmp_path / "preds.csv",
            ["Arquivo", "Gabarito", "Predicao"],
            [["0101-01.png", "a b c d", "a b c x"]],
        )
        output = tmp_path / "out"

        result = run_metrics(predictions, output, resamples=200, seed=42)

        assert result.returncode == 0, result.stderr
        metrics = read_manifest(output)["metrics"]
        assert_within_1e9(metrics["em"]["estimate"], 0.0, "cli em")
        assert metrics["em"]["estimate"] != 1 - metrics["wer"]["estimate"]

    def test_em80_uses_the_published_levenshtein_ratio_similarity(self) -> None:
        # python-Levenshtein's ratio (the formula of the prior work) gives
        # 0.8 for this pair — enough for EM@80% — while the naive
        # 1 - distance/max(len) formula gives 0.6 and would fail the cutoff.
        from htrbench.metrics import score

        metrics = score("abcde", "aabce")

        assert_within_1e9(metrics.similarity, 0.8, "similarity ratio formula")
        assert metrics.em80 == 1.0


# ---------------------------------------------------------------------------
# 6. CLI: manifest shape, defaults and error handling
# ---------------------------------------------------------------------------


class TestMetricsCommand:
    def test_help_lists_the_metrics_options(self) -> None:
        result = run_module("metrics", "--help")

        assert result.returncode == 0, result.stderr
        combined = result.stdout + result.stderr
        for option in ("--predictions", "--compare", "--output", "--seed", "--resamples"):
            assert option in combined, f"missing {option} in metrics help"

    def test_manifest_has_the_agreed_shape_and_default_seed_and_resamples(
        self, tmp_path: Path
    ) -> None:
        predictions = LEGACY_DIR / "resultados_paddle_cpu_bressay.csv"
        output = tmp_path / "out"

        result = run_metrics(predictions, output)

        assert result.returncode == 0, result.stderr
        manifest = read_manifest(output)

        for key in (
            "command",
            "seed",
            "resamples",
            "bootstrap",
            "predictions",
            "compare",
            "counts",
            "metrics",
            "paired",
        ):
            assert key in manifest, f"manifest missing key {key}"

        assert manifest["command"] == "metrics"
        assert manifest["seed"] == 42  # default
        assert manifest["resamples"] == 2000  # default
        assert manifest["bootstrap"] == "cluster_page"
        assert Path(manifest["predictions"]).resolve() == predictions.resolve()
        assert manifest["compare"] is None
        assert manifest["paired"] is None

        assert set(manifest["metrics"]) == set(METRIC_KEYS)
        for metric in METRIC_KEYS:
            entry = manifest["metrics"][metric]
            assert set(entry) == {"estimate", "ci95"}
            low, high = entry["ci95"]
            assert low <= high, metric

    def test_explicit_seed_and_resamples_are_recorded(self, tmp_path: Path) -> None:
        predictions = write_predictions(
            tmp_path / "preds.csv",
            ["Arquivo", "Gabarito", "Predicao"],
            [["0101-01.png", "casa", "casa"]],
        )
        output = tmp_path / "out"

        result = run_metrics(predictions, output, seed=7, resamples=100)

        assert result.returncode == 0, result.stderr
        manifest = read_manifest(output)
        assert manifest["seed"] == 7
        assert manifest["resamples"] == 100

    def test_column_aliases_are_matched_case_insensitively(self, tmp_path: Path) -> None:
        cases = [
            # (header, rows) — each accepted alias set must work.
            (
                ["referencia", "predicao", "pagina"],
                [["casa amarela", "casa amarela", "p1"], ["bola azul", "bola", "p2"]],
            ),
            (
                ["Gabarito", "Predicao", "Arquivo"],
                [["casa amarela", "casa amarela", "p1-01.png"], ["bola azul", "bola", "p2-01.png"]],
            ),
            (
                ["id", "gabarito", "predicao"],
                [["p1-01.png", "casa amarela", "casa amarela"], ["p2-01.png", "bola azul", "bola"]],
            ),
        ]
        for i, (header, rows) in enumerate(cases):
            predictions = write_predictions(tmp_path / f"preds-{i}.csv", header, rows)
            output = tmp_path / f"out-{i}"

            result = run_metrics(predictions, output, resamples=50, seed=42)

            assert result.returncode == 0, f"alias case {i}: {result.stderr}"
            manifest = read_manifest(output)
            assert manifest["counts"]["total"] == 2
            assert manifest["counts"]["evaluated"] == 2
            assert manifest["counts"]["discarded_empty_reference"] == 0
            assert_within_1e9(manifest["metrics"]["em"]["estimate"], 0.5, f"case {i} em")

    def test_missing_predictions_file_fails_cleanly(self, tmp_path: Path) -> None:
        ghost = tmp_path / "ghost.csv"
        output = tmp_path / "out"

        result = run_metrics(ghost, output)

        assert result.returncode != 0
        combined = result.stdout + result.stderr
        assert "Traceback" not in combined
        # The skeleton argparse error ("unrecognized arguments") is not an
        # acceptable diagnostic for a missing input file.
        assert "unrecognized arguments" not in combined
        assert re.search(
            r"not found|does not exist|no such file|missing", combined, re.IGNORECASE
        ), combined

    def test_missing_required_column_fails_cleanly(self, tmp_path: Path) -> None:
        predictions = write_predictions(
            tmp_path / "no-prediction-column.csv",
            ["Arquivo", "Gabarito"],
            [["0101-01.png", "casa"]],
        )
        output = tmp_path / "out"

        result = run_metrics(predictions, output)

        assert result.returncode != 0
        combined = result.stdout + result.stderr
        assert "Traceback" not in combined
        assert "unrecognized arguments" not in combined
        assert re.search(r"prediction|predicao|predição|column", combined, re.IGNORECASE), combined

    def test_no_evaluable_samples_fails_cleanly(self, tmp_path: Path) -> None:
        predictions = write_predictions(
            tmp_path / "all-empty.csv",
            ["Arquivo", "Gabarito", "Predicao"],
            [
                ["0101-01.png", "@@???@@", "algo"],
                ["0102-01.png", "--texto--", "outro"],
            ],
        )
        output = tmp_path / "out"

        result = run_metrics(predictions, output)

        assert result.returncode != 0
        combined = result.stdout + result.stderr
        assert "Traceback" not in combined
        assert "unrecognized arguments" not in combined
        assert re.search(r"empty|discard|evaluab|no samples", combined, re.IGNORECASE), combined

    def test_duplicate_sample_ids_fail_cleanly(self, tmp_path: Path) -> None:
        # A duplicated sample id would make pairing ambiguous; the command
        # must reject the file instead of silently keeping the last row.
        predictions = write_predictions(
            tmp_path / "dup-ids.csv",
            ["Arquivo", "Gabarito", "Predicao"],
            [
                ["0101-01.png", "casa amarela", "casa amarela"],
                ["0101-01.png", "bola azul", "bola vermelha"],
                ["0102-01.png", "gato preto", "gato preto"],
            ],
        )
        output = tmp_path / "out"

        result = run_metrics(predictions, output, resamples=50, seed=42)

        assert result.returncode != 0
        combined = result.stdout + result.stderr
        assert "Traceback" not in combined
        assert "unrecognized arguments" not in combined
        assert re.search(r"duplicat|duplicad|repeated|sample.?id", combined, re.IGNORECASE), (
            combined
        )

    def test_compare_missing_sample_ids_fail_cleanly(self, tmp_path: Path) -> None:
        # The compare file must cover every evaluable sample id of the
        # primary predictions; silently dropping unmatched pairs would bias
        # the paired test.
        primary = write_predictions(
            tmp_path / "primary.csv",
            ["Arquivo", "Gabarito", "Predicao"],
            [
                ["p1", "casa amarela", "casa amarela"],
                ["p2", "bola azul", "bola azul"],
            ],
        )
        partial = write_predictions(
            tmp_path / "partial.csv",
            ["Arquivo", "Gabarito", "Predicao"],
            [["p1", "casa amarela", "noite escura"]],
        )
        output = tmp_path / "out"

        result = run_metrics(primary, output, compare=partial, resamples=50, seed=42)

        assert result.returncode != 0
        combined = result.stdout + result.stderr
        assert "Traceback" not in combined
        assert "unrecognized arguments" not in combined
        assert re.search(r"match|correspond|align|unmatched|missing", combined, re.IGNORECASE), (
            combined
        )


# ---------------------------------------------------------------------------
# 6b. Paragraph normalization and paragraph scoring (issue #38)
# ---------------------------------------------------------------------------


class TestParagraphNormalization:
    def test_normalize_paragraph_text_dehyphenates_hyphen_line_break(self) -> None:
        from htrbench.metrics import normalize_paragraph_text

        assert normalize_paragraph_text("am-\nplamente") == "amplamente"
        assert normalize_paragraph_text("am- \n plamente") == "amplamente"
        # Issue #45: only a hyphen followed by a line break is dehyphenated.
        # A legitimate hyphen followed by a space stays inside its own line
        # and is never united with the next word; the word/line cleanup keeps
        # the hyphen itself (as the legacy per-sample reproduction requires).
        assert normalize_paragraph_text("am- plamente") == "am- plamente"

    def test_normalize_paragraph_text_applies_the_base_cleanup(self) -> None:
        from htrbench.metrics import normalize_paragraph_text, normalize_text

        assert normalize_paragraph_text("##Olá   MUNDO##") == normalize_text("##Olá   MUNDO##")
        assert normalize_paragraph_text("##Olá   MUNDO##") == "olá mundo"
        assert normalize_paragraph_text("@@???@@ texto") == "texto"

    def test_normalize_paragraph_text_keeps_regular_hyphenated_words(self) -> None:
        from htrbench.metrics import normalize_paragraph_text

        assert normalize_paragraph_text("público-privado") == "público-privado"
        assert normalize_paragraph_text("casa amarela") == "casa amarela"
        assert normalize_paragraph_text("longa-metragem nacional") == "longa-metragem nacional"

    def test_word_and_line_level_text_is_unchanged_by_paragraph_rule(self) -> None:
        from htrbench.metrics import normalize_paragraph_text, normalize_text

        for text in ("diagnóstico", "uma linha simples", "público-privado"):
            assert normalize_paragraph_text(text) == normalize_text(text), (
                f"paragraph normalization must not alter word/line text: {text!r}"
            )

    def test_paragraph_score_differs_from_plain_score_on_hyphen_break(self) -> None:
        from htrbench.metrics import score

        reference = "a am-\nplamente casa"
        prediction = "a amplamente casa"

        paragraph = score(reference, prediction, paragraph=True)
        plain = score(reference, prediction, paragraph=False)

        assert paragraph.em == 1.0, "dehyphenation must make the paragraph an exact match"
        assert paragraph.levenshtein == 0
        assert plain.em == 0.0, "the plain word/line score must still see the hyphen mismatch"
        assert plain.levenshtein > 0

    def test_paragraph_score_dehyphenates_reference_and_prediction(self) -> None:
        from htrbench.metrics import score

        metrics = score("am-\nplamente", "am-\n plamente", paragraph=True)
        assert metrics.em == 1.0
        assert metrics.levenshtein == 0

    def test_paragraph_false_preserves_the_current_word_line_behavior_exactly(self) -> None:
        from htrbench.metrics import score

        pairs = (
            ("##diagnóstico##", "diagnóstico"),
            ("a b c d", "a b c x"),
            ("am-\nplamente", "amplamente"),
            ("", ""),
        )
        for reference, prediction in pairs:
            assert score(reference, prediction, paragraph=False) == score(reference, prediction), (
                f"paragraph=False must reproduce the current score for {reference!r}"
            )

    def test_paragraph_score_is_identical_to_plain_score_without_hyphen_breaks(self) -> None:
        from htrbench.metrics import score

        for reference, prediction in (("a b c", "a b x"), ("público-privado", "publico privado")):
            assert score(reference, prediction, paragraph=True) == score(
                reference, prediction, paragraph=False
            )


# ---------------------------------------------------------------------------
# 6c. BRESSAY marker convention, line-bounded cleanup and illegible flag
#     (issue #45)
# ---------------------------------------------------------------------------


class TestBressayMarkerConvention:
    """One row per rule of the documented BRESSAY convention (issue #45).

    Expected values come verbatim from the convention: insertions
    ``##...##``/``$$...$$`` are unwrapped with their content kept (loose
    opening/closing markers included), strikethroughs ``--...--`` and
    illegible fragments ``@@\\?*@@`` (any number of ``?``) are removed, and
    struck insertions lose both the insertion and the struck content.
    """

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            # strikethrough (legible text) is removed
            ("--oficiais--", ""),
            ("--texto--", ""),
            # illegible fragments are removed for any number of "?"
            ("@@???@@", ""),
            ("@@?@@", ""),
            ("@@?????@@", ""),
            ("--@@?????@@--", ""),
            ("##@@?????@@##", ""),
            ("$$@@??@@$$", ""),
            ("$$@@???@@$$", ""),
            # superscript/subscript insertions are unwrapped, content kept
            ("##indicativos", "indicativos"),
            ("de##", "de"),
            ("$$que nos executa.$$", "que nos executa."),
            ("##culpa-## --@@???@@--", "culpa-"),
            ("##diretor## --director--", "diretor"),
            # struck insertion: insertion unwrapped, struck content removed
            ("##--texto--##", ""),
            ("$$--legível--$$", ""),
            ("##--xxx--##", ""),
        ],
    )
    def test_normalize_text_applies_the_bressay_convention(self, raw: str, expected: str) -> None:
        from htrbench.metrics import normalize_text

        assert normalize_text(raw) == expected

    def test_unclosed_marker_does_not_swallow_the_next_line(self) -> None:
        from htrbench.metrics import normalize_text

        # "##indicativos" has no closing marker on its own line. Pairing it
        # across the line break would consume the closing marker of the
        # proper insertion on the next line ("b##c##d"), leaving a loose
        # marker mid-word and splitting the unwrapped text ("b c d" instead
        # of the correct "bcd"). Each markup must be bounded to its line.
        assert normalize_text("##uma\nb##c##d") == "uma bcd"


class TestIllegibleFlag:
    """Every evaluated sample carries ``has_illegible`` from the raw reference."""

    @pytest.mark.parametrize(
        "reference",
        [
            "@@???@@ casa",
            "@@?@@ casa",
            "@@?????@@ casa",
            "##@@???@@## casa",
            "--@@???@@-- casa",
            "$$--@@???@@--$$ casa",
        ],
    )
    def test_has_illegible_is_true_whenever_the_raw_reference_has_an_illegible_fragment(
        self, reference: str
    ) -> None:
        from htrbench.metrics import score

        assert score(reference, "casa").has_illegible is True

    def test_has_illegible_follows_the_raw_reference_not_the_prediction(self) -> None:
        from htrbench.metrics import score

        assert score("casa amarela", "casa amarela").has_illegible is False
        assert score("##inserção## --riscado--", "inserção").has_illegible is False
        # The flag describes the reference stratum: an illegible fragment on
        # the prediction side does not mark the sample.
        assert score("casa amarela", "@@???@@").has_illegible is False

    def test_partial_illegible_reference_is_marked_and_still_scored(self) -> None:
        from htrbench.metrics import score

        # The line is kept in the sample: only the illegible fragment leaves
        # the reference, the rest is scored normally.
        metrics = score("@@???@@ casa amarela", "casa amarela")

        assert metrics.has_illegible is True
        assert metrics.em == 1.0

    def test_fully_illegible_reference_is_flagged_even_though_it_cleans_to_empty(self) -> None:
        from htrbench.metrics import score

        metrics = score("@@???@@", "texto")

        assert metrics.has_illegible is True

    def test_has_illegible_is_present_for_paragraph_scoring_too(self) -> None:
        from htrbench.metrics import score

        metrics = score("@@???@@ casa", "casa", paragraph=True)

        assert metrics.has_illegible is True


class TestEmptyReferenceDiscard:
    """References that clean to empty leave the main metric and are counted.

    The generalized illegible fragment (any number of ``?``) must also clean
    to empty: a fixed ``@@???@@`` pattern would silently keep these samples
    in the metric with the markup text as reference.
    """

    DISCARD_ROWS = [
        ["0101-01.png", "@@?????@@", "qualquer coisa"],
        ["0102-01.png", "##@@??@@##", "outro"],
        ["0103-01.png", "texto limpo", "texto limpo"],
    ]

    def test_run_metrics_excludes_empty_references_and_counts_the_discards(
        self, tmp_path: Path
    ) -> None:
        from htrbench.metrics import run_metrics as run_metrics_seam

        predictions = write_predictions(
            tmp_path / "preds.csv",
            ["Arquivo", "Gabarito", "Predicao"],
            self.DISCARD_ROWS,
        )
        output = tmp_path / "out"

        result = run_metrics_seam(predictions, output, resamples=50, seed=42)

        assert result.evaluated == 1
        assert result.discarded == 2

        manifest = read_manifest(output)
        assert manifest["counts"]["total"] == 3
        assert manifest["counts"]["evaluated"] == 1
        assert manifest["counts"]["discarded_empty_reference"] == 2
        assert_within_1e9(manifest["metrics"]["em"]["estimate"], 1.0, "em after discards")

    def test_cli_discards_references_with_generalized_illegible_fragments(
        self, tmp_path: Path
    ) -> None:
        predictions = write_predictions(
            tmp_path / "preds.csv",
            ["Arquivo", "Gabarito", "Predicao"],
            self.DISCARD_ROWS,
        )
        output = tmp_path / "out"

        result = run_metrics(predictions, output, resamples=50, seed=42)

        assert result.returncode == 0, result.stderr
        assert "Traceback" not in result.stdout + result.stderr
        manifest = read_manifest(output)
        assert manifest["counts"]["total"] == 3
        assert manifest["counts"]["evaluated"] == 1
        assert manifest["counts"]["discarded_empty_reference"] == 2


# ---------------------------------------------------------------------------
# 7. Parquet prediction files are supported (issue #34)
# ---------------------------------------------------------------------------


PARQUET_COLUMNS = ["sample_id", "page", "reference", "prediction"]

# Realistic non-empty rows, including accented Portuguese references: reading
# a parquet with the CSV text reader would trip over its binary payload, so
# the accented text makes any encoding mishandling observable in the metrics.
PREDICTION_ROWS = [
    ["0101-01.png", "0101", "casa amarela", "casa amarela"],
    ["0102-01.png", "0102", "coração contente", "coraçao contente"],
    ["0103-01.png", "0103", "informação importante", "informaçao importante"],
    ["0104-01.png", "0104", "ação e reação", "ação correta"],
    ["0105-01.png", "0105", "ônibus lotado", "onibus cheio"],
]


class TestParquetInput:
    def test_parquet_predictions_are_scored_like_csv(self, tmp_path: Path) -> None:
        csv_predictions = write_predictions(
            tmp_path / "preds.csv", PARQUET_COLUMNS, PREDICTION_ROWS
        )
        parquet_predictions = write_predictions_parquet(
            tmp_path / "preds.parquet", PARQUET_COLUMNS, PREDICTION_ROWS
        )
        csv_output = tmp_path / "out-csv"
        parquet_output = tmp_path / "out-parquet"

        csv_result = run_metrics(csv_predictions, csv_output, resamples=200, seed=42)
        parquet_result = run_metrics(parquet_predictions, parquet_output, resamples=200, seed=42)

        assert csv_result.returncode == 0, csv_result.stderr
        assert parquet_result.returncode == 0, parquet_result.stderr
        csv_manifest = read_manifest(csv_output)
        parquet_manifest = read_manifest(parquet_output)

        assert parquet_manifest["counts"]["evaluated"] == len(PREDICTION_ROWS)
        assert parquet_manifest["counts"] == csv_manifest["counts"]
        for metric in METRIC_KEYS:
            assert_within_1e9(
                parquet_manifest["metrics"][metric]["estimate"],
                csv_manifest["metrics"][metric]["estimate"],
                f"parquet vs csv {metric}",
            )
            assert (
                parquet_manifest["metrics"][metric]["ci95"]
                == csv_manifest["metrics"][metric]["ci95"]
            ), metric

    def test_parquet_compare_file_is_supported(self, tmp_path: Path) -> None:
        primary = write_predictions(tmp_path / "primary.csv", PARQUET_COLUMNS, PREDICTION_ROWS)
        compare = write_predictions_parquet(
            tmp_path / "compare.parquet",
            PARQUET_COLUMNS,
            [
                ["0101-01.png", "0101", "casa amarela", "casa amarela"],
                ["0102-01.png", "0102", "coração contente", "coração contente"],
                ["0103-01.png", "0103", "informação importante", "informação importante"],
                ["0104-01.png", "0104", "ação e reação", "ação e reação"],
                ["0105-01.png", "0105", "ônibus lotado", "ônibus lotado"],
            ],
        )
        output = tmp_path / "out"

        result = run_metrics(primary, output, compare=compare, resamples=200, seed=42)

        assert result.returncode == 0, result.stderr
        paired = read_manifest(output)["paired"]
        assert paired is not None
        assert paired["metric"] == "em"
        assert paired["samples"] == len(PREDICTION_ROWS)
