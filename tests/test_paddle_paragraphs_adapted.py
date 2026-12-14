"""Validate the committed adapted-Paddle paragraph artifacts (issue #40).

Two layers are exercised:

- The committed benchmark artifacts under ``results/``: the adapted Paddle
  paragraph run (``results/ft-paddle-eval-paragraphs``), its metrics, the
  ablation sample (``results/zero-shot/ablation.jsonl``), the 134-paragraph
  ablation run and metrics, the four-model evaluate aggregate
  (``results/ft-paddle-compare-paragraphs``) and the four paired-comparison
  metric manifests.  They are the executable form of the #40 acceptance
  criteria.  Until the runs are generated and committed, they fail — that is
  the expected red phase.
- The ``htrbench.evaluate`` public seam: the committed adapted run must be
  accepted, and a run whose ``weights.sha256`` diverges from the committed
  training manifest of ``adaptation.run_id`` must be rejected with
  ``EvaluateError`` even when the weights file itself is missing (issue #40:
  an adapted run is no longer allowed to skip weights verification).
"""

from __future__ import annotations

import csv
import json
import math
import re
import shutil
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from htrbench.metrics import normalize_text, score

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS = REPO_ROOT / "results"
SAMPLES = RESULTS / "zero-shot" / "samples.jsonl"
ABLATION_SAMPLES = RESULTS / "zero-shot" / "ablation.jsonl"

BASE_CHECKPOINT = "PP-OCRv6_medium_rec"
TRAINING_RUN_ID = "ft-paddle-rec"
TRAINING_MANIFEST = RESULTS / TRAINING_RUN_ID / "manifest.json"

MAIN_RUN = RESULTS / "ft-paddle-eval-paragraphs"
MAIN_METRICS = RESULTS / "ft-paddle-eval-paragraphs-metrics"
ABLATION_RUN = RESULTS / "ft-paddle-eval-paragraphs-ablation"
ABLATION_METRICS = RESULTS / "ft-paddle-eval-paragraphs-ablation-metrics"
AGGREGATE = RESULTS / "ft-paddle-compare-paragraphs"

MAIN_PREDICTIONS_SUFFIX = "results/ft-paddle-eval-paragraphs/predictions.parquet"

ZERO_SHOT_BASE_RUN = RESULTS / "zs-v2-paddleocr-paragraphs-gpu"
BASELINE_RUNS = {
    "trocr": RESULTS / "zs-v2-trocr-paragraphs-gpu",
    "qwen-4b": RESULTS / "zs-v2-qwen-4b-paragraphs-gpu",
    "qwen-8b": RESULTS / "zs-v2-qwen-8b-paragraphs-gpu",
}
MELHOR_ESFORCO_RUN = RESULTS / "ft-qwen-8b-melhor-esforco-freeze_vit-eval-paragraphs"

COMPARE_DIRS = {
    "qwen-8b-melhor-esforco": (
        RESULTS / "ft-paddle-compare-paragraphs-qwen-8b-melhor-esforco",
        "results/ft-qwen-8b-melhor-esforco-freeze_vit-eval-paragraphs/predictions.parquet",
        MELHOR_ESFORCO_RUN,
    ),
    "zero-shot-paddle": (
        RESULTS / "ft-paddle-compare-paragraphs-zero-shot-paddle",
        "results/zs-v2-paddleocr-paragraphs-gpu/predictions.parquet",
        ZERO_SHOT_BASE_RUN,
    ),
    "zero-shot-qwen-8b": (
        RESULTS / "ft-paddle-compare-paragraphs-zero-shot-qwen-8b",
        "results/zs-v2-qwen-8b-paragraphs-gpu/predictions.parquet",
        BASELINE_RUNS["qwen-8b"],
    ),
    "zero-shot-qwen-4b": (
        RESULTS / "ft-paddle-compare-paragraphs-zero-shot-qwen-4b",
        "results/zs-v2-qwen-4b-paragraphs-gpu/predictions.parquet",
        BASELINE_RUNS["qwen-4b"],
    ),
}

AGGREGATE_MODELS = ("paddleocr", "trocr", "qwen-4b", "qwen-8b")
METRIC_KEYS = ("em", "em80", "cer", "wer", "levenshtein", "similarity")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _load_json(path: Path) -> dict:
    assert path.is_file(), f"missing artifact: {path}"
    return json.loads(path.read_text(encoding="utf-8"))


def _load_jsonl(path: Path) -> list[dict]:
    assert path.is_file(), f"missing artifact: {path}"
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _load_predictions(run: Path) -> list[dict]:
    path = run / "predictions.parquet"
    assert path.is_file(), f"missing artifact: {path}"
    return pq.read_table(path).to_pylist()


def _sample_ids_by_level(entries: list[dict]) -> dict[str, list[str]]:
    levels = ("words", "lines", "paragraphs")
    ids: dict[str, list[str]] = {level: [] for level in levels}
    for entry in entries:
        assert entry["level"] in ids, f"unexpected level {entry['level']!r}"
        ids[entry["level"]].append(entry["sample_id"])
    return ids


def _training() -> dict:
    manifest = _load_json(TRAINING_MANIFEST)
    assert manifest.get("command") == "train", (
        f"{TRAINING_MANIFEST} must be the committed training manifest of '{TRAINING_RUN_ID}'"
    )
    return manifest


def _assert_adapted_weights_contract(manifest: dict, label: str) -> None:
    training = _training()
    weights = manifest.get("weights")
    assert isinstance(weights, dict), f"{label}: missing 'weights' block"
    assert weights.get("base_checkpoint") == BASE_CHECKPOINT, (
        f"{label}: weights.base_checkpoint must be {BASE_CHECKPOINT!r}"
    )
    assert weights.get("sha256") == training["weights"]["sha256"], (
        f"{label}: weights.sha256 must equal the '{TRAINING_RUN_ID}' training manifest hash"
    )
    assert weights.get("url") == training["weights"].get("url"), (
        f"{label}: weights.url must match the '{TRAINING_RUN_ID}' training manifest"
    )
    weights_path = str(weights.get("path", "")).replace("\\", "/")
    assert TRAINING_RUN_ID in weights_path and "export" in weights_path, (
        f"{label}: weights.path must point at the {TRAINING_RUN_ID}/export checkpoint, "
        f"got {weights_path!r}"
    )

    adaptation = manifest.get("adaptation")
    assert isinstance(adaptation, dict), f"{label}: missing 'adaptation' block"
    expected = training["adaptation"]
    for key in (
        "run_id",
        "method",
        "base_checkpoint",
        "seed",
        "config_sha256",
        "data_manifest_sha256",
    ):
        assert adaptation.get(key) == expected.get(key), (
            f"{label}: adaptation.{key} must match the '{TRAINING_RUN_ID}' training manifest "
            f"(expected {expected.get(key)!r}, got {adaptation.get(key)!r})"
        )
    assert adaptation["run_id"] == TRAINING_RUN_ID


def _assert_paragraph_run_manifest(manifest: dict, label: str, expected_samples: int) -> None:
    assert manifest["command"] == "benchmark", f"{label}: command must be 'benchmark'"
    assert manifest["model"] == "paddleocr", f"{label}: model must be 'paddleocr'"
    assert manifest["level"] == "paragraphs", f"{label}: level must be 'paragraphs'"
    assert manifest["mode"] == "pipeline", f"{label}: paragraph mode must be 'pipeline'"
    assert manifest["checkpoint"] == BASE_CHECKPOINT
    assert manifest["experiment"] == "adapted", (
        f"{label}: the adapted run must be labelled experiment='adapted'"
    )
    assert manifest["seed"] == 42
    assert manifest["samples"] == expected_samples
    assert re.fullmatch(r"[0-9a-f]{40}", str(manifest["commit"])), (
        f"{label}: commit must be a 40-char sha, got {manifest['commit']!r}"
    )
    hardware = manifest["hardware"]
    assert isinstance(hardware, dict) and hardware, f"{label}: hardware block is missing"

    pipeline = manifest["pipeline"]
    assert pipeline["detector"] is True, f"{label}: the paragraph pipeline needs the detector"
    assert pipeline["recognizer"] is True, f"{label}: the paragraph pipeline needs the recognizer"

    config = manifest["config"]
    assert config["level"] == "paragraphs"
    assert config["metrics_rule"] == "paragraph_dehyphenation", (
        f"{label}: paragraph scoring must use the dehyphenation rule"
    )
    sample_file = str(config["sample_file"]).replace("\\", "/")
    assert sample_file.endswith(expected_sample_file(expected_samples)), (
        f"{label}: must consume the agreed sample file, got {sample_file!r}"
    )
    model_dir = str(config["model_dir"]).replace("\\", "/")
    assert TRAINING_RUN_ID in model_dir and "export" in model_dir, (
        f"{label}: config.model_dir must point at the {TRAINING_RUN_ID}/export checkpoint, "
        f"got {model_dir!r}"
    )


def expected_sample_file(expected_samples: int) -> str:
    if expected_samples == 400:
        return "results/zero-shot/samples.jsonl"
    assert expected_samples == 134
    return "results/zero-shot/ablation.jsonl"


def _evaluable(rows: list[dict]) -> list[dict]:
    return [row for row in rows if normalize_text(row["reference"] or "")]


def _assert_metrics_manifest(manifest: dict, label: str, expected: int) -> None:
    assert manifest["command"] == "metrics", f"{label}: command must be 'metrics'"
    assert manifest["level"] == "paragraphs", f"{label}: level must be 'paragraphs'"
    counts = manifest["counts"]
    assert counts["total"] == expected, f"{label}: counts.total must be {expected}"
    assert counts["evaluated"] == expected, (
        f"{label}: counts.evaluated must be {expected}; empty or illegible-only "
        "references follow the ADR 0016 policy and must be reported here"
    )
    assert counts["discarded_empty_reference"] == 0, (
        f"{label}: no paragraph sample may be discarded as empty reference"
    )
    metrics = manifest["metrics"]
    assert set(metrics) == set(METRIC_KEYS), (
        f"{label}: metrics must carry all six keys, got {sorted(metrics)}"
    )
    for key in METRIC_KEYS:
        block = metrics[key]
        assert isinstance(block["estimate"], (int, float)) and math.isfinite(block["estimate"]), (
            f"{label}/{key}: estimate must be a finite number"
        )
        assert len(block["ci95"]) == 2, f"{label}/{key}: ci95 must have two bounds"
        low, high = block["ci95"]
        assert all(
            isinstance(bound, (int, float)) and math.isfinite(bound) for bound in (low, high)
        ), f"{label}/{key}: ci95 bounds must be finite numbers"
        assert low <= high, f"{label}/{key}: ci95 bounds must be ordered"


def _assert_summary_row(row: dict[str, str], label: str, samples: int) -> None:
    assert row["mode"] == "pipeline", f"{label}: summary mode must be 'pipeline'"
    assert int(row["samples"]) == samples, (
        f"{label}: summary samples must be {samples}, got {row['samples']!r}"
    )
    for key in METRIC_KEYS:
        value = float(row[key])
        assert math.isfinite(value), f"{label}/{key}: summary metric must be numeric"


# ---------------------------------------------------------------------------
# 1. Adapted paragraph benchmark run (400 main paragraphs)
# ---------------------------------------------------------------------------


class TestAdaptedParagraphRun:
    def test_run_directory_exists_with_manifest_parquet_and_log(self) -> None:
        assert MAIN_RUN.is_dir(), f"missing adapted paragraph run: {MAIN_RUN}"
        assert (MAIN_RUN / "manifest.json").is_file(), f"{MAIN_RUN}: missing manifest.json"
        assert (MAIN_RUN / "predictions.parquet").is_file(), (
            f"{MAIN_RUN}: missing predictions.parquet"
        )
        assert (MAIN_RUN / "run.log").is_file(), f"{MAIN_RUN}: missing run.log"

    def test_manifest_records_the_adapted_pipeline_contract(self) -> None:
        manifest = _load_json(MAIN_RUN / "manifest.json")
        _assert_paragraph_run_manifest(manifest, str(MAIN_RUN), expected_samples=400)

    def test_weights_and_adaptation_match_the_training_manifest(self) -> None:
        manifest = _load_json(MAIN_RUN / "manifest.json")
        _assert_adapted_weights_contract(manifest, str(MAIN_RUN))

    def test_predictions_cover_exactly_the_400_main_paragraphs(self) -> None:
        rows = _load_predictions(MAIN_RUN)
        ids = [row["sample_id"] for row in rows]
        assert len(ids) == len(set(ids)), f"{MAIN_RUN}: duplicate sample_id in predictions.parquet"
        wanted = set(_sample_ids_by_level(_load_jsonl(SAMPLES))["paragraphs"])
        assert len(wanted) == 400, "the main sample file must provide 400 paragraphs"
        missing = sorted(wanted - set(ids))
        extra = sorted(set(ids) - wanted)
        assert not missing, (
            f"{MAIN_RUN}: {len(missing)} paragraphs sample(s) missing "
            f"(first: {missing[0] if missing else ''})"
        )
        assert not extra, f"{MAIN_RUN}: {len(extra)} sample(s) outside the paragraph set"

        statuses = {row["status"] for row in rows}
        assert statuses == {"ok"}, (
            f"{MAIN_RUN}: every paragraph prediction must be ok, got {statuses}"
        )

        references = {entry["sample_id"]: entry["text"] for entry in _load_jsonl(SAMPLES)}
        mismatched = [
            row["sample_id"] for row in rows if row["reference"] != references[row["sample_id"]]
        ]
        assert not mismatched, (
            f"{MAIN_RUN}: stored reference diverges from the sample file for {mismatched[:5]}"
        )

    def test_predictions_differ_from_the_zero_shot_base_checkpoint_run(self) -> None:
        adapted = {row["sample_id"]: row["prediction"] for row in _load_predictions(MAIN_RUN)}
        baseline = {
            row["sample_id"]: row["prediction"] for row in _load_predictions(ZERO_SHOT_BASE_RUN)
        }
        assert baseline, f"missing zero-shot base run: {ZERO_SHOT_BASE_RUN}"
        assert adapted != baseline, (
            "the adapted paragraph run must come from the fine-tuned checkpoint: its "
            "predictions are identical to the zero-shot base checkpoint run "
            f"{ZERO_SHOT_BASE_RUN.name}, which means the evaluation used the base "
            "checkpoint instead of the adapted weights"
        )


# ---------------------------------------------------------------------------
# 2. Metrics for the 400 main paragraphs
# ---------------------------------------------------------------------------


class TestMainMetrics:
    def test_metrics_manifest_reports_all_six_metrics_with_ci(self) -> None:
        manifest = _load_json(MAIN_METRICS / "manifest.json")
        _assert_metrics_manifest(manifest, str(MAIN_METRICS), expected=400)

    def test_published_em_and_cer_match_the_parquet_recomputation(self) -> None:
        manifest = _load_json(MAIN_METRICS / "manifest.json")
        rows = _load_predictions(MAIN_RUN)
        evaluated = _evaluable(rows)
        assert len(evaluated) == 400
        scored = [score(row["reference"], row["prediction"], paragraph=True) for row in evaluated]
        em = sum(m.em for m in scored) / len(scored)
        cer = sum(m.cer for m in scored) / len(scored)
        assert manifest["metrics"]["em"]["estimate"] == pytest.approx(em), (
            "published EM must match score(..., paragraph=True) over the parquet "
            "(paragraph_dehyphenation)"
        )
        assert manifest["metrics"]["cer"]["estimate"] == pytest.approx(cer), (
            "published CER must match score(..., paragraph=True) over the parquet"
        )


# ---------------------------------------------------------------------------
# 3. Ablation sample set (800) and the 134-paragraph evaluation for #18
# ---------------------------------------------------------------------------


class TestAblationSampleSet:
    def test_ablation_jsonl_has_800_entries_with_the_agreed_level_counts(self) -> None:
        entries = _load_jsonl(ABLATION_SAMPLES)
        assert len(entries) == 800, f"{ABLATION_SAMPLES} must carry 800 entries"
        counts = {level: len(ids) for level, ids in _sample_ids_by_level(entries).items()}
        assert counts == {"words": 333, "lines": 333, "paragraphs": 134}, (
            f"ablation level counts must be 333/333/134, got {counts}"
        )
        splits = {entry["split"] for entry in entries}
        assert splits == {"test"}, f"ablation entries must all be split test, got {splits}"

    def test_ablation_paragraphs_are_a_subset_of_the_main_paragraphs(self) -> None:
        ablation_ids = set(_sample_ids_by_level(_load_jsonl(ABLATION_SAMPLES))["paragraphs"])
        assert len(ablation_ids) == 134, (
            f"the ablation must select 134 paragraphs, got {len(ablation_ids)}"
        )
        main_ids = set(_sample_ids_by_level(_load_jsonl(SAMPLES))["paragraphs"])
        outside = sorted(ablation_ids - main_ids)
        assert not outside, (
            f"ablation paragraphs sample(s) outside the 400 main paragraphs: {outside[:5]}"
        )


class TestAblationRun:
    def test_manifest_records_the_adapted_pipeline_contract(self) -> None:
        assert ABLATION_RUN.is_dir(), f"missing ablation paragraph run: {ABLATION_RUN}"
        manifest = _load_json(ABLATION_RUN / "manifest.json")
        _assert_paragraph_run_manifest(manifest, str(ABLATION_RUN), expected_samples=134)
        _assert_adapted_weights_contract(manifest, str(ABLATION_RUN))

    def test_predictions_cover_exactly_the_134_ablation_paragraphs(self) -> None:
        rows = _load_predictions(ABLATION_RUN)
        ids = [row["sample_id"] for row in rows]
        wanted = set(_sample_ids_by_level(_load_jsonl(ABLATION_SAMPLES))["paragraphs"])
        assert len(ids) == len(set(ids)), (
            f"{ABLATION_RUN}: duplicate sample_id in predictions.parquet"
        )
        missing = sorted(wanted - set(ids))
        extra = sorted(set(ids) - wanted)
        assert not missing, (
            f"{ABLATION_RUN}: {len(missing)} paragraphs sample(s) missing from the "
            f"ablation run (first: {missing[0] if missing else ''}) — the #18 ablation "
            "needs every ablation paragraphs id covered"
        )
        assert not extra, (
            f"{ABLATION_RUN}: {len(extra)} sample(s) outside the ablation paragraphs set"
        )
        statuses = {row["status"] for row in rows}
        assert statuses == {"ok"}, (
            f"{ABLATION_RUN}: every paragraphs prediction must be ok, got {statuses}"
        )


class TestAblationMetrics:
    def test_metrics_manifest_reports_all_six_metrics_with_ci(self) -> None:
        manifest = _load_json(ABLATION_METRICS / "manifest.json")
        _assert_metrics_manifest(manifest, str(ABLATION_METRICS), expected=134)


# ---------------------------------------------------------------------------
# 4. Evaluate aggregate over the four paragraph runs
# ---------------------------------------------------------------------------


class TestAggregate:
    def _manifest(self) -> dict:
        return _load_json(AGGREGATE / "manifest.json")

    def test_aggregate_records_adapted_paddle_paragraph_cell(self) -> None:
        manifest = self._manifest()
        paddle = manifest["models"]["paddleocr"]
        assert paddle["adapted"] is True, (
            "the aggregate must mark paddleocr as adapted for the paragraph run"
        )
        training = _training()
        assert any(
            entry.get("sha256") == training["weights"]["sha256"] for entry in paddle["weights"]
        ), "paddleocr weights must include the adapted checkpoint sha256"

        block = paddle["levels"]["paragraphs"]["devices"]["gpu"]
        assert block["mode"] == "pipeline"
        assert block["discarded"] == 0, "no paragraph sample may be discarded"
        strata = block["strata"]
        assert strata["all"]["samples"] == 400, "stratum all must cover the 400 main paragraphs"

        rows = _load_predictions(MAIN_RUN)
        _, no_illegible = self._split(rows)
        assert strata["no_illegible"]["samples"] == len(no_illegible), (
            "stratum no_illegible must exclude exactly the @@?@@-marked paragraphs"
        )

    @staticmethod
    def _split(rows: list[dict]) -> tuple[list[dict], list[dict]]:
        evaluated = _evaluable(rows)
        no_illegible = [
            row
            for row in evaluated
            if not score(row["reference"], row["prediction"], paragraph=True).has_illegible
        ]
        return evaluated, no_illegible

    def test_paragraph_strata_have_all_six_metrics_with_ci_and_raw_sensitivity(self) -> None:
        manifest = self._manifest()
        strata = manifest["models"]["paddleocr"]["levels"]["paragraphs"]["devices"]["gpu"]["strata"]
        for stratum in ("all", "no_illegible"):
            block = strata[stratum]
            assert set(block["metrics"]) == set(METRIC_KEYS)
            for key in METRIC_KEYS:
                metrics = block["metrics"][key]
                assert math.isfinite(metrics["estimate"])
                low, high = metrics["ci95"]
                assert all(math.isfinite(bound) for bound in (low, high))
            raw = block.get("raw")
            assert isinstance(raw, dict), (
                f"paragraph stratum {stratum} must record the raw/un-normalized sensitivity"
            )
            assert set(raw) == set(METRIC_KEYS)
            for key in METRIC_KEYS:
                assert math.isfinite(raw[key]["estimate"])
                low, high = raw[key]["ci95"]
                assert all(math.isfinite(bound) for bound in (low, high))

    def test_paired_comparisons_cover_all_six_model_pairs(self) -> None:
        manifest = self._manifest()
        found: dict[frozenset[str], dict] = {}
        for entry in manifest["paired"]:
            if entry["level"] != "paragraphs":
                continue
            found.setdefault(frozenset((entry["a"], entry["b"])), entry)
        expected_pairs = {
            frozenset(pair)
            for i, first in enumerate(AGGREGATE_MODELS)
            for second in AGGREGATE_MODELS[i + 1 :]
            for pair in [(first, second)]
        }
        missing = {tuple(sorted(pair)) for pair in expected_pairs if pair not in found}
        assert not missing, (
            f"aggregate is missing paragraph paired comparisons for {sorted(missing)}"
        )
        for pair, entry in found.items():
            assert entry["metric"] == "em"
            assert math.isfinite(entry["estimate"]), f"paired {tuple(sorted(pair))}: estimate"
            low, high = entry["ci95"]
            assert all(math.isfinite(bound) for bound in (low, high)), (
                f"paired {tuple(sorted(pair))}: ci95"
            )

    def test_summary_csv_has_paddle_paragraph_pipeline_rows(self) -> None:
        path = AGGREGATE / "summary.csv"
        assert path.is_file(), f"missing aggregate summary: {path}"
        with path.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        _, no_illegible = self._split(_load_predictions(MAIN_RUN))
        by_stratum = {
            row["stratum"]: row
            for row in rows
            if row["model"] == "paddleocr"
            and row["level"] == "paragraphs"
            and row["device"] == "gpu"
        }
        assert set(by_stratum) == {"all", "no_illegible"}, (
            "summary must have paddleocr paragraphs gpu rows for both strata, "
            f"got {sorted(by_stratum)}"
        )
        _assert_summary_row(by_stratum["all"], "paddleocr/paragraphs/gpu/all", samples=400)
        _assert_summary_row(
            by_stratum["no_illegible"],
            "paddleocr/paragraphs/gpu/no_illegible",
            samples=len(no_illegible),
        )


# ---------------------------------------------------------------------------
# 5. Paired comparison manifests (adapted Paddle vs baselines)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("label", sorted(COMPARE_DIRS))
class TestPairedCompareManifest:
    def test_manifest_points_at_the_adapted_run_and_the_baseline(self, label: str) -> None:
        directory, expected_compare, _ = COMPARE_DIRS[label]
        manifest = _load_json(directory / "manifest.json")
        assert manifest["command"] == "metrics", f"{label}: command must be 'metrics'"
        assert manifest["level"] == "paragraphs", f"{label}: level must be 'paragraphs'"
        assert manifest["counts"]["evaluated"] == 400, (
            f"{label}: the paired comparison must evaluate the 400 paragraphs"
        )

        predictions = str(manifest["predictions"]).replace("\\", "/")
        assert predictions.endswith(MAIN_PREDICTIONS_SUFFIX), (
            f"{label}: predictions must be the adapted paragraph run, got {predictions!r}"
        )
        compare = str(manifest["compare"]).replace("\\", "/")
        assert compare.endswith(expected_compare), (
            f"{label}: compare must be {expected_compare}, got {compare!r}"
        )

    def test_paired_block_matches_the_parquet_recomputation(self, label: str) -> None:
        directory, _, baseline_run = COMPARE_DIRS[label]
        manifest = _load_json(directory / "manifest.json")
        paired = manifest["paired"]
        assert isinstance(paired, dict), f"{label}: missing paired comparison block"
        assert paired["metric"] == "em"
        assert paired["samples"] == 400
        estimate, ci95 = paired["estimate"], paired["ci95"]
        assert math.isfinite(estimate)
        assert len(ci95) == 2 and all(math.isfinite(bound) for bound in ci95)
        assert 0.0 <= paired["p_value"] <= 1.0
        assert isinstance(paired["indistinguishable"], bool)

        primary = {row["sample_id"]: row for row in _load_predictions(MAIN_RUN)}
        compare = {row["sample_id"]: row for row in _load_predictions(baseline_run)}
        differences = [
            score(compare[sid]["reference"], compare[sid]["prediction"], paragraph=True).em
            - score(primary[sid]["reference"], primary[sid]["prediction"], paragraph=True).em
            for sid, row in primary.items()
            if normalize_text(row["reference"] or "")
        ]
        assert len(differences) == 400
        assert paired["estimate"] == pytest.approx(sum(differences) / len(differences)), (
            f"{label}: paired.estimate must be the mean EM difference "
            "(compare minus primary) recomputed with score(..., paragraph=True)"
        )


# ---------------------------------------------------------------------------
# 6. htrbench.evaluate seam
# ---------------------------------------------------------------------------


def _evaluate_runs(paddle_run: Path, output_dir: Path):
    from htrbench.evaluate import evaluate

    return evaluate(
        {
            "paddleocr": [paddle_run],
            "trocr": [BASELINE_RUNS["trocr"]],
            "qwen-4b": [BASELINE_RUNS["qwen-4b"]],
            "qwen-8b": [BASELINE_RUNS["qwen-8b"]],
        },
        SAMPLES,
        output_dir,
        resamples=10,
    )


class TestEvaluateSeam:
    def test_evaluate_accepts_the_committed_adapted_paragraph_run(self, tmp_path: Path) -> None:
        from htrbench.evaluate import EvaluateResult

        result = _evaluate_runs(MAIN_RUN, tmp_path / "eval-out")

        assert isinstance(result, EvaluateResult)
        manifest = json.loads((tmp_path / "eval-out" / "manifest.json").read_text("utf-8"))
        assert manifest["experiment"] == "mixed", (
            "only paddleocr is adapted, so the aggregate must be labelled 'mixed'"
        )
        paddle = manifest["models"]["paddleocr"]
        assert paddle["adapted"] is True
        training = _training()
        assert any(
            entry.get("sha256") == training["weights"]["sha256"] for entry in paddle["weights"]
        )

    def test_evaluate_rejects_weights_that_diverge_from_the_training_manifest(
        self, tmp_path: Path
    ) -> None:
        from htrbench.evaluate import EvaluateError

        copied = tmp_path / "ft-paddle-eval-paragraphs"
        shutil.copytree(MAIN_RUN, copied)
        manifest_path = copied / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["weights"]["path"] = "weights/missing/model.json"
        manifest["weights"]["sha256"] = "0" * 64
        manifest["adaptation"]["run_id"] = TRAINING_RUN_ID
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

        with pytest.raises(EvaluateError) as excinfo:
            _evaluate_runs(copied, tmp_path / "eval-out")

        message = str(excinfo.value).lower()
        assert "weights" in message, f"the error must name the weights, got: {excinfo.value}"
        assert "checksum" in message or "sha256" in message or "checkpoint" in message, (
            f"the error must name the diverging weights/checksum, got: {excinfo.value}"
        )
