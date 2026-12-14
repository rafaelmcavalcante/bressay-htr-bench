"""Audit the committed whole-page and appendix artifacts (issue #19).

These tests read the files committed under ``results/`` and ``docs/`` after
the molab runs are collected. They are the executable form of the #19
acceptance criteria: the 199-page end-to-end run, the six appendix runs over
the full 88,776-sample test set, the aggregate produced by
``htrbench appendix aggregate``, and the documentation page. Until those
artifacts are generated and committed, they fail — that is the expected red
phase.

Missing coverage is reported by naming the count and the first missing
sample/page id, so an absent sample fails the test loudly.
"""

from __future__ import annotations

import csv
import json
import math
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from htrbench.metrics import normalize_paragraph_text, score

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS = REPO_ROOT / "results"
DOCS = REPO_ROOT / "docs"

PAGE_SAMPLES = RESULTS / "page-samples.jsonl"
TEST_SET = RESULTS / "test-set.jsonl"
TRAIN_MANIFEST = RESULTS / "ft-paddle-rec" / "manifest.json"
PAGE_RUN_ID = "page-paddle-adapted"
PAGE_RUN = RESULTS / PAGE_RUN_ID
PAGE_METRICS = RESULTS / "page-paddle-adapted-metrics"
AGGREGATE = RESULTS / "appendix"
DOC = DOCS / "pagina-e-apendice.md"
MAIN_SAMPLES = RESULTS / "zero-shot" / "samples.jsonl"  # the 2,400-sample subsample

PADDLE_CHECKPOINT = "PP-OCRv6_medium_rec"
TROCR_CHECKPOINT = "microsoft/trocr-large-handwritten"

LEVELS = ("words", "lines", "paragraphs")
MODELS = ("paddleocr", "trocr")
STRATA = ("all", "no_illegible")
METRIC_KEYS = ("em", "em80", "cer", "wer", "levenshtein", "similarity")
LEVEL_COUNTS = {"words": 82026, "lines": 5916, "paragraphs": 834}
TEST_SET_TOTAL = 88776
TEST_PAGES = 199

SUMMARY_HEADER = (
    "model,level,mode,stratum,samples,discarded,"
    "em,em_ci_low,em_ci_high,em80,em80_ci_low,em80_ci_high,"
    "cer,cer_ci_low,cer_ci_high,wer,wer_ci_low,wer_ci_high,"
    "levenshtein,levenshtein_ci_low,levenshtein_ci_high,"
    "similarity,similarity_ci_low,similarity_ci_high"
)

APPENDIX_RUN_IDS = tuple(f"appendix-{model}-{level}" for model in MODELS for level in LEVELS)
APPENDIX_MODES = {
    ("paddleocr", "words"): "rec",
    ("paddleocr", "lines"): "rec",
    ("paddleocr", "paragraphs"): "pipeline",
    ("trocr", "words"): "line",
    ("trocr", "lines"): "line",
    ("trocr", "paragraphs"): "pipeline",
}


# ---------------------------------------------------------------------------
# Shared readers
# ---------------------------------------------------------------------------


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache
def page_samples() -> tuple[dict, ...]:
    return tuple(read_jsonl(PAGE_SAMPLES))


@lru_cache
def _test_set_samples() -> tuple[dict, ...]:
    return tuple(read_jsonl(TEST_SET))


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


@lru_cache
def training_manifest() -> dict:
    return read_json(TRAIN_MANIFEST)


@lru_cache
def _test_set_ids_by_level() -> dict[str, set[str]]:
    ids: dict[str, set[str]] = {level: set() for level in LEVELS}
    for entry in _test_set_samples():
        ids[entry["level"]].add(entry["sample_id"])
    return ids


def assert_weights_and_adaptation_match_training(run_id: str, manifest: dict) -> None:
    """The adapted contract: run weights/adaptation agree with the training run."""
    train = training_manifest()
    train_weights = train["weights"]

    assert "weights" in manifest, f"{run_id}: the adapted run must carry a weights block"
    assert "adaptation" in manifest, f"{run_id}: the adapted run must carry an adaptation block"
    weights, adaptation = manifest["weights"], manifest["adaptation"]
    assert weights.get("sha256") == train_weights["sha256"], (
        f"{run_id}: weights.sha256 must match the training manifest"
    )
    assert weights.get("base_checkpoint") == PADDLE_CHECKPOINT, (
        f"{run_id}: weights.base_checkpoint must be the base {PADDLE_CHECKPOINT}"
    )
    assert adaptation.get("run_id") == train["run_id"], (
        f"{run_id}: adaptation.run_id must match the training run {train['run_id']!r}"
    )
    assert adaptation.get("base_checkpoint"), f"{run_id}: adaptation.base_checkpoint is required"
    assert adaptation.get("method"), f"{run_id}: adaptation.method is required"


def is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


# ---------------------------------------------------------------------------
# 1. Sample files
# ---------------------------------------------------------------------------


def test_page_samples_file_lists_the_199_distinct_whole_test_pages() -> None:
    assert PAGE_SAMPLES.is_file(), f"missing committed artifact: {PAGE_SAMPLES}"
    entries = page_samples()

    assert len(entries) == TEST_PAGES, (
        f"page samples must list the {TEST_PAGES} test pages, got {len(entries)}"
    )
    ids = [entry["sample_id"] for entry in entries]
    assert len(set(ids)) == TEST_PAGES, "page sample ids must be distinct"
    bad_level = [entry["sample_id"] for entry in entries if entry["level"] != "pages"]
    assert not bad_level, (
        f"{len(bad_level)} entries are not level 'pages' (first: {bad_level[0]!r}) — "
        "page samples must never contain ready crops"
    )
    bad_split = [entry["sample_id"] for entry in entries if entry["split"] != "test"]
    assert not bad_split, f"{len(bad_split)} entries are not split 'test' (first: {bad_split[0]!r})"


def test_test_set_file_covers_the_full_88776_sample_universe() -> None:
    assert TEST_SET.is_file(), f"missing committed artifact: {TEST_SET}"
    entries = _test_set_samples()

    assert len(entries) == TEST_SET_TOTAL, (
        f"the test set must hold {TEST_SET_TOTAL} samples, got {len(entries)}"
    )
    counts = Counter(entry["level"] for entry in entries)
    assert dict(counts) == LEVEL_COUNTS, f"level counts must be {LEVEL_COUNTS}, got {dict(counts)}"
    bad_split = [entry["sample_id"] for entry in entries if entry["split"] != "test"]
    assert not bad_split, f"{len(bad_split)} entries are not split 'test' (first: {bad_split[0]!r})"
    pages = {entry["page"] for entry in entries}
    assert len(pages) == TEST_PAGES, (
        f"the test set must span {TEST_PAGES} distinct pages, got {len(pages)}"
    )


# ---------------------------------------------------------------------------
# 2. The 199-page end-to-end run
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("artifact", ["manifest.json", "predictions.parquet", "run.log"])
def test_page_run_artifacts_exist(artifact: str) -> None:
    path = PAGE_RUN / artifact
    assert path.is_file(), f"missing committed artifact: {path}"


def test_page_run_manifest_records_the_whole_page_contract() -> None:
    assert (PAGE_RUN / "manifest.json").is_file(), f"missing committed artifact: {PAGE_RUN}"
    manifest = read_json(PAGE_RUN / "manifest.json")

    assert manifest["command"] == "benchmark"
    assert manifest["model"] == "paddleocr"
    assert manifest["level"] == "pages"
    assert manifest["mode"] == "pipeline"
    assert manifest["engine"] == "paddle"
    assert manifest["checkpoint"] == PADDLE_CHECKPOINT
    assert manifest["pipeline"]["detector"] is True, "the whole-page pipeline must run the detector"
    assert manifest["pipeline"]["recognizer"] is True
    assert re.fullmatch(r"[0-9a-f]{40}", str(manifest["commit"]))

    assert_weights_and_adaptation_match_training(PAGE_RUN_ID, manifest)

    config = manifest["config"]
    assert str(config["model_dir"]).endswith("results/ft-paddle-rec/export"), (
        "the page run must use the adapted export"
    )
    assert str(config["sample_file"]).endswith("results/page-samples.jsonl")
    assert manifest["samples"] == TEST_PAGES
    assert manifest["counts"] == {"total": TEST_PAGES, "ok": TEST_PAGES, "errors": 0}, (
        f"all {TEST_PAGES} pages must transcribe successfully, got {manifest['counts']}"
    )


def test_page_run_cost_contract_uses_one_image_per_page() -> None:
    manifest = read_json(PAGE_RUN / "manifest.json")

    p50 = manifest["latency"]["p50_seconds"]
    price = manifest["pricing"]["price_per_gpu_hour"]
    per_1000 = manifest["per_1000_pages"]
    assert per_1000["seconds"] == pytest.approx(p50 * 1000.0, rel=1e-9), (
        "a page is one image: per_1000_pages.seconds must be p50 x 1000, ignoring "
        "configs/custo.yaml's 446 crops_per_page"
    )
    assert per_1000["usd"] == pytest.approx(p50 * 1000.0 * price / 3600.0, rel=1e-9)

    cost_per_page = manifest["cost_per_page"]
    assert cost_per_page["seconds"] == pytest.approx(p50, rel=1e-9), (
        "cost_per_page.seconds must equal the page latency p50"
    )
    assert cost_per_page["usd"] == pytest.approx(p50 * price / 3600.0, rel=1e-9)
    assert is_number(cost_per_page["energy_joules"]) or cost_per_page["energy_joules"] == "N/A"


def test_page_run_predictions_cover_exactly_the_199_pages() -> None:
    assert (PAGE_RUN / "predictions.parquet").is_file(), (
        f"missing committed artifact: {PAGE_RUN / 'predictions.parquet'}"
    )
    rows = pq.read_table(PAGE_RUN / "predictions.parquet").to_pylist()
    ids = [row["sample_id"] for row in rows]

    wanted = {entry["sample_id"] for entry in page_samples()}
    missing = sorted(wanted - set(ids))
    extra = sorted(set(ids) - wanted)
    assert not missing, f"{len(missing)} page(s) missing (first: {missing[0]!r})"
    assert not extra, f"{len(extra)} page id(s) outside the page sample set (first: {extra[0]!r})"
    assert len(ids) == len(set(ids)), "duplicate page ids in the parquet"

    references = {entry["sample_id"]: entry["text"] for entry in page_samples()}
    for row in rows:
        assert row["status"] == "ok", f"{row['sample_id']}: status must be ok"
        assert row["reference"] == references[row["sample_id"]], (
            f"{row['sample_id']}: parquet reference must match the page sample text"
        )


def test_page_metrics_manifest_reports_pages_level_metrics() -> None:
    assert (PAGE_METRICS / "manifest.json").is_file(), (
        f"missing committed artifact: {PAGE_METRICS / 'manifest.json'}"
    )
    manifest = read_json(PAGE_METRICS / "manifest.json")

    assert manifest["command"] == "metrics"
    assert manifest["level"] == "pages"
    counts = manifest["counts"]
    assert counts["total"] == TEST_PAGES
    assert counts["evaluated"] + counts["discarded_empty_reference"] == TEST_PAGES, (
        "ADR 0016: every page is either evaluated or discarded as empty reference"
    )

    rows = pq.read_table(PAGE_RUN / "predictions.parquet").to_pylist()
    ok_rows = [row for row in rows if row["status"] == "ok"]
    evaluable = [row for row in ok_rows if normalize_paragraph_text(row["reference"] or "")]
    no_illegible = [
        row
        for row in evaluable
        if not score(row["reference"], row["prediction"], paragraph=True).has_illegible
    ]

    for stratum, expected_rows in (("all", evaluable), ("no_illegible", no_illegible)):
        block = manifest["strata"][stratum]
        assert block["samples"] == len(expected_rows), (
            f"strata[{stratum}].samples must be {len(expected_rows)}"
        )
        for metric, values in block["metrics"].items():
            assert is_number(values["estimate"]) and is_number(values["ci95"][0]), (
                f"strata[{stratum}].metrics[{metric}] must be numeric with a finite CI"
            )
        em = sum(
            score(row["reference"], row["prediction"], paragraph=True).em for row in expected_rows
        ) / len(expected_rows)
        assert block["metrics"]["em"]["estimate"] == pytest.approx(em, abs=1e-9), (
            f"strata[{stratum}].em must match the paragraph-dehyphenation recomputation"
        )


# ---------------------------------------------------------------------------
# 3. The six appendix runs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("run_id", APPENDIX_RUN_IDS)
@pytest.mark.parametrize("artifact", ["manifest.json", "predictions.parquet", "run.log"])
def test_appendix_run_artifacts_exist(run_id: str, artifact: str) -> None:
    path = RESULTS / run_id / artifact
    assert path.is_file(), f"missing committed artifact: {path}"


@pytest.mark.parametrize("run_id", APPENDIX_RUN_IDS)
def test_appendix_run_manifest_records_the_expected_contract(run_id: str) -> None:
    manifest = read_json(RESULTS / run_id / "manifest.json")
    model = "paddleocr" if "paddleocr" in run_id else "trocr"
    level = run_id.rsplit("-", 1)[-1]
    expected_mode = APPENDIX_MODES[(model, level)]

    assert manifest["command"] == "benchmark"
    assert manifest["model"] == model
    assert manifest["level"] == level
    assert manifest["mode"] == expected_mode
    assert manifest["split"] == "test"
    assert manifest["seed"] == 42
    assert re.fullmatch(r"[0-9a-f]{40}", str(manifest["commit"]))
    assert str(manifest["config"]["sample_file"]).endswith("results/test-set.jsonl")

    if expected_mode == "pipeline":
        assert manifest["pipeline"]["detector"] is True, (
            f"{run_id}: pipeline runs must run the detector"
        )

    if model == "paddleocr":
        assert manifest["checkpoint"] == PADDLE_CHECKPOINT
        assert_weights_and_adaptation_match_training(run_id, manifest)
    else:
        assert manifest["checkpoint"] == TROCR_CHECKPOINT, (
            f"{run_id}: TrOCR is zero-shot on {TROCR_CHECKPOINT}"
        )
        assert "weights" not in manifest, (
            f"{run_id}: the zero-shot TrOCR run must not carry a weights block"
        )
        assert "adaptation" not in manifest, (
            f"{run_id}: the zero-shot TrOCR run must not carry an adaptation block"
        )
        assert manifest.get("experiment") != "adapted", (
            f"{run_id}: the TrOCR run must not be labelled adapted"
        )

    expected_count = LEVEL_COUNTS[level]
    assert manifest["samples"] == expected_count, f"{run_id}: samples must be {expected_count}"
    assert manifest["counts"] == {
        "total": expected_count,
        "ok": expected_count,
        "errors": 0,
    }, f"{run_id}: every sample must transcribe successfully, got {manifest['counts']}"


@pytest.mark.parametrize("run_id", APPENDIX_RUN_IDS)
def test_appendix_run_predictions_cover_exactly_the_test_set_level(run_id: str) -> None:
    level = run_id.rsplit("-", 1)[-1]
    rows = pq.read_table(RESULTS / run_id / "predictions.parquet").to_pylist()
    ids = [row["sample_id"] for row in rows]

    wanted = _test_set_ids_by_level()[level]
    missing = sorted(wanted - set(ids))
    extra = sorted(set(ids) - wanted)
    assert not missing, (
        f"{run_id}: {len(missing)} {level} sample(s) missing (first: {missing[0]!r})"
    )
    assert not extra, f"{run_id}: {len(extra)} sample(s) outside the test set (first: {extra[0]!r})"
    assert len(ids) == len(set(ids)), f"{run_id}: duplicate sample ids in the parquet"
    assert len(ids) == LEVEL_COUNTS[level]
    bad_status = [row["sample_id"] for row in rows if row["status"] != "ok"]
    assert not bad_status, f"{run_id}: {len(bad_status)} rows are not ok (first: {bad_status[0]!r})"


# ---------------------------------------------------------------------------
# 4. The aggregate
# ---------------------------------------------------------------------------


def test_appendix_aggregate_manifest_records_the_full_contract() -> None:
    manifest_path = AGGREGATE / "manifest.json"
    assert manifest_path.is_file(), f"missing committed artifact: {manifest_path}"
    manifest = read_json(manifest_path)

    assert manifest["command"] == "appendix"
    assert re.fullmatch(r"[0-9a-f]{40}", str(manifest["commit"]))
    assert manifest["bootstrap"] == "cluster_page"
    assert manifest["strata"] == ["all", "no_illegible"]
    assert is_number(manifest.get("seed")) and is_number(manifest.get("resamples"))

    assert manifest["samples"]["count"] == TEST_SET_TOTAL, (
        f"the appendix must cover {TEST_SET_TOTAL} samples"
    )
    assert manifest["samples"]["counts"] == LEVEL_COUNTS
    assert manifest["main_samples"]["count"] == 2400, (
        "the subsample comparison must use the 2,400 main samples"
    )
    assert str(manifest["main_samples"]["path"]).endswith("results/zero-shot/samples.jsonl"), (
        "the subsample must be the versioned main sample set"
    )
    assert manifest["expected"]["counts"] == LEVEL_COUNTS
    assert manifest["expected"]["total"] == TEST_SET_TOTAL
    assert manifest["expected"]["pages"] == TEST_PAGES

    assert set(manifest["models"]) == set(MODELS)
    paddle = manifest["models"]["paddleocr"]
    assert paddle["checkpoint"] == PADDLE_CHECKPOINT
    assert paddle["adapted"] is True
    assert paddle["weights"] and paddle["adaptation"]
    assert set(paddle["levels"]) == set(LEVELS)
    trocr = manifest["models"]["trocr"]
    assert trocr["checkpoint"] == TROCR_CHECKPOINT, (
        "the aggregate must register the explicit zero-shot TrOCR checkpoint"
    )
    assert trocr["zero_shot"] is True and trocr["adapted"] is False
    assert "weights" not in trocr and "adaptation" not in trocr, (
        "the TrOCR aggregate entry must not carry weights/adaptation"
    )
    assert set(trocr["levels"]) == set(LEVELS)

    for model in MODELS:
        for level in LEVELS:
            entry = manifest["models"][model]["levels"][level]
            assert entry["mode"] == ("pipeline" if level == "paragraphs" else "isolated")
            for stratum in STRATA:
                block = entry["strata"][stratum]
                if block["samples"] == 0:
                    assert block["metrics"] is None
                else:
                    for metric, values in block["metrics"].items():
                        assert is_number(values["estimate"]), (
                            f"{model}/{level}/{stratum}/{metric}: estimate must be finite"
                        )
                        assert all(is_number(v) for v in values["ci95"])

    entries = manifest["subsample_comparison"]
    seen = {(e["model"], e["level"], e["metric"]) for e in entries}
    assert seen == {
        (model, level, metric) for model in MODELS for level in LEVELS for metric in METRIC_KEYS
    }, "subsample_comparison must cover 2 models x 3 levels x 6 metrics"
    for entry in entries:
        assert entry["stratum"] == "all"
        assert is_number(entry["full_estimate"]) and is_number(entry["subsample_estimate"])
        assert isinstance(entry["within_full_ci"], bool)
        assert is_number(entry["difference"])
    assert isinstance(manifest.get("subsample_discussion"), str)
    assert manifest["subsample_discussion"].strip(), (
        "the subsample comparison must be discussed in the manifest"
    )

    cost = manifest["cost_comparison"]
    end_to_end = cost["end_to_end"]
    assert end_to_end["run_id"] == PAGE_RUN_ID
    assert end_to_end["pages"] == TEST_PAGES
    assert is_number(end_to_end["seconds_per_page"])
    assert is_number(end_to_end["usd_per_page"])
    assert set(cost["derived_by_crop"]) == set(LEVELS)
    for level in LEVELS:
        block = cost["derived_by_crop"][level]
        assert is_number(block["crops_per_page"])
        assert is_number(block["seconds_per_page"]) and is_number(block["usd_per_page"])
        assert is_number(block["ratio_to_end_to_end"])
    assert isinstance(cost.get("explanation"), str)
    assert cost["explanation"].strip(), (
        "the end-to-end vs derived cost divergence must be explained in the manifest"
    )


def test_appendix_summary_csv_has_the_twelve_contract_rows_matching_the_manifest() -> None:
    assert (AGGREGATE / "summary.csv").is_file(), (
        f"missing committed artifact: {AGGREGATE / 'summary.csv'}"
    )
    reader = list(csv.reader((AGGREGATE / "summary.csv").read_text(encoding="utf-8").splitlines()))
    header, rows = reader[0], reader[1:]

    assert ",".join(header) == SUMMARY_HEADER
    manifest = read_json(AGGREGATE / "manifest.json")
    expected_keys = [
        (model, level, stratum) for model in MODELS for level in LEVELS for stratum in STRATA
    ]
    assert [(row[0], row[1], row[3]) for row in rows] == expected_keys, (
        "summary.csv must hold 12 rows in model x level x stratum order"
    )
    for row in rows:
        model, level, stratum = row[0], row[1], row[3]
        assert row[2] == ("pipeline" if level == "paragraphs" else "isolated")
        block = manifest["models"][model]["levels"][level]["strata"][stratum]
        if block["samples"] == 0:
            assert all(cell == "N/A" for cell in row[6:])
        else:
            assert row[4] == str(block["samples"])
            for offset, metric in enumerate(METRIC_KEYS):
                assert float(row[6 + offset * 3]) == pytest.approx(
                    block["metrics"][metric]["estimate"]
                ), f"summary {model}/{level}/{stratum}/{metric} must match the manifest"


# ---------------------------------------------------------------------------
# 5. Documentation
# ---------------------------------------------------------------------------


def test_doc_documents_the_page_experiment_the_appendix_and_the_cost_divergence() -> None:
    assert DOC.is_file(), f"missing documentation page: {DOC}"
    text = DOC.read_text(encoding="utf-8")

    assert "199" in text, "the doc must present the 199-page end-to-end experiment"
    assert "88.776" in text or "88776" in text, (
        "the doc must present the appendix over the full 88,776-sample test set"
    )
    assert TROCR_CHECKPOINT in text, "the doc must name the explicit zero-shot TrOCR checkpoint"
    assert "zero-shot" in text.lower(), "the doc must state that TrOCR is zero-shot"
    for reference in (
        "results/page-paddle-adapted",
        "results/appendix",
        "results/appendix-paddleocr-",
        "results/appendix-trocr-",
    ):
        assert reference in text, f"the doc must reference {reference}"
    assert "0016" in text, "the doc must reference ADR 0016"
    assert "detector" in text.lower(), (
        "the doc must explain the end-to-end vs derived cost divergence (detector amortization)"
    )
