"""Validate the committed zero-shot v2 run artifacts (issue #50).

These tests read the files committed under ``results/zs-v2-*`` and the
aggregate in ``results/zero-shot-v2/``. They are the executable form of the
#50 acceptance criteria: the 15 runs, their manifest contract, the exact
sample coverage, and the aggregate must all agree. Until the runs are
generated and committed, they fail — that is the expected red phase.
"""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from htrbench.metrics import normalize_paragraph_text, score

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS = REPO_ROOT / "results"
SAMPLES = RESULTS / "zero-shot" / "samples.jsonl"
AGGREGATE = RESULTS / "zero-shot-v2"

PADDLE_CHECKPOINT = "PP-OCRv6_medium_rec"
TROCR_CHECKPOINT = "microsoft/trocr-large-handwritten"
QWEN_4B_CHECKPOINT = "Qwen/Qwen3-VL-4B-Instruct"
QWEN_8B_CHECKPOINT = "Qwen/Qwen3-VL-8B-Instruct"

LEVELS = ("words", "lines", "paragraphs")
LEVEL_COUNTS = {"words": 1000, "lines": 1000, "paragraphs": 400}
STRATA = ("all", "no_illegible")

V1_RUN_IDS = (
    "zs-paddleocr-words",
    "zs-paddleocr-lines",
    "zs-paddleocr-paragraphs",
    "zs-trocr-words",
    "zs-trocr-lines",
    "zs-trocr-paragraphs",
    "zs-qwen-4b-words",
    "zs-qwen-4b-lines",
    "zs-qwen-4b-paragraphs",
    "zs-qwen-8b-words",
    "zs-qwen-8b-lines",
    "zs-qwen-8b-paragraphs",
)


@dataclass(frozen=True)
class RunExpectation:
    """The contract one ``results/zs-v2-*`` directory must satisfy."""

    run_id: str
    model: str
    manifest_model: str
    level: str
    device: str
    checkpoint: str
    mode: str
    pipeline: bool
    generation_applicable: bool


def _build_expectations() -> dict[str, RunExpectation]:
    runs: list[RunExpectation] = []
    for level in LEVELS:
        for device in ("cpu", "gpu"):
            runs.append(
                RunExpectation(
                    run_id=f"zs-v2-paddleocr-{level}-{device}",
                    model="paddleocr",
                    manifest_model="paddleocr",
                    level=level,
                    device=device,
                    checkpoint=PADDLE_CHECKPOINT,
                    mode="pipeline" if level == "paragraphs" else "rec",
                    pipeline=level == "paragraphs",
                    generation_applicable=False,
                )
            )
    for level in LEVELS:
        runs.append(
            RunExpectation(
                run_id=f"zs-v2-trocr-{level}-gpu",
                model="trocr",
                manifest_model="trocr",
                level=level,
                device="gpu",
                checkpoint=TROCR_CHECKPOINT,
                mode="pipeline" if level == "paragraphs" else "line",
                pipeline=level == "paragraphs",
                generation_applicable=True,
            )
        )
    for model, checkpoint in (
        ("qwen-4b", QWEN_4B_CHECKPOINT),
        ("qwen-8b", QWEN_8B_CHECKPOINT),
    ):
        for level in LEVELS:
            runs.append(
                RunExpectation(
                    run_id=f"zs-v2-{model}-{level}-gpu",
                    model=model,
                    manifest_model="qwen",
                    level=level,
                    device="gpu",
                    checkpoint=checkpoint,
                    mode="vlm",
                    pipeline=False,
                    generation_applicable=True,
                )
            )
    return {run.run_id: run for run in runs}


EXPECTED = _build_expectations()


def _manifest(run_id: str) -> dict:
    path = RESULTS / run_id / "manifest.json"
    assert path.is_file(), f"missing manifest for run {run_id}: {path}"
    return json.loads(path.read_text(encoding="utf-8"))


def _sample_ids_by_level() -> dict[str, set[str]]:
    ids: dict[str, set[str]] = {level: set() for level in LEVELS}
    with SAMPLES.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            assert entry["split"] == "test", f"sample {entry['sample_id']} is not in the test split"
            ids[entry["level"]].add(entry["sample_id"])
    return ids


def _summary_rows() -> list[dict[str, str]]:
    path = AGGREGATE / "summary.csv"
    assert path.is_file(), f"missing v2 aggregate summary: {path}"
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _summary_row(rows: list[dict[str, str]], model: str, level: str, device: str, stratum: str):
    matches = [
        row
        for row in rows
        if row["model"] == model
        and row["level"] == level
        and row["device"] == device
        and row["stratum"] == stratum
    ]
    assert len(matches) == 1, (
        f"expected exactly one summary row for {model}/{level}/{device}/{stratum}, "
        f"got {matches!r}"
    )
    return matches[0]


def test_the_fifteen_run_directories_exist_and_nothing_else() -> None:
    actual = {path.name for path in RESULTS.glob("zs-v2-*") if path.is_dir()}
    missing = sorted(set(EXPECTED) - actual)
    extra = sorted(actual - set(EXPECTED))

    assert not missing, f"missing zero-shot v2 run(s): {', '.join(missing)}"
    assert not extra, f"unexpected zero-shot v2 run directory(ies): {', '.join(extra)}"


@pytest.mark.parametrize("run_id", sorted(EXPECTED))
def test_run_has_the_manifest_and_parquet_and_a_zero_exit(run_id: str) -> None:
    expected = EXPECTED[run_id]
    target = RESULTS / run_id

    assert target.is_dir(), (
        f"missing run {expected.model}/{expected.level}/{expected.device}: {run_id}"
    )
    assert (target / "manifest.json").is_file(), f"{run_id}: missing manifest.json"
    assert (target / "predictions.parquet").is_file(), f"{run_id}: missing predictions.parquet"
    exit_path = target / "run.exit"
    assert exit_path.is_file(), f"{run_id}: missing run.exit"
    assert exit_path.read_text(encoding="utf-8").strip() == "0", (
        f"{run_id}: run did not finish cleanly (run.exit != 0)"
    )


@pytest.mark.parametrize("run_id", sorted(EXPECTED))
def test_manifest_records_the_full_contract(run_id: str) -> None:
    expected = EXPECTED[run_id]
    manifest = _manifest(run_id)

    assert re.fullmatch(r"[0-9a-f]{40}", str(manifest["commit"])), (
        f"{run_id}: commit must be a 40-char sha, got {manifest['commit']!r}"
    )
    assert manifest["seed"] == 42, f"{run_id}: seed must be 42"
    assert manifest["config"]["seed"] == 42, f"{run_id}: config.seed must be 42"
    assert manifest["split"] == "test", f"{run_id}: split must be test"
    assert manifest["config"]["split"] == "test", f"{run_id}: config.split must be test"

    sample_file = str(manifest["config"]["sample_file"]).replace("\\", "/")
    assert sample_file.endswith("results/zero-shot/samples.jsonl"), (
        f"{run_id}: must consume the versioned main sample, got {sample_file!r}"
    )

    assert manifest["model"] == expected.manifest_model, (
        f"{run_id}: manifest model must be {expected.manifest_model!r}, "
        f"got {manifest['model']!r}"
    )
    assert manifest["checkpoint"] == expected.checkpoint, (
        f"{run_id}: checkpoint must be {expected.checkpoint!r}, got {manifest['checkpoint']!r}"
    )
    assert manifest["level"] == expected.level, f"{run_id}: level must be {expected.level}"
    assert manifest["mode"] == expected.mode, (
        f"{run_id}: mode must be {expected.mode!r}, got {manifest['mode']!r}"
    )
    assert manifest["device"] == expected.device, (
        f"{run_id}: device must be {expected.device!r}, got {manifest['device']!r}"
    )

    hardware = manifest["hardware"]
    assert isinstance(hardware, dict) and hardware, f"{run_id}: hardware block is missing"
    assert hardware.get("kind") == expected.device, (
        f"{run_id}: hardware.kind must be {expected.device!r}, got {hardware.get('kind')!r}"
    )

    assert manifest["engine"] == "transformers", (
        f"{run_id}: engine must be 'transformers', got {manifest['engine']!r}"
    )

    generation = manifest["generation"]
    assert isinstance(generation, dict), f"{run_id}: generation block is missing"
    assert generation["applicable"] is expected.generation_applicable, (
        f"{run_id}: generation.applicable must be {expected.generation_applicable}"
    )
    limit_reached = generation["limit_reached"]
    if expected.generation_applicable:
        assert isinstance(limit_reached, int) and not isinstance(limit_reached, bool), (
            f"{run_id}: generation.limit_reached must be an integer, got {limit_reached!r}"
        )
    else:
        assert limit_reached is None, f"{run_id}: Paddle must not report a generation cap"
        assert generation.get("reason"), f"{run_id}: Paddle must document the long-line limitation"

    count = LEVEL_COUNTS[expected.level]
    assert manifest["samples"] == count, f"{run_id}: samples must be {count}"
    assert manifest["config"]["samples"] == count, f"{run_id}: config.samples must be {count}"
    assert manifest["counts"]["total"] == count, f"{run_id}: counts.total must be {count}"

    if expected.model == "paddleocr":
        assert manifest["input_shape"] == [3, 48, 320], (
            f"{run_id}: Paddle must keep the decided 3x48x320 input shape"
        )
        assert "320" in generation["reason"], (
            f"{run_id}: the limitation must reference the 320 px long-line decision"
        )
        assert manifest["pipeline"]["detector"] is expected.pipeline, (
            f"{run_id}: Paddle pipeline detector must be {expected.pipeline}"
        )
    elif expected.model == "trocr":
        assert manifest["pipeline"]["detector"] is expected.pipeline, (
            f"{run_id}: TrOCR pipeline detector must be {expected.pipeline}"
        )
    else:
        metrics_rule = manifest["config"]["metrics_rule"]
        wanted = "paragraph_dehyphenation" if expected.level == "paragraphs" else "plain"
        assert metrics_rule == wanted, (
            f"{run_id}: metrics_rule must be {wanted!r}, got {metrics_rule!r}"
        )


@pytest.mark.parametrize("run_id", sorted(EXPECTED))
def test_predictions_cover_exactly_the_level_sample(run_id: str) -> None:
    expected = EXPECTED[run_id]
    table = pq.read_table(RESULTS / run_id / "predictions.parquet", columns=["sample_id"])
    ids = table.column("sample_id").to_pylist()

    assert len(ids) == len(set(ids)), f"{run_id}: duplicate sample_id in the parquet"
    wanted = _sample_ids_by_level()[expected.level]
    actual = set(ids)
    missing = sorted(wanted - actual)
    extra = sorted(actual - wanted)
    assert not missing, (
        f"{run_id}: {len(missing)} {expected.level} sample(s) missing "
        f"(first: {missing[0]})"
    )
    assert not extra, (
        f"{run_id}: {len(extra)} sample(s) outside the main sample set "
        f"(first: {extra[0]})"
    )


def test_aggregate_v2_covers_every_model_level_and_device() -> None:
    manifest_path = AGGREGATE / "manifest.json"
    assert manifest_path.is_file(), f"missing v2 aggregate manifest: {manifest_path}"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert manifest["samples"]["count"] == 2400, "aggregate must cover the 2,400 main samples"
    assert manifest["samples"]["levels"] == LEVEL_COUNTS, (
        f"aggregate level split must be {LEVEL_COUNTS}, got {manifest['samples']['levels']}"
    )

    rows = _summary_rows()
    expected_cells: list[tuple[str, str, str]] = []
    for level in LEVELS:
        for device in ("cpu", "gpu"):
            expected_cells.append(("paddleocr", level, device))
    for model in ("trocr", "qwen-4b", "qwen-8b"):
        for level in LEVELS:
            expected_cells.append((model, level, "gpu"))

    for model, level, device in expected_cells:
        mode = (
            "pipeline"
            if model in ("paddleocr", "trocr") and level == "paragraphs"
            else "isolated"
        )
        assert model in manifest["models"], f"aggregate is missing model {model}"
        device_block = manifest["models"][model]["levels"][level]["devices"].get(device)
        assert device_block is not None, (
            f"aggregate is missing {model}/{level}/device={device}"
        )
        assert device_block["mode"] == mode, (
            f"aggregate {model}/{level}/{device} mode must be {mode!r}"
        )
        for stratum in STRATA:
            row = _summary_row(rows, model, level, device, stratum)
            assert row["mode"] == mode, (
                f"summary {model}/{level}/{device}/{stratum} mode must be {mode!r}"
            )
            assert row["samples"].isdigit(), (
                f"summary {model}/{level}/{device}/{stratum} has no sample count"
            )
        all_row = _summary_row(rows, model, level, device, "all")
        assert int(all_row["samples"]) > 0, (
            f"summary {model}/{level}/{device}/all has no evaluable sample"
        )


def test_qwen_paragraph_rows_reproduce_the_aggregate_em() -> None:
    rows = _summary_rows()
    for model in ("qwen-4b", "qwen-8b"):
        run_id = f"zs-v2-{model}-paragraphs-gpu"
        table = pq.read_table(
            RESULTS / run_id / "predictions.parquet",
            columns=["reference", "prediction"],
        )
        predictions = table.to_pylist()
        evaluable = [
            row for row in predictions if normalize_paragraph_text(row["reference"] or "")
        ]
        assert evaluable, f"{run_id}: no evaluable paragraph rows"
        em = sum(
            score(row["reference"], row["prediction"], paragraph=True).em for row in evaluable
        ) / len(evaluable)

        published = float(_summary_row(rows, model, "paragraphs", "gpu", "all")["em"])
        assert published == pytest.approx(em, abs=1e-12), (
            f"{model}/paragraphs: summary EM {published} does not match the parquet "
            f"(paragraph_dehyphenation) recomputation {em}"
        )


def test_v1_results_stay_published_and_separate() -> None:
    assert (RESULTS / "zero-shot" / "manifest.json").is_file()
    assert (RESULTS / "zero-shot" / "samples.jsonl").is_file()
    for run_id in V1_RUN_IDS:
        assert (RESULTS / run_id / "manifest.json").is_file(), f"v1 run {run_id} disappeared"
    assert not (RESULTS / "zero-shot" / "zero-shot-v2").exists(), (
        "the v2 aggregate must not be nested inside the v1 zero-shot directory"
    )
