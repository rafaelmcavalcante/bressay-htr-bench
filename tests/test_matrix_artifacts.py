"""Audit the committed ablation-matrix artifacts (issue #18).

These tests read the files committed under ``results/ablation-runs/`` and
``results/ablation-matrix/`` after the molab runs are collected. They are the
executable form of the #18 acceptance criteria: the 24 preprocessing runs
(3 variants × 3 adapted checkpoints), the 15 resolution runs (3 levels × 2
adapted Qwen checkpoints), the 800-sample ablation subsample, and the
aggregate produced by ``htrbench matrix aggregate``. Until those artifacts
are generated and committed, they fail — that is the expected red phase.

Results are not hand-filled: the metric estimates in the aggregate are
recomputed here from the committed parquet files against the ablation
references via :func:`htrbench.metrics.score`.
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

from htrbench.metrics import (
    cluster_bootstrap_ci,
    normalize_paragraph_text,
    normalize_text,
    score,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS = REPO_ROOT / "results"
RUNS = RESULTS / "ablation-runs"
PREPROCESSING_RUNS = RUNS / "preprocessing"
RESOLUTION_RUNS = RUNS / "resolution"
MATRIX = RESULTS / "ablation-matrix"
ABLATION_SAMPLES = RESULTS / "zero-shot" / "ablation.jsonl"
TRAIN_MANIFEST = RESULTS / "ft-paddle-rec" / "manifest.json"

PADDLE_CHECKPOINT = "PP-OCRv6_medium_rec"
QWEN_4B_CHECKPOINT = "ramorca/qwen3-vl-4b-bressay-freeze_vit"
QWEN_8B_CHECKPOINT = "ramorca/qwen3-vl-8b-bressay-melhor-esforco-freeze_vit"
CHECKPOINTS = {
    "paddleocr": PADDLE_CHECKPOINT,
    "qwen-4b": QWEN_4B_CHECKPOINT,
    "qwen-8b": QWEN_8B_CHECKPOINT,
}

LEVELS = ("words", "lines", "paragraphs")
VARIANTS = ("none", "basic", "complete")
RESOLUTION_LEVELS = ("low", "default", "high")
RESOLUTION_MODELS = ("qwen-4b", "qwen-8b")
APPLICABLE = {
    "paddleocr": ("words", "lines", "paragraphs"),
    "qwen-4b": ("words", "lines"),
    "qwen-8b": ("words", "lines", "paragraphs"),
}
COUNTS = {"words": 333, "lines": 333, "paragraphs": 134}
TOTAL = 800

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

PREPROCESSING_CELLS = [
    (checkpoint, variant, level)
    for checkpoint in ("paddleocr", "qwen-4b", "qwen-8b")
    for variant in VARIANTS
    for level in APPLICABLE[checkpoint]
]
RESOLUTION_CELLS = [
    (checkpoint, resolution, level)
    for checkpoint in RESOLUTION_MODELS
    for resolution in RESOLUTION_LEVELS
    for level in APPLICABLE[checkpoint]
]


# ---------------------------------------------------------------------------
# Shared readers
# ---------------------------------------------------------------------------


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


@lru_cache
def ablation_samples() -> tuple[dict, ...]:
    return tuple(read_jsonl(ABLATION_SAMPLES))


@lru_cache
def ablation_ids_by_level() -> dict[str, set[str]]:
    ids: dict[str, set[str]] = {level: set() for level in LEVELS}
    for entry in ablation_samples():
        ids[entry["level"]].add(entry["sample_id"])
    return ids


@lru_cache
def training_manifest() -> dict:
    return read_json(TRAIN_MANIFEST)


def is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def canonical_checkpoint(manifest: dict) -> str | None:
    """Map a benchmark manifest (model, checkpoint) to the matrix checkpoint id.

    Real Qwen manifests record ``model == "qwen"`` and distinguish the adapted
    checkpoints via the ``checkpoint`` string only.
    """
    model = manifest.get("model")
    checkpoint = manifest.get("checkpoint")
    for checkpoint_id, adapted_checkpoint in CHECKPOINTS.items():
        if checkpoint != adapted_checkpoint:
            continue
        if checkpoint_id == "paddleocr" and model == "paddleocr":
            return checkpoint_id
        if checkpoint_id != "paddleocr" and model == "qwen":
            return checkpoint_id
    return None


def run_dir_for(checkpoint: str, variant: str, level: str) -> Path:
    return PREPROCESSING_RUNS / checkpoint / variant / level


def resolution_dir_for(checkpoint: str, resolution: str, level: str) -> Path:
    return RESOLUTION_RUNS / checkpoint / resolution / level


def resolve_committed_path(value: object) -> Path | None:
    """Resolve an aggregate provenance value to a committed file, if possible."""
    if not isinstance(value, str) or not value.strip():
        return None
    candidate = Path(value)
    options = (
        [candidate] if candidate.is_absolute() else [REPO_ROOT / candidate, MATRIX / candidate]
    )
    for option in options:
        if option.is_file():
            return option
    matches = sorted(RUNS.rglob(candidate.name)) if RUNS.is_dir() else []
    return matches[0] if len(matches) == 1 else None


def assert_weights_and_adaptation_match_training(label: str, manifest: dict) -> None:
    """The adapted contract: run weights/adaptation agree with the training run."""
    train = training_manifest()

    assert "weights" in manifest, f"{label}: the adapted run must carry a weights block"
    assert "adaptation" in manifest, f"{label}: the adapted run must carry an adaptation block"
    weights, adaptation = manifest["weights"], manifest["adaptation"]
    assert weights.get("base_checkpoint") == PADDLE_CHECKPOINT, (
        f"{label}: weights.base_checkpoint must be the base {PADDLE_CHECKPOINT}"
    )
    assert isinstance(weights.get("sha256"), str) and weights["sha256"].strip(), (
        f"{label}: weights.sha256 must be recorded"
    )
    assert adaptation.get("run_id") == train["run_id"], (
        f"{label}: adaptation.run_id must match the training run {train['run_id']!r}"
    )
    assert adaptation.get("base_checkpoint"), f"{label}: adaptation.base_checkpoint is required"
    assert adaptation.get("method"), f"{label}: adaptation.method is required"


# ---------------------------------------------------------------------------
# 1. The 800-sample ablation subsample
# ---------------------------------------------------------------------------


def test_ablation_sample_file_covers_the_800_sample_contract() -> None:
    assert ABLATION_SAMPLES.is_file(), f"missing committed artifact: {ABLATION_SAMPLES}"
    entries = ablation_samples()

    ids = [entry["sample_id"] for entry in entries]
    assert len(ids) == TOTAL == len(set(ids)), (
        f"the ablation subsample must hold {TOTAL} unique samples, got {len(ids)}"
    )
    counts = Counter(entry["level"] for entry in entries)
    assert dict(counts) == COUNTS, f"level counts must be {COUNTS}, got {dict(counts)}"
    bad_split = [entry["sample_id"] for entry in entries if entry["split"] != "test"]
    assert not bad_split, f"{len(bad_split)} entries are not split 'test' (first: {bad_split[0]!r})"
    for field in ("sample_id", "page", "level", "split", "text"):
        empty = [entry["sample_id"] for entry in entries if not str(entry.get(field, "")).strip()]
        assert not empty, f"{len(empty)} entries have an empty {field!r} (first: {empty[0]!r})"


# ---------------------------------------------------------------------------
# 2. The 24 preprocessing runs
# ---------------------------------------------------------------------------


ARTIFACT_NAMES = ["manifest.json", "predictions.parquet", "run.log", "run.exit"]


@pytest.mark.parametrize(("checkpoint", "variant", "level"), PREPROCESSING_CELLS)
@pytest.mark.parametrize("artifact", ARTIFACT_NAMES)
def test_preprocessing_run_artifacts_exist(
    checkpoint: str, variant: str, level: str, artifact: str
) -> None:
    path = run_dir_for(checkpoint, variant, level) / artifact
    assert path.is_file(), (
        f"missing preprocessing run artifact: checkpoint '{checkpoint}' variant '{variant}' "
        f"level '{level}' -> {path}"
    )


@pytest.mark.parametrize(("checkpoint", "variant", "level"), PREPROCESSING_CELLS)
def test_preprocessing_run_exit_code_is_zero(checkpoint: str, variant: str, level: str) -> None:
    path = run_dir_for(checkpoint, variant, level) / "run.exit"
    assert path.is_file(), (
        f"missing run.exit for checkpoint '{checkpoint}' variant '{variant}' level '{level}'"
    )
    assert path.read_text(encoding="utf-8").strip() == "0", (
        f"checkpoint '{checkpoint}' variant '{variant}' level '{level}': run.exit must be 0"
    )


@pytest.mark.parametrize(("checkpoint", "variant", "level"), PREPROCESSING_CELLS)
def test_preprocessing_run_manifest_records_the_cell_contract(
    checkpoint: str, variant: str, level: str
) -> None:
    path = run_dir_for(checkpoint, variant, level) / "manifest.json"
    assert path.is_file(), (
        f"missing manifest for checkpoint '{checkpoint}' variant '{variant}' level '{level}'"
    )
    manifest = read_json(path)
    label = f"{checkpoint}/{variant}/{level}"

    assert manifest["command"] == "benchmark", f"{label}: command must be benchmark"
    expected_model = "paddleocr" if checkpoint == "paddleocr" else "qwen"
    assert manifest["model"] == expected_model, (
        f"{label}: model must be '{expected_model}' (real Qwen manifests record 'qwen', "
        "not 'qwen-4b'/'qwen-8b')"
    )
    assert manifest["checkpoint"] == CHECKPOINTS[checkpoint], (
        f"{label}: checkpoint must be '{CHECKPOINTS[checkpoint]}'"
    )
    assert manifest["level"] == level
    assert manifest["split"] == "test"
    assert re.fullmatch(r"[0-9a-f]{40}", str(manifest["commit"])), f"{label}: commit must be 40-hex"
    for field in ("seed", "config", "hardware"):
        assert manifest.get(field) not in (None, "", {}, []), f"{label}: missing {field!r}"
    assert manifest["samples"] == COUNTS[level], f"{label}: samples must be {COUNTS[level]}"

    preprocess = manifest.get("preprocess")
    assert isinstance(preprocess, dict) and preprocess.get("variant") == variant, (
        f"{label}: manifest must record preprocess.variant '{variant}', got {preprocess!r}"
    )

    if checkpoint == "paddleocr":
        if level == "paragraphs":
            assert manifest["mode"] == "pipeline", (
                f"{label}: the Paddle paragraph cell must come from the adapted pipeline "
                "of #40 (mode=pipeline)"
            )
            assert manifest["pipeline"]["detector"] is True, (
                f"{label}: the adapted pipeline must run the detector"
            )
        else:
            assert manifest["mode"] == "rec", f"{label}: words/lines run the isolated recognizer"
        assert_weights_and_adaptation_match_training(label, manifest)
    else:
        resolution = manifest.get("resolution")
        assert isinstance(resolution, dict) and resolution.get("level") == "default", (
            f"{label}: preprocessing runs must be at resolution 'default', got {resolution!r}"
        )


@pytest.mark.parametrize(("checkpoint", "variant", "level"), PREPROCESSING_CELLS)
def test_preprocessing_run_cost_is_numeric(checkpoint: str, variant: str, level: str) -> None:
    manifest = read_json(run_dir_for(checkpoint, variant, level) / "manifest.json")
    per_1000 = manifest.get("per_1000_pages")
    assert isinstance(per_1000, dict), (
        f"{checkpoint}/{variant}/{level}: per_1000_pages block is required"
    )
    for field in ("seconds", "usd"):
        assert is_number(per_1000.get(field)), (
            f"{checkpoint}/{variant}/{level}: per_1000_pages.{field} must be numeric, "
            f"got {per_1000.get(field)!r} — no cost may be hand-filled"
        )
    energy = per_1000.get("energy_joules")
    assert is_number(energy) or energy == "N/A", (
        f"{checkpoint}/{variant}/{level}: energy must be numeric or 'N/A', got {energy!r}"
    )


@pytest.mark.parametrize(("checkpoint", "variant", "level"), PREPROCESSING_CELLS)
def test_preprocessing_run_predictions_cover_exactly_the_ablation_level(
    checkpoint: str, variant: str, level: str
) -> None:
    rows = pq.read_table(
        run_dir_for(checkpoint, variant, level) / "predictions.parquet"
    ).to_pylist()
    ids = [row["sample_id"] for row in rows]
    wanted = ablation_ids_by_level()[level]

    missing = sorted(wanted - set(ids))
    assert not missing, (
        f"{checkpoint}/{variant}/{level}: {len(missing)} {level} sample(s) missing "
        f"(first: {missing[0]!r})"
    )
    extra = sorted(set(ids) - wanted)
    assert not extra, (
        f"{checkpoint}/{variant}/{level}: {len(extra)} sample id(s) outside the 800-sample "
        f"ablation set (first: {extra[0]!r})"
    )
    assert len(ids) == len(set(ids)), f"{checkpoint}/{variant}/{level}: duplicate sample ids"
    assert len(ids) == COUNTS[level]
    bad_status = [row["sample_id"] for row in rows if row["status"] != "ok"]
    assert not bad_status, (
        f"{checkpoint}/{variant}/{level}: {len(bad_status)} rows are not ok "
        f"(first: {bad_status[0]!r})"
    )


def test_no_duplicate_preprocessing_run_for_the_same_cell() -> None:
    assert PREPROCESSING_RUNS.is_dir(), f"missing committed directory: {PREPROCESSING_RUNS}"
    seen: dict[tuple[str, str, str], Path] = {}
    duplicates: list[str] = []
    for manifest_path in sorted(PREPROCESSING_RUNS.rglob("manifest.json")):
        run_dir = manifest_path.parent
        manifest = read_json(manifest_path)
        checkpoint = canonical_checkpoint(manifest)
        variant = (manifest.get("preprocess") or {}).get("variant")
        level = manifest.get("level")
        if checkpoint is None or variant not in VARIANTS or level not in LEVELS:
            duplicates.append(
                f"{run_dir}: unrecognized cell (model={manifest.get('model')!r}, "
                f"checkpoint={manifest.get('checkpoint')!r}, variant={variant!r}, "
                f"level={level!r})"
            )
            continue
        key = (checkpoint, variant, level)
        if key in seen:
            duplicates.append(f"duplicate run for cell {key}: {seen[key]} and {run_dir}")
        seen[key] = run_dir
    assert not duplicates, "\n".join(duplicates)
    assert len(seen) == 24, f"expected 24 preprocessing runs, found {len(seen)}"


def test_no_qwen_4b_paragraphs_run_exists() -> None:
    assert PREPROCESSING_RUNS.is_dir(), f"missing committed directory: {PREPROCESSING_RUNS}"
    assert RESOLUTION_RUNS.is_dir(), f"missing committed directory: {RESOLUTION_RUNS}"
    offenders: list[str] = []
    for axis_root in (PREPROCESSING_RUNS, RESOLUTION_RUNS):
        for manifest_path in axis_root.rglob("manifest.json"):
            manifest = read_json(manifest_path)
            if (
                canonical_checkpoint(manifest) == "qwen-4b"
                and manifest.get("level") == "paragraphs"
            ):
                offenders.append(str(manifest_path.parent))
    assert not offenders, (
        "the Qwen 4B must never receive a paragraph cell (N/A); found runs: " + ", ".join(offenders)
    )


# ---------------------------------------------------------------------------
# 3. The 15 resolution runs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("checkpoint", "resolution", "level"), RESOLUTION_CELLS)
@pytest.mark.parametrize("artifact", ARTIFACT_NAMES)
def test_resolution_run_artifacts_exist(
    checkpoint: str, resolution: str, level: str, artifact: str
) -> None:
    path = resolution_dir_for(checkpoint, resolution, level) / artifact
    assert path.is_file(), (
        f"missing resolution run artifact: checkpoint '{checkpoint}' resolution '{resolution}' "
        f"level '{level}' -> {path}"
    )


@pytest.mark.parametrize(("checkpoint", "resolution", "level"), RESOLUTION_CELLS)
def test_resolution_run_exit_code_is_zero(checkpoint: str, resolution: str, level: str) -> None:
    path = resolution_dir_for(checkpoint, resolution, level) / "run.exit"
    assert path.is_file(), (
        f"missing run.exit for checkpoint '{checkpoint}' resolution '{resolution}' level '{level}'"
    )
    assert path.read_text(encoding="utf-8").strip() == "0", (
        f"checkpoint '{checkpoint}' resolution '{resolution}' level '{level}': run.exit must be 0"
    )


@pytest.mark.parametrize(("checkpoint", "resolution", "level"), RESOLUTION_CELLS)
def test_resolution_run_manifest_records_the_cell_contract(
    checkpoint: str, resolution: str, level: str
) -> None:
    path = resolution_dir_for(checkpoint, resolution, level) / "manifest.json"
    assert path.is_file(), (
        f"missing manifest for checkpoint '{checkpoint}' resolution '{resolution}' level '{level}'"
    )
    manifest = read_json(path)
    label = f"{checkpoint}/{resolution}/{level}"

    assert manifest["command"] == "benchmark"
    assert manifest["model"] == "qwen", (
        f"{label}: resolution runs are Qwen runs, model must be 'qwen'"
    )
    assert manifest["checkpoint"] == CHECKPOINTS[checkpoint]
    assert manifest["level"] == level
    assert manifest["split"] == "test"
    assert manifest["samples"] == COUNTS[level]
    assert manifest["mode"] == "vlm", f"{label}: resolution runs are VLM runs"

    preprocess = manifest.get("preprocess")
    assert isinstance(preprocess, dict) and preprocess.get("variant") == "none", (
        f"{label}: resolution runs must hold the input fixed at variant 'none', got {preprocess!r}"
    )
    recorded = manifest.get("resolution")
    assert isinstance(recorded, dict) and recorded.get("level") == resolution, (
        f"{label}: manifest must record resolution.level '{resolution}', got {recorded!r}"
    )


@pytest.mark.parametrize(("checkpoint", "resolution", "level"), RESOLUTION_CELLS)
def test_resolution_run_predictions_cover_exactly_the_ablation_level(
    checkpoint: str, resolution: str, level: str
) -> None:
    rows = pq.read_table(
        resolution_dir_for(checkpoint, resolution, level) / "predictions.parquet"
    ).to_pylist()
    ids = [row["sample_id"] for row in rows]
    wanted = ablation_ids_by_level()[level]

    missing = sorted(wanted - set(ids))
    assert not missing, (
        f"{checkpoint}/{resolution}/{level}: {len(missing)} {level} sample(s) missing "
        f"(first: {missing[0]!r})"
    )
    extra = sorted(set(ids) - wanted)
    assert not extra, (
        f"{checkpoint}/{resolution}/{level}: {len(extra)} sample id(s) outside the 800-sample "
        f"ablation set (first: {extra[0]!r})"
    )
    assert len(ids) == len(set(ids))
    assert len(ids) == COUNTS[level]
    assert all(row["status"] == "ok" for row in rows)


def test_no_duplicate_resolution_run_for_the_same_cell() -> None:
    assert RESOLUTION_RUNS.is_dir(), f"missing committed directory: {RESOLUTION_RUNS}"
    seen: dict[tuple[str, str, str], Path] = {}
    duplicates: list[str] = []
    for manifest_path in sorted(RESOLUTION_RUNS.rglob("manifest.json")):
        run_dir = manifest_path.parent
        manifest = read_json(manifest_path)
        checkpoint = canonical_checkpoint(manifest)
        resolution = (manifest.get("resolution") or {}).get("level")
        level = manifest.get("level")
        if (
            checkpoint is None
            or checkpoint not in RESOLUTION_MODELS
            or resolution not in RESOLUTION_LEVELS
        ):
            duplicates.append(
                f"{run_dir}: unrecognized cell (model={manifest.get('model')!r}, "
                f"checkpoint={manifest.get('checkpoint')!r}, resolution={resolution!r}, "
                f"level={level!r})"
            )
            continue
        key = (checkpoint, resolution, level)
        if key in seen:
            duplicates.append(f"duplicate run for cell {key}: {seen[key]} and {run_dir}")
        seen[key] = run_dir
    assert not duplicates, "\n".join(duplicates)
    assert len(seen) == 15, f"expected 15 resolution runs, found {len(seen)}"


# ---------------------------------------------------------------------------
# 4. The aggregate
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def aggregate() -> dict:
    manifest_path = MATRIX / "manifest.json"
    assert manifest_path.is_file(), f"missing committed artifact: {manifest_path}"
    manifest = read_json(manifest_path)

    for name in ("tradeoff.csv", "same_input.csv", "best_preprocessing.csv"):
        assert (MATRIX / name).is_file(), f"missing committed artifact: {MATRIX / name}"

    return {"manifest": manifest}


def test_aggregate_manifest_records_provenance_and_samples(aggregate) -> None:
    manifest = aggregate["manifest"]

    assert manifest["command"] == "matrix"
    assert re.fullmatch(r"[0-9a-f]{40}", str(manifest["commit"]))
    assert is_number(manifest.get("seed")) and is_number(manifest.get("resamples"))
    assert manifest["bootstrap"] == "cluster_page"
    assert manifest["confidence"] == 0.95
    assert manifest["samples"]["count"] == TOTAL
    assert manifest["samples"]["counts"] == COUNTS
    assert str(manifest["samples"]["path"]).endswith("results/zero-shot/ablation.jsonl")
    assert manifest["expected"]["counts"] == COUNTS
    assert manifest["expected"]["total"] == TOTAL


def test_aggregate_has_all_nine_preprocessing_cells(aggregate) -> None:
    manifest = aggregate["manifest"]

    cells = manifest["preprocessing"]["cells"]
    missing = [
        (checkpoint, variant)
        for checkpoint in ("paddleocr", "qwen-4b", "qwen-8b")
        for variant in VARIANTS
        if checkpoint not in cells or variant not in cells[checkpoint]
    ]
    assert not missing, "missing preprocessing cell(s): " + ", ".join(
        f"checkpoint '{c}' variant '{v}'" for c, v in missing
    )
    for checkpoint, variant, level in PREPROCESSING_CELLS:
        levels = cells[checkpoint][variant]["levels"]
        assert level in levels, (
            f"missing preprocessing cell for checkpoint '{checkpoint}' and variant '{variant}' "
            f"at level '{level}'"
        )


def test_aggregate_has_all_six_resolution_cells(aggregate) -> None:
    manifest = aggregate["manifest"]

    cells = manifest["resolution"]["cells"]
    missing = [
        (checkpoint, resolution)
        for checkpoint in RESOLUTION_MODELS
        for resolution in RESOLUTION_LEVELS
        if checkpoint not in cells or resolution not in cells[checkpoint]
    ]
    assert not missing, "missing resolution cell(s): " + ", ".join(
        f"checkpoint '{c}' level '{r}'" for c, r in missing
    )
    for checkpoint, resolution, level in RESOLUTION_CELLS:
        levels = cells[checkpoint][resolution]["levels"]
        assert level in levels, (
            f"missing resolution cell for checkpoint '{checkpoint}' and level '{resolution}' "
            f"at dataset level '{level}'"
        )


def test_aggregate_qwen_4b_paragraphs_is_na_in_both_axes(aggregate) -> None:
    manifest = aggregate["manifest"]

    for axis in ("preprocessing", "resolution"):
        cells = manifest[axis]["cells"]["qwen-4b"]
        factors = VARIANTS if axis == "preprocessing" else RESOLUTION_LEVELS
        for factor in factors:
            assert cells[factor]["levels"]["paragraphs"] == "N/A", (
                f"{axis}: the Qwen 4B paragraph cell must be 'N/A', got "
                f"{cells[factor]['levels']['paragraphs']!r}"
            )


def test_aggregate_level_blocks_carry_metrics_cost_and_provenance(aggregate) -> None:
    manifest = aggregate["manifest"]

    for axis, factors in (
        ("preprocessing", VARIANTS),
        ("resolution", RESOLUTION_LEVELS),
    ):
        for checkpoint in ("paddleocr", "qwen-4b", "qwen-8b"):
            if axis == "resolution" and checkpoint == "paddleocr":
                continue
            for factor in factors:
                levels = manifest[axis]["cells"][checkpoint][factor]["levels"]
                for level, block in levels.items():
                    if not isinstance(block, dict):
                        assert block == "N/A" and (checkpoint, level) == ("qwen-4b", "paragraphs")
                        continue
                    label = f"{axis}/{checkpoint}/{factor}/{level}"
                    assert set(block["metrics"]) == set(METRIC_KEYS), (
                        f"{label}: all six metrics with CIs are required"
                    )
                    for metric, values in block["metrics"].items():
                        assert is_number(values["estimate"]), f"{label}/{metric}: estimate"
                        assert all(is_number(v) for v in values["ci95"]), f"{label}/{metric}: ci95"
                    cost = block["cost_per_1000_pages"]
                    assert is_number(cost["seconds"]) and is_number(cost["usd"]), (
                        f"{label}: cost per 1,000 pages must be numeric"
                    )
                    for field in ("run", "manifest", "commit", "seed", "config", "hardware"):
                        assert field in block, f"{label}: provenance field {field!r} is required"


def test_aggregate_source_paths_point_to_committed_run_manifests(aggregate) -> None:
    manifest = aggregate["manifest"]

    unresolved: list[str] = []
    for axis, factors in (
        ("preprocessing", VARIANTS),
        ("resolution", RESOLUTION_LEVELS),
    ):
        for checkpoint in ("paddleocr", "qwen-4b", "qwen-8b"):
            if axis == "resolution" and checkpoint == "paddleocr":
                continue
            for factor in factors:
                levels = manifest[axis]["cells"][checkpoint][factor]["levels"]
                for level, block in levels.items():
                    if not isinstance(block, dict):
                        continue
                    label = f"{axis}/{checkpoint}/{factor}/{level}"
                    resolved = resolve_committed_path(block.get("manifest"))
                    if resolved is None or resolved.name != "manifest.json":
                        unresolved.append(f"{label}: manifest provenance {block.get('manifest')!r}")
                        continue
                    assert (
                        resolved.parent.is_dir()
                        and (resolved.parent / "predictions.parquet").is_file()
                    ), f"{label}: {resolved} is not a committed run directory"
    assert not unresolved, (
        "every aggregate source path must point to a committed run manifest:\n"
        + "\n".join(unresolved)
    )


def test_aggregate_results_match_recomputed_metrics_from_the_parquets(aggregate) -> None:
    """No hand-filled numbers: EM and CER are recomputed from the committed parquets."""
    manifest = aggregate["manifest"]
    references = {entry["sample_id"]: entry["text"] for entry in ablation_samples()}

    for axis, factors in (
        ("preprocessing", VARIANTS),
        ("resolution", RESOLUTION_LEVELS),
    ):
        for checkpoint in ("paddleocr", "qwen-4b", "qwen-8b"):
            if axis == "resolution" and checkpoint == "paddleocr":
                continue
            for factor in factors:
                levels = manifest[axis]["cells"][checkpoint][factor]["levels"]
                for level, block in levels.items():
                    if not isinstance(block, dict):
                        continue
                    label = f"{axis}/{checkpoint}/{factor}/{level}"
                    resolved = resolve_committed_path(block.get("manifest"))
                    assert resolved is not None, f"{label}: cannot resolve the source run"
                    rows = pq.read_table(resolved.parent / "predictions.parquet").to_pylist()
                    paragraph = level == "paragraphs"
                    normalizer = normalize_paragraph_text if paragraph else normalize_text
                    scored = [
                        score(references[row["sample_id"]], row["prediction"], paragraph=paragraph)
                        for row in rows
                        if normalizer(references.get(row["sample_id"], ""))
                    ]
                    em = sum(item.em for item in scored) / len(scored)
                    cer = sum(item.cer for item in scored) / len(scored)
                    assert block["metrics"]["em"]["estimate"] == pytest.approx(em, abs=1e-9), (
                        f"{label}: aggregate EM does not match the recomputation from "
                        f"{resolved.parent.name}/predictions.parquet"
                    )
                    assert block["metrics"]["cer"]["estimate"] == pytest.approx(cer, abs=1e-9), (
                        f"{label}: aggregate CER does not match the recomputation from "
                        f"{resolved.parent.name}/predictions.parquet"
                    )


def test_aggregate_ci_bounds_match_cluster_bootstrap_recomputation(aggregate) -> None:
    """CI bounds come from the cluster-page bootstrap, not from a hand-filled interval."""
    manifest = aggregate["manifest"]
    block = manifest["preprocessing"]["cells"]["paddleocr"]["none"]["levels"]["words"]
    resolved = resolve_committed_path(block["manifest"])
    assert resolved is not None, (
        f"cannot resolve the source run manifest for paddleocr/none/words: "
        f"{block.get('manifest')!r}"
    )

    rows = pq.read_table(resolved.parent / "predictions.parquet").to_pylist()
    evaluable = [row for row in rows if normalize_text(row["reference"] or "")]
    assert evaluable, "paddleocr/none/words must have evaluable rows to bootstrap"
    pages = [row["page"] for row in evaluable]
    seed = block.get("seed", manifest["seed"])

    for metric in METRIC_KEYS:
        values = [
            float(getattr(score(row["reference"], row["prediction"]), metric)) for row in evaluable
        ]
        estimate = sum(values) / len(values)
        low, high = cluster_bootstrap_ci(
            values,
            pages,
            seed=seed,
            resamples=manifest["resamples"],
            confidence=manifest["confidence"],
        )
        recorded = block["metrics"][metric]
        assert recorded["estimate"] == pytest.approx(estimate, abs=1e-9), (
            f"paddleocr/none/words {metric}: estimate must match the recomputation"
        )
        assert recorded["ci95"][0] == pytest.approx(low, abs=1e-9), (
            f"paddleocr/none/words {metric}: ci95 low must match the cluster-page "
            f"bootstrap (seed={seed}, resamples={manifest['resamples']}, "
            f"confidence={manifest['confidence']})"
        )
        assert recorded["ci95"][1] == pytest.approx(high, abs=1e-9), (
            f"paddleocr/none/words {metric}: ci95 high must match the cluster-page "
            f"bootstrap (seed={seed}, resamples={manifest['resamples']}, "
            f"confidence={manifest['confidence']})"
        )


def test_aggregate_tradeoff_curve_has_39_points(aggregate) -> None:
    manifest = aggregate["manifest"]

    points = manifest["tradeoff"]["points"]
    assert len(points) == 39, (
        f"the trade-off curve must hold 24 preprocessing + 15 resolution points, got {len(points)}"
    )
    axes = Counter(point["axis"] for point in points)
    assert axes == {"preprocessing": 24, "resolution": 15}
    for point in points:
        assert set(point) >= {
            "axis",
            "checkpoint",
            "variant",
            "resolution",
            "level",
            "metrics",
            "cost_per_1000_pages",
        }
        for values in point["metrics"].values():
            assert is_number(values["estimate"]) and all(is_number(v) for v in values["ci95"])
        assert is_number(point["cost_per_1000_pages"]["seconds"])
        assert is_number(point["cost_per_1000_pages"]["usd"])


def test_aggregate_same_input_and_best_preprocessing_are_reported_separately(aggregate) -> None:
    manifest = aggregate["manifest"]

    same_input = manifest["same_input"]
    assert isinstance(same_input["description"], str) and same_input["description"].strip()
    assert set(same_input["variants"]) == set(VARIANTS)
    for variant in VARIANTS:
        for level in LEVELS:
            entries = same_input["variants"][variant]["levels"][level]
            assert set(entries) == {"paddleocr", "qwen-4b", "qwen-8b"}
            if level == "paragraphs":
                assert entries["qwen-4b"] == "N/A", (
                    "same_input must keep the Qwen 4B paragraph as 'N/A'"
                )
            else:
                assert isinstance(entries["qwen-4b"], dict)

    best = manifest["best_preprocessing"]
    assert best["selection_metric"] == "cer_macro"
    assert best["tie_break"] == "em80_macro"
    assert set(best["families"]) == {"paddleocr", "qwen"}
    assert best["families"]["paddleocr"]["checkpoints"] == ["paddleocr"]
    assert best["families"]["qwen"]["checkpoints"] == ["qwen-4b", "qwen-8b"]
    for family in best["families"].values():
        assert set(family["by_variant"]) == set(VARIANTS)
        assert family["best_variant"] in VARIANTS


def test_best_preprocessing_selection_matches_the_recomputed_macro_cer(aggregate) -> None:
    """The best variant per family follows from the cell metrics, not from a hand-pick."""
    manifest = aggregate["manifest"]
    best = manifest["best_preprocessing"]

    family_entries = {
        "paddleocr": [("paddleocr", variant, level) for variant in VARIANTS for level in LEVELS],
        "qwen": [
            (checkpoint, variant, level)
            for checkpoint in RESOLUTION_MODELS
            for variant in VARIANTS
            for level in APPLICABLE[checkpoint]
        ],
    }
    for family, entries in family_entries.items():
        macro_cer: dict[str, float] = {}
        macro_em80: dict[str, float] = {}
        for variant in VARIANTS:
            values_cer = []
            values_em80 = []
            for checkpoint, _variant, level in entries:
                if _variant != variant:
                    continue
                block = manifest["preprocessing"]["cells"][checkpoint][variant]["levels"][level]
                values_cer.append(block["metrics"]["cer"]["estimate"])
                values_em80.append(block["metrics"]["em80"]["estimate"])
            macro_cer[variant] = sum(values_cer) / len(values_cer)
            macro_em80[variant] = sum(values_em80) / len(values_em80)
        entry = best["families"][family]
        expected = min(VARIANTS, key=lambda v: (macro_cer[v], -macro_em80[v], VARIANTS.index(v)))
        assert entry["best_variant"] == expected, (
            f"family {family}: best_variant must be the lowest macro-CER "
            f"({macro_cer}), got {entry['best_variant']!r}"
        )
        assert entry["macro_cer"] == pytest.approx(macro_cer[entry["best_variant"]], abs=1e-9)
        assert entry["macro_em80"] == pytest.approx(macro_em80[entry["best_variant"]], abs=1e-9)


# ---------------------------------------------------------------------------
# 5. CSV files
# ---------------------------------------------------------------------------


def test_tradeoff_csv_has_the_exact_header_and_39_ordered_rows() -> None:
    path = MATRIX / "tradeoff.csv"
    assert path.is_file(), f"missing committed artifact: {path}"
    rows = list(csv.reader(path.read_text(encoding="utf-8").splitlines()))
    header, data = rows[0], rows[1:]

    assert ",".join(header) == TRADEOFF_HEADER
    assert len(data) == 39, f"tradeoff.csv must hold 39 rows, got {len(data)}"
    expected_keys = [("preprocessing", c, v, "", lev) for c, v, lev in PREPROCESSING_CELLS]
    expected_keys += [("resolution", c, "", r, lev) for c, r, lev in RESOLUTION_CELLS]
    assert [(row[0], row[1], row[2], row[3], row[4]) for row in data] == expected_keys


def test_tradeoff_csv_values_match_the_aggregate_manifest(aggregate) -> None:
    rows = list(csv.reader((MATRIX / "tradeoff.csv").read_text(encoding="utf-8").splitlines()))
    manifest = aggregate["manifest"]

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
    for row in rows[1:]:
        point = points[(row[0], row[1], row[2], row[3], row[4])]
        for offset, metric in enumerate(METRIC_KEYS):
            values = point["metrics"][metric]
            assert float(row[6 + offset * 3]) == pytest.approx(values["estimate"]), (
                f"tradeoff.csv row {row[:5]} {metric} must match the manifest"
            )
        cost = point["cost_per_1000_pages"]
        assert float(row[24]) == pytest.approx(cost["seconds"])
        assert float(row[25]) == pytest.approx(cost["usd"])


def test_same_input_csv_has_24_rows_and_no_qwen_4b_paragraph() -> None:
    path = MATRIX / "same_input.csv"
    assert path.is_file(), f"missing committed artifact: {path}"
    rows = list(csv.reader(path.read_text(encoding="utf-8").splitlines()))
    header, data = rows[0], rows[1:]

    assert ",".join(header) == SAME_INPUT_HEADER
    keys = [(row[0], row[1], row[2]) for row in data]
    bad = [key for key in keys if key[1] == "paragraphs" and key[2] == "qwen-4b"]
    assert not bad, (
        "same_input.csv must not contain a Qwen 4B paragraph row (N/A); got "
        + ", ".join(str(key) for key in bad)
    )
    expected = [
        (variant, level, checkpoint)
        for checkpoint in ("paddleocr", "qwen-4b", "qwen-8b")
        for variant in VARIANTS
        for level in APPLICABLE[checkpoint]
    ]
    assert len(data) == 24
    assert sorted(keys) == sorted(expected)


def test_best_preprocessing_csv_matches_the_aggregate_manifest(aggregate) -> None:
    rows = list(
        csv.reader((MATRIX / "best_preprocessing.csv").read_text(encoding="utf-8").splitlines())
    )
    manifest = aggregate["manifest"]

    assert ",".join(rows[0]) == BEST_PREPROCESSING_HEADER
    data = rows[1:]
    assert [row[0] for row in data] == ["paddleocr", "qwen"]
    for row in data:
        family = manifest["best_preprocessing"]["families"][row[0]]
        assert row[1] == "|".join(family["checkpoints"])
        assert row[2] == family["best_variant"]
        assert float(row[3]) == pytest.approx(family["macro_cer"])
        assert float(row[4]) == pytest.approx(family["macro_em80"])
