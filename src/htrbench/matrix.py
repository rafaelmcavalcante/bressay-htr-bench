"""Results matrix and ablations over the 800-sample subsample (issue #18)."""

from __future__ import annotations

import csv
import io
import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]

from htrbench.dataset import _write_text_atomic
from htrbench.metrics import (
    SampleMetrics,
    cluster_bootstrap_ci,
    normalize_paragraph_text,
    normalize_text,
    score,
)
from htrbench.provenance import current_commit

PREPROCESS_VARIANTS = ("none", "basic", "complete")
RESOLUTION_LEVELS = ("low", "default", "high")
MATRIX_LEVELS = ("words", "lines", "paragraphs")
MATRIX_MODELS = ("paddleocr", "qwen-4b", "qwen-8b")
RESOLUTION_MODELS = ("qwen-4b", "qwen-8b")
APPLICABLE_LEVELS = {
    "paddleocr": ("words", "lines", "paragraphs"),
    "qwen-4b": ("words", "lines"),
    "qwen-8b": ("words", "lines", "paragraphs"),
}
SAMPLE_COUNTS = {"words": 333, "lines": 333, "paragraphs": 134}
SAMPLE_TOTAL = 800
MATRIX_CHECKPOINTS = {
    "paddleocr": "PP-OCRv6_medium_rec",
    "qwen-4b": "ramorca/qwen3-vl-4b-bressay-freeze_vit",
    "qwen-8b": "ramorca/qwen3-vl-8b-bressay-melhor-esforco-freeze_vit",
}
TRAINING_RUN_ID = "ft-paddle-rec"

_METRIC_KEYS = ("em", "em80", "cer", "wer", "levenshtein", "similarity")
_PROVENANCE_FIELDS = ("commit", "seed", "config", "hardware")
_COMMIT = re.compile(r"[0-9a-f]{40}")
_FAMILIES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("paddleocr", ("paddleocr",)),
    ("qwen", ("qwen-4b", "qwen-8b")),
)
_TRADEOFF_COLUMNS = (
    "axis",
    "checkpoint",
    "variant",
    "resolution",
    "level",
    "samples",
    "em",
    "em_ci_low",
    "em_ci_high",
    "em80",
    "em80_ci_low",
    "em80_ci_high",
    "cer",
    "cer_ci_low",
    "cer_ci_high",
    "wer",
    "wer_ci_low",
    "wer_ci_high",
    "levenshtein",
    "levenshtein_ci_low",
    "levenshtein_ci_high",
    "similarity",
    "similarity_ci_low",
    "similarity_ci_high",
    "seconds_per_1000_pages",
    "usd_per_1000_pages",
    "energy_joules_per_1000_pages",
)
_SAME_INPUT_COLUMNS = (
    "variant",
    "level",
    "checkpoint",
    "mode",
    "samples",
    "discarded",
    "em",
    "em_ci_low",
    "em_ci_high",
    "em80",
    "em80_ci_low",
    "em80_ci_high",
    "cer",
    "cer_ci_low",
    "cer_ci_high",
    "wer",
    "wer_ci_low",
    "wer_ci_high",
    "levenshtein",
    "levenshtein_ci_low",
    "levenshtein_ci_high",
    "similarity",
    "similarity_ci_low",
    "similarity_ci_high",
    "seconds_per_1000_pages",
    "usd_per_1000_pages",
    "energy_joules_per_1000_pages",
)
_BEST_PREPROCESSING_COLUMNS = (
    "family",
    "checkpoints",
    "best_variant",
    "best_macro_cer",
    "best_macro_em80",
)


class MatrixError(Exception):
    """Raised when the matrix inputs are invalid or incomplete."""


@dataclass(frozen=True)
class MatrixResult:
    """Outcome of a successful ``matrix aggregate`` run."""

    preprocessing_cells: int
    resolution_cells: int
    samples: int
    output: Path
    manifest: Path
    tradeoff: Path
    same_input: Path
    best_preprocessing: Path


@dataclass(frozen=True)
class _Prediction:
    sample_id: str
    page: str
    reference: str
    prediction: str
    status: str


def aggregate_matrix(
    preprocessing_runs: Sequence[str | Path],
    resolution_runs: Sequence[str | Path],
    samples: str | Path,
    output_dir: str | Path,
    *,
    seed: int = 42,
    resamples: int = 2000,
) -> MatrixResult:
    """Aggregate the 9 preprocessing cells, 6 resolution cells and the trade-off curve."""
    if resamples <= 0:
        raise MatrixError("resamples must be positive")
    preprocess_paths = [Path(path) for path in preprocessing_runs]
    resolution_paths = [Path(path) for path in resolution_runs]
    if not preprocess_paths:
        raise MatrixError("at least one preprocessing run path is required")
    if not resolution_paths:
        raise MatrixError("at least one resolution run path is required")

    entries, counts, ids_by_level = _load_samples(Path(samples))
    expected_by_id = {
        cast("str", entry["sample_id"]): (cast("str", entry["page"]), cast("str", entry["text"]))
        for entry in entries
    }
    preprocessing = _aggregate_preprocessing(
        preprocess_paths, ids_by_level, expected_by_id, seed=seed, resamples=resamples
    )
    resolution = _aggregate_resolution(
        resolution_paths, ids_by_level, expected_by_id, seed=seed, resamples=resamples
    )

    points = _tradeoff_points(preprocessing, resolution)
    same_input = _same_input(preprocessing)
    best_preprocessing = _best_preprocessing(preprocessing)

    output = Path(output_dir)
    manifest_path = output / "manifest.json"
    tradeoff_path = output / "tradeoff.csv"
    same_input_path = output / "same_input.csv"
    best_path = output / "best_preprocessing.csv"

    manifest: dict[str, Any] = {
        "command": "matrix",
        "commit": current_commit(),
        "seed": seed,
        "resamples": resamples,
        "bootstrap": "cluster_page",
        "confidence": 0.95,
        "samples": {
            "path": str(Path(samples).resolve()),
            "count": len(entries),
            "counts": dict(counts),
        },
        "expected": {
            "counts": dict(SAMPLE_COUNTS),
            "total": SAMPLE_TOTAL,
        },
        "preprocessing": preprocessing,
        "resolution": resolution,
        "tradeoff": {"points": points},
        "same_input": same_input,
        "best_preprocessing": best_preprocessing,
        "artifacts": {
            "manifest": "manifest.json",
            "tradeoff": "tradeoff.csv",
            "same_input": "same_input.csv",
            "best_preprocessing": "best_preprocessing.csv",
        },
    }
    _write_text_atomic(
        manifest_path,
        json.dumps(manifest, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True) + "\n",
    )
    _write_text_atomic(tradeoff_path, _tradeoff_csv(points))
    _write_text_atomic(same_input_path, _same_input_csv(preprocessing))
    _write_text_atomic(best_path, _best_preprocessing_csv(best_preprocessing))

    preprocessing_cells = sum(len(PREPROCESS_VARIANTS) for _ in MATRIX_MODELS)
    resolution_cells = len(RESOLUTION_MODELS) * len(RESOLUTION_LEVELS)
    return MatrixResult(
        preprocessing_cells=preprocessing_cells,
        resolution_cells=resolution_cells,
        samples=len(entries),
        output=output,
        manifest=manifest_path,
        tradeoff=tradeoff_path,
        same_input=same_input_path,
        best_preprocessing=best_path,
    )


def _aggregate_preprocessing(
    paths: Sequence[Path],
    ids_by_level: Mapping[str, set[str]],
    expected_by_id: Mapping[str, tuple[str, str]],
    *,
    seed: int,
    resamples: int,
) -> dict[str, Any]:
    run_dirs = _discover_runs(paths)
    cells: dict[str, dict[str, dict[str, dict[str, Any]]]] = {
        checkpoint: {variant: {} for variant in PREPROCESS_VARIANTS} for checkpoint in MATRIX_MODELS
    }
    sources: dict[tuple[str, str, str], Path] = {}
    for run_dir in run_dirs:
        manifest = _load_manifest(run_dir)
        checkpoint, level = _validate_common(run_dir, manifest)
        variant = _validate_variant(run_dir, manifest)
        if checkpoint in RESOLUTION_MODELS:
            resolution_block = manifest.get("resolution")
            resolution_level = (
                resolution_block.get("level") if isinstance(resolution_block, Mapping) else None
            )
            if resolution_level != "default":
                raise MatrixError(
                    f"run '{run_dir}': preprocessing runs must be at resolution 'default', "
                    f"got {resolution_level!r}"
                )
        key = (checkpoint, variant, level)
        if key in sources:
            first = sources[key]
            raise MatrixError(
                f"duplicate preprocessing run for checkpoint '{checkpoint}', variant "
                f"'{variant}', level '{level}': '{first}' and '{run_dir}'"
            )
        sources[key] = run_dir
        rows = _load_predictions(run_dir)
        _validate_coverage(str(run_dir), level, rows, ids_by_level[level], expected_by_id)
        cost = _load_cost(run_dir, manifest)
        cells[checkpoint][variant][level] = _score_level(
            run_dir,
            manifest,
            level,
            rows,
            cost,
            seed=seed,
            resamples=resamples,
        )

    for checkpoint in MATRIX_MODELS:
        for variant in PREPROCESS_VARIANTS:
            for level in APPLICABLE_LEVELS[checkpoint]:
                if level not in cells[checkpoint][variant]:
                    raise MatrixError(
                        f"missing preprocessing cell for checkpoint '{checkpoint}' and variant "
                        f"'{variant}' at level '{level}'"
                    )

    cells_out: dict[str, Any] = {}
    for checkpoint in MATRIX_MODELS:
        cells_out[checkpoint] = {}
        for variant in PREPROCESS_VARIANTS:
            levels_out: dict[str, Any] = {}
            for level in MATRIX_LEVELS:
                block = cells[checkpoint][variant].get(level)
                levels_out[level] = block if block is not None else "N/A"
            cells_out[checkpoint][variant] = {
                "checkpoint": checkpoint,
                "variant": variant,
                "levels": levels_out,
            }
    return {
        "variants": list(PREPROCESS_VARIANTS),
        "checkpoints": list(MATRIX_MODELS),
        "applicable_levels": {
            checkpoint: list(APPLICABLE_LEVELS[checkpoint]) for checkpoint in MATRIX_MODELS
        },
        "cells": cells_out,
    }


def _aggregate_resolution(
    paths: Sequence[Path],
    ids_by_level: Mapping[str, set[str]],
    expected_by_id: Mapping[str, tuple[str, str]],
    *,
    seed: int,
    resamples: int,
) -> dict[str, Any]:
    run_dirs = _discover_runs(paths)
    cells: dict[str, dict[str, dict[str, dict[str, Any]]]] = {
        checkpoint: {resolution: {} for resolution in RESOLUTION_LEVELS}
        for checkpoint in RESOLUTION_MODELS
    }
    sources: dict[tuple[str, str, str], Path] = {}
    for run_dir in run_dirs:
        manifest = _load_manifest(run_dir)
        checkpoint, level = _validate_common(run_dir, manifest)
        if checkpoint not in RESOLUTION_MODELS:
            raise MatrixError(
                f"run '{run_dir}': checkpoint '{checkpoint}' is not part of the resolution axis; "
                f"expected one of: {', '.join(RESOLUTION_MODELS)}"
            )
        variant = _validate_variant(run_dir, manifest)
        if variant != "none":
            raise MatrixError(
                f"run '{run_dir}': resolution runs must keep preprocess.variant == 'none', "
                f"got {variant!r}"
            )
        resolution_block = manifest.get("resolution")
        resolution_level = (
            resolution_block.get("level") if isinstance(resolution_block, Mapping) else None
        )
        if not isinstance(resolution_level, str) or resolution_level not in RESOLUTION_LEVELS:
            raise MatrixError(
                f"run '{run_dir}': missing or invalid resolution.level {resolution_level!r}; "
                f"expected one of: {', '.join(RESOLUTION_LEVELS)}"
            )
        key = (checkpoint, resolution_level, level)
        if key in sources:
            first = sources[key]
            raise MatrixError(
                f"duplicate resolution run for checkpoint '{checkpoint}', resolution level "
                f"'{resolution_level}', dataset level '{level}': '{first}' and '{run_dir}'"
            )
        sources[key] = run_dir
        rows = _load_predictions(run_dir)
        _validate_coverage(str(run_dir), level, rows, ids_by_level[level], expected_by_id)
        cost = _load_cost(run_dir, manifest)
        cells[checkpoint][resolution_level][level] = _score_level(
            run_dir,
            manifest,
            level,
            rows,
            cost,
            seed=seed,
            resamples=resamples,
        )

    for checkpoint in RESOLUTION_MODELS:
        for resolution_level in RESOLUTION_LEVELS:
            for level in APPLICABLE_LEVELS[checkpoint]:
                if level not in cells[checkpoint][resolution_level]:
                    raise MatrixError(
                        f"missing resolution cell for checkpoint '{checkpoint}' and level "
                        f"'{resolution_level}' at dataset level '{level}'"
                    )

    cells_out: dict[str, Any] = {}
    for checkpoint in RESOLUTION_MODELS:
        cells_out[checkpoint] = {}
        for resolution_level in RESOLUTION_LEVELS:
            levels_out: dict[str, Any] = {}
            for level in MATRIX_LEVELS:
                block = cells[checkpoint][resolution_level].get(level)
                levels_out[level] = block if block is not None else "N/A"
            cells_out[checkpoint][resolution_level] = {
                "checkpoint": checkpoint,
                "resolution": resolution_level,
                "levels": levels_out,
            }
    return {
        "resolution_levels": list(RESOLUTION_LEVELS),
        "checkpoints": list(RESOLUTION_MODELS),
        "applicable_levels": {
            checkpoint: list(APPLICABLE_LEVELS[checkpoint]) for checkpoint in RESOLUTION_MODELS
        },
        "cells": cells_out,
    }


def _discover_runs(paths: Sequence[Path]) -> list[Path]:
    run_dirs: list[Path] = []
    for path in paths:
        try:
            exists = path.exists()
        except OSError as exc:
            raise MatrixError(f"cannot read run path '{path}': {exc.strerror or exc}") from exc
        if not exists:
            raise MatrixError(f"run path not found: '{path}'")
        if _is_run_dir(path):
            run_dirs.append(path)
            continue
        if not path.is_dir():
            raise MatrixError(f"run path is not a directory: '{path}'")
        found = sorted(
            {
                manifest_path.parent
                for manifest_path in path.rglob("manifest.json")
                if (manifest_path.parent / "predictions.parquet").is_file()
            }
        )
        if not found:
            raise MatrixError(
                f"no run directories under '{path}' "
                "(expected predictions.parquet and manifest.json)"
            )
        run_dirs.extend(found)
    return run_dirs


def _is_run_dir(path: Path) -> bool:
    return (path / "predictions.parquet").is_file() and (path / "manifest.json").is_file()


def _load_manifest(run_dir: Path) -> dict[str, Any]:
    path = run_dir / "manifest.json"
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise MatrixError(f"cannot read run manifest '{path}': {exc.strerror or exc}") from exc
    except json.JSONDecodeError as exc:
        raise MatrixError(f"invalid JSON in run manifest '{path}'") from exc
    if not isinstance(raw, dict):
        raise MatrixError(f"run manifest '{path}' must be an object")
    return cast("dict[str, Any]", raw)


def _validate_common(run_dir: Path, manifest: Mapping[str, Any]) -> tuple[str, str]:
    if manifest.get("command") != "benchmark":
        raise MatrixError(
            f"run '{run_dir}': manifest command is {manifest.get('command')!r}; "
            "expected 'benchmark'"
        )
    for field in _PROVENANCE_FIELDS:
        if _is_empty(manifest.get(field)):
            raise MatrixError(f"run '{run_dir}': missing provenance field '{field}'")
    commit = manifest.get("commit")
    if not isinstance(commit, str) or not _COMMIT.fullmatch(commit):
        raise MatrixError(f"run '{run_dir}': invalid commit {commit!r}; expected a 40-hex sha")

    checkpoint = _checkpoint_id(run_dir, manifest)
    level = manifest.get("level")
    if not isinstance(level, str) or level not in MATRIX_LEVELS:
        raise MatrixError(f"run '{run_dir}': unsupported level {level!r}")
    if level not in APPLICABLE_LEVELS[checkpoint]:
        if checkpoint == "qwen-4b" and level == "paragraphs":
            raise MatrixError(
                f"run '{run_dir}': checkpoint 'qwen-4b' at level 'paragraphs' is N/A "
                "(not applicable); the controlled Qwen 4B must never receive paragraph inputs"
            )
        raise MatrixError(
            f"run '{run_dir}': level '{level}' is not applicable to checkpoint '{checkpoint}'"
        )
    if checkpoint == "paddleocr":
        _validate_paddle_contract(run_dir, manifest)
        if level == "paragraphs":
            mode = manifest.get("mode")
            if mode != "pipeline":
                raise MatrixError(
                    f"run '{run_dir}' (paddleocr paragraphs): has mode {mode!r}; "
                    "paragraph runs require mode 'pipeline'"
                )
            pipeline = manifest.get("pipeline")
            if not isinstance(pipeline, Mapping) or pipeline.get("detector") is not True:
                raise MatrixError(
                    f"run '{run_dir}' (paddleocr paragraphs): pipeline run must record "
                    "pipeline.detector as true"
                )

    expected_samples = SAMPLE_COUNTS[level]
    samples = manifest.get("samples")
    if samples != expected_samples:
        raise MatrixError(
            f"run '{run_dir}': records samples {samples!r}; expected {expected_samples} "
            f"for level '{level}'"
        )
    return checkpoint, level


def _checkpoint_id(run_dir: Path, manifest: Mapping[str, Any]) -> str:
    model = manifest.get("model")
    checkpoint = manifest.get("checkpoint")
    if model == "paddleocr":
        expected = MATRIX_CHECKPOINTS["paddleocr"]
        if checkpoint != expected:
            raise MatrixError(
                f"run '{run_dir}': model 'paddleocr' declares checkpoint {checkpoint!r}; "
                f"expected '{expected}'"
            )
        return "paddleocr"
    if model == "qwen":
        for checkpoint_id in RESOLUTION_MODELS:
            if checkpoint == MATRIX_CHECKPOINTS[checkpoint_id]:
                return checkpoint_id
        expected_qwen = " or ".join(repr(MATRIX_CHECKPOINTS[cid]) for cid in RESOLUTION_MODELS)
        raise MatrixError(
            f"run '{run_dir}': unsupported adapted Qwen checkpoint {checkpoint!r}; "
            f"expected {expected_qwen}"
        )
    raise MatrixError(
        f"run '{run_dir}': unsupported model {model!r}; expected 'paddleocr' or 'qwen'"
    )


def _validate_paddle_contract(run_dir: Path, manifest: Mapping[str, Any]) -> None:
    label = f"run '{run_dir}' (paddleocr)"
    if "weights" not in manifest:
        raise MatrixError(
            f"{label}: missing 'weights' block required for the adapted PaddleOCR contract"
        )
    if "adaptation" not in manifest:
        raise MatrixError(
            f"{label}: missing 'adaptation' block required for the adapted PaddleOCR contract"
        )
    weights_raw = manifest.get("weights")
    adaptation_raw = manifest.get("adaptation")
    if not isinstance(weights_raw, Mapping):
        raise MatrixError(f"{label}: has an invalid 'weights' block")
    if not isinstance(adaptation_raw, Mapping):
        raise MatrixError(f"{label}: has an invalid 'adaptation' block")
    weights = cast("Mapping[str, Any]", weights_raw)
    adaptation = cast("Mapping[str, Any]", adaptation_raw)

    sha256 = weights.get("sha256")
    if not isinstance(sha256, str) or not sha256.strip():
        raise MatrixError(f"{label}: missing non-empty 'weights.sha256'")
    base_checkpoint = weights.get("base_checkpoint")
    expected_base = MATRIX_CHECKPOINTS["paddleocr"]
    if base_checkpoint != expected_base:
        raise MatrixError(
            f"{label}: weights.base_checkpoint is {base_checkpoint!r}; expected '{expected_base}'"
        )
    run_id = adaptation.get("run_id")
    if run_id != TRAINING_RUN_ID:
        raise MatrixError(f"{label}: adaptation.run_id is {run_id!r}; expected '{TRAINING_RUN_ID}'")
    for field in ("base_checkpoint", "method"):
        value = adaptation.get(field)
        if not isinstance(value, str) or not value.strip():
            raise MatrixError(f"{label}: missing non-empty 'adaptation.{field}'")


def _validate_variant(run_dir: Path, manifest: Mapping[str, Any]) -> str:
    preprocess = manifest.get("preprocess")
    if not isinstance(preprocess, Mapping):
        raise MatrixError(
            f"run '{run_dir}': missing preprocess.variant in the run manifest; "
            f"expected one of: {', '.join(PREPROCESS_VARIANTS)}"
        )
    variant = preprocess.get("variant")
    if not isinstance(variant, str) or variant not in PREPROCESS_VARIANTS:
        raise MatrixError(
            f"run '{run_dir}': invalid preprocess.variant {variant!r}; "
            f"expected one of: {', '.join(PREPROCESS_VARIANTS)}"
        )
    return variant


def _load_predictions(run_dir: Path) -> list[_Prediction]:
    path = run_dir / "predictions.parquet"
    try:
        table = pq.read_table(path)
    except (OSError, pa.ArrowException) as exc:
        raise MatrixError(f"cannot read predictions '{path}': {exc}") from exc
    required = ("sample_id", "page", "reference", "prediction", "status")
    missing_columns = [name for name in required if name not in table.column_names]
    if missing_columns:
        raise MatrixError(
            f"predictions '{path}' is missing required column(s): {', '.join(missing_columns)}"
        )
    return [
        _Prediction(
            sample_id=_as_text(row.get("sample_id")),
            page=_as_text(row.get("page")),
            reference=_as_text(row.get("reference")),
            prediction=_as_text(row.get("prediction")),
            status=_as_text(row.get("status")),
        )
        for row in table.to_pylist()
    ]


def _validate_coverage(
    label: str,
    level: str,
    rows: Sequence[_Prediction],
    expected_ids: set[str],
    expected_by_id: Mapping[str, tuple[str, str]],
) -> None:
    counts: dict[str, int] = {}
    for row in rows:
        counts[row.sample_id] = counts.get(row.sample_id, 0) + 1
    duplicates = [sample_id for sample_id, count in counts.items() if count > 1]
    if duplicates:
        sample_id = duplicates[0]
        raise MatrixError(
            f"run '{label}': duplicate sample id '{sample_id}' ({counts[sample_id]} occurrences)"
        )
    actual = set(counts)
    missing = sorted(expected_ids - actual)
    if missing:
        raise MatrixError(
            f"run '{label}': {len(missing)} sample id(s) missing from the ablation set for "
            f"level '{level}' (first: {missing[0]!r})"
        )
    extra = sorted(actual - expected_ids)
    if extra:
        raise MatrixError(
            f"run '{label}': {len(extra)} sample id(s) outside the 800-sample ablation set "
            f"for level '{level}' (first: {extra[0]!r})"
        )
    bad = [row for row in rows if row.status != "ok"]
    if bad:
        raise MatrixError(
            f"run '{label}': row for sample id {bad[0].sample_id!r} has status "
            f"{bad[0].status!r}; every row must be 'ok'"
        )
    for row in rows:
        expected_page, expected_text = expected_by_id[row.sample_id]
        if row.page != expected_page:
            raise MatrixError(
                f"run '{label}': row for sample id {row.sample_id!r} has page "
                f"{row.page!r}; sample file records {expected_page!r}"
            )
        if row.reference != expected_text:
            raise MatrixError(
                f"run '{label}': row for sample id {row.sample_id!r} has reference "
                f"{row.reference!r}; sample file records {expected_text!r}"
            )


def _load_cost(run_dir: Path, manifest: Mapping[str, Any]) -> dict[str, Any]:
    per_1000 = manifest.get("per_1000_pages")
    if not isinstance(per_1000, Mapping):
        raise MatrixError(f"run '{run_dir}': missing 'per_1000_pages' block")
    per_1000_map = cast("Mapping[str, Any]", per_1000)
    seconds = per_1000_map.get("seconds")
    if not _is_number(seconds):
        raise MatrixError(
            f"run '{run_dir}': per_1000_pages.seconds must be numeric, got {seconds!r}"
        )
    usd = per_1000_map.get("usd")
    if not _is_number(usd):
        raise MatrixError(f"run '{run_dir}': per_1000_pages.usd must be numeric, got {usd!r}")
    energy = per_1000_map.get("energy_joules")
    energy_out: float | str
    if energy == "N/A":
        energy_out = "N/A"
    elif _is_number(energy):
        energy_out = float(cast("float", energy))
    else:
        raise MatrixError(
            f"run '{run_dir}': per_1000_pages.energy_joules must be numeric or 'N/A', "
            f"got {energy!r}"
        )
    return {
        "seconds": float(cast("float", seconds)),
        "usd": float(cast("float", usd)),
        "energy_joules": energy_out,
    }


def _score_level(
    run_dir: Path,
    manifest: Mapping[str, Any],
    level: str,
    rows: Sequence[_Prediction],
    cost: Mapping[str, Any],
    *,
    seed: int,
    resamples: int,
) -> dict[str, Any]:
    paragraph = level == "paragraphs"
    normalizer = _normalizer(level)
    selected = [row for row in rows if normalizer(row.reference)]
    if not selected:
        raise MatrixError(
            f"run '{run_dir}': no evaluable samples for level '{level}' after discarding "
            "empty references"
        )
    scored = [score(row.reference, row.prediction, paragraph=paragraph) for row in selected]
    metrics = _metric_blocks(
        scored,
        [row.page for row in selected],
        seed=seed,
        resamples=resamples,
    )
    return {
        "mode": manifest.get("mode"),
        "samples": len(rows),
        "discarded": len(rows) - len(selected),
        "metrics": metrics,
        "cost_per_1000_pages": dict(cost),
        "run": str(run_dir),
        "manifest": str(run_dir / "manifest.json"),
        "commit": manifest.get("commit"),
        "seed": manifest.get("seed"),
        "config": manifest.get("config"),
        "hardware": manifest.get("hardware"),
    }


def _metric_blocks(
    scored: Sequence[SampleMetrics],
    pages: Sequence[str],
    *,
    seed: int,
    resamples: int,
) -> dict[str, Any]:
    blocks: dict[str, Any] = {}
    for key in _METRIC_KEYS:
        values = [float(getattr(metrics, key)) for metrics in scored]
        low, high = cluster_bootstrap_ci(
            values, pages, seed=seed, resamples=resamples, confidence=0.95
        )
        blocks[key] = {
            "estimate": sum(values) / len(values),
            "ci95": [low, high],
        }
    return blocks


def _load_samples(
    path: Path,
) -> tuple[list[dict[str, Any]], dict[str, int], dict[str, set[str]]]:
    entries = _read_jsonl(path, label="sample file")
    if not entries:
        raise MatrixError(f"sample file '{path}' is empty")
    counts = {level: 0 for level in MATRIX_LEVELS}
    ids_by_level: dict[str, set[str]] = {level: set() for level in MATRIX_LEVELS}
    seen: set[str] = set()
    for entry in entries:
        sample_id = entry.get("sample_id")
        if not isinstance(sample_id, str) or not sample_id.strip():
            raise MatrixError(f"sample file '{path}' has an entry without a sample_id")
        for field in ("page", "level", "split"):
            value = entry.get(field)
            if not isinstance(value, str) or not value.strip():
                raise MatrixError(
                    f"sample '{sample_id}' in '{path}' is missing non-empty '{field}'"
                )
        if not isinstance(entry.get("text"), str):
            raise MatrixError(f"sample '{sample_id}' in '{path}' is missing 'text'")
        level = cast("str", entry["level"])
        if level not in MATRIX_LEVELS:
            raise MatrixError(f"sample '{sample_id}' has unsupported level {level!r}")
        if entry.get("split") != "test":
            raise MatrixError(
                f"sample '{sample_id}' has split {entry.get('split')!r}; expected 'test'"
            )
        if sample_id in seen:
            raise MatrixError(f"duplicate sample_id '{sample_id}' in sample file '{path}'")
        seen.add(sample_id)
        counts[level] += 1
        ids_by_level[level].add(sample_id)
    if len(entries) != SAMPLE_TOTAL:
        raise MatrixError(
            f"sample file '{path}' has {len(entries)} samples; expected {SAMPLE_TOTAL}"
        )
    if counts != SAMPLE_COUNTS:
        raise MatrixError(
            f"sample file '{path}' has level counts {counts}; expected {SAMPLE_COUNTS}"
        )
    return entries, counts, ids_by_level


def _read_jsonl(path: Path, *, label: str) -> list[dict[str, Any]]:
    try:
        is_file = path.is_file()
    except OSError as exc:
        raise MatrixError(f"cannot read {label} '{path}': {exc.strerror or exc}") from exc
    if not is_file:
        raise MatrixError(f"{label} not found: '{path}'")
    entries: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line_number, raw in enumerate(handle, start=1):
                line = raw.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise MatrixError(
                        f"invalid JSON on line {line_number} of {label} '{path}'"
                    ) from exc
                if not isinstance(entry, dict):
                    raise MatrixError(f"line {line_number} of {label} '{path}' is not an object")
                entries.append(cast("dict[str, Any]", entry))
    except OSError as exc:
        raise MatrixError(f"cannot read {label} '{path}': {exc.strerror or exc}") from exc
    return entries


def _tradeoff_points(
    preprocessing: Mapping[str, Any], resolution: Mapping[str, Any]
) -> list[dict[str, Any]]:
    points: list[dict[str, Any]] = []
    preprocessing_cells = preprocessing["cells"]
    for checkpoint in MATRIX_MODELS:
        for variant in PREPROCESS_VARIANTS:
            levels = preprocessing_cells[checkpoint][variant]["levels"]
            for level in MATRIX_LEVELS:
                block = levels[level]
                if not isinstance(block, dict):
                    continue
                points.append(
                    {
                        "axis": "preprocessing",
                        "checkpoint": checkpoint,
                        "variant": variant,
                        "resolution": None,
                        "level": level,
                        "mode": block["mode"],
                        "samples": block["samples"],
                        "metrics": block["metrics"],
                        "cost_per_1000_pages": block["cost_per_1000_pages"],
                    }
                )
    resolution_cells = resolution["cells"]
    for checkpoint in RESOLUTION_MODELS:
        for resolution_level in RESOLUTION_LEVELS:
            levels = resolution_cells[checkpoint][resolution_level]["levels"]
            for level in MATRIX_LEVELS:
                block = levels[level]
                if not isinstance(block, dict):
                    continue
                points.append(
                    {
                        "axis": "resolution",
                        "checkpoint": checkpoint,
                        "variant": None,
                        "resolution": resolution_level,
                        "level": level,
                        "mode": block["mode"],
                        "samples": block["samples"],
                        "metrics": block["metrics"],
                        "cost_per_1000_pages": block["cost_per_1000_pages"],
                    }
                )
    return points


def _same_input(preprocessing: Mapping[str, Any]) -> dict[str, Any]:
    cells = preprocessing["cells"]
    variants: dict[str, Any] = {}
    for variant in PREPROCESS_VARIANTS:
        levels_out: dict[str, Any] = {}
        for level in MATRIX_LEVELS:
            entries: dict[str, Any] = {}
            for checkpoint in MATRIX_MODELS:
                entries[checkpoint] = cells[checkpoint][variant]["levels"][level]
            levels_out[level] = entries
        variants[variant] = {"levels": levels_out}
    return {
        "description": (
            "Same preprocessing variant input applied to every adapted checkpoint, reported "
            "per level and checkpoint separately from the best-per-family selection."
        ),
        "variants": variants,
    }


def _best_preprocessing(preprocessing: Mapping[str, Any]) -> dict[str, Any]:
    cells = preprocessing["cells"]
    families: dict[str, Any] = {}
    for family, checkpoints in _FAMILIES:
        by_variant: dict[str, Any] = {}
        for variant in PREPROCESS_VARIANTS:
            cer_values: list[float] = []
            em80_values: list[float] = []
            entries: list[dict[str, Any]] = []
            for checkpoint in checkpoints:
                for level in APPLICABLE_LEVELS[checkpoint]:
                    block = cells[checkpoint][variant]["levels"][level]
                    cer = float(block["metrics"]["cer"]["estimate"])
                    em80 = float(block["metrics"]["em80"]["estimate"])
                    cer_values.append(cer)
                    em80_values.append(em80)
                    entries.append(
                        {
                            "checkpoint": checkpoint,
                            "level": level,
                            "cer": cer,
                            "em80": em80,
                        }
                    )
            by_variant[variant] = {
                "macro_cer": sum(cer_values) / len(cer_values),
                "macro_em80": sum(em80_values) / len(em80_values),
                "entries": entries,
            }
        best_variant = min(
            PREPROCESS_VARIANTS,
            key=lambda variant: (
                by_variant[variant]["macro_cer"],
                -by_variant[variant]["macro_em80"],
                PREPROCESS_VARIANTS.index(variant),
            ),
        )
        families[family] = {
            "family": family,
            "checkpoints": list(checkpoints),
            "best_variant": best_variant,
            "macro_cer": by_variant[best_variant]["macro_cer"],
            "macro_em80": by_variant[best_variant]["macro_em80"],
            "by_variant": by_variant,
        }
    return {
        "selection_metric": "cer_macro",
        "tie_break": "em80_macro",
        "families": families,
    }


def _tradeoff_csv(points: Sequence[Mapping[str, Any]]) -> str:
    rows: list[list[str]] = [list(_TRADEOFF_COLUMNS)]
    for point in points:
        cost = point["cost_per_1000_pages"]
        cells = [
            str(point["axis"]),
            str(point["checkpoint"]),
            "" if point["variant"] is None else str(point["variant"]),
            "" if point["resolution"] is None else str(point["resolution"]),
            str(point["level"]),
            str(point["samples"]),
        ]
        cells.extend(_metric_cells(point["metrics"]))
        cells.extend(_cost_cells(cost))
        rows.append(cells)
    return _csv_text(rows)


def _same_input_csv(preprocessing: Mapping[str, Any]) -> str:
    cells = preprocessing["cells"]
    rows: list[list[str]] = [list(_SAME_INPUT_COLUMNS)]
    for variant in PREPROCESS_VARIANTS:
        for level in MATRIX_LEVELS:
            for checkpoint in MATRIX_MODELS:
                if level not in APPLICABLE_LEVELS[checkpoint]:
                    continue
                block = cells[checkpoint][variant]["levels"][level]
                row = [
                    variant,
                    level,
                    checkpoint,
                    str(block["mode"]),
                    str(block["samples"]),
                    str(block["discarded"]),
                ]
                row.extend(_metric_cells(block["metrics"]))
                row.extend(_cost_cells(block["cost_per_1000_pages"]))
                rows.append(row)
    return _csv_text(rows)


def _best_preprocessing_csv(best: Mapping[str, Any]) -> str:
    rows: list[list[str]] = [list(_BEST_PREPROCESSING_COLUMNS)]
    for family, _checkpoints in _FAMILIES:
        entry = best["families"][family]
        rows.append(
            [
                str(entry["family"]),
                "|".join(entry["checkpoints"]),
                str(entry["best_variant"]),
                _format_number(float(entry["macro_cer"])),
                _format_number(float(entry["macro_em80"])),
            ]
        )
    return _csv_text(rows)


def _metric_cells(metrics: Mapping[str, Any]) -> list[str]:
    cells: list[str] = []
    for key in _METRIC_KEYS:
        values = metrics[key]
        cells.extend(
            (
                _format_number(float(values["estimate"])),
                _format_number(float(values["ci95"][0])),
                _format_number(float(values["ci95"][1])),
            )
        )
    return cells


def _cost_cells(cost: Mapping[str, Any]) -> list[str]:
    energy = cost["energy_joules"]
    return [
        _format_number(float(cost["seconds"])),
        _format_number(float(cost["usd"])),
        "N/A" if energy == "N/A" else _format_number(float(energy)),
    ]


def _csv_text(rows: Sequence[Sequence[str]]) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerows(rows)
    return buffer.getvalue()


def _normalizer(level: str) -> Callable[[str], str]:
    return normalize_paragraph_text if level == "paragraphs" else normalize_text


def _as_text(value: object) -> str:
    return "" if value is None else str(value)


def _is_empty(value: object) -> bool:
    if value is None:
        return True
    if isinstance(value, (str, dict, list, tuple)) and not value:
        return True
    return False


def _is_number(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _format_number(value: float) -> str:
    return repr(float(value))


__all__ = [
    "APPLICABLE_LEVELS",
    "MATRIX_CHECKPOINTS",
    "MATRIX_LEVELS",
    "MATRIX_MODELS",
    "PREPROCESS_VARIANTS",
    "RESOLUTION_LEVELS",
    "RESOLUTION_MODELS",
    "SAMPLE_COUNTS",
    "SAMPLE_TOTAL",
    "MatrixError",
    "MatrixResult",
    "aggregate_matrix",
]
