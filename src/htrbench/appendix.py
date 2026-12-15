"""Appendix aggregation over the full BRESSAY test set and whole-page run."""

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

PADDLE_CHECKPOINT = "PP-OCRv6_medium_rec"
TROCR_CHECKPOINT = "microsoft/trocr-large-handwritten"
APPENDIX_LEVELS = ("words", "lines", "paragraphs")
APPENDIX_MODELS = ("paddleocr", "trocr")
TEST_SET_COUNTS = {"words": 82026, "lines": 5916, "paragraphs": 834}
TEST_SET_TOTAL = 88776
TEST_PAGES = 199
PAGE_RUN_ID = "page-paddle-adapted"

_STRATA = ("all", "no_illegible")
_METRIC_KEYS = ("em", "em80", "cer", "wer", "levenshtein", "similarity")
_PROVENANCE_FIELDS = ("commit", "seed", "config", "hardware")
_COMMIT = re.compile(r"[0-9a-f]{40}")
_SUMMARY_COLUMNS = (
    "model",
    "level",
    "mode",
    "stratum",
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
)


class AppendixError(Exception):
    """Raised when the appendix inputs are invalid or incomplete."""


@dataclass(frozen=True)
class AppendixRunSpec:
    """One of the six appendix benchmark runs."""

    run_id: str
    model: str
    level: str
    pipeline: bool
    adapted: bool
    checkpoint: str


APPENDIX_RUNS: tuple[AppendixRunSpec, ...] = tuple(
    AppendixRunSpec(
        run_id=f"appendix-{model}-{level}",
        model=model,
        level=level,
        pipeline=level == "paragraphs",
        adapted=model == "paddleocr",
        checkpoint=PADDLE_CHECKPOINT if model == "paddleocr" else TROCR_CHECKPOINT,
    )
    for model in APPENDIX_MODELS
    for level in APPENDIX_LEVELS
)


@dataclass(frozen=True)
class AppendixResult:
    """Outcome of a successful ``appendix aggregate`` run."""

    models: int
    samples: int
    output: Path
    manifest: Path
    summary: Path


@dataclass(frozen=True)
class _TrainingContract:
    run_id: str
    sha256: str
    weights: dict[str, Any]
    adaptation: dict[str, Any]


@dataclass(frozen=True)
class _SourceRun:
    path: Path
    manifest: dict[str, Any]


@dataclass(frozen=True)
class _Prediction:
    sample_id: str
    page: str
    reference: str
    prediction: str
    status: str


def build_command(repo: Path, spec: AppendixRunSpec) -> list[str]:
    """Build the command line for one appendix benchmark run."""
    needs_paddle = spec.model == "paddleocr" or spec.pipeline
    python = repo / (".venv-paddle" if needs_paddle else ".venv") / "bin" / "python"
    command = [
        str(python),
        "-m",
        "htrbench",
        "benchmark",
        "--model",
        spec.model,
        "--level",
        spec.level,
        "--index",
        "data/bressay-index.jsonl",
        "--root",
        "data/bressay",
        "--sample-file",
        "results/test-set.jsonl",
        "--output",
        f"results/{spec.run_id}",
        "--device",
        "gpu",
        "--cost-config",
        "configs/custo.yaml",
    ]
    if spec.model == "paddleocr":
        command += [
            "--checkpoint",
            PADDLE_CHECKPOINT,
            "--model-dir",
            "results/ft-paddle-rec/export",
            "--engine",
            "paddle",
            "--input-shape",
            "3",
            "48",
            "320",
        ]
    else:
        command += ["--checkpoint", TROCR_CHECKPOINT]
    if spec.pipeline:
        command.append("--pipeline")
    return command


def build_page_command(repo: Path) -> list[str]:
    """Build the whole-page end-to-end benchmark command."""
    python = repo / ".venv-paddle" / "bin" / "python"
    return [
        str(python),
        "-m",
        "htrbench",
        "benchmark",
        "--model",
        "paddleocr",
        "--level",
        "pages",
        "--pipeline",
        "--model-dir",
        "results/ft-paddle-rec/export",
        "--engine",
        "paddle",
        "--checkpoint",
        PADDLE_CHECKPOINT,
        "--input-shape",
        "3",
        "48",
        "320",
        "--index",
        "data/bressay-index.jsonl",
        "--root",
        "data/bressay",
        "--sample-file",
        "results/page-samples.jsonl",
        "--output",
        f"results/{PAGE_RUN_ID}",
        "--device",
        "gpu",
        "--cost-config",
        "configs/custo.yaml",
    ]


def load_page_samples(path: str | Path) -> list[dict[str, Any]]:
    """Read the whole-page sample JSONL, rejecting ready crop entries."""
    sample_path = Path(path)
    entries = _read_jsonl(sample_path, label="page sample file")
    if not entries:
        raise AppendixError(f"page sample file '{sample_path}' is empty")

    seen: set[str] = set()
    for entry in entries:
        sample_id = entry.get("sample_id")
        if not isinstance(sample_id, str) or not sample_id.strip():
            raise AppendixError(
                f"page sample file '{sample_path}' has an entry without a sample_id"
            )
        level = entry.get("level")
        if level != "pages":
            raise AppendixError(
                f"page sample '{sample_id}' has level '{level}' — ready crop/recorte entries "
                "are not whole pages; the page sample file requires level 'pages'"
            )
        if entry.get("split") != "test":
            raise AppendixError(
                f"page sample '{sample_id}' has split {entry.get('split')!r}; expected 'test'"
            )
        for field in ("page", "image"):
            value = entry.get(field)
            if not isinstance(value, str) or not value.strip():
                raise AppendixError(f"page sample '{sample_id}' is missing non-empty '{field}'")
        if sample_id in seen:
            raise AppendixError(
                f"duplicate sample_id '{sample_id}' in page sample file '{sample_path}'"
            )
        seen.add(sample_id)
    return entries


def aggregate_appendix(
    runs: Mapping[str, Sequence[str | Path]],
    test_samples: str | Path,
    main_samples: str | Path,
    page_samples: str | Path,
    page_run: str | Path,
    output_dir: str | Path,
    *,
    training_manifest: str | Path,
    seed: int = 42,
    resamples: int = 2000,
) -> AppendixResult:
    """Aggregate the six appendix runs, the page run and the subsample comparison."""
    if resamples <= 0:
        raise AppendixError("resamples must be positive")

    grouped_paths = _normalise_runs(runs)
    training = _load_training_manifest(Path(training_manifest))
    test_entries, counts, ids_by_level = _load_test_samples(Path(test_samples))
    test_level_by_id = {
        cast("str", entry["sample_id"]): cast("str", entry["level"]) for entry in test_entries
    }
    main_entries, main_ids_by_level = _load_main_samples(Path(main_samples))
    for entry in main_entries:
        sample_id = cast("str", entry["sample_id"])
        level = cast("str", entry["level"])
        if sample_id not in test_level_by_id:
            raise AppendixError(f"main sample '{sample_id}' is not in the test set")
        if test_level_by_id[sample_id] != level:
            raise AppendixError(
                f"main sample '{sample_id}' has level '{level}' but the test set has "
                f"'{test_level_by_id[sample_id]}'"
            )
    page_entries = load_page_samples(Path(page_samples))

    models: dict[str, Any] = {}
    predictions: dict[tuple[str, str], list[_Prediction]] = {}
    cell_manifests: dict[tuple[str, str], dict[str, Any]] = {}

    for model in APPENDIX_MODELS:
        run_dirs: list[Path] = []
        for raw_path in grouped_paths[model]:
            run_dirs.extend(_discover_runs(raw_path))

        cells: dict[str, _SourceRun] = {}
        for run_dir in run_dirs:
            run_manifest = _load_manifest(run_dir)
            owner = run_manifest.get("model")
            if owner != model:
                raise AppendixError(f"run '{run_dir}' declares model {owner!r}, expected '{model}'")
            run_level = run_manifest.get("level")
            if not isinstance(run_level, str) or run_level not in APPENDIX_LEVELS:
                raise AppendixError(
                    f"run '{run_dir}' has unsupported level {run_level!r} for the appendix"
                )
            if run_level in cells:
                raise AppendixError(
                    f"duplicate run for model '{model}', level '{run_level}': "
                    f"'{run_dir}' and '{cells[run_level].path}'"
                )
            cells[run_level] = _SourceRun(path=run_dir, manifest=run_manifest)

        for level in APPENDIX_LEVELS:
            if level not in cells:
                raise AppendixError(f"missing run for model '{model}', level '{level}'")

        levels: dict[str, Any] = {}
        runs_entries: list[dict[str, Any]] = []
        for level in APPENDIX_LEVELS:
            source = cells[level]
            cell_manifest = source.manifest
            _validate_source_manifest(model, level, source.path, cell_manifest, training)
            rows = _load_predictions(source.path)
            _validate_coverage(model, level, rows, ids_by_level[level])
            predictions[(model, level)] = rows
            cell_manifests[(model, level)] = cell_manifest
            levels[level] = _score_level(level, rows, seed=seed, resamples=resamples)
            runs_entries.append(
                {
                    "path": str(source.path),
                    "manifest": str(source.path / "manifest.json"),
                    "samples": len(rows),
                    "mode": cell_manifest.get("mode"),
                    "commit": cell_manifest.get("commit"),
                    "seed": cell_manifest.get("seed"),
                    "config": cell_manifest.get("config"),
                    "hardware": cell_manifest.get("hardware"),
                }
            )

        if model == "paddleocr":
            models[model] = {
                "checkpoint": PADDLE_CHECKPOINT,
                "adapted": True,
                "weights": dict(training.weights),
                "adaptation": dict(training.adaptation),
                "levels": levels,
                "runs": runs_entries,
            }
        else:
            models[model] = {
                "checkpoint": TROCR_CHECKPOINT,
                "zero_shot": True,
                "adapted": False,
                "levels": levels,
                "runs": runs_entries,
            }

    page_manifest = _load_and_validate_page_run(Path(page_run), training, page_entries)

    comparison = _subsample_comparison(
        models,
        predictions,
        main_ids_by_level,
        seed=seed,
        resamples=resamples,
    )
    outside = sum(1 for entry in comparison if not entry["within_full_ci"])
    discussion = (
        "The 2,400-sample main set is compared with the full test set on stratum 'all' "
        "using the same paragraph dehyphenation rule and ADR 0016 discard policy; each "
        "entry reports the subsample estimate minus the full-set estimate and whether the "
        "subsample estimate falls inside the full-set 95% cluster-bootstrap interval. "
        f"{outside} of {len(comparison)} cells fall outside the full-set interval, which "
        "reflects subsampling variability of a smaller page cluster sample rather than a "
        "different scoring rule."
    )
    cost = _cost_comparison(
        page_manifest,
        cell_manifests,
        page_entries,
        test_entries,
        counts,
    )

    output = Path(output_dir)
    manifest_path = output / "manifest.json"
    summary_path = output / "summary.csv"
    manifest: dict[str, Any] = {
        "command": "appendix",
        "commit": current_commit(),
        "seed": seed,
        "resamples": resamples,
        "bootstrap": "cluster_page",
        "strata": list(_STRATA),
        "samples": {
            "path": str(Path(test_samples).resolve()),
            "count": len(test_entries),
            "counts": dict(counts),
        },
        "main_samples": {
            "path": str(Path(main_samples).resolve()),
            "count": len(main_entries),
        },
        "expected": {
            "counts": dict(TEST_SET_COUNTS),
            "total": TEST_SET_TOTAL,
            "pages": TEST_PAGES,
        },
        "models": models,
        "subsample_comparison": comparison,
        "subsample_discussion": discussion,
        "cost_comparison": cost,
        "artifacts": {
            "manifest": "manifest.json",
            "summary": "summary.csv",
        },
    }
    _write_text_atomic(
        manifest_path,
        json.dumps(manifest, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True) + "\n",
    )
    _write_text_atomic(summary_path, _summary_text(models))
    return AppendixResult(
        models=len(APPENDIX_MODELS),
        samples=len(test_entries),
        output=output,
        manifest=manifest_path,
        summary=summary_path,
    )


def _normalise_runs(
    runs: Mapping[str, Sequence[str | Path]],
) -> dict[str, list[Path]]:
    missing = [model for model in APPENDIX_MODELS if model not in runs]
    if missing:
        raise AppendixError(f"missing required model(s): {', '.join(missing)}")
    unknown = sorted(model for model in runs if model not in APPENDIX_MODELS)
    if unknown:
        raise AppendixError(f"unknown model id(s): {', '.join(unknown)}")
    grouped: dict[str, list[Path]] = {}
    for model in APPENDIX_MODELS:
        paths = [Path(path) for path in runs[model]]
        if not paths:
            raise AppendixError(f"model '{model}' has no run path")
        grouped[model] = paths
    return grouped


def _load_training_manifest(path: Path) -> _TrainingContract:
    data = _read_json_object(path, label="training manifest")
    if data.get("command") != "train":
        raise AppendixError(
            f"training manifest '{path}' must have command 'train', got {data.get('command')!r}"
        )
    run_id = data.get("run_id")
    if not isinstance(run_id, str) or not run_id.strip():
        raise AppendixError(f"training manifest '{path}' is missing a non-empty 'run_id'")

    weights_raw = data.get("weights")
    if not isinstance(weights_raw, Mapping):
        raise AppendixError(f"training manifest '{path}' is missing a valid 'weights' block")
    weights = cast("Mapping[str, Any]", weights_raw)
    sha256 = weights.get("sha256")
    if not isinstance(sha256, str) or not sha256.strip():
        raise AppendixError(f"training manifest '{path}' is missing non-empty 'weights.sha256'")
    base_checkpoint = weights.get("base_checkpoint")
    if base_checkpoint != PADDLE_CHECKPOINT:
        raise AppendixError(
            f"training manifest '{path}' weights.base_checkpoint is {base_checkpoint!r}; "
            f"expected '{PADDLE_CHECKPOINT}'"
        )

    adaptation_raw = data.get("adaptation")
    if not isinstance(adaptation_raw, Mapping):
        raise AppendixError(f"training manifest '{path}' is missing a valid 'adaptation' block")
    adaptation = cast("Mapping[str, Any]", adaptation_raw)
    adaptation_run_id = adaptation.get("run_id")
    if adaptation_run_id != run_id:
        raise AppendixError(
            f"training manifest '{path}' adaptation.run_id is {adaptation_run_id!r}; "
            f"expected '{run_id}'"
        )
    for field in ("base_checkpoint", "method"):
        value = adaptation.get(field)
        if not isinstance(value, str) or not value.strip():
            raise AppendixError(
                f"training manifest '{path}' is missing non-empty 'adaptation.{field}'"
            )

    return _TrainingContract(
        run_id=run_id,
        sha256=sha256,
        weights=dict(weights),
        adaptation=dict(adaptation),
    )


def _load_test_samples(
    path: Path,
) -> tuple[list[dict[str, Any]], dict[str, int], dict[str, set[str]]]:
    entries = _read_jsonl(path, label="test sample file")
    if not entries:
        raise AppendixError(f"test sample file '{path}' is empty")
    counts = {level: 0 for level in APPENDIX_LEVELS}
    ids_by_level: dict[str, set[str]] = {level: set() for level in APPENDIX_LEVELS}
    seen: set[str] = set()
    for entry in entries:
        sample_id = entry.get("sample_id")
        if not isinstance(sample_id, str) or not sample_id.strip():
            raise AppendixError(f"test sample file '{path}' has an entry without a sample_id")
        level = entry.get("level")
        if level not in APPENDIX_LEVELS:
            raise AppendixError(f"test sample '{sample_id}' has unsupported level {level!r}")
        assert isinstance(level, str)
        if entry.get("split") != "test":
            raise AppendixError(
                f"test sample '{sample_id}' has split {entry.get('split')!r}; expected 'test'"
            )
        page = entry.get("page")
        if not isinstance(page, str) or not page.strip():
            raise AppendixError(f"test sample '{sample_id}' is missing a non-empty 'page'")
        if sample_id in seen:
            raise AppendixError(f"duplicate sample_id '{sample_id}' in test sample file '{path}'")
        seen.add(sample_id)
        counts[level] += 1
        ids_by_level[level].add(sample_id)
    return entries, counts, ids_by_level


def _load_main_samples(path: Path) -> tuple[list[dict[str, Any]], dict[str, set[str]]]:
    entries = _read_jsonl(path, label="main sample file")
    if not entries:
        raise AppendixError(f"main sample file '{path}' is empty")
    ids_by_level: dict[str, set[str]] = {level: set() for level in APPENDIX_LEVELS}
    seen: set[str] = set()
    for entry in entries:
        sample_id = entry.get("sample_id")
        if not isinstance(sample_id, str) or not sample_id.strip():
            raise AppendixError(f"main sample file '{path}' has an entry without a sample_id")
        level = entry.get("level")
        if level not in APPENDIX_LEVELS:
            raise AppendixError(f"main sample '{sample_id}' has unsupported level {level!r}")
        assert isinstance(level, str)
        if sample_id in seen:
            raise AppendixError(f"duplicate sample_id '{sample_id}' in main sample file '{path}'")
        seen.add(sample_id)
        ids_by_level[level].add(sample_id)
    return entries, ids_by_level


def _discover_runs(path: Path) -> list[Path]:
    try:
        exists = path.exists()
    except OSError as exc:
        raise AppendixError(f"cannot read run path '{path}': {exc.strerror or exc}") from exc
    if not exists:
        raise AppendixError(f"run path not found: '{path}'")
    if _is_run_dir(path):
        return [path]
    if not path.is_dir():
        raise AppendixError(f"run path is not a directory: '{path}'")

    found = sorted(
        {
            manifest_path.parent
            for manifest_path in path.rglob("manifest.json")
            if (manifest_path.parent / "predictions.parquet").is_file()
        }
    )
    if not found:
        raise AppendixError(
            f"no run directories under '{path}' (expected predictions.parquet and manifest.json)"
        )
    return found


def _is_run_dir(path: Path) -> bool:
    return (path / "predictions.parquet").is_file() and (path / "manifest.json").is_file()


def _load_manifest(run_dir: Path) -> dict[str, Any]:
    return _read_json_object(run_dir / "manifest.json", label="run manifest")


def _validate_source_manifest(
    model: str,
    level: str,
    run_dir: Path,
    manifest: Mapping[str, Any],
    training: _TrainingContract,
) -> None:
    _validate_provenance(run_dir, manifest)
    if manifest.get("level") != level:
        raise AppendixError(
            f"run '{run_dir.name}' declares level {manifest.get('level')!r}, expected '{level}'"
        )

    checkpoint = manifest.get("checkpoint")
    if model == "paddleocr":
        if checkpoint != PADDLE_CHECKPOINT:
            raise AppendixError(
                f"paddleocr run '{run_dir.name}' declares checkpoint {checkpoint!r}; "
                f"expected '{PADDLE_CHECKPOINT}'"
            )
    else:
        _validate_zero_shot(run_dir, manifest)

    expected_mode = _expected_mode(model, level)
    mode = manifest.get("mode")
    if mode != expected_mode:
        raise AppendixError(
            f"run '{run_dir.name}' ({model} {level}) has mode {mode!r}; expected '{expected_mode}'"
        )
    if expected_mode == "pipeline":
        pipeline = manifest.get("pipeline")
        if not isinstance(pipeline, Mapping) or pipeline.get("detector") is not True:
            raise AppendixError(
                f"pipeline run '{run_dir.name}' must record pipeline.detector as true"
            )

    if model == "paddleocr":
        _validate_adapted_contract(run_dir, manifest, training)


def _expected_mode(model: str, level: str) -> str:
    if level == "paragraphs":
        return "pipeline"
    if model == "paddleocr":
        return "rec"
    return "line"


def _validate_provenance(run_dir: Path, manifest: Mapping[str, Any]) -> None:
    label = run_dir.name
    for field in _PROVENANCE_FIELDS:
        if _is_empty(manifest.get(field)):
            raise AppendixError(f"run '{label}' is missing provenance field '{field}'")
    commit = manifest.get("commit")
    if not isinstance(commit, str) or not _COMMIT.fullmatch(commit):
        raise AppendixError(f"run '{label}' has invalid commit {commit!r}; expected a 40-hex sha")


def _validate_zero_shot(run_dir: Path, manifest: Mapping[str, Any]) -> None:
    label = run_dir.name
    checkpoint = manifest.get("checkpoint")
    if checkpoint != TROCR_CHECKPOINT:
        raise AppendixError(
            f"trocr run '{label}' declares checkpoint {checkpoint!r}; TrOCR is zero-shot on "
            f"'{TROCR_CHECKPOINT}' and must not use an adapted checkpoint"
        )
    if "weights" in manifest or "adaptation" in manifest:
        raise AppendixError(
            f"trocr run '{label}' carries a weights or adaptation block; TrOCR is zero-shot "
            "and must not have an adapted contract"
        )
    if manifest.get("experiment") == "adapted":
        raise AppendixError(
            f"trocr run '{label}' is labelled experiment='adapted'; TrOCR is zero-shot"
        )


def _validate_adapted_contract(
    run_dir: Path,
    manifest: Mapping[str, Any],
    training: _TrainingContract,
) -> None:
    label = run_dir.name
    if "weights" not in manifest:
        raise AppendixError(
            f"run '{label}' is missing the 'weights' block required for the adapted Paddle contract"
        )
    if "adaptation" not in manifest:
        raise AppendixError(
            f"run '{label}' is missing the 'adaptation' block required for the adapted "
            "Paddle contract"
        )
    weights_raw = manifest.get("weights")
    adaptation_raw = manifest.get("adaptation")
    if not isinstance(weights_raw, Mapping):
        raise AppendixError(f"run '{label}' has an invalid 'weights' block")
    if not isinstance(adaptation_raw, Mapping):
        raise AppendixError(f"run '{label}' has an invalid 'adaptation' block")
    weights = cast("Mapping[str, Any]", weights_raw)
    adaptation = cast("Mapping[str, Any]", adaptation_raw)

    sha256 = weights.get("sha256")
    if not isinstance(sha256, str) or not sha256.strip():
        raise AppendixError(f"run '{label}' is missing non-empty 'weights.sha256'")
    if sha256.lower() != training.sha256.lower():
        raise AppendixError(
            f"run '{label}' weights.sha256 {sha256!r} does not match training manifest "
            f"sha256 {training.sha256!r}"
        )
    base_checkpoint = weights.get("base_checkpoint")
    if base_checkpoint != PADDLE_CHECKPOINT:
        raise AppendixError(
            f"run '{label}' weights.base_checkpoint is {base_checkpoint!r}; expected "
            f"'{PADDLE_CHECKPOINT}'"
        )
    adaptation_run_id = adaptation.get("run_id")
    if adaptation_run_id != training.run_id:
        raise AppendixError(
            f"run '{label}' adaptation.run_id is {adaptation_run_id!r}; expected "
            f"'{training.run_id}'"
        )
    for field in ("base_checkpoint", "method"):
        value = adaptation.get(field)
        if not isinstance(value, str) or not value.strip():
            raise AppendixError(f"run '{label}' is missing non-empty 'adaptation.{field}'")


def _load_predictions(run_dir: Path) -> list[_Prediction]:
    path = run_dir / "predictions.parquet"
    try:
        table = pq.read_table(path)
    except (OSError, pa.ArrowException) as exc:
        raise AppendixError(f"cannot read predictions '{path}': {exc}") from exc
    rows: list[_Prediction] = []
    for row in table.to_pylist():
        rows.append(
            _Prediction(
                sample_id=_as_text(row.get("sample_id")),
                page=_as_text(row.get("page")),
                reference=_as_text(row.get("reference")),
                prediction=_as_text(row.get("prediction")),
                status=_as_text(row.get("status")),
            )
        )
    return rows


def _validate_coverage(
    model: str,
    level: str,
    rows: Sequence[_Prediction],
    expected_ids: set[str],
) -> None:
    counts: dict[str, int] = {}
    for row in rows:
        counts[row.sample_id] = counts.get(row.sample_id, 0) + 1
    duplicates = [sample_id for sample_id, count in counts.items() if count > 1]
    if duplicates:
        raise AppendixError(
            f"{model} {level}: duplicate sample id '{duplicates[0]}' "
            f"({counts[duplicates[0]]} occurrences)"
        )
    actual = set(counts)
    missing = sorted(expected_ids - actual)
    if missing:
        raise AppendixError(
            f"{model} {level}: {len(missing)} sample(s) missing (first: {missing[0]!r})"
        )
    extra = sorted(actual - expected_ids)
    if extra:
        raise AppendixError(
            f"{model} {level}: {len(extra)} extra sample(s) not in the test set "
            f"(first: {extra[0]!r})"
        )
    bad = [row.sample_id for row in rows if row.status != "ok"]
    if bad:
        raise AppendixError(
            f"{model} {level}: {len(bad)} row(s) without status 'ok' (first: {bad[0]!r})"
        )


def _validate_page_coverage(
    label: str,
    rows: Sequence[_Prediction],
    expected_ids: set[str],
) -> None:
    counts: dict[str, int] = {}
    for row in rows:
        counts[row.sample_id] = counts.get(row.sample_id, 0) + 1
    duplicates = [sample_id for sample_id, count in counts.items() if count > 1]
    if duplicates:
        raise AppendixError(
            f"page run '{label}': duplicate page id '{duplicates[0]}' "
            f"({counts[duplicates[0]]} occurrences)"
        )
    actual = set(counts)
    missing = sorted(expected_ids - actual)
    if missing:
        raise AppendixError(
            f"page run '{label}': {len(missing)} page(s) missing (first: {missing[0]!r})"
        )
    extra = sorted(actual - expected_ids)
    if extra:
        raise AppendixError(
            f"page run '{label}': {len(extra)} extra page(s) outside the page sample set "
            f"(first: {extra[0]!r})"
        )
    bad = [row.sample_id for row in rows if row.status != "ok"]
    if bad:
        raise AppendixError(
            f"page run '{label}': {len(bad)} row(s) without status 'ok' (first: {bad[0]!r})"
        )


def _load_and_validate_page_run(
    page_run: Path,
    training: _TrainingContract,
    page_entries: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    run_dirs = _discover_runs(page_run)
    if len(run_dirs) != 1:
        raise AppendixError(
            f"page run path '{page_run}' must contain exactly one run directory, "
            f"found {len(run_dirs)}"
        )
    run_dir = run_dirs[0]
    manifest = _load_manifest(run_dir)
    _validate_provenance(run_dir, manifest)
    if manifest.get("model") != "paddleocr":
        raise AppendixError(
            f"page run '{run_dir.name}' must be model 'paddleocr', got {manifest.get('model')!r}"
        )
    if manifest.get("level") != "pages":
        raise AppendixError(
            f"page run '{run_dir.name}' must have level 'pages', got {manifest.get('level')!r}"
        )
    if manifest.get("mode") != "pipeline":
        raise AppendixError(
            f"page run '{run_dir.name}' must have mode 'pipeline', got {manifest.get('mode')!r}"
        )
    if manifest.get("checkpoint") != PADDLE_CHECKPOINT:
        raise AppendixError(
            f"page run '{run_dir.name}' declares checkpoint {manifest.get('checkpoint')!r}; "
            f"expected '{PADDLE_CHECKPOINT}'"
        )
    pipeline = manifest.get("pipeline")
    if (
        not isinstance(pipeline, Mapping)
        or pipeline.get("detector") is not True
        or pipeline.get("recognizer") is not True
    ):
        raise AppendixError(
            f"page run '{run_dir.name}' must record pipeline.detector and pipeline.recognizer "
            "as true"
        )
    _validate_adapted_contract(run_dir, manifest, training)

    config = manifest.get("config")
    if not isinstance(config, Mapping) or _is_empty(config.get("sample_file")):
        raise AppendixError(f"page run '{run_dir.name}' must record config.sample_file")
    expected_ids = {cast("str", entry["sample_id"]) for entry in page_entries}
    samples = manifest.get("samples")
    if samples != len(expected_ids):
        raise AppendixError(
            f"page run '{run_dir.name}' records {samples!r} samples; expected {len(expected_ids)} "
            "from the page sample file"
        )
    rows = _load_predictions(run_dir)
    _validate_page_coverage(run_dir.name, rows, expected_ids)
    return manifest


def _scored_rows(
    rows: Sequence[_Prediction],
    level: str,
    allowed_ids: set[str] | None = None,
) -> tuple[list[_Prediction], list[SampleMetrics]]:
    paragraph = level in ("paragraphs", "pages")
    normalizer = _normalizer(level)
    selected = [
        row
        for row in rows
        if (allowed_ids is None or row.sample_id in allowed_ids) and normalizer(row.reference)
    ]
    scored = [score(row.reference, row.prediction, paragraph=paragraph) for row in selected]
    return selected, scored


def _score_level(
    level: str,
    rows: Sequence[_Prediction],
    *,
    seed: int,
    resamples: int,
) -> dict[str, Any]:
    selected, scored = _scored_rows(rows, level)
    no_illegible = [
        (row, metrics)
        for row, metrics in zip(selected, scored, strict=True)
        if not metrics.has_illegible
    ]
    discarded = len(rows) - len(selected)
    strata: dict[str, Any] = {}
    for stratum, subset_rows, subset_scored in (
        ("all", selected, scored),
        (
            "no_illegible",
            [row for row, _metrics in no_illegible],
            [metrics for _row, metrics in no_illegible],
        ),
    ):
        if not subset_rows:
            strata[stratum] = {"samples": 0, "discarded": discarded, "metrics": None}
            continue
        strata[stratum] = {
            "samples": len(subset_rows),
            "discarded": discarded,
            "metrics": _metric_blocks(
                subset_scored,
                [row.page for row in subset_rows],
                seed=seed,
                resamples=resamples,
            ),
        }
    return {
        "mode": "pipeline" if level == "paragraphs" else "isolated",
        "discarded": discarded,
        "strata": strata,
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


def _subsample_comparison(
    models: Mapping[str, Any],
    predictions: Mapping[tuple[str, str], Sequence[_Prediction]],
    main_ids_by_level: Mapping[str, set[str]],
    *,
    seed: int,
    resamples: int,
) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for model in APPENDIX_MODELS:
        for level in APPENDIX_LEVELS:
            full_block = models[model]["levels"][level]["strata"]["all"]
            full_metrics = full_block["metrics"]
            if full_metrics is None:
                raise AppendixError(
                    f"{model} {level}: no evaluable samples for the full-set comparison"
                )
            subset_rows, subset_scored = _scored_rows(
                predictions[(model, level)], level, main_ids_by_level[level]
            )
            if not subset_rows:
                raise AppendixError(f"{model} {level}: subsample has no evaluable samples")
            subsample_metrics = _metric_blocks(
                subset_scored,
                [row.page for row in subset_rows],
                seed=seed,
                resamples=resamples,
            )
            for metric in _METRIC_KEYS:
                full_metric = full_metrics[metric]
                sub_metric = subsample_metrics[metric]
                full_estimate = float(full_metric["estimate"])
                full_ci = [float(full_metric["ci95"][0]), float(full_metric["ci95"][1])]
                sub_estimate = float(sub_metric["estimate"])
                sub_ci = [float(sub_metric["ci95"][0]), float(sub_metric["ci95"][1])]
                entries.append(
                    {
                        "model": model,
                        "level": level,
                        "metric": metric,
                        "full_estimate": full_estimate,
                        "full_ci95": full_ci,
                        "subsample_estimate": sub_estimate,
                        "subsample_ci95": sub_ci,
                        "difference": sub_estimate - full_estimate,
                        "within_full_ci": bool(full_ci[0] <= sub_estimate <= full_ci[1]),
                        "samples_full": int(full_block["samples"]),
                        "samples_subsample": len(subset_rows),
                        "stratum": "all",
                    }
                )
    return entries


def _cost_comparison(
    page_manifest: Mapping[str, Any],
    cell_manifests: Mapping[tuple[str, str], Mapping[str, Any]],
    page_entries: Sequence[Mapping[str, Any]],
    test_entries: Sequence[Mapping[str, Any]],
    counts: Mapping[str, int],
) -> dict[str, Any]:
    latency = page_manifest.get("latency")
    if not isinstance(latency, Mapping):
        raise AppendixError("page run manifest is missing a valid 'latency' block")
    seconds_per_page = float(latency["p50_seconds"])
    if seconds_per_page <= 0:
        raise AppendixError("page run latency p50_seconds must be positive")

    per_1000_raw = page_manifest.get("per_1000_pages")
    if not isinstance(per_1000_raw, Mapping):
        raise AppendixError("page run manifest is missing a valid 'per_1000_pages' block")
    per_1000 = dict(cast("Mapping[str, Any]", per_1000_raw))
    pricing = page_manifest.get("pricing")
    if not isinstance(pricing, Mapping):
        raise AppendixError("page run manifest is missing a valid 'pricing' block")
    price = float(pricing["price_per_gpu_hour"])
    usd_per_page = float(per_1000["usd"]) / 1000.0
    energy_per_page: float | str = "N/A"
    energy = page_manifest.get("energy")
    if isinstance(energy, Mapping):
        candidate = energy.get("j_per_image")
        if _is_number(candidate):
            energy_per_page = float(cast("float", candidate))
    if energy_per_page == "N/A":
        candidate = per_1000.get("energy_joules")
        if _is_number(candidate):
            energy_per_page = float(cast("float", candidate)) / 1000.0

    distinct_pages = len({str(entry.get("page")) for entry in test_entries})
    if distinct_pages <= 0:
        raise AppendixError("test set has no distinct pages for the crop cost derivation")

    derived: dict[str, Any] = {}
    for level in APPENDIX_LEVELS:
        crop_manifest = cell_manifests[("paddleocr", level)]
        crop_latency = crop_manifest.get("latency")
        if not isinstance(crop_latency, Mapping):
            raise AppendixError(
                f"paddleocr {level} run manifest is missing a valid 'latency' block"
            )
        seconds_per_crop = float(crop_latency["p50_seconds"])
        crops_per_page = counts[level] / distinct_pages
        crop_seconds_per_page = seconds_per_crop * crops_per_page
        derived[level] = {
            "crops_per_page": crops_per_page,
            "seconds_per_crop": seconds_per_crop,
            "seconds_per_page": crop_seconds_per_page,
            "usd_per_page": crop_seconds_per_page * price / 3600.0,
            "ratio_to_end_to_end": crop_seconds_per_page / seconds_per_page,
        }

    explanation = (
        "The end-to-end page cost is one detector+recognizer execution over the whole page "
        "image, so the detector is amortized once per page. The derived crop cost runs the "
        "adapted recognizer on the dataset's pre-cut words/lines/paragraphs (with the "
        "paragraph pipeline including its own detector call per paragraph) and multiplies "
        "that crop latency by the level count divided by the distinct test-set pages. "
        "The divergence comes from segmentation of the whole page versus the dataset crops "
        "and from the detector being paid once per page end-to-end but once per paragraph "
        "or crop in the derived path; the ratios record that difference."
    )
    return {
        "end_to_end": {
            "run_id": PAGE_RUN_ID,
            "pages": len(page_entries),
            "seconds_per_page": seconds_per_page,
            "usd_per_page": usd_per_page,
            "energy_joules_per_page": energy_per_page,
            "per_1000_pages": per_1000,
        },
        "derived_by_crop": derived,
        "explanation": explanation,
    }


def _summary_text(models: Mapping[str, Any]) -> str:
    rows: list[list[str]] = [list(_SUMMARY_COLUMNS)]
    for model in APPENDIX_MODELS:
        levels = models[model]["levels"]
        for level in APPENDIX_LEVELS:
            entry = levels[level]
            mode = str(entry["mode"])
            for stratum in _STRATA:
                block = entry["strata"][stratum]
                cells = [
                    model,
                    level,
                    mode,
                    stratum,
                    str(block["samples"]),
                    str(block["discarded"]),
                ]
                metrics = block["metrics"]
                if metrics is None:
                    cells.extend(["N/A"] * (len(_METRIC_KEYS) * 3))
                else:
                    for key in _METRIC_KEYS:
                        metric = metrics[key]
                        cells.extend(
                            (
                                _format_number(float(metric["estimate"])),
                                _format_number(float(metric["ci95"][0])),
                                _format_number(float(metric["ci95"][1])),
                            )
                        )
                rows.append(cells)
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerows(rows)
    return buffer.getvalue()


def _normalizer(level: str) -> Callable[[str], str]:
    return normalize_paragraph_text if level in ("paragraphs", "pages") else normalize_text


def _read_json_object(path: Path, *, label: str) -> dict[str, Any]:
    try:
        is_file = path.is_file()
    except OSError as exc:
        raise AppendixError(f"cannot read {label} '{path}': {exc.strerror or exc}") from exc
    if not is_file:
        raise AppendixError(f"{label} not found: '{path}'")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise AppendixError(f"cannot read {label} '{path}': {exc.strerror or exc}") from exc
    except json.JSONDecodeError as exc:
        raise AppendixError(f"invalid JSON in {label} '{path}'") from exc
    if not isinstance(raw, dict):
        raise AppendixError(f"{label} '{path}' must be an object")
    return cast("dict[str, Any]", raw)


def _read_jsonl(path: Path, *, label: str) -> list[dict[str, Any]]:
    try:
        is_file = path.is_file()
    except OSError as exc:
        raise AppendixError(f"cannot read {label} '{path}': {exc.strerror or exc}") from exc
    if not is_file:
        raise AppendixError(f"{label} not found: '{path}'")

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
                    raise AppendixError(
                        f"invalid JSON on line {line_number} of {label} '{path}'"
                    ) from exc
                if not isinstance(entry, dict):
                    raise AppendixError(f"line {line_number} of {label} '{path}' is not an object")
                entries.append(cast("dict[str, Any]", entry))
    except OSError as exc:
        raise AppendixError(f"cannot read {label} '{path}': {exc.strerror or exc}") from exc
    return entries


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
    "APPENDIX_LEVELS",
    "APPENDIX_MODELS",
    "APPENDIX_RUNS",
    "PADDLE_CHECKPOINT",
    "PAGE_RUN_ID",
    "TEST_PAGES",
    "TEST_SET_COUNTS",
    "TEST_SET_TOTAL",
    "TROCR_CHECKPOINT",
    "AppendixError",
    "AppendixResult",
    "AppendixRunSpec",
    "aggregate_appendix",
    "build_command",
    "build_page_command",
    "load_page_samples",
]
