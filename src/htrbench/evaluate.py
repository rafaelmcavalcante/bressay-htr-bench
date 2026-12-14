"""Zero-shot evaluation across the four required models."""

from __future__ import annotations

import csv
import io
import json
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
    paired_bootstrap,
    score,
)
from htrbench.provenance import current_commit
from htrbench.training import hash_path

REQUIRED_MODELS = {
    "paddleocr": "PP-OCRv6_medium_rec",
    "trocr": "microsoft/trocr-large-handwritten",
    "qwen-4b": "Qwen/Qwen3-VL-4B-Instruct",
    "qwen-8b": "Qwen/Qwen3-VL-8B-Instruct",
}

APPLICABLE_LEVELS = {
    "paddleocr": ("words", "lines", "paragraphs"),
    "trocr": ("words", "lines", "paragraphs"),
    "qwen-4b": ("words", "lines", "paragraphs"),
    "qwen-8b": ("words", "lines", "paragraphs"),
}

_REPO_ROOT = Path(__file__).resolve().parents[2]
_MODEL_ORDER = tuple(REQUIRED_MODELS)
_LEVELS = ("words", "lines", "paragraphs")
_STRATA = ("all", "no_illegible")
_DEVICES = ("cpu", "gpu")
_METRIC_KEYS = ("em", "em80", "cer", "wer", "levenshtein", "similarity")
_PROVENANCE_FIELDS = ("commit", "seed", "config", "hardware")
_SUMMARY_COLUMNS = (
    "model",
    "level",
    "mode",
    "device",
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


class EvaluateError(Exception):
    """Raised when the zero-shot evaluation inputs are invalid."""


@dataclass(frozen=True)
class EvaluateResult:
    """Outcome of a successful ``evaluate`` run."""

    models: int
    samples: int
    output: Path
    summary: Path


@dataclass(frozen=True)
class _Sample:
    sample_id: str
    level: str
    text: str


@dataclass(frozen=True)
class _Prediction:
    sample_id: str
    page: str
    reference: str
    prediction: str


def evaluate(
    runs: Mapping[str, Sequence[str | Path]],
    samples_path: str | Path,
    output_dir: str | Path,
    *,
    seed: int = 42,
    resamples: int = 2000,
) -> EvaluateResult:
    """Aggregate the four model result sets and write the manifest and summary."""
    if resamples <= 0:
        raise EvaluateError("resamples must be positive")

    grouped = _model_paths(runs)
    samples = _load_samples(Path(samples_path))

    counts: dict[str, int] = {level: 0 for level in _LEVELS}
    ids_by_level: dict[str, set[str]] = {level: set() for level in _LEVELS}
    discarded_by_level: dict[str, int] = {level: 0 for level in _LEVELS}
    for sample in samples:
        if sample.level not in ids_by_level:
            raise EvaluateError(f"sample file contains unsupported level '{sample.level}'")
        counts[sample.level] += 1
        ids_by_level[sample.level].add(sample.sample_id)
        if not _normalizer(sample.level)(sample.text):
            discarded_by_level[sample.level] += 1

    models: dict[str, Any] = {}
    predictions: dict[tuple[str, str, str], list[_Prediction]] = {}
    for model in _MODEL_ORDER:
        run_dirs: list[Path] = []
        for raw_path in grouped[model]:
            run_dirs.extend(_discover_runs(Path(raw_path)))

        runs_entries: list[dict[str, Any]] = []
        groups: dict[tuple[str, str], list[tuple[str, list[_Prediction]]]] = {}
        for run_dir in run_dirs:
            run_manifest = _load_manifest(run_dir)
            level, run_mode, adaptation = _validate_source_manifest(model, run_dir, run_manifest)
            device = _resolve_device(run_manifest)
            run_rows = _load_predictions(run_dir)
            groups.setdefault((level, device), []).append((run_mode, run_rows))
            runs_entries.append(
                {
                    "path": str(run_dir),
                    "manifest": str(run_dir / "manifest.json"),
                    "samples": len(run_rows),
                    "device": device,
                    "commit": run_manifest["commit"],
                    "seed": run_manifest["seed"],
                    "config": run_manifest["config"],
                    "hardware": run_manifest["hardware"],
                    "adapted": adaptation is not None,
                    "weights": adaptation["weights"] if adaptation is not None else None,
                    "adaptation": (adaptation["adaptation"] if adaptation is not None else None),
                }
            )

        for (level, device), members in groups.items():
            if len(members) > 1:
                raise EvaluateError(
                    f"duplicate run for model '{model}', level '{level}', device '{device}'"
                )

        levels: dict[str, Any] = {}
        for level in _LEVELS:
            if level not in APPLICABLE_LEVELS[model]:
                levels[level] = "N/A"
                continue
            paragraph = level == "paragraphs"
            normalizer = _normalizer(level)
            devices: dict[str, Any] = {}
            for (group_level, device), members in sorted(groups.items()):
                if group_level != level:
                    continue
                run_mode, rows = members[0]
                _validate_level_rows(model, level, device, rows, ids_by_level[level])
                predictions[(model, level, device)] = rows

                evaluable = [row for row in rows if normalizer(row.reference)]
                no_illegible = [
                    row
                    for row in evaluable
                    if not score(row.reference, row.prediction, paragraph=paragraph).has_illegible
                ]
                strata: dict[str, Any] = {}
                for stratum, subset in (("all", evaluable), ("no_illegible", no_illegible)):
                    if not subset:
                        strata[stratum] = {
                            "samples": 0,
                            "metrics": None,
                            **({"raw": None} if paragraph else {}),
                        }
                        continue
                    scored = [
                        score(row.reference, row.prediction, paragraph=paragraph) for row in subset
                    ]
                    stratum_entry: dict[str, Any] = {
                        "samples": len(subset),
                        "metrics": _metric_blocks(scored, subset, seed=seed, resamples=resamples),
                    }
                    if paragraph:
                        raw_scored = [
                            score(row.reference, row.prediction, paragraph=False) for row in subset
                        ]
                        stratum_entry["raw"] = _metric_blocks(
                            raw_scored, subset, seed=seed, resamples=resamples
                        )
                    strata[stratum] = stratum_entry
                devices[device] = {
                    "mode": "pipeline" if run_mode == "pipeline" else "isolated",
                    "discarded": len(rows) - len(evaluable),
                    "strata": strata,
                }
            levels[level] = {"devices": devices}

        adapted_runs = [entry for entry in runs_entries if entry["adapted"]]
        models[model] = {
            "checkpoint": REQUIRED_MODELS[model],
            "adapted": bool(adapted_runs),
            "weights": [entry["weights"] for entry in adapted_runs],
            "adaptations": [entry["adaptation"] for entry in adapted_runs],
            "levels": levels,
            "runs": runs_entries,
        }

    output = Path(output_dir)
    samples_reference = str(Path(samples_path).resolve())
    hardware = {
        model: sorted({run["device"] for run in model_entry["runs"]})
        for model, model_entry in models.items()
    }
    adapted_models = [model for model, entry in models.items() if entry["adapted"]]
    if len(adapted_models) == len(_MODEL_ORDER):
        experiment = "adapted"
    elif adapted_models:
        experiment = "mixed"
    else:
        experiment = "zero-shot"
    manifest: dict[str, Any] = {
        "command": "evaluate",
        "experiment": experiment,
        "adapted": bool(adapted_models),
        "adapted_models": adapted_models,
        "commit": current_commit(),
        "config": {
            "bootstrap": "cluster_page",
            "confidence": 0.95,
            "resamples": resamples,
            "samples": samples_reference,
        },
        "seed": seed,
        "resamples": resamples,
        "bootstrap": "cluster_page",
        "strata": list(_STRATA),
        "discarded": {
            "empty_reference": {
                "total": sum(discarded_by_level.values()),
                "by_level": discarded_by_level,
            }
        },
        "hardware": hardware,
        "artifacts": {
            "manifest": "manifest.json",
            "samples": samples_reference,
            "summary": "summary.csv",
        },
        "samples": {
            "count": len(samples),
            "levels": counts,
            "path": samples_reference,
        },
        "models": models,
        "paired": _paired_comparisons(predictions, seed=seed, resamples=resamples),
    }
    _write_text_atomic(
        output / "manifest.json",
        json.dumps(manifest, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True) + "\n",
    )

    summary = output / "summary.csv"
    _write_text_atomic(summary, _summary_text(models))
    return EvaluateResult(
        models=len(_MODEL_ORDER),
        samples=len(samples),
        output=output,
        summary=summary,
    )


def _model_paths(runs: Mapping[str, Sequence[str | Path]]) -> dict[str, list[Path]]:
    missing = [model for model in _MODEL_ORDER if model not in runs]
    if missing:
        raise EvaluateError(f"missing required model(s): {', '.join(missing)}")
    unknown = sorted(model for model in runs if model not in REQUIRED_MODELS)
    if unknown:
        raise EvaluateError(f"unknown model id(s): {', '.join(unknown)}")
    return {model: [Path(path) for path in runs[model]] for model in _MODEL_ORDER}


def _normalizer(level: str) -> Callable[[str], str]:
    return normalize_paragraph_text if level == "paragraphs" else normalize_text


def _load_samples(path: Path) -> list[_Sample]:
    samples: list[_Sample] = []
    for entry in _read_jsonl(path, label="sample file"):
        sample_id = entry.get("sample_id")
        level = entry.get("level")
        if not isinstance(sample_id, str) or not sample_id:
            raise EvaluateError(f"sample file '{path}' has an entry without a sample_id")
        if not isinstance(level, str) or not level:
            raise EvaluateError(f"sample file '{path}' has an entry without a level")
        samples.append(_Sample(sample_id=sample_id, level=level, text=_as_text(entry.get("text"))))
    return samples


def _read_jsonl(path: Path, *, label: str) -> list[dict[str, Any]]:
    try:
        is_file = path.is_file()
    except OSError as exc:
        raise EvaluateError(f"cannot read {label} '{path}': {exc.strerror or exc}") from exc
    if not is_file:
        raise EvaluateError(f"{label} not found: '{path}'")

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
                    raise EvaluateError(
                        f"invalid JSON on line {line_number} of {label} '{path}'"
                    ) from exc
                if not isinstance(entry, dict):
                    raise EvaluateError(f"line {line_number} of {label} '{path}' is not an object")
                entries.append(cast("dict[str, Any]", entry))
    except OSError as exc:
        raise EvaluateError(f"cannot read {label} '{path}': {exc.strerror or exc}") from exc
    return entries


def _discover_runs(path: Path) -> list[Path]:
    try:
        exists = path.exists()
    except OSError as exc:
        raise EvaluateError(f"cannot read run path '{path}': {exc.strerror or exc}") from exc
    if not exists:
        raise EvaluateError(f"run path not found: '{path}'")
    if _is_run_dir(path):
        return [path]
    if not path.is_dir():
        raise EvaluateError(f"run path is not a directory: '{path}'")

    found = sorted(
        {
            manifest_path.parent
            for manifest_path in path.rglob("manifest.json")
            if (manifest_path.parent / "predictions.parquet").is_file()
        }
    )
    if not found:
        raise EvaluateError(
            f"no run directories under '{path}' (expected predictions.parquet and manifest.json)"
        )
    return found


def _is_run_dir(path: Path) -> bool:
    return (path / "predictions.parquet").is_file() and (path / "manifest.json").is_file()


def _load_manifest(run_dir: Path) -> dict[str, Any]:
    path = run_dir / "manifest.json"
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise EvaluateError(f"cannot read run manifest '{path}': {exc.strerror or exc}") from exc
    except json.JSONDecodeError as exc:
        raise EvaluateError(f"invalid JSON in run manifest '{path}'") from exc
    if not isinstance(raw, dict):
        raise EvaluateError(f"run manifest '{path}' must be an object")
    return cast("dict[str, Any]", raw)


def _resolve_device(manifest: Mapping[str, Any]) -> str:
    device = manifest.get("device")
    if isinstance(device, str) and device in _DEVICES:
        return device
    kind = _hardware_kind(manifest.get("hardware"))
    if kind in _DEVICES:
        return kind
    return "unknown"


def _validate_source_manifest(
    model: str, run_dir: Path, manifest: Mapping[str, Any]
) -> tuple[str, str, dict[str, Any] | None]:
    manifest_path = run_dir / "manifest.json"
    for field in _PROVENANCE_FIELDS:
        if _is_empty(manifest.get(field)):
            raise EvaluateError(
                f"run manifest '{manifest_path}' is missing provenance field '{field}'"
            )

    checkpoint = manifest.get("checkpoint")
    expected = REQUIRED_MODELS[model]
    if checkpoint != expected:
        raise EvaluateError(
            f"run manifest '{manifest_path}' has checkpoint {checkpoint!r}, "
            f"but {model} requires '{expected}'"
        )

    level = manifest.get("level")
    if not isinstance(level, str) or not level:
        raise EvaluateError(f"run manifest '{manifest_path}' has no level")
    if level not in APPLICABLE_LEVELS[model]:
        raise EvaluateError(f"{model} does not support level '{level}' from '{manifest_path}'")

    mode = manifest.get("mode")
    if not isinstance(mode, str) or not mode:
        raise EvaluateError(f"run manifest '{manifest_path}' has no mode")
    if level == "paragraphs":
        if model in ("paddleocr", "trocr"):
            if mode != "pipeline":
                raise EvaluateError(
                    f"{model} paragraph run '{manifest_path}' has mode '{mode}'; "
                    "paragraph runs require mode=pipeline"
                )
        elif mode not in ("vlm", "isolated"):
            raise EvaluateError(
                f"{model} paragraph run '{manifest_path}' has mode '{mode}'; "
                "VLM paragraphs are isolated"
            )
    elif mode == "pipeline" and level != "pages":
        raise EvaluateError(
            f"{model} {level} run '{manifest_path}' has mode=pipeline; the pipeline "
            "is only valid at paragraph or page level"
        )

    adaptation = _validate_adaptation(model, run_dir, manifest, checkpoint)
    return level, mode, adaptation


def _validate_adaptation(
    model: str,
    run_dir: Path,
    manifest: Mapping[str, Any],
    checkpoint: object,
) -> dict[str, Any] | None:
    """Validate the adapted-run checkpoint contract, if present."""
    manifest_path = run_dir / "manifest.json"
    has_weights = "weights" in manifest
    has_adaptation = "adaptation" in manifest
    if not has_weights and not has_adaptation:
        return None
    if has_weights != has_adaptation:
        missing = "weights" if not has_weights else "adaptation"
        raise EvaluateError(
            f"run manifest '{manifest_path}' has an incomplete adapted-run contract: "
            f"missing '{missing}'"
        )

    weights = manifest.get("weights")
    adaptation = manifest.get("adaptation")
    if not isinstance(weights, Mapping):
        raise EvaluateError(f"run manifest '{manifest_path}' has an invalid 'weights' block")
    if not isinstance(adaptation, Mapping):
        raise EvaluateError(f"run manifest '{manifest_path}' has an invalid 'adaptation' block")

    path = weights.get("path")
    sha256 = weights.get("sha256")
    weights_base = weights.get("base_checkpoint")
    adaptation_base = adaptation.get("base_checkpoint")
    method = adaptation.get("method")
    for name, value in (
        ("weights.path", path),
        ("weights.sha256", sha256),
        ("weights.base_checkpoint", weights_base),
        ("adaptation.base_checkpoint", adaptation_base),
        ("adaptation.method", method),
    ):
        if not isinstance(value, str) or not value.strip():
            raise EvaluateError(f"run manifest '{manifest_path}' has no non-empty '{name}'")
    assert isinstance(path, str)
    assert isinstance(sha256, str)
    assert isinstance(weights_base, str)
    assert isinstance(adaptation_base, str)

    if weights_base != checkpoint or adaptation_base != checkpoint:
        raise EvaluateError(
            f"run manifest '{manifest_path}' declares weights for checkpoint "
            f"'{weights_base}' and adaptation base '{adaptation_base}', but the "
            f"run checkpoint is '{checkpoint}'"
        )

    _validate_training_manifest(manifest_path, adaptation, weights_base, sha256)

    weights_path = Path(path)
    if not weights_path.is_absolute():
        weights_path = run_dir / weights_path
    verified = weights_path.exists()
    if verified:
        try:
            actual = hash_path(weights_path)
        except OSError as exc:
            raise EvaluateError(
                f"cannot hash weights '{weights_path}': {exc.strerror or exc}"
            ) from exc
        if actual.lower() != sha256.lower():
            raise EvaluateError(
                f"weights checksum mismatch for '{weights_path}': "
                f"declared {sha256.lower()}, got {actual.lower()}"
            )
    return {
        "weights": {**dict(weights), "verified": verified},
        "adaptation": dict(adaptation),
        "verified": verified,
    }


def _validate_training_manifest(
    manifest_path: Path,
    adaptation: Mapping[str, Any],
    weights_base: str,
    sha256: str,
) -> None:
    run_id = adaptation.get("run_id")
    if not isinstance(run_id, str) or not run_id:
        return
    training_path = _REPO_ROOT / "results" / run_id / "manifest.json"
    try:
        if not training_path.is_file():
            return
        payload = json.loads(training_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return
    if not isinstance(payload, dict) or payload.get("command") != "train":
        return
    training_weights = payload.get("weights")
    if not isinstance(training_weights, Mapping):
        return

    expected_sha = training_weights.get("sha256")
    if isinstance(expected_sha, str) and expected_sha.lower() != sha256.lower():
        raise EvaluateError(
            f"run manifest '{manifest_path}' weights checksum {sha256.lower()} does not "
            f"match the training manifest '{training_path}' sha256 {expected_sha.lower()} "
            f"for adaptation '{run_id}'"
        )
    expected_base = training_weights.get("base_checkpoint")
    if isinstance(expected_base, str) and expected_base != weights_base:
        raise EvaluateError(
            f"run manifest '{manifest_path}' weights base_checkpoint '{weights_base}' does "
            f"not match the training manifest '{training_path}' checkpoint "
            f"'{expected_base}' for adaptation '{run_id}'"
        )


def _is_empty(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, (str, dict, list, tuple)) and not value:
        return True
    return False


def _load_predictions(run_dir: Path) -> list[_Prediction]:
    path = run_dir / "predictions.parquet"
    try:
        table = pq.read_table(path)
    except (OSError, pa.ArrowException) as exc:
        raise EvaluateError(f"cannot read predictions '{path}': {exc}") from exc
    rows: list[_Prediction] = []
    for row in table.to_pylist():
        rows.append(
            _Prediction(
                sample_id=_as_text(row.get("sample_id")),
                page=_as_text(row.get("page")),
                reference=_as_text(row.get("reference")),
                prediction=_as_text(row.get("prediction")),
            )
        )
    return rows


def _as_text(value: object) -> str:
    return "" if value is None else str(value)


def _hardware_kind(hardware: object) -> str:
    if isinstance(hardware, Mapping):
        kind = hardware.get("kind")
        if isinstance(kind, str) and kind:
            return kind
    return "unknown"


def _validate_level_rows(
    model: str,
    level: str,
    device: str,
    rows: Sequence[_Prediction],
    expected_ids: set[str],
) -> None:
    counts: dict[str, int] = {}
    for row in rows:
        counts[row.sample_id] = counts.get(row.sample_id, 0) + 1
    duplicates = [sample_id for sample_id, count in counts.items() if count > 1]
    if duplicates:
        sample_id = duplicates[0]
        raise EvaluateError(
            f"duplicate sample id '{sample_id}' in {model} {level} device={device} "
            f"({counts[sample_id]} occurrences)"
        )

    actual_ids = set(counts)
    missing = expected_ids - actual_ids
    if missing:
        raise EvaluateError(
            f"{model} {level} device={device}: {len(missing)} missing sample(s) "
            "not covered by the run(s)"
        )
    extra = actual_ids - expected_ids
    if extra:
        raise EvaluateError(
            f"{model} {level} device={device}: {len(extra)} extra sample(s) "
            "not present in the sample set"
        )


def _metric_blocks(
    scored: Sequence[SampleMetrics],
    rows: Sequence[_Prediction],
    *,
    seed: int,
    resamples: int,
) -> dict[str, Any]:
    pages = [row.page for row in rows]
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


def _stratum_rows(
    rows: Sequence[_Prediction], stratum: str, *, paragraph: bool
) -> list[_Prediction]:
    normalizer = _normalizer("paragraphs" if paragraph else "words")
    evaluable = [row for row in rows if normalizer(row.reference)]
    if stratum == "all":
        return evaluable
    return [
        row
        for row in evaluable
        if not score(row.reference, row.prediction, paragraph=paragraph).has_illegible
    ]


def _paired_comparisons(
    predictions: Mapping[tuple[str, str, str], Sequence[_Prediction]],
    *,
    seed: int,
    resamples: int,
) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for level in _LEVELS:
        paragraph = level == "paragraphs"
        devices = sorted(
            {device for (_, group_level, device) in predictions if group_level == level}
        )
        for device in devices:
            models = [model for model in _MODEL_ORDER if (model, level, device) in predictions]
            for stratum in _STRATA:
                subsets = {
                    model: _stratum_rows(
                        predictions[(model, level, device)], stratum, paragraph=paragraph
                    )
                    for model in models
                }
                for index, first in enumerate(models):
                    for second in models[index + 1 :]:
                        rows_second = {
                            row.sample_id: row for row in predictions[(second, level, device)]
                        }
                        differences = [
                            score(
                                rows_second[row.sample_id].reference,
                                rows_second[row.sample_id].prediction,
                                paragraph=paragraph,
                            ).em
                            - score(row.reference, row.prediction, paragraph=paragraph).em
                            for row in subsets[first]
                        ]
                        if not differences:
                            continue
                        result = paired_bootstrap(differences, seed=seed, resamples=resamples)
                        entries.append(
                            {
                                "level": level,
                                "device": device,
                                "stratum": stratum,
                                "a": first,
                                "b": second,
                                "metric": "em",
                                "samples": len(differences),
                                "estimate": result.estimate,
                                "ci95": [result.ci_low, result.ci_high],
                                "p_value": result.p_value,
                                "indistinguishable": result.indistinguishable,
                            }
                        )
    return entries


def _summary_text(models: Mapping[str, Any]) -> str:
    rows: list[list[str]] = [list(_SUMMARY_COLUMNS)]
    for model in _MODEL_ORDER:
        levels = models[model]["levels"]
        for level in _LEVELS:
            block = levels[level]
            if block == "N/A":
                rows.append([model, level, *(["N/A"] * (len(_SUMMARY_COLUMNS) - 2))])
                continue
            for device, device_block in sorted(block["devices"].items()):
                for stratum in _STRATA:
                    stratum_block = device_block["strata"][stratum]
                    cells = [
                        model,
                        level,
                        str(device_block["mode"]),
                        device,
                        stratum,
                        str(stratum_block["samples"]),
                        str(device_block["discarded"]),
                    ]
                    metrics = stratum_block["metrics"]
                    if metrics is None:
                        cells.extend(["N/A"] * (len(_METRIC_KEYS) * 3))
                    else:
                        for key in _METRIC_KEYS:
                            metric = metrics[key]
                            cells.extend(
                                (
                                    _format_number(metric["estimate"]),
                                    _format_number(metric["ci95"][0]),
                                    _format_number(metric["ci95"][1]),
                                )
                            )
                    rows.append(cells)
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerows(rows)
    return buffer.getvalue()


def _format_number(value: float) -> str:
    return repr(float(value))


__all__ = [
    "APPLICABLE_LEVELS",
    "REQUIRED_MODELS",
    "EvaluateError",
    "EvaluateResult",
    "evaluate",
]
