"""Generate paper tables (LaTeX) and figures (PDF) from versioned results."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import yaml

ZERO_SHOT_MODELS = ("paddleocr", "trocr", "qwen-4b", "qwen-8b")
LEVELS = ("words", "lines", "paragraphs")
PREPROCESS_VARIANTS = ("none", "basic", "complete")
RESOLUTION_LEVELS = ("low", "default", "high")
METRIC_NAMES = ("em", "em80", "cer", "wer")
FIGURE_KINDS = (
    "training_curve",
    "general_metrics",
    "accuracy_cost",
    "preprocessing_effect",
    "resolution_effect",
    "zero_shot_vs_adapted",
)
TABLE_KINDS = (
    "general_metrics",
    "accuracy_cost",
    "preprocessing_effect",
    "resolution_effect",
    "zero_shot_vs_adapted",
    "training_curve",
)

MODEL_LABELS = {
    "paddleocr": "PaddleOCR",
    "trocr": "TrOCR",
    "qwen-4b": "Qwen 4B",
    "qwen-8b": "Qwen 8B",
}
LEVEL_LABELS = {
    "words": "palavras",
    "lines": "linhas",
    "paragraphs": "parágrafos",
}
VARIANT_LABELS = {
    "none": "sem",
    "basic": "básico",
    "complete": "completo",
}
RESOLUTION_LABELS = {
    "low": "baixa",
    "default": "padrão",
    "high": "alta",
}

_QWEN_ADAPTED = (
    (
        "qwen-4b",
        "controlada",
        "lines",
        "ft-qwen-4b-controlada-freeze_vit-eval-lines",
        "ft-qwen-4b-controlada-freeze_vit-eval-metrics",
    ),
    (
        "qwen-8b",
        "controlada",
        "lines",
        "ft-qwen-8b-controlada-freeze_vit-eval-lines",
        "ft-qwen-8b-controlada-freeze_vit-eval-metrics",
    ),
    (
        "qwen-8b",
        "melhor-esforco",
        "words",
        "ft-qwen-8b-melhor-esforco-freeze_vit-eval-words",
        "ft-qwen-8b-melhor-esforco-freeze_vit-eval-words-metrics",
    ),
    (
        "qwen-8b",
        "melhor-esforco",
        "lines",
        "ft-qwen-8b-melhor-esforco-freeze_vit-eval-lines",
        "ft-qwen-8b-melhor-esforco-freeze_vit-eval-lines-metrics",
    ),
    (
        "qwen-8b",
        "melhor-esforco",
        "paragraphs",
        "ft-qwen-8b-melhor-esforco-freeze_vit-eval-paragraphs",
        "ft-qwen-8b-melhor-esforco-freeze_vit-eval-paragraphs-metrics",
    ),
)
_PADDLE_ADAPTED = (
    ("lines", "ft-paddle-compare", ("ft-paddle-compare", "ft-paddle-eval-lines-bench")),
    (
        "paragraphs",
        "ft-paddle-compare-paragraphs",
        ("ft-paddle-compare-paragraphs", "ft-paddle-eval-paragraphs"),
    ),
)
_ID_PATTERN = re.compile(r"[a-z0-9][a-z0-9-]*")
_COLORS: dict[str, tuple[float, float, float]] = {
    "blue": (0.12, 0.35, 0.68),
    "orange": (0.87, 0.45, 0.08),
    "green": (0.16, 0.55, 0.30),
    "red": (0.72, 0.16, 0.16),
    "purple": (0.45, 0.25, 0.62),
    "gray": (0.45, 0.45, 0.45),
    "lightgray": (0.78, 0.78, 0.78),
    "dark": (0.12, 0.12, 0.12),
}


class FiguresError(Exception):
    """Raised when the catalog or a source result is missing or invalid."""


@dataclass(frozen=True)
class ArtifactSpec:
    """One figure or table declared in ``figures.yaml``."""

    id: str
    title: str
    kind: str
    runs: tuple[str, ...]


@dataclass(frozen=True)
class Catalog:
    """Parsed ``figures.yaml`` catalog."""

    figures: tuple[ArtifactSpec, ...]
    tables: tuple[ArtifactSpec, ...]


@dataclass(frozen=True)
class BuildResult:
    """Outcome of a successful ``figures build`` run."""

    figures: int
    tables: int
    output: Path
    manifest: Path


@dataclass(frozen=True)
class MetricValue:
    """Point estimate and 95% confidence interval."""

    estimate: float
    low: float
    high: float


def load_catalog(path: str | Path) -> Catalog:
    """Load and validate the ``figures.yaml`` catalog."""
    catalog_path = Path(path)
    if not catalog_path.is_file():
        raise FiguresError(f"catalog not found: '{catalog_path}'")
    try:
        text = catalog_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise FiguresError(f"cannot read catalog '{catalog_path}': {exc}") from exc
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise FiguresError(f"invalid YAML in catalog '{catalog_path}': {exc}") from exc
    if not isinstance(data, Mapping):
        raise FiguresError(f"catalog '{catalog_path}' root must be a mapping")
    if "version" in data and data["version"] != 1:
        raise FiguresError(f"catalog '{catalog_path}' has unsupported version {data['version']!r}")
    if "figures" not in data:
        raise FiguresError(f"catalog '{catalog_path}' is missing the 'figures' list")
    figures = _parse_specs(data.get("figures"), "figure", FIGURE_KINDS)
    if not figures:
        raise FiguresError(f"catalog '{catalog_path}' defines no figures")
    tables = _parse_specs(data.get("tables", []), "table", TABLE_KINDS)
    seen: set[str] = set()
    for spec in (*figures, *tables):
        if spec.id in seen:
            raise FiguresError(f"catalog has duplicate id '{spec.id}'")
        seen.add(spec.id)
    return Catalog(figures=figures, tables=tables)


def build_artifacts(
    catalog_path: str | Path,
    results_dir: str | Path,
    output_dir: str | Path,
) -> BuildResult:
    """Regenerate every table and figure from the versioned results."""
    catalog = load_catalog(catalog_path)
    results_root = Path(results_dir)
    built: dict[str, bytes] = {}
    entries: list[dict[str, Any]] = []

    for spec in catalog.figures:
        data = _load_artifact_data(spec, results_root, label="figure")
        source_runs = data["source_runs"]
        pdf = _render_figure(spec, data, source_runs)
        wrapper = _render_figure_wrapper(spec, data, source_runs).encode("utf-8")
        built[f"figures/{spec.id}.pdf"] = pdf
        built[f"figures/{spec.id}.tex"] = wrapper
        entries.append(
            {
                "id": spec.id,
                "type": "figure",
                "kind": spec.kind,
                "title": spec.title,
                "path": f"figures/{spec.id}.pdf",
                "source": f"figures/{spec.id}.tex",
                "source_runs": source_runs,
            }
        )

    for spec in catalog.tables:
        data = _load_artifact_data(spec, results_root, label="table")
        source_runs = data["source_runs"]
        tex = _render_table(spec, data, source_runs).encode("utf-8")
        built[f"tables/{spec.id}.tex"] = tex
        entries.append(
            {
                "id": spec.id,
                "type": "table",
                "kind": spec.kind,
                "title": spec.title,
                "path": f"tables/{spec.id}.tex",
                "source_runs": source_runs,
            }
        )

    manifest = {
        "version": 1,
        "catalog": Path(catalog_path).name,
        "artifacts": entries,
    }
    manifest_bytes = (
        json.dumps(manifest, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    for relative in sorted(built):
        _write_bytes_atomic(output / relative, built[relative])
    _write_bytes_atomic(output / "manifest.json", manifest_bytes)
    _prune_stale(output, built)
    return BuildResult(
        figures=len(catalog.figures),
        tables=len(catalog.tables),
        output=output,
        manifest=output / "manifest.json",
    )


def _parse_specs(raw: object, label: str, allowed_kinds: Sequence[str]) -> tuple[ArtifactSpec, ...]:
    if not isinstance(raw, list):
        raise FiguresError(f"catalog '{label}s' must be a list")
    specs: list[ArtifactSpec] = []
    for index, item in enumerate(raw):
        if not isinstance(item, Mapping):
            raise FiguresError(f"{label} entry #{index + 1} must be a mapping")
        identifier = item.get("id")
        if not isinstance(identifier, str) or not _ID_PATTERN.fullmatch(identifier):
            raise FiguresError(f"{label} entry #{index + 1} has invalid id {identifier!r}")
        title = item.get("title")
        if not isinstance(title, str) or not title.strip():
            raise FiguresError(f"{label} '{identifier}' is missing a non-empty title")
        kind = item.get("kind")
        if not isinstance(kind, str) or kind not in allowed_kinds:
            raise FiguresError(
                f"{label} '{identifier}' has unsupported kind {kind!r}; "
                f"expected one of: {', '.join(allowed_kinds)}"
            )
        runs = item.get("runs")
        if (
            not isinstance(runs, list)
            or not runs
            or any(not isinstance(run, str) or not run.strip() for run in runs)
        ):
            raise FiguresError(f"{label} '{identifier}' must declare a non-empty 'runs' list")
        specs.append(
            ArtifactSpec(
                id=identifier,
                title=title.strip(),
                kind=kind,
                runs=tuple(str(run).strip() for run in runs),
            )
        )
    return tuple(specs)


def _write_bytes_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_bytes(data)
    temporary.replace(path)


def _prune_stale(output: Path, built: Mapping[str, bytes]) -> None:
    for directory, extensions in (("figures", (".pdf", ".tex")), ("tables", (".tex",))):
        target = output / directory
        if not target.is_dir():
            continue
        for path in sorted(target.iterdir()):
            if path.is_file() and path.suffix in extensions:
                if f"{directory}/{path.name}" not in built:
                    path.unlink()


# ---------------------------------------------------------------------------
# Source loading and validation
# ---------------------------------------------------------------------------


def _resolve_ref(reference: str, results_root: Path) -> Path:
    path = Path(reference)
    if path.is_absolute():
        parts = path.parts
        for index in range(len(parts) - 1, -1, -1):
            if parts[index] == "results" and index < len(parts) - 1:
                return results_root.joinpath(*parts[index + 1 :])
        return path
    parts = path.parts
    if parts and parts[0] == "results":
        return results_root.joinpath(*parts[1:])
    return results_root / path


def _read_json_file(path: Path, owner: str, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise FiguresError(f"{owner}: missing result '{label}' (expected {path})")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise FiguresError(f"{owner}: cannot read result '{label}': {exc}") from exc
    if not isinstance(data, dict):
        raise FiguresError(f"{owner}: result '{label}' must be a JSON object")
    return cast("dict[str, Any]", data)


def _load_run_manifest(run_id: str, results_root: Path, owner: str) -> tuple[dict[str, Any], Path]:
    run_dir = _resolve_ref(run_id, results_root)
    manifest_path = run_dir / "manifest.json"
    manifest = _read_json_file(manifest_path, owner, run_id)
    return manifest, run_dir


def _load_manifest_ref(
    reference: str, results_root: Path, owner: str, label: str | None = None
) -> tuple[dict[str, Any], Path]:
    path = _resolve_ref(reference, results_root)
    if path.suffix != ".json":
        path = path / "manifest.json"
    display = label or _display_ref(path, results_root)
    return _read_json_file(path, owner, display), path


def _display_ref(path: Path, results_root: Path) -> str:
    try:
        return path.resolve().relative_to(results_root.resolve()).as_posix()
    except ValueError:
        return path.name


def _run_ref_from_manifest(ref: str, results_root: Path) -> str:
    path = _resolve_ref(ref, results_root)
    if path.name == "manifest.json":
        path = path.parent
    return _display_ref(path, results_root)


def _require_catalog_runs(spec: ArtifactSpec, results_root: Path, owner: str) -> None:
    for run in spec.runs:
        if spec.kind == "training_curve":
            _load_training_history(run, results_root, owner)
            continue
        manifest_path = _resolve_ref(run, results_root) / "manifest.json"
        if not manifest_path.is_file():
            raise FiguresError(f"{owner}: missing source run '{run}' (expected {manifest_path})")


def _load_artifact_data(spec: ArtifactSpec, results_root: Path, label: str) -> dict[str, Any]:
    owner = f"{label} '{spec.id}'"
    if spec.kind == "training_curve":
        if len(spec.runs) != 1:
            raise FiguresError(
                f"{owner}: training_curve requires exactly one source run, got {len(spec.runs)}"
            )
        run = spec.runs[0]
        history = _load_training_history(run, results_root, owner)
        return {
            "kind": "training_curve",
            "run": run,
            "history": history,
            "samples": _training_sample_count(run, results_root),
            "source_runs": [run],
        }

    _require_catalog_runs(spec, results_root, owner)
    if spec.kind == "general_metrics":
        rows, source_runs = _load_general_metrics(results_root, owner)
        return {
            "kind": spec.kind,
            "rows": rows,
            "source_runs": _merge_runs(spec.runs, source_runs),
        }
    if spec.kind == "accuracy_cost":
        data = _load_accuracy_cost(results_root, owner)
        data["source_runs"] = _merge_runs(spec.runs, data["source_runs"])
        return data
    if spec.kind == "preprocessing_effect":
        data = _load_axis_effect(results_root, owner, "preprocessing")
        data["source_runs"] = _merge_runs(spec.runs, data["source_runs"])
        return data
    if spec.kind == "resolution_effect":
        data = _load_axis_effect(results_root, owner, "resolution")
        data["source_runs"] = _merge_runs(spec.runs, data["source_runs"])
        return data
    if spec.kind == "zero_shot_vs_adapted":
        data = _load_zero_shot_vs_adapted(results_root, owner)
        data["source_runs"] = _merge_runs(spec.runs, data["source_runs"])
        return data
    raise FiguresError(f"{owner}: unsupported kind '{spec.kind}'")


def _merge_runs(declared: Sequence[str], discovered: Sequence[str]) -> list[str]:
    ordered: list[str] = []
    for run in (*declared, *discovered):
        if run and run not in ordered:
            ordered.append(run)
    return sorted(ordered)


def _training_sample_count(run: str, results_root: Path) -> int | None:
    manifest_path = _resolve_ref(run, results_root) / "manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    data = manifest.get("data") if isinstance(manifest, Mapping) else None
    raw = data.get("count") if isinstance(data, Mapping) else None
    if _is_number(raw):
        return int(cast("int | float", raw))
    return None


def _load_training_history(run: str, results_root: Path, owner: str) -> list[dict[str, float]]:
    lowered = run.lower()
    if "trocr" in lowered:
        raise FiguresError(
            f"{owner}: TrOCR has no training run; cannot generate a training curve for '{run}'"
        )
    manifest_path = _resolve_ref(run, results_root) / "manifest.json"
    if not manifest_path.is_file():
        raise FiguresError(f"{owner}: missing source run '{run}' (expected {manifest_path})")
    manifest = _read_json_file(manifest_path, owner, run)
    checkpoint = str(manifest.get("checkpoint", "")).lower()
    model = str(manifest.get("model", "")).lower()
    if "trocr" in checkpoint or model == "trocr":
        raise FiguresError(
            f"{owner}: TrOCR has no training run; cannot generate a training curve for '{run}'"
        )
    if manifest.get("command") != "train":
        raise FiguresError(f"{owner}: source run '{run}' is not a training run")
    history_path = manifest_path.parent / "history.jsonl"
    if not history_path.is_file():
        raise FiguresError(
            f"{owner}: source run '{run}' is missing history.jsonl (expected {history_path})"
        )
    rows: list[dict[str, float]] = []
    try:
        lines = history_path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise FiguresError(f"{owner}: cannot read history for run '{run}': {exc}") from exc
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as exc:
            raise FiguresError(
                f"{owner}: invalid history.jsonl line {line_number} for run '{run}': {exc}"
            ) from exc
        if not isinstance(raw, Mapping):
            raise FiguresError(
                f"{owner}: history.jsonl line {line_number} for run '{run}' must be an object"
            )
        row: dict[str, float] = {}
        for field in ("epoch", "train_loss", "val_loss", "val_cer"):
            value = raw.get(field)
            if not _is_number(value):
                raise FiguresError(
                    f"{owner}: history for run '{run}' is missing numeric '{field}' on line "
                    f"{line_number}"
                )
            row[field] = float(cast("int | float", value))
        rows.append(row)
    if not rows:
        raise FiguresError(f"{owner}: history.jsonl for run '{run}' is empty")
    rows.sort(key=lambda row: row["epoch"])
    return rows


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _number(value: object, owner: str, label: str) -> float:
    if not _is_number(value):
        raise FiguresError(f"{owner}: '{label}' must be a finite number, got {value!r}")
    return float(cast("int | float", value))


def _metric(block: Mapping[str, Any], name: str, owner: str, label: str) -> MetricValue:
    raw = block.get(name)
    if not isinstance(raw, Mapping):
        raise FiguresError(f"{owner}: missing metric '{name}' in {label}")
    estimate = _number(raw.get("estimate"), owner, f"{label}.{name}.estimate")
    ci = raw.get("ci95")
    if not isinstance(ci, list) or len(ci) != 2:
        raise FiguresError(f"{owner}: metric '{name}' in {label} must have a two-value ci95")
    low = _number(ci[0], owner, f"{label}.{name}.ci95[0]")
    high = _number(ci[1], owner, f"{label}.{name}.ci95[1]")
    return MetricValue(estimate=estimate, low=low, high=high)


def _metrics_map(block: Mapping[str, Any], owner: str, label: str) -> dict[str, MetricValue]:
    metrics = block.get("metrics")
    if not isinstance(metrics, Mapping):
        raise FiguresError(f"{owner}: missing metrics block in {label}")
    return {name: _metric(metrics, name, owner, label) for name in METRIC_NAMES}


def _find_zero_shot_run(
    model_block: Mapping[str, Any],
    model: str,
    level: str,
    owner: str,
    results_root: Path,
) -> str:
    runs = model_block.get("runs")
    if not isinstance(runs, list):
        raise FiguresError(f"{owner}: zero-shot-v2 has no runs list for model '{model}'")
    matches: list[str] = []
    for entry in runs:
        if not isinstance(entry, Mapping):
            continue
        config = entry.get("config")
        entry_level = config.get("level") if isinstance(config, Mapping) else None
        if entry.get("device") != "gpu" or entry_level != level:
            continue
        path = entry.get("path")
        if isinstance(path, str) and path:
            matches.append(path)
        elif isinstance(entry.get("manifest"), str):
            matches.append(str(Path(entry["manifest"]).parent))
    if not matches:
        raise FiguresError(
            f"{owner}: zero-shot-v2 is missing the gpu run for model '{model}', level '{level}'"
        )
    if len(matches) > 1:
        raise FiguresError(
            f"{owner}: zero-shot-v2 has duplicate gpu runs for model '{model}', level '{level}': "
            f"{', '.join(matches)}"
        )
    return _run_ref_from_manifest(matches[0], results_root)


def _load_zero_shot_baseline(
    results_root: Path, owner: str
) -> tuple[dict[tuple[str, str], dict[str, Any]], list[str]]:
    manifest, _ = _load_run_manifest("zero-shot-v2", results_root, owner)
    models = manifest.get("models")
    if not isinstance(models, Mapping):
        raise FiguresError(f"{owner}: zero-shot-v2 manifest has no models block")
    rows: dict[tuple[str, str], dict[str, Any]] = {}
    source_runs: list[str] = []
    for model in ZERO_SHOT_MODELS:
        model_block = models.get(model)
        if not isinstance(model_block, Mapping):
            raise FiguresError(f"{owner}: zero-shot-v2 is missing model '{model}'")
        levels = model_block.get("levels")
        if not isinstance(levels, Mapping):
            raise FiguresError(f"{owner}: zero-shot-v2 has no levels for model '{model}'")
        for level in LEVELS:
            level_block = levels.get(level)
            if not isinstance(level_block, Mapping):
                raise FiguresError(
                    f"{owner}: zero-shot-v2 is missing level '{level}' for model '{model}'"
                )
            devices = level_block.get("devices")
            device_block = devices.get("gpu") if isinstance(devices, Mapping) else None
            if not isinstance(device_block, Mapping):
                raise FiguresError(
                    f"{owner}: zero-shot-v2 is missing gpu results for '{model}'/{level}"
                )
            strata = device_block.get("strata")
            stratum = strata.get("all") if isinstance(strata, Mapping) else None
            if not isinstance(stratum, Mapping):
                raise FiguresError(
                    f"{owner}: zero-shot-v2 is missing stratum 'all' for '{model}'/{level}"
                )
            run_ref = _find_zero_shot_run(model_block, model, level, owner, results_root)
            run_manifest, _ = _load_run_manifest(run_ref, results_root, owner)
            source_runs.append(run_ref)
            rows[(model, level)] = {
                "model": model,
                "level": level,
                "samples": _number(stratum.get("samples"), owner, f"{model}/{level}.samples"),
                "metrics": _metrics_map(stratum, owner, f"zero-shot-v2 {model}/{level}"),
                "run": run_ref,
                "run_manifest": run_manifest,
            }
    return rows, source_runs


def _load_general_metrics(results_root: Path, owner: str) -> tuple[list[dict[str, Any]], list[str]]:
    baseline, source_runs = _load_zero_shot_baseline(results_root, owner)
    rows = [baseline[(model, level)] for model in ZERO_SHOT_MODELS for level in LEVELS]
    return rows, source_runs


def _load_ablation_matrix(results_root: Path, owner: str) -> tuple[dict[str, Any], list[str]]:
    manifest, _ = _load_run_manifest("ablation-matrix", results_root, owner)
    source_runs: list[str] = []
    for axis in ("preprocessing", "resolution"):
        axis_block = manifest.get(axis)
        if not isinstance(axis_block, Mapping):
            raise FiguresError(f"{owner}: ablation-matrix is missing axis '{axis}'")
        cells = axis_block.get("cells")
        if not isinstance(cells, Mapping):
            raise FiguresError(f"{owner}: ablation-matrix has no cells for axis '{axis}'")
        for checkpoint, variants in cells.items():
            if not isinstance(variants, Mapping):
                continue
            for variant, cell in variants.items():
                if not isinstance(cell, Mapping):
                    continue
                levels = cell.get("levels")
                if not isinstance(levels, Mapping):
                    raise FiguresError(
                        f"{owner}: ablation-matrix cell '{checkpoint}/{variant}' has no levels"
                    )
                for level, level_data in levels.items():
                    if not isinstance(level_data, Mapping):
                        continue
                    ref = level_data.get("manifest")
                    if not isinstance(ref, str) or not ref:
                        raise FiguresError(
                            f"{owner}: ablation-matrix cell "
                            f"'{checkpoint}/{variant}/{level}' has no manifest path"
                        )
                    path = _resolve_ref(ref, results_root)
                    if not path.is_file():
                        run_label = _run_ref_from_manifest(ref, results_root)
                        raise FiguresError(
                            f"{owner}: missing result '{run_label}' (expected {path})"
                        )
                    source_runs.append(_run_ref_from_manifest(ref, results_root))
    source_runs.append("ablation-matrix")
    return manifest, source_runs


def _load_accuracy_cost(results_root: Path, owner: str) -> dict[str, Any]:
    baseline, baseline_runs = _load_zero_shot_baseline(results_root, owner)
    matrix, matrix_runs = _load_ablation_matrix(results_root, owner)
    baseline_points: list[dict[str, Any]] = []
    for (model, level), row in baseline.items():
        cost_block = row["run_manifest"].get("per_1000_pages")
        if not isinstance(cost_block, Mapping):
            raise FiguresError(f"{owner}: run '{row['run']}' has no per_1000_pages cost block")
        raw_usd = cost_block.get("usd")
        usd: float | None = None
        if _is_number(raw_usd):
            usd = float(cast("int | float", raw_usd))
        elif raw_usd != "N/A":
            raise FiguresError(
                f"{owner}: run '{row['run']}' has invalid per_1000_pages.usd {raw_usd!r}"
            )
        baseline_points.append(
            {
                "model": model,
                "level": level,
                "samples": row["samples"],
                "metrics": row["metrics"],
                "usd": usd,
                "run": row["run"],
            }
        )
    tradeoff = matrix.get("tradeoff")
    raw_points = tradeoff.get("points") if isinstance(tradeoff, Mapping) else None
    if not isinstance(raw_points, list) or not raw_points:
        raise FiguresError(f"{owner}: ablation-matrix has no tradeoff points")
    adapted_points: list[dict[str, Any]] = []
    for index, point in enumerate(raw_points):
        if not isinstance(point, Mapping):
            raise FiguresError(f"{owner}: tradeoff point #{index + 1} must be a mapping")
        cost = point.get("cost_per_1000_pages")
        if not isinstance(cost, Mapping):
            raise FiguresError(f"{owner}: tradeoff point #{index + 1} has no cost")
        label = f"tradeoff point #{index + 1}"
        raw_usd = cost.get("usd")
        adapted_usd: float | None = None
        if _is_number(raw_usd):
            adapted_usd = float(cast("int | float", raw_usd))
        elif raw_usd != "N/A":
            raise FiguresError(f"{owner}: {label} has invalid cost.usd {raw_usd!r}")
        adapted_points.append(
            {
                "axis": str(point.get("axis", "")),
                "checkpoint": str(point.get("checkpoint", "")),
                "variant": point.get("variant"),
                "resolution": point.get("resolution"),
                "level": str(point.get("level", "")),
                "samples": _number(point.get("samples"), owner, f"{label}.samples"),
                "metrics": _metrics_map(point, owner, label),
                "usd": adapted_usd,
                "run": "ablation-matrix",
            }
        )
    return {
        "kind": "accuracy_cost",
        "baseline": baseline_points,
        "adapted": adapted_points,
        "source_runs": baseline_runs + matrix_runs,
    }


def _load_axis_effect(results_root: Path, owner: str, axis: str) -> dict[str, Any]:
    matrix, matrix_runs = _load_ablation_matrix(results_root, owner)
    axis_block = matrix.get(axis)
    if not isinstance(axis_block, Mapping):
        raise FiguresError(f"{owner}: ablation-matrix is missing axis '{axis}'")
    cells = axis_block.get("cells")
    checkpoints = axis_block.get("checkpoints")
    applicable = axis_block.get("applicable_levels")
    if not isinstance(cells, Mapping) or not isinstance(checkpoints, list):
        raise FiguresError(f"{owner}: ablation-matrix '{axis}' block is incomplete")
    if not isinstance(applicable, Mapping):
        raise FiguresError(f"{owner}: ablation-matrix '{axis}' has no applicable_levels")
    if axis == "preprocessing":
        variants: Sequence[str] = tuple(
            str(item) for item in axis_block.get("variants", PREPROCESS_VARIANTS)
        )
        expected_variants = PREPROCESS_VARIANTS
    else:
        variants = tuple(
            str(item) for item in axis_block.get("resolution_levels", RESOLUTION_LEVELS)
        )
        expected_variants = RESOLUTION_LEVELS
    if sorted(variants) != sorted(expected_variants):
        raise FiguresError(
            f"{owner}: expected variants {', '.join(expected_variants)}, got {', '.join(variants)}"
        )
    rows: list[dict[str, Any]] = []
    source_runs = list(matrix_runs)
    for checkpoint in checkpoints:
        checkpoint_str = str(checkpoint)
        levels = applicable.get(checkpoint_str)
        if not isinstance(levels, list):
            raise FiguresError(
                f"{owner}: ablation-matrix '{axis}' has no levels for '{checkpoint_str}'"
            )
        checkpoint_cells = cells.get(checkpoint_str)
        for variant in variants:
            cell = checkpoint_cells.get(variant) if isinstance(checkpoint_cells, Mapping) else None
            if not isinstance(cell, Mapping):
                raise FiguresError(
                    f"{owner}: missing ablation-matrix cell '{checkpoint_str}/{variant}'"
                )
            cell_levels = cell.get("levels")
            if not isinstance(cell_levels, Mapping):
                raise FiguresError(
                    f"{owner}: ablation-matrix cell '{checkpoint_str}/{variant}' has no levels"
                )
            for level in levels:
                level_str = str(level)
                level_data = cell_levels.get(level_str)
                if not isinstance(level_data, Mapping):
                    raise FiguresError(
                        f"{owner}: missing result for '{checkpoint_str}/{variant}/{level_str}'"
                    )
                ref = level_data.get("manifest")
                if not isinstance(ref, str) or not ref:
                    raise FiguresError(
                        f"{owner}: cell '{checkpoint_str}/{variant}/{level_str}' has no manifest"
                    )
                path = _resolve_ref(ref, results_root)
                if not path.is_file():
                    run_label = _run_ref_from_manifest(ref, results_root)
                    raise FiguresError(f"{owner}: missing result '{run_label}' (expected {path})")
                run_ref = _run_ref_from_manifest(ref, results_root)
                source_runs.append(run_ref)
                rows.append(
                    {
                        "checkpoint": checkpoint_str,
                        "variant": variant,
                        "level": level_str,
                        "samples": _number(
                            level_data.get("samples"),
                            owner,
                            f"{checkpoint_str}/{variant}/{level_str}.samples",
                        ),
                        "metrics": _metrics_map(
                            level_data, owner, f"{checkpoint_str}/{variant}/{level_str}"
                        ),
                        "run": run_ref,
                    }
                )
    return {
        "kind": f"{axis}_effect",
        "axis": axis,
        "variants": list(variants),
        "rows": rows,
        "source_runs": source_runs,
    }


def _load_zero_shot_vs_adapted(results_root: Path, owner: str) -> dict[str, Any]:
    baseline, baseline_runs = _load_zero_shot_baseline(results_root, owner)
    rows: list[dict[str, Any]] = []
    source_runs = list(baseline_runs)

    for level, aggregate_run, extra_runs in _PADDLE_ADAPTED:
        aggregate, _ = _load_run_manifest(aggregate_run, results_root, owner)
        for run in extra_runs:
            _load_run_manifest(run, results_root, owner)
            source_runs.append(run)
        models = aggregate.get("models")
        paddle = models.get("paddleocr") if isinstance(models, Mapping) else None
        levels = paddle.get("levels") if isinstance(paddle, Mapping) else None
        level_block = levels.get(level) if isinstance(levels, Mapping) else None
        devices = level_block.get("devices") if isinstance(level_block, Mapping) else None
        device = devices.get("gpu") if isinstance(devices, Mapping) else None
        strata = device.get("strata") if isinstance(device, Mapping) else None
        stratum = strata.get("all") if isinstance(strata, Mapping) else None
        if not isinstance(stratum, Mapping):
            raise FiguresError(
                f"{owner}: aggregate '{aggregate_run}' is missing paddleocr gpu/{level}/all"
            )
        base = baseline[("paddleocr", level)]
        rows.append(
            {
                "family": "paddleocr",
                "model": "paddleocr",
                "track": "adaptado",
                "label": "PaddleOCR",
                "level": level,
                "samples": _number(
                    stratum.get("samples"), owner, f"{aggregate_run}.paddleocr.{level}.samples"
                ),
                "baseline_samples": base["samples"],
                "baseline_metrics": base["metrics"],
                "adapted_metrics": _metrics_map(
                    stratum, owner, f"{aggregate_run} paddleocr/{level}"
                ),
                "baseline_run": base["run"],
                "adapted_run": extra_runs[-1],
            }
        )

    baseline_models = {
        "qwen-4b": "Qwen 4B",
        "qwen-8b": "Qwen 8B",
    }
    for model, track, level, run_id, metrics_run in _QWEN_ADAPTED:
        _load_run_manifest(run_id, results_root, owner)
        metrics_manifest, _ = _load_run_manifest(metrics_run, results_root, owner)
        source_runs.extend([run_id, metrics_run])
        metrics = metrics_manifest.get("metrics")
        if not isinstance(metrics, Mapping):
            raise FiguresError(f"{owner}: metrics run '{metrics_run}' has no metrics block")
        counts = metrics_manifest.get("counts")
        evaluated = counts.get("evaluated") if isinstance(counts, Mapping) else None
        base = baseline[(model, level)]
        track_label = "melhor esforço" if track in {"melhor_esforco", "melhor-esforco"} else track
        rows.append(
            {
                "family": model,
                "model": model,
                "track": track_label,
                "label": baseline_models[model],
                "level": level,
                "samples": _number(evaluated, owner, f"{metrics_run}.counts.evaluated"),
                "baseline_samples": base["samples"],
                "baseline_metrics": base["metrics"],
                "adapted_metrics": {
                    name: _metric(metrics, name, owner, f"{metrics_run}.{name}")
                    for name in METRIC_NAMES
                },
                "baseline_run": base["run"],
                "adapted_run": run_id,
            }
        )

    for level in ("words", "lines", "paragraphs"):
        base = baseline[("trocr", level)]
        rows.append(
            {
                "family": "trocr",
                "model": "trocr",
                "track": "zero-shot",
                "label": "TrOCR",
                "level": level,
                "samples": base["samples"],
                "baseline_samples": base["samples"],
                "baseline_metrics": base["metrics"],
                "adapted_metrics": None,
                "baseline_run": base["run"],
                "adapted_run": None,
            }
        )

    return {
        "kind": "zero_shot_vs_adapted",
        "rows": rows,
        "source_runs": source_runs,
    }


# ---------------------------------------------------------------------------
# PDF generation (dependency-free, deterministic)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Rect:
    left: float
    right: float
    bottom: float
    top: float

    @property
    def width(self) -> float:
        return self.right - self.left

    @property
    def height(self) -> float:
        return self.top - self.bottom


class _Canvas:
    def __init__(self) -> None:
        self.ops: list[str] = []

    def line(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        *,
        color: tuple[float, float, float] = _COLORS["dark"],
        width: float = 0.8,
        dash: Sequence[float] | None = None,
    ) -> None:
        r, g, b = color
        dash_text = "[" + " ".join(f"{value:.2f}" for value in dash) + "] 0 d" if dash else "[] 0 d"
        self.ops.append(
            f"{r:.3f} {g:.3f} {b:.3f} RG {width:.2f} w {dash_text} "
            f"{x1:.2f} {y1:.2f} m {x2:.2f} {y2:.2f} l S"
        )

    def polyline(
        self,
        points: Sequence[tuple[float, float]],
        *,
        color: tuple[float, float, float],
        width: float = 1.1,
        dash: Sequence[float] | None = None,
    ) -> None:
        if len(points) < 2:
            return
        r, g, b = color
        dash_text = "[" + " ".join(f"{value:.2f}" for value in dash) + "] 0 d" if dash else "[] 0 d"
        path = " ".join(
            f"{x:.2f} {y:.2f} {'m' if index == 0 else 'l'}" for index, (x, y) in enumerate(points)
        )
        self.ops.append(f"{r:.3f} {g:.3f} {b:.3f} RG {width:.2f} w {dash_text} {path} S")

    def rect(
        self,
        x: float,
        y: float,
        width: float,
        height: float,
        *,
        fill: tuple[float, float, float] | None = None,
        stroke: tuple[float, float, float] | None = None,
        line_width: float = 0.6,
    ) -> None:
        parts: list[str] = []
        if fill is not None:
            parts.append(f"{fill[0]:.3f} {fill[1]:.3f} {fill[2]:.3f} rg")
        if stroke is not None:
            parts.append(f"{stroke[0]:.3f} {stroke[1]:.3f} {stroke[2]:.3f} RG {line_width:.2f} w")
        operator = "B" if fill is not None and stroke is not None else "f" if fill else "S"
        parts.append(f"{x:.2f} {y:.2f} {width:.2f} {height:.2f} re {operator}")
        self.ops.append(" ".join(parts))

    def circle(
        self,
        cx: float,
        cy: float,
        radius: float,
        *,
        fill: tuple[float, float, float] | None = None,
        stroke: tuple[float, float, float] | None = None,
        line_width: float = 0.7,
    ) -> None:
        k = 0.5522847498 * radius
        path = (
            f"{cx + radius:.2f} {cy:.2f} m "
            f"{cx + radius:.2f} {cy + k:.2f} {cx + k:.2f} {cy + radius:.2f} "
            f"{cx:.2f} {cy + radius:.2f} c "
            f"{cx - k:.2f} {cy + radius:.2f} {cx - radius:.2f} {cy + k:.2f} "
            f"{cx - radius:.2f} {cy:.2f} c "
            f"{cx - radius:.2f} {cy - k:.2f} {cx - k:.2f} {cy - radius:.2f} "
            f"{cx:.2f} {cy - radius:.2f} c "
            f"{cx + k:.2f} {cy - radius:.2f} {cx + radius:.2f} {cy - k:.2f} "
            f"{cx + radius:.2f} {cy:.2f} c h"
        )
        parts: list[str] = []
        if fill is not None:
            parts.append(f"{fill[0]:.3f} {fill[1]:.3f} {fill[2]:.3f} rg")
        if stroke is not None:
            parts.append(f"{stroke[0]:.3f} {stroke[1]:.3f} {stroke[2]:.3f} RG {line_width:.2f} w")
        operator = "B" if fill is not None and stroke is not None else "f" if fill else "S"
        parts.append(f"{path} {operator}")
        self.ops.append(" ".join(parts))

    def triangle(
        self,
        cx: float,
        cy: float,
        size: float,
        *,
        fill: tuple[float, float, float],
        stroke: tuple[float, float, float] | None = None,
    ) -> None:
        x1, y1 = cx, cy + size
        x2, y2 = cx - size * 0.9, cy - size * 0.7
        x3, y3 = cx + size * 0.9, cy - size * 0.7
        parts = [f"{fill[0]:.3f} {fill[1]:.3f} {fill[2]:.3f} rg"]
        if stroke is not None:
            parts.append(f"{stroke[0]:.3f} {stroke[1]:.3f} {stroke[2]:.3f} RG 0.6 w")
        operator = "B" if stroke is not None else "f"
        parts.append(f"{x1:.2f} {y1:.2f} m {x2:.2f} {y2:.2f} l {x3:.2f} {y3:.2f} l h {operator}")
        self.ops.append(" ".join(parts))

    def text(
        self,
        x: float,
        y: float,
        text: str,
        *,
        size: float = 7.0,
        color: tuple[float, float, float] = _COLORS["dark"],
        bold: bool = False,
        anchor: str = "left",
    ) -> None:
        width = len(text) * size * (0.53 if bold else 0.5)
        if anchor == "center":
            x -= width / 2
        elif anchor == "right":
            x -= width
        font = "F2" if bold else "F1"
        r, g, b = color
        self.ops.append(
            f"{r:.3f} {g:.3f} {b:.3f} rg BT /{font} {size:.2f} Tf "
            f"{x:.2f} {y:.2f} Td ({_pdf_escape(text)}) Tj ET"
        )


def _pdf_escape(text: str) -> str:
    encoded = text.encode("cp1252", errors="replace")
    out: list[str] = []
    for byte in encoded:
        char = chr(byte)
        if char in "()\\":
            out.append("\\" + char)
        elif 32 <= byte < 127:
            out.append(char)
        else:
            out.append(f"\\{byte:03o}")
    return "".join(out)


def _build_pdf(
    canvas: _Canvas,
    *,
    width: float,
    height: float,
    title: str,
    source_runs: Sequence[str],
) -> bytes:
    stream = ("\n".join(canvas.ops) + "\n").encode("latin-1")
    subject = "source-runs: " + ", ".join(source_runs)
    keywords = "htrbench; provenance; " + " ".join(f"run:{run}" for run in source_runs)
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {width:.2f} {height:.2f}] "
            "/Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> /Contents 4 0 R >>"
        ).encode("latin-1"),
        b"<< /Length "
        + str(len(stream)).encode("ascii")
        + b" >>\nstream\n"
        + stream
        + b"endstream\n",
        (
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
        ).encode("latin-1"),
        (
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>"
        ).encode("latin-1"),
        (
            f"<< /Title ({_pdf_escape(title)}) /Subject ({_pdf_escape(subject)}) "
            f"/Keywords ({_pdf_escape(keywords)}) /Creator (htrbench) "
            "/Producer (htrbench figures build) >>"
        ).encode("latin-1"),
    ]
    data = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets: list[int] = []
    for index, body in enumerate(objects, start=1):
        offsets.append(len(data))
        data += f"{index} 0 obj\n".encode("ascii")
        data += body
        data += b"\nendobj\n"
    xref = len(data)
    data += f"xref\n0 {len(objects) + 1}\n".encode("ascii")
    data += b"0000000000 65535 f \n"
    for offset in offsets:
        data += f"{offset:010d} 00000 n \n".encode("ascii")
    data += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R /Info 7 0 R >>\n"
        f"startxref\n{xref}\n%%EOF\n"
    ).encode("ascii")
    return bytes(data)


_SINGLE_COLUMN_WIDTH = 252.0
_DOUBLE_COLUMN_WIDTH = 516.0
_MIN_FONT_PT = 7.0
_WIDE_FIGURE_KINDS = frozenset(
    {
        "general_metrics",
        "accuracy_cost",
        "preprocessing_effect",
        "resolution_effect",
        "zero_shot_vs_adapted",
    }
)
_METRIC_TITLES = {
    "em": "EM (%)",
    "em80": "EM@80%",
    "cer": "CER (%)",
    "wer": "WER (%)",
}
_AXIS_LABELS = {
    "preprocessing": "pré-processamento",
    "resolution": "resolução",
}


def _clean_title(title: str) -> str:
    cleaned = re.sub(r"\s*\\?#\d+", "", title)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" -—–")
    return cleaned or title


def _fmt_decimal(value: float, decimals: int = 1) -> str:
    return f"{value:.{decimals}f}".replace(".", ",")


def _fmt_int(value: int) -> str:
    return f"{value:,}".replace(",", ".")


def _fmt_pct(value: float) -> str:
    return f"{_fmt_decimal(value * 100, 1)}%"


def _fmt_metric(value: MetricValue) -> str:
    return f"{_fmt_pct(value.estimate)} ({_fmt_decimal(value.low * 100, 1)}–{_fmt_pct(value.high)})"


def _fmt_metric_compact(value: MetricValue) -> str:
    return (
        f"{_fmt_decimal(value.estimate * 100, 1)} "
        f"({_fmt_decimal(value.low * 100, 1)}–{_fmt_decimal(value.high * 100, 1)})"
    )


def _format_cost(value: float | None) -> str:
    if value is None or value <= 0:
        return "N/A"
    formatted = f"{value:,.2f}"
    return formatted.replace(",", "X").replace(".", ",").replace("X", ".")


def _fmt_tick(value: float, *, percent: bool) -> str:
    if percent:
        return _fmt_pct(value)
    if abs(value) >= 100:
        return f"{value:.0f}"
    if abs(value) >= 10:
        return _fmt_decimal(value, 1)
    return _fmt_decimal(value, 2)


def _fmt_epoch(value: float) -> str:
    if math.isclose(value, round(value)):
        return str(int(round(value)))
    return _fmt_decimal(value, 1)


def _fmt_cost_tick(value: float) -> str:
    if value >= 1000:
        return f"{value:,.0f}".replace(",", ".")
    if value >= 1:
        return f"{value:.0f}"
    return _fmt_decimal(value, 1)


def _nice_upper(values: Sequence[float], *, zero: bool = True) -> float:
    finite = [value for value in values if math.isfinite(value)]
    if not finite:
        return 1.0
    high = max(finite)
    if zero:
        return max(high * 1.12, 0.05)
    low = min(finite)
    return max(high + (high - low) * 0.15, high * 1.05, 0.01)


def _wrap_label(text: str, max_chars: int) -> list[str]:
    if max_chars <= 0:
        return [text]
    lines: list[str] = []
    for segment in text.split("\n"):
        words = segment.split()
        current = ""
        for word in words:
            candidate = word if not current else f"{current} {word}"
            if len(candidate) <= max_chars or not current:
                current = candidate
            else:
                lines.append(current)
                current = word
        if current:
            lines.append(current)
    return lines or [""]


def _draw_category_labels(
    canvas: _Canvas,
    frame: _Rect,
    centers: Sequence[float],
    labels: Sequence[str],
    *,
    max_chars: int,
    size: float = _MIN_FONT_PT,
) -> None:
    for center, label in zip(centers, labels, strict=True):
        lines = _wrap_label(label, max_chars)
        for index, line in enumerate(lines):
            canvas.text(
                center,
                frame.bottom - 10.0 - index * (size + 1.4),
                line,
                size=size,
                anchor="center",
            )


def _draw_y_axis(
    canvas: _Canvas,
    frame: _Rect,
    ymin: float,
    ymax: float,
    *,
    percent: bool = False,
    tick_count: int = 5,
) -> None:
    span = ymax - ymin
    for index in range(tick_count + 1):
        fraction = index / tick_count
        value = ymin + span * fraction
        y = frame.bottom + frame.height * fraction
        canvas.line(
            frame.left,
            y,
            frame.right,
            y,
            color=_COLORS["lightgray"],
            width=0.5,
        )
        canvas.text(
            frame.left - 4,
            y - 2.2,
            _fmt_tick(value, percent=percent),
            size=_MIN_FONT_PT,
            color=_COLORS["gray"],
            anchor="right",
        )
    canvas.line(frame.left, frame.bottom, frame.left, frame.top, width=0.9)
    canvas.line(frame.left, frame.bottom, frame.right, frame.bottom, width=0.9)


def _draw_legend(
    canvas: _Canvas,
    y: float,
    items: Sequence[tuple[str, tuple[float, float, float], str]],
    *,
    width: float,
    size: float = _MIN_FONT_PT,
) -> None:
    estimates = [size * 0.5 * len(label) + 18 for label, _, _ in items]
    total = sum(estimates) + 10 * (len(items) - 1)
    x = max(8.0, (width - total) / 2)
    for (label, color, shape), item_width in zip(items, estimates, strict=True):
        cy = y + 2.2
        if shape == "square":
            canvas.rect(x, cy - 2.5, 5, 5, fill=color)
        elif shape == "line":
            canvas.line(x, cy, x + 7, cy, color=color, width=1.2)
        else:
            canvas.circle(x + 2.5, cy, 2.5, fill=color)
        canvas.text(x + 10, y, label, size=size)
        x += item_width + 10


def _panel_title(canvas: _Canvas, frame: _Rect, title: str) -> None:
    canvas.text(frame.left, frame.top + 11.0, title, size=8.0, bold=True)


def _draw_grouped_panel(
    canvas: _Canvas,
    frame: _Rect,
    *,
    categories: Sequence[str],
    series: Sequence[tuple[str, tuple[float, float, float], Sequence[MetricValue]]],
    bar_fraction: float = 0.82,
) -> None:
    high = max(
        (max(value.estimate, value.high) for _, _, values in series for value in values),
        default=0.05,
    )
    ymax = _nice_upper([high])
    _draw_y_axis(canvas, frame, 0.0, ymax, percent=True)
    count = max(len(categories), 1)
    group_width = frame.width / count
    max_chars = max(1, int(group_width / (_MIN_FONT_PT * 0.55)))
    centers = [frame.left + group_width * (index + 0.5) for index in range(len(categories))]
    _draw_category_labels(canvas, frame, centers, categories, max_chars=max_chars)
    series_count = max(len(series), 1)
    bar_width = group_width * bar_fraction / series_count
    for category_index, center in enumerate(centers):
        group_left = center - group_width * bar_fraction / 2
        for series_index, (_, color, values) in enumerate(series):
            value = values[category_index]
            x = group_left + series_index * bar_width
            bar_height = min(max(value.estimate / ymax, 0.0), 1.0) * frame.height
            if bar_height > 0:
                canvas.rect(x, frame.bottom, bar_width * 0.86, bar_height, fill=color)
            else:
                canvas.line(
                    x,
                    frame.bottom,
                    x + bar_width * 0.86,
                    frame.bottom,
                    color=color,
                    width=0.8,
                )
            cx = x + bar_width * 0.43
            y_low = frame.bottom + min(max(value.low / ymax, 0.0), 1.0) * frame.height
            y_high = frame.bottom + min(max(value.high / ymax, 0.0), 1.0) * frame.height
            canvas.line(cx, y_low, cx, y_high, color=_COLORS["dark"], width=0.55)
            canvas.line(
                cx - 1.6,
                y_high,
                cx + 1.6,
                y_high,
                color=_COLORS["dark"],
                width=0.55,
            )
            canvas.line(
                cx - 1.6,
                y_low,
                cx + 1.6,
                y_low,
                color=_COLORS["dark"],
                width=0.55,
            )


def _target_width(spec: ArtifactSpec) -> float:
    return _DOUBLE_COLUMN_WIDTH if spec.kind in _WIDE_FIGURE_KINDS else _SINGLE_COLUMN_WIDTH


def _render_figure(spec: ArtifactSpec, data: dict[str, Any], source_runs: Sequence[str]) -> bytes:
    kind = spec.kind
    if kind == "training_curve":
        return _render_training_curve(spec, data, source_runs)
    if kind == "general_metrics":
        return _render_general_metrics(spec, data, source_runs)
    if kind == "accuracy_cost":
        return _render_accuracy_cost(spec, data, source_runs)
    if kind == "preprocessing_effect":
        return _render_axis_effect(spec, data, source_runs)
    if kind == "resolution_effect":
        return _render_axis_effect(spec, data, source_runs)
    if kind == "zero_shot_vs_adapted":
        return _render_zero_shot_vs_adapted(spec, data, source_runs)
    raise FiguresError(f"figure '{spec.id}': unsupported kind '{kind}'")


def _render_training_curve(
    spec: ArtifactSpec, data: dict[str, Any], source_runs: Sequence[str]
) -> bytes:
    history: list[dict[str, float]] = data["history"]
    width, height = _SINGLE_COLUMN_WIDTH, 240.0
    canvas = _Canvas()
    _draw_legend(
        canvas,
        height - 12.0,
        [
            ("perda de treino", _COLORS["blue"], "line"),
            ("perda de validação", _COLORS["orange"], "line"),
        ],
        width=width,
    )
    epochs = [row["epoch"] for row in history]
    losses = [row["train_loss"] for row in history] + [row["val_loss"] for row in history]
    loss_min = min(0.0, min(losses))
    loss_max = max(losses) * 1.1 if max(losses) > 0 else 1.0
    if loss_max <= loss_min:
        loss_max = loss_min + 1.0
    cer_max = _nice_upper([row["val_cer"] for row in history])
    top = height - 42.0
    bottom = 52.0
    gap = 18.0
    left_margin = 38.0
    right_margin = 10.0
    panel_width = (width - left_margin - right_margin - gap) / 2
    frame_loss = _Rect(left_margin, left_margin + panel_width, bottom, top)
    cer_left = left_margin + panel_width + gap
    frame_cer = _Rect(cer_left, cer_left + panel_width, bottom, top)
    x_min = min(epochs)
    x_max = max(epochs)

    def x_for(epoch: float, frame: _Rect) -> float:
        if x_max == x_min:
            return frame.left + frame.width / 2
        return frame.left + (epoch - x_min) / (x_max - x_min) * frame.width

    _draw_y_axis(canvas, frame_loss, loss_min, loss_max)
    _draw_y_axis(canvas, frame_cer, 0.0, cer_max, percent=True)
    _panel_title(canvas, frame_loss, "Perda")
    _panel_title(canvas, frame_cer, "CER de validação (%)")
    step = max(1.0, math.ceil((x_max - x_min) / 5)) if x_max > x_min else 1.0
    tick = x_min
    while tick <= x_max + 1e-9:
        canvas.text(
            x_for(tick, frame_loss),
            frame_loss.bottom - 10.0,
            _fmt_epoch(tick),
            size=_MIN_FONT_PT,
            anchor="center",
        )
        canvas.text(
            x_for(tick, frame_cer),
            frame_cer.bottom - 10.0,
            _fmt_epoch(tick),
            size=_MIN_FONT_PT,
            anchor="center",
        )
        tick += step
    canvas.text(
        frame_loss.left + frame_loss.width / 2,
        frame_loss.bottom - 21.0,
        "época",
        size=_MIN_FONT_PT,
        anchor="center",
    )
    canvas.text(
        frame_cer.left + frame_cer.width / 2,
        frame_cer.bottom - 21.0,
        "época",
        size=_MIN_FONT_PT,
        anchor="center",
    )
    for field, color, frame, ymin, ymax in (
        ("train_loss", _COLORS["blue"], frame_loss, loss_min, loss_max),
        ("val_loss", _COLORS["orange"], frame_loss, loss_min, loss_max),
        ("val_cer", _COLORS["green"], frame_cer, 0.0, cer_max),
    ):
        points = [
            (
                x_for(row["epoch"], frame),
                frame.bottom + (row[field] - ymin) / (ymax - ymin) * frame.height,
            )
            for row in history
        ]
        canvas.polyline(points, color=color, width=1.2)
        for x, y in points:
            canvas.circle(x, y, 1.8, fill=color)
    return _build_pdf(
        canvas,
        width=width,
        height=height,
        title=_clean_title(spec.title),
        source_runs=source_runs,
    )


def _render_general_metrics(
    spec: ArtifactSpec, data: dict[str, Any], source_runs: Sequence[str]
) -> bytes:
    rows = data["rows"]
    width, height = _DOUBLE_COLUMN_WIDTH, 420.0
    canvas = _Canvas()
    colors = {"words": _COLORS["blue"], "lines": _COLORS["orange"], "paragraphs": _COLORS["green"]}
    legend = [(LEVEL_LABELS[level], colors[level], "square") for level in LEVELS]
    _draw_legend(canvas, height - 12.0, legend, width=width)
    categories = [MODEL_LABELS[model] for model in ZERO_SHOT_MODELS]
    left_margin = 44.0
    right_margin = 12.0
    gap_x = 24.0
    gap_y = 34.0
    top = height - 44.0
    bottom = 36.0
    panel_width = (width - left_margin - right_margin - gap_x) / 2
    panel_height = (top - bottom - gap_y) / 2
    for row_index, row_metrics in enumerate((("em", "em80"), ("cer", "wer"))):
        for col_index, metric in enumerate(row_metrics):
            panel_left = left_margin + col_index * (panel_width + gap_x)
            panel_top = top - row_index * (panel_height + gap_y)
            frame = _Rect(panel_left, panel_left + panel_width, panel_top - panel_height, panel_top)
            series: list[tuple[str, tuple[float, float, float], list[MetricValue]]] = []
            for level in LEVELS:
                values = []
                for model in ZERO_SHOT_MODELS:
                    match = next(
                        item for item in rows if item["model"] == model and item["level"] == level
                    )
                    values.append(match["metrics"][metric])
                series.append((LEVEL_LABELS[level], colors[level], values))
            _draw_grouped_panel(
                canvas,
                frame,
                categories=categories,
                series=series,
                bar_fraction=0.82,
            )
            _panel_title(canvas, frame, _METRIC_TITLES[metric])
    return _build_pdf(
        canvas,
        width=width,
        height=height,
        title=_clean_title(spec.title),
        source_runs=source_runs,
    )


def _render_accuracy_cost(
    spec: ArtifactSpec, data: dict[str, Any], source_runs: Sequence[str]
) -> bytes:
    width, height = _DOUBLE_COLUMN_WIDTH, 300.0
    canvas = _Canvas()
    _draw_legend(
        canvas,
        height - 12.0,
        [
            ("zero-shot v2", _COLORS["dark"], "square"),
            ("PaddleOCR adaptado", _COLORS["blue"], "circle"),
            ("Qwen 4B adaptado", _COLORS["orange"], "circle"),
            ("Qwen 8B adaptado", _COLORS["green"], "circle"),
        ],
        width=width,
    )
    baseline_all = list(data["baseline"])
    adapted_all = list(data["adapted"])
    excluded_count = sum(
        1 for item in (*baseline_all, *adapted_all) if item["usd"] is None or item["usd"] <= 0
    )
    baseline = [item for item in baseline_all if item["usd"] is not None and item["usd"] > 0]
    adapted = [item for item in adapted_all if item["usd"] is not None and item["usd"] > 0]
    if not baseline and not adapted:
        raise FiguresError(f"figure '{spec.id}': no positive cost points for log scale")
    all_costs = [item["usd"] for item in baseline] + [item["usd"] for item in adapted]
    all_cer = [item["metrics"]["cer"].estimate for item in baseline] + [
        item["metrics"]["cer"].estimate for item in adapted
    ]
    min_log = math.floor(math.log10(min(all_costs)))
    max_log = math.ceil(math.log10(max(all_costs)))
    if min_log == max_log:
        max_log += 1
    ymax = _nice_upper(all_cer)
    left_margin = 54.0
    right_margin = 12.0
    bottom = 58.0
    top = height - 46.0
    frame = _Rect(left_margin, width - right_margin, bottom, top)
    _panel_title(canvas, frame, "CER (%, menor é melhor)")

    def x_for(usd: float) -> float:
        value = math.log10(usd)
        return frame.left + (value - min_log) / (max_log - min_log) * frame.width

    def y_for(cer: float) -> float:
        return frame.bottom + min(max(cer / ymax, 0.0), 1.0) * frame.height

    _draw_y_axis(canvas, frame, 0.0, ymax, percent=True)
    for decade in range(min_log, max_log + 1):
        x = frame.left + (decade - min_log) / (max_log - min_log) * frame.width
        canvas.line(x, frame.bottom, x, frame.top, color=_COLORS["lightgray"], width=0.5)
        canvas.text(
            x,
            frame.bottom - 11.0,
            _fmt_cost_tick(10.0**decade),
            size=_MIN_FONT_PT,
            anchor="center",
        )
    canvas.text(
        frame.left + frame.width / 2,
        frame.bottom - 23.0,
        "US$ por 1.000 páginas (escala log)",
        size=_MIN_FONT_PT,
        anchor="center",
    )
    if excluded_count:
        noun = "ponto" if excluded_count == 1 else "pontos"
        suffix = "omitido" if excluded_count == 1 else "omitidos"
        canvas.text(
            width / 2,
            6.0,
            f"{excluded_count} {noun} sem custo válido (N/A) {suffix}",
            size=_MIN_FONT_PT,
            color=_COLORS["gray"],
            anchor="center",
        )
    for point in baseline:
        x, y = x_for(point["usd"]), y_for(point["metrics"]["cer"].estimate)
        canvas.rect(x - 2.6, y - 2.6, 5.2, 5.2, fill=_COLORS["dark"])
    checkpoint_colors = {
        "paddleocr": _COLORS["blue"],
        "qwen-4b": _COLORS["orange"],
        "qwen-8b": _COLORS["green"],
    }
    for point in adapted:
        color = checkpoint_colors.get(point["checkpoint"], _COLORS["purple"])
        x, y = x_for(point["usd"]), y_for(point["metrics"]["cer"].estimate)
        canvas.circle(x, y, 2.7, fill=color)
    return _build_pdf(
        canvas,
        width=width,
        height=height,
        title=_clean_title(spec.title),
        source_runs=source_runs,
    )


def _render_axis_effect(
    spec: ArtifactSpec, data: dict[str, Any], source_runs: Sequence[str]
) -> bytes:
    rows = data["rows"]
    axis = data["axis"]
    variants = data["variants"]
    width, height = _DOUBLE_COLUMN_WIDTH, 390.0
    canvas = _Canvas()
    variant_colors = {
        "none": _COLORS["gray"],
        "basic": _COLORS["blue"],
        "complete": _COLORS["orange"],
        "low": _COLORS["gray"],
        "default": _COLORS["blue"],
        "high": _COLORS["orange"],
    }
    labels = VARIANT_LABELS if axis == "preprocessing" else RESOLUTION_LABELS
    _draw_legend(
        canvas,
        height - 12.0,
        [
            (labels.get(variant, variant), variant_colors.get(variant, _COLORS["dark"]), "square")
            for variant in variants
        ],
        width=width,
    )
    cell_keys: list[tuple[str, str]] = []
    for row in rows:
        key = (row["checkpoint"], row["level"])
        if key not in cell_keys:
            cell_keys.append(key)
    categories = [
        f"{MODEL_LABELS.get(checkpoint, checkpoint)}\n{LEVEL_LABELS.get(level, level)}"
        for checkpoint, level in cell_keys
    ]
    left_margin = 44.0
    right_margin = 12.0
    top = height - 44.0
    panel_height = 120.0
    gap = 54.0
    frame_top = _Rect(
        left_margin,
        width - right_margin,
        top - panel_height,
        top,
    )
    lower_top = top - panel_height - gap
    frame_bottom = _Rect(
        left_margin,
        width - right_margin,
        lower_top - panel_height,
        lower_top,
    )
    for frame, metric in ((frame_top, "cer"), (frame_bottom, "em80")):
        series = []
        for variant in variants:
            values: list[MetricValue] = []
            for checkpoint, level in cell_keys:
                match = next(
                    row
                    for row in rows
                    if row["checkpoint"] == checkpoint
                    and row["level"] == level
                    and row["variant"] == variant
                )
                values.append(match["metrics"][metric])
            series.append((variant, variant_colors.get(variant, _COLORS["dark"]), values))
        _draw_grouped_panel(
            canvas,
            frame,
            categories=categories,
            series=series,
            bar_fraction=0.82,
        )
        _panel_title(canvas, frame, _METRIC_TITLES[metric])
    return _build_pdf(
        canvas,
        width=width,
        height=height,
        title=_clean_title(spec.title),
        source_runs=source_runs,
    )


def _render_zero_shot_vs_adapted(
    spec: ArtifactSpec, data: dict[str, Any], source_runs: Sequence[str]
) -> bytes:
    rows = data["rows"]
    width, height = _DOUBLE_COLUMN_WIDTH, 400.0
    canvas = _Canvas()
    _draw_legend(
        canvas,
        height - 12.0,
        [
            ("zero-shot v2", _COLORS["gray"], "square"),
            ("adaptado", _COLORS["blue"], "square"),
        ],
        width=width,
    )
    categories = [_paired_category_label(row) for row in rows]
    left_margin = 44.0
    right_margin = 12.0
    top = height - 42.0
    panel_height = 125.0
    gap = 56.0
    frame_cer = _Rect(
        left_margin,
        width - right_margin,
        top - panel_height,
        top,
    )
    lower_top = top - panel_height - gap
    frame_em = _Rect(
        left_margin,
        width - right_margin,
        lower_top - panel_height,
        lower_top,
    )
    max_cer = max(
        max(
            row["baseline_metrics"]["cer"].estimate,
            row["baseline_metrics"]["cer"].high,
            *(
                [0.0]
                if row["adapted_metrics"] is None
                else [
                    row["adapted_metrics"]["cer"].estimate,
                    row["adapted_metrics"]["cer"].high,
                ]
            ),
        )
        for row in rows
    )
    max_em = max(
        max(
            row["baseline_metrics"]["em80"].estimate,
            row["baseline_metrics"]["em80"].high,
            *(
                [0.0]
                if row["adapted_metrics"] is None
                else [
                    row["adapted_metrics"]["em80"].estimate,
                    row["adapted_metrics"]["em80"].high,
                ]
            ),
        )
        for row in rows
    )
    for frame, metric, ymax in (
        (frame_cer, "cer", _nice_upper([max_cer])),
        (frame_em, "em80", _nice_upper([max_em])),
    ):
        _draw_y_axis(canvas, frame, 0.0, ymax, percent=True)
        _panel_title(canvas, frame, _METRIC_TITLES[metric])
        count = max(len(rows), 1)
        group_width = frame.width / count
        bar_width = group_width * 0.34
        max_chars = max(1, int(group_width / (_MIN_FONT_PT * 0.55)))
        centers = [frame.left + group_width * (index + 0.5) for index in range(len(rows))]
        _draw_category_labels(canvas, frame, centers, categories, max_chars=max_chars)
        for index, row in enumerate(rows):
            center = centers[index]
            baseline = row["baseline_metrics"][metric]
            adapted = None if row["adapted_metrics"] is None else row["adapted_metrics"][metric]
            for offset, value, color in (
                (-bar_width * 0.55, baseline, _COLORS["gray"]),
                (bar_width * 0.55, adapted, _COLORS["blue"]),
            ):
                if value is None:
                    canvas.text(
                        center + offset,
                        frame.bottom + 5.0,
                        "N/A",
                        size=_MIN_FONT_PT,
                        color=_COLORS["gray"],
                        anchor="center",
                    )
                    continue
                x = center + offset - bar_width / 2
                bar_height = min(max(value.estimate / ymax, 0.0), 1.0) * frame.height
                if bar_height > 0:
                    canvas.rect(x, frame.bottom, bar_width, bar_height, fill=color)
                else:
                    canvas.line(
                        x,
                        frame.bottom,
                        x + bar_width,
                        frame.bottom,
                        color=color,
                        width=0.8,
                    )
                y_low = frame.bottom + min(max(value.low / ymax, 0.0), 1.0) * frame.height
                y_high = frame.bottom + min(max(value.high / ymax, 0.0), 1.0) * frame.height
                cx = x + bar_width / 2
                canvas.line(cx, y_low, cx, y_high, color=_COLORS["dark"], width=0.5)
                canvas.line(
                    cx - 1.4,
                    y_high,
                    cx + 1.4,
                    y_high,
                    color=_COLORS["dark"],
                    width=0.5,
                )
                canvas.line(
                    cx - 1.4,
                    y_low,
                    cx + 1.4,
                    y_low,
                    color=_COLORS["dark"],
                    width=0.5,
                )
    return _build_pdf(
        canvas,
        width=width,
        height=height,
        title=_clean_title(spec.title),
        source_runs=source_runs,
    )


def _paired_category_label(row: Mapping[str, Any]) -> str:
    family = str(row["model"])
    label = MODEL_LABELS.get(family, str(row["label"]))
    track = str(row["track"])
    level = LEVEL_LABELS.get(str(row["level"]), str(row["level"]))
    return f"{label}\n{track}\n{level}"


# ---------------------------------------------------------------------------
# LaTeX generation
# ---------------------------------------------------------------------------


def _tex(value: object) -> str:
    text = str(value)
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(char, char) for char in text)


def _sample_values(data: Mapping[str, Any]) -> list[int]:
    values: list[int] = []
    rows = data.get("rows")
    if isinstance(rows, list):
        for row in rows:
            if not isinstance(row, Mapping):
                continue
            for key in ("samples", "baseline_samples"):
                value = row.get(key)
                if _is_number(value):
                    values.append(int(round(float(cast("int | float", value)))))
    for key in ("baseline", "adapted"):
        items = data.get(key)
        if isinstance(items, list):
            for item in items:
                if not isinstance(item, Mapping):
                    continue
                value = item.get("samples")
                if _is_number(value):
                    values.append(int(round(float(cast("int | float", value)))))
    return values


def _n_phrase(data: Mapping[str, Any]) -> str:
    values = _sample_values(data)
    if not values:
        return "n = 1"
    low, high = min(values), max(values)
    if low == high:
        return f"n = {_fmt_int(low)}"
    return f"n = {_fmt_int(low)} a {_fmt_int(high)}"


def _training_n_phrase(data: Mapping[str, Any]) -> str:
    samples = data.get("samples")
    if _is_number(samples) and int(cast("int | float", samples)) > 0:
        count = int(cast("int | float", samples))
        return f"n = {_fmt_int(count)} recortes de linha"
    epochs = len(data["history"])
    noun = "época" if epochs == 1 else "épocas"
    return f"n = {epochs} {noun}"


def _caption(spec: ArtifactSpec, data: Mapping[str, Any], label: str) -> str:
    title = _clean_title(spec.title).rstrip(".")
    kind = spec.kind
    is_table = label == "table"
    if kind == "training_curve":
        shown = (
            "Perda de treino e de validação e CER de validação por época; "
            "IC 95% não se aplica a curvas de treino"
        )
        n_phrase = _training_n_phrase(data)
    elif kind == "general_metrics":
        if is_table:
            shown = (
                "Valores em percentual de EM, EM@80%, CER e WER por modelo e nível, "
                "com IC 95% por cluster bootstrap na página"
            )
        else:
            shown = (
                "Barras agrupadas por modelo e nível para EM, EM@80%, CER e WER; "
                "barras = estimativa pontual e hastes = IC 95% por cluster bootstrap na página"
            )
        n_phrase = _n_phrase(data)
    elif kind == "accuracy_cost":
        if is_table:
            shown = (
                "CER e EM@80% em percentual com IC 95% por cluster bootstrap e custo em "
                "US$ por 1.000 páginas"
            )
        else:
            shown = (
                "CER (menor é melhor) em função do custo em US$ por 1.000 páginas, em escala "
                "logarítmica; IC 95% por cluster bootstrap na página e pontos sem custo válido "
                "omitidos e indicados"
            )
        n_phrase = _n_phrase(data)
    elif kind == "preprocessing_effect":
        axis_label = _AXIS_LABELS["preprocessing"]
        if is_table:
            shown = (
                f"Variantes de {axis_label} por modelo e nível, com CER e EM@80% em percentual "
                "e IC 95% por cluster bootstrap na página"
            )
        else:
            shown = (
                f"Efeito das variantes de {axis_label} sobre CER e EM@80% por modelo e nível; "
                "barras = estimativa e hastes = IC 95% por cluster bootstrap na página"
            )
        n_phrase = _n_phrase(data)
    elif kind == "resolution_effect":
        axis_label = _AXIS_LABELS["resolution"]
        if is_table:
            shown = (
                f"Níveis de {axis_label} por modelo e nível, com CER e EM@80% em percentual "
                "e IC 95% por cluster bootstrap na página"
            )
        else:
            shown = (
                f"Efeito dos níveis de {axis_label} sobre CER e EM@80% por modelo e nível; "
                "barras = estimativa e hastes = IC 95% por cluster bootstrap na página"
            )
        n_phrase = _n_phrase(data)
    elif kind == "zero_shot_vs_adapted":
        if is_table:
            shown = (
                "Comparação entre zero-shot v2 e adaptado por modelo e nível, com valores em "
                "percentual e IC 95% por cluster bootstrap na página; células não aplicáveis "
                "aparecem como --"
            )
        else:
            shown = (
                "Comparação entre zero-shot v2 e adaptado por modelo e nível para CER e EM@80%; "
                "barras = estimativa e hastes = IC 95% por cluster bootstrap na página; "
                "células não aplicáveis aparecem como N/A"
            )
        n_phrase = _n_phrase(data)
    else:
        shown = "Valores com IC 95% por cluster bootstrap na página"
        n_phrase = _n_phrase(data)
    return f"{title}. {shown}; {n_phrase}."


def _source_comment(source_runs: Sequence[str]) -> list[str]:
    return [
        "% Generated by `htrbench figures build` (do not edit).",
        "% source-runs: " + ", ".join(source_runs),
    ]


def _render_figure_wrapper(
    spec: ArtifactSpec, data: Mapping[str, Any], source_runs: Sequence[str]
) -> str:
    wide = spec.kind in _WIDE_FIGURE_KINDS
    environment = "figure*" if wide else "figure"
    width_option = r"\textwidth" if wide else r"\linewidth"
    caption = _caption(spec, data, "figure")
    lines = [
        *_source_comment(source_runs),
        f"% figure-id: {spec.id}",
        f"\\begin{{{environment}}}[t]",
        "\\centering",
        f"\\includegraphics[width={width_option}]{{figures/{spec.id}.pdf}}",
        f"\\caption{{{_tex(caption)}}}",
        f"\\label{{fig:{spec.id}}}",
        f"\\end{{{environment}}}",
        "",
    ]
    return "\n".join(lines)


def _render_table(spec: ArtifactSpec, data: dict[str, Any], source_runs: Sequence[str]) -> str:
    kind = spec.kind
    if kind == "general_metrics":
        return _render_general_metrics_table(spec, data, source_runs)
    if kind == "accuracy_cost":
        return _render_accuracy_cost_table(spec, data, source_runs)
    if kind == "preprocessing_effect":
        return _render_axis_effect_table(spec, data, source_runs)
    if kind == "resolution_effect":
        return _render_axis_effect_table(spec, data, source_runs)
    if kind == "zero_shot_vs_adapted":
        return _render_zero_shot_vs_adapted_table(spec, data, source_runs)
    if kind == "training_curve":
        return _render_training_curve_table(spec, data, source_runs)
    raise FiguresError(f"table '{spec.id}': unsupported kind '{kind}'")


def _render_general_metrics_table(
    spec: ArtifactSpec, data: dict[str, Any], source_runs: Sequence[str]
) -> str:
    caption = _caption(spec, data, "table")
    lines = [
        *_source_comment(source_runs),
        "\\begin{table*}[t]",
        "\\centering",
        f"\\caption{{{_tex(caption)}}}",
        f"\\label{{tab:{spec.id}}}",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{3pt}",
        "\\begin{tabular}{llrllll}",
        "\\hline",
        "Modelo & Nível & $n$ & EM (IC 95\\%) & EM@80\\% (IC 95\\%) & CER (IC 95\\%) & "
        "WER (IC 95\\%) \\\\",
        "\\hline",
    ]
    for row in data["rows"]:
        metrics = row["metrics"]
        lines.append(
            f"{_tex(MODEL_LABELS[row['model']])} & {_tex(LEVEL_LABELS[row['level']])} & "
            f"{int(row['samples'])} & {_tex(_fmt_metric(metrics['em']))} & "
            f"{_tex(_fmt_metric(metrics['em80']))} & {_tex(_fmt_metric(metrics['cer']))} & "
            f"{_tex(_fmt_metric(metrics['wer']))} \\\\ % source-runs: {row['run']}"
        )
    lines.extend(["\\hline", "\\end{tabular}", "\\end{table*}", ""])
    return "\n".join(lines)


def _render_accuracy_cost_table(
    spec: ArtifactSpec, data: dict[str, Any], source_runs: Sequence[str]
) -> str:
    caption = _caption(spec, data, "table")
    lines = [
        *_source_comment(source_runs),
        "\\begin{table*}[t]",
        "\\centering",
        f"\\caption{{{_tex(caption)}}}",
        f"\\label{{tab:{spec.id}}}",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{1.5pt}",
        "\\begin{tabular}{lllrlll}",
        "\\hline",
        "Modelo / condição & Nível & $n$ & CER & EM@80\\% & US\\$ \\\\",
        "\\hline",
    ]
    for point in data["baseline"]:
        metrics = point["metrics"]
        condition = f"{MODEL_LABELS[point['model']]} (zero-shot v2)"
        lines.append(
            f"{_tex(condition)} & {_tex(LEVEL_LABELS[point['level']])} & "
            f"{int(point['samples'])} & {_tex(_fmt_metric(metrics['cer']))} & "
            f"{_tex(_fmt_metric(metrics['em80']))} & {_format_cost(point['usd'])} \\\\"
            f" % source-runs: {point['run']}"
        )
    for point in data["adapted"]:
        metrics = point["metrics"]
        axis_label = _AXIS_LABELS.get(str(point["axis"]), str(point["axis"]))
        if point["axis"] == "preprocessing":
            adjustment = VARIANT_LABELS.get(str(point["variant"]), str(point["variant"]))
        else:
            adjustment = RESOLUTION_LABELS.get(str(point["resolution"]), str(point["resolution"]))
        condition = (
            f"{MODEL_LABELS.get(point['checkpoint'], point['checkpoint'])} — "
            f"{axis_label}: {adjustment}"
        )
        lines.append(
            f"{_tex(condition)} & "
            f"{_tex(LEVEL_LABELS.get(point['level'], point['level']))} & "
            f"{int(point['samples'])} & {_tex(_fmt_metric(metrics['cer']))} & "
            f"{_tex(_fmt_metric(metrics['em80']))} & {_format_cost(point['usd'])} \\\\"
            f" % source-runs: {point['run']}"
        )
    lines.extend(["\\hline", "\\end{tabular}", "\\end{table*}", ""])
    return "\n".join(lines)


def _render_axis_effect_table(
    spec: ArtifactSpec, data: dict[str, Any], source_runs: Sequence[str]
) -> str:
    axis = data["axis"]
    header_variant = "Variante" if axis == "preprocessing" else "Resolução"
    labels = VARIANT_LABELS if axis == "preprocessing" else RESOLUTION_LABELS
    caption = _caption(spec, data, "table")
    lines = [
        *_source_comment(source_runs),
        "\\begin{table*}[t]",
        "\\centering",
        f"\\caption{{{_tex(caption)}}}",
        f"\\label{{tab:{spec.id}}}",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{1.5pt}",
        "\\begin{tabular}{lllrll}",
        "\\hline",
        f"Modelo & Nível & {header_variant} & $n$ & CER & EM@80\\% \\\\",
        "\\hline",
    ]
    for row in data["rows"]:
        metrics = row["metrics"]
        lines.append(
            f"{_tex(MODEL_LABELS.get(row['checkpoint'], row['checkpoint']))} & "
            f"{_tex(LEVEL_LABELS.get(row['level'], row['level']))} & "
            f"{_tex(labels.get(row['variant'], row['variant']))} & "
            f"{int(row['samples'])} & {_tex(_fmt_metric(metrics['cer']))} & "
            f"{_tex(_fmt_metric(metrics['em80']))} \\\\"
            f" % source-runs: {row['run']}"
        )
    lines.extend(["\\hline", "\\end{tabular}", "\\end{table*}", ""])
    return "\n".join(lines)


def _table_metric_header(name: str, track: str) -> str:
    return f"\\begin{{tabular}}[b]{{@{{}}c@{{}}}}{name}\\\\{track}\\\\(IC 95\\%)\\end{{tabular}}"


def _render_zero_shot_vs_adapted_table(
    spec: ArtifactSpec, data: dict[str, Any], source_runs: Sequence[str]
) -> str:
    caption = _caption(spec, data, "table")
    lines = [
        *_source_comment(source_runs),
        "\\begin{table*}[t]",
        "\\centering",
        f"\\caption{{{_tex(caption)}}}",
        f"\\label{{tab:{spec.id}}}",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{1.5pt}",
        "\\begin{tabular}{llrllllll}",
        "\\hline",
        "Modelo & Nível & $n$ & "
        + _table_metric_header("CER (\\%)", "zero-shot")
        + " & "
        + _table_metric_header("CER (\\%)", "adaptado")
        + " & "
        + _table_metric_header("EM@80\\% (\\%)", "zero-shot")
        + " & "
        + _table_metric_header("EM@80\\% (\\%)", "adaptado")
        + " & "
        + _table_metric_header("EM (\\%)", "zero-shot")
        + " & "
        + _table_metric_header("EM (\\%)", "adaptado")
        + " \\\\",
        "\\hline",
    ]
    for row in data["rows"]:
        base = row["baseline_metrics"]
        adapted = row["adapted_metrics"]
        adapted_text = {
            name: "--" if adapted is None else _tex(_fmt_metric_compact(adapted[name]))
            for name in ("cer", "em80", "em")
        }
        model_block = (
            "\\begin{tabular}[c]{@{}l@{}}"
            f"{_tex(MODEL_LABELS.get(row['model'], row['label']))}\\\\"
            f"{_tex(row['track'])}"
            "\\end{tabular}"
        )
        lines.append(
            f"{model_block} & "
            f"{_tex(LEVEL_LABELS.get(row['level'], row['level']))} & {int(row['samples'])} & "
            f"{_tex(_fmt_metric_compact(base['cer']))} & {adapted_text['cer']} & "
            f"{_tex(_fmt_metric_compact(base['em80']))} & {adapted_text['em80']} & "
            f"{_tex(_fmt_metric_compact(base['em']))} & {adapted_text['em']} \\\\"
            f" % source-runs: {row['baseline_run']}, {row['adapted_run'] or 'none'}"
        )
    lines.extend(["\\hline", "\\end{tabular}", "\\end{table*}", ""])
    return "\n".join(lines)


def _render_training_curve_table(
    spec: ArtifactSpec, data: dict[str, Any], source_runs: Sequence[str]
) -> str:
    caption = _caption(spec, data, "table")
    lines = [
        *_source_comment(source_runs),
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{{_tex(caption)}}}",
        f"\\label{{tab:{spec.id}}}",
        "\\small",
        "\\begin{tabular}{rrrr}",
        "\\hline",
        "Época & Perda de treino & Perda de validação & CER de validação (\\%) \\\\",
        "\\hline",
    ]
    for row in data["history"]:
        lines.append(
            f"{_fmt_epoch(row['epoch'])} & {_fmt_decimal(row['train_loss'], 4)} & "
            f"{_fmt_decimal(row['val_loss'], 4)} & {_fmt_pct(row['val_cer'])} \\\\"
            f" % source-runs: {data['run']}"
        )
    lines.extend(["\\hline", "\\end{tabular}", "\\end{table}", ""])
    return "\n".join(lines)


__all__ = [
    "ArtifactSpec",
    "BuildResult",
    "Catalog",
    "FiguresError",
    "build_artifacts",
    "load_catalog",
]
