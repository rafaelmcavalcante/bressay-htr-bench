"""Metrics, confidence intervals and paired comparison for HTR predictions."""

from __future__ import annotations

import csv
import json
import math
import random
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jiwer
import Levenshtein
import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]

from htrbench.dataset import _write_text_atomic


class MetricsError(Exception):
    """Raised when metrics cannot be computed from the given inputs."""


@dataclass(frozen=True)
class SampleMetrics:
    """Metrics for one reference/prediction pair."""

    em: float
    em80: float
    cer: float
    wer: float
    levenshtein: int
    similarity: float
    has_illegible: bool = False


@dataclass(frozen=True)
class PairedResult:
    """Outcome of a paired bootstrap comparison."""

    estimate: float
    ci_low: float
    ci_high: float
    p_value: float
    indistinguishable: bool


@dataclass(frozen=True)
class MetricsResult:
    """Outcome of a successful ``metrics`` run."""

    evaluated: int
    discarded: int
    output: Path


@dataclass(frozen=True)
class _Prediction:
    sample_id: str
    page: str
    reference: str
    prediction: str


_REFERENCE_ALIASES = ("reference", "gabarito", "referencia")
_PREDICTION_ALIASES = ("prediction", "predicao")
_PAGE_ALIASES = ("page", "pagina")
_SAMPLE_ID_ALIASES = ("sample_id", "arquivo", "file", "id")
_METRIC_KEYS = ("em", "em80", "cer", "wer", "levenshtein", "similarity")


_ILLEGIBLE = re.compile(r"@@\?*@@")
_SUPERSCRIPT_INSERTION = re.compile(r"##([^#\n]*?)##")
_SUBSCRIPT_INSERTION = re.compile(r"\$\$([^$\n]*?)\$\$")
_STRIKETHROUGH = re.compile(r"--.*?--")
_LOOSE_MARKUP = re.compile(r"##|\$\$|--+")


def _normalize_line(line: str) -> str:
    """Apply the BRESSAY cleanup to a single line (markup is line-bounded)."""
    line = _SUPERSCRIPT_INSERTION.sub(r"\1", line)
    line = _SUBSCRIPT_INSERTION.sub(r"\1", line)
    line = _STRIKETHROUGH.sub(" ", line)
    line = _ILLEGIBLE.sub(" ", line)
    line = _LOOSE_MARKUP.sub(" ", line)
    return line


def clean_artifacts(text: str) -> str:
    """Remove the BRESSAY annotation artifacts, preserving case and punctuation."""
    return "\n".join(_normalize_line(line) for line in text.splitlines())


def normalize_text(text: str) -> str:
    """Apply the BRESSAY annotation cleanup to a transcription."""
    return " ".join(clean_artifacts(text).split()).lower()


def dehyphenate_paragraph(text: str) -> str:
    """Join words split by a hyphen at a line break, the BRESSAY paragraph rule."""
    return re.sub(r"(\w)-[ \t]*\r?\n[ \t]*", r"\1", text)


def normalize_paragraph_text(text: str) -> str:
    """Apply the annotation cleanup plus BRESSAY paragraph dehyphenation."""
    return normalize_text(dehyphenate_paragraph(text))


def score(reference: str, prediction: str, *, paragraph: bool = False) -> SampleMetrics:
    """Score one pair after applying the annotation cleanup.

    ``paragraph=True`` also dehyphenates words split by a line break, the
    BRESSAY paragraph convention; word and line scoring stays unchanged.
    """
    normalizer = normalize_paragraph_text if paragraph else normalize_text
    cleaned_reference = normalizer(reference)
    cleaned_prediction = normalizer(prediction)
    has_illegible = _ILLEGIBLE.search(reference) is not None

    if not cleaned_reference and not cleaned_prediction:
        return SampleMetrics(
            em=1.0,
            em80=1.0,
            cer=0.0,
            wer=0.0,
            levenshtein=0,
            similarity=1.0,
            has_illegible=has_illegible,
        )

    if not cleaned_reference or not cleaned_prediction:
        longest = max(len(cleaned_reference), len(cleaned_prediction))
        return SampleMetrics(
            em=0.0,
            em80=0.0,
            cer=1.0,
            wer=1.0,
            levenshtein=longest,
            similarity=0.0,
            has_illegible=has_illegible,
        )

    similarity = float(Levenshtein.ratio(cleaned_reference, cleaned_prediction))
    return SampleMetrics(
        em=1.0 if cleaned_reference == cleaned_prediction else 0.0,
        em80=1.0 if similarity >= 0.80 else 0.0,
        cer=float(jiwer.cer(cleaned_reference, cleaned_prediction)),
        wer=float(jiwer.wer(cleaned_reference, cleaned_prediction)),
        levenshtein=int(Levenshtein.distance(cleaned_reference, cleaned_prediction)),
        similarity=similarity,
        has_illegible=has_illegible,
    )


def cluster_bootstrap_ci(
    values: Sequence[float],
    pages: Sequence[str],
    *,
    seed: int,
    resamples: int,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Return the percentile CI resampling whole pages with replacement."""
    if len(values) != len(pages):
        raise MetricsError("values and pages must have the same length")
    if not values:
        raise MetricsError("cannot bootstrap an empty sample")
    _validate_bootstrap_args(resamples, confidence)

    grouped: dict[str, list[float]] = {}
    for value, page in zip(values, pages, strict=True):
        grouped.setdefault(page, []).append(float(value))

    page_ids = list(grouped)
    rng = random.Random(seed)
    replicates: list[float] = []
    for _ in range(resamples):
        sampled: list[float] = []
        for _page in range(len(page_ids)):
            sampled.extend(grouped[rng.choice(page_ids)])
        replicates.append(sum(sampled) / len(sampled))

    alpha = (1.0 - confidence) / 2.0
    return _percentile(replicates, alpha), _percentile(replicates, 1.0 - alpha)


def naive_bootstrap_ci(
    values: Sequence[float],
    *,
    seed: int,
    resamples: int,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Return the percentile CI resampling individual values with replacement."""
    if not values:
        raise MetricsError("cannot bootstrap an empty sample")
    _validate_bootstrap_args(resamples, confidence)

    population = [float(value) for value in values]
    rng = random.Random(seed)
    replicates: list[float] = []
    for _ in range(resamples):
        sampled = [rng.choice(population) for _ in range(len(population))]
        replicates.append(sum(sampled) / len(sampled))

    alpha = (1.0 - confidence) / 2.0
    return _percentile(replicates, alpha), _percentile(replicates, 1.0 - alpha)


def paired_bootstrap(
    differences: Sequence[float],
    *,
    seed: int,
    resamples: int,
    alpha: float = 0.05,
) -> PairedResult:
    """Test whether the mean paired difference is distinguishable from zero."""
    if not differences:
        raise MetricsError("cannot test an empty set of differences")
    if resamples <= 0:
        raise MetricsError("resamples must be positive")
    if not 0.0 < alpha < 1.0:
        raise MetricsError("alpha must be between 0 and 1")

    population = [float(value) for value in differences]
    estimate = sum(population) / len(population)

    rng = random.Random(seed)
    replicates: list[float] = []
    for _ in range(resamples):
        sampled = [rng.choice(population) for _ in range(len(population))]
        replicates.append(sum(sampled) / len(sampled))

    lower = _percentile(replicates, alpha / 2.0)
    upper = _percentile(replicates, 1.0 - alpha / 2.0)
    not_above = sum(1 for value in replicates if value <= 0.0) / len(replicates)
    not_below = sum(1 for value in replicates if value >= 0.0) / len(replicates)
    p_value = min(1.0, 2.0 * min(not_above, not_below))

    return PairedResult(
        estimate=estimate,
        ci_low=lower,
        ci_high=upper,
        p_value=p_value,
        indistinguishable=p_value >= alpha,
    )


def run_metrics(
    predictions_path: str | Path,
    output_dir: str | Path,
    *,
    compare_path: str | Path | None = None,
    seed: int = 42,
    resamples: int = 2000,
    level: str | None = None,
) -> MetricsResult:
    """Score a prediction CSV or parquet and write the manifest.

    An optional second predictions file is compared with a paired bootstrap.
    ``level="paragraphs"`` and ``level="pages"`` score with the BRESSAY
    paragraph dehyphenation, including in the paired comparison; words, lines
    and ``None`` keep the plain rule.
    """
    if resamples <= 0:
        raise MetricsError("resamples must be positive")

    paragraph = level in ("paragraphs", "pages")
    predictions = Path(predictions_path)
    records = _load_predictions(predictions)
    total = len(records)
    evaluated = [record for record in records if normalize_text(record.reference)]
    discarded = total - len(evaluated)
    if not evaluated:
        raise MetricsError(
            "no evaluable samples: every reference is empty after annotation cleanup "
            f"({discarded} discarded)"
        )

    scored = [
        score(record.reference, record.prediction, paragraph=paragraph) for record in evaluated
    ]
    pages = [record.page for record in evaluated]

    manifest_metrics = _metric_blocks(scored, pages, seed=seed, resamples=resamples)
    no_illegible_pairs = [
        (record, metrics)
        for record, metrics in zip(evaluated, scored, strict=True)
        if not metrics.has_illegible
    ]
    strata: dict[str, Any] = {
        "all": {"samples": len(evaluated), "metrics": manifest_metrics},
        "no_illegible": {
            "samples": len(no_illegible_pairs),
            "metrics": (
                _metric_blocks(
                    [metrics for _record, metrics in no_illegible_pairs],
                    [record.page for record, _metrics in no_illegible_pairs],
                    seed=seed,
                    resamples=resamples,
                )
                if no_illegible_pairs
                else None
            ),
        },
    }

    paired: dict[str, Any] | None = None
    if compare_path is not None:
        paired = _paired_comparison(
            Path(compare_path),
            evaluated,
            seed=seed,
            resamples=resamples,
            paragraph=paragraph,
        )

    output = Path(output_dir)
    manifest: dict[str, Any] = {
        "command": "metrics",
        "seed": seed,
        "resamples": resamples,
        "bootstrap": "cluster_page",
        "level": level,
        "predictions": str(predictions.resolve()),
        "compare": str(Path(compare_path).resolve()) if compare_path is not None else None,
        "counts": {
            "total": total,
            "evaluated": len(evaluated),
            "discarded_empty_reference": discarded,
        },
        "metrics": manifest_metrics,
        "strata": strata,
        "paired": paired,
    }
    _write_text_atomic(
        output / "manifest.json",
        json.dumps(manifest, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True) + "\n",
    )
    return MetricsResult(evaluated=len(evaluated), discarded=discarded, output=output)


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


def _paired_comparison(
    compare_path: Path,
    evaluated: Sequence[_Prediction],
    *,
    seed: int,
    resamples: int,
    paragraph: bool = False,
) -> dict[str, Any]:
    compare_records = _load_predictions(compare_path)
    compare_em = {
        record.sample_id: score(record.reference, record.prediction, paragraph=paragraph).em
        for record in compare_records
        if normalize_text(record.reference)
    }
    primary_ids = {record.sample_id for record in evaluated}
    compare_ids = set(compare_em)
    if primary_ids != compare_ids:
        missing = sorted(primary_ids - compare_ids)
        extra = sorted(compare_ids - primary_ids)
        details: list[str] = []
        if missing:
            details.append(f"{len(missing)} missing from compare file: {_preview_ids(missing)}")
        if extra:
            details.append(f"{len(extra)} not present in primary file: {_preview_ids(extra)}")
        raise MetricsError("prediction files do not match by sample id: " + "; ".join(details))

    differences = [
        compare_em[record.sample_id]
        - score(record.reference, record.prediction, paragraph=paragraph).em
        for record in evaluated
    ]

    result = paired_bootstrap(differences, seed=seed, resamples=resamples, alpha=0.05)
    return {
        "metric": "em",
        "samples": len(differences),
        "estimate": result.estimate,
        "ci95": [result.ci_low, result.ci_high],
        "p_value": result.p_value,
        "indistinguishable": result.indistinguishable,
    }


def _load_predictions(path: Path) -> list[_Prediction]:
    try:
        is_file = path.is_file()
    except OSError as exc:
        raise MetricsError(f"cannot read predictions: {exc.strerror or exc}") from exc
    if not is_file:
        raise MetricsError(f"predictions file not found: '{path}'")

    if path.suffix.lower() == ".parquet":
        records = _load_parquet_predictions(path)
    else:
        records = _load_csv_predictions(path)

    seen: dict[str, int] = {}
    for record in records:
        seen[record.sample_id] = seen.get(record.sample_id, 0) + 1
    duplicates = {sample_id: count for sample_id, count in seen.items() if count > 1}
    if duplicates:
        sample_id, count = next(iter(duplicates.items()))
        raise MetricsError(
            f"duplicate sample id in predictions file '{path}': '{sample_id}' appears {count} times"
        )
    return records


def _load_csv_predictions(path: Path) -> list[_Prediction]:
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                raise MetricsError(f"predictions file has no header: '{path}'")
            columns = _columns_from_names(reader.fieldnames)
            return _records_from_rows(columns, reader)
    except OSError as exc:
        raise MetricsError(f"cannot read predictions: {exc.strerror or exc}") from exc


def _load_parquet_predictions(path: Path) -> list[_Prediction]:
    try:
        table = pq.read_table(path)
    except (OSError, pa.ArrowException) as exc:
        raise MetricsError(f"cannot read predictions: {exc}") from exc
    columns = _columns_from_names(table.column_names)
    rows = [
        {name: _string_cell(row.get(name)) for name in table.column_names}
        for row in table.to_pylist()
    ]
    return _records_from_rows(columns, rows)


def _columns_from_names(names: Iterable[str | None]) -> dict[str, str]:
    columns: dict[str, str] = {}
    for name in names:
        if name and name.strip():
            columns[name.strip().lower()] = name
    return columns


def _records_from_rows(
    columns: Mapping[str, str],
    rows: Iterable[Mapping[str, str | None]],
) -> list[_Prediction]:
    reference_column = _require_column(columns, _REFERENCE_ALIASES, "reference")
    prediction_column = _require_column(columns, _PREDICTION_ALIASES, "prediction")
    page_column = _optional_column(columns, _PAGE_ALIASES)
    sample_column = _optional_column(columns, _SAMPLE_ID_ALIASES)

    records: list[_Prediction] = []
    for index, row in enumerate(rows):
        sample_id = _cell(row, sample_column) or str(index)
        page = _cell(row, page_column) or _page_from_sample_id(sample_id)
        records.append(
            _Prediction(
                sample_id=sample_id,
                page=page,
                reference=_cell(row, reference_column),
                prediction=_cell(row, prediction_column),
            )
        )
    return records


def _string_cell(value: Any) -> str:
    if value is None:
        return ""
    return str(value)


def _preview_ids(sample_ids: Sequence[str], limit: int = 10) -> str:
    preview = ", ".join(sample_ids[:limit])
    if len(sample_ids) > limit:
        preview += f", ... ({len(sample_ids)} total)"
    return preview


def _require_column(columns: Mapping[str, str], aliases: Sequence[str], label: str) -> str:
    column = _optional_column(columns, aliases)
    if column is None:
        accepted = ", ".join(aliases)
        raise MetricsError(
            f"predictions file is missing a {label} column (accepted aliases: {accepted})"
        )
    return column


def _optional_column(columns: Mapping[str, str], aliases: Sequence[str]) -> str | None:
    for alias in aliases:
        if alias in columns:
            return columns[alias]
    return None


def _cell(row: Mapping[str, str | None], column: str | None) -> str:
    if column is None:
        return ""
    return row.get(column) or ""


def _page_from_sample_id(sample_id: str) -> str:
    stem = Path(sample_id.replace("\\", "/")).stem
    parts = stem.split("-")
    return "-".join(parts[:2]) if len(parts) >= 2 else stem


def _validate_bootstrap_args(resamples: int, confidence: float) -> None:
    if resamples <= 0:
        raise MetricsError("resamples must be positive")
    if not 0.0 < confidence < 1.0:
        raise MetricsError("confidence must be between 0 and 1")


def _percentile(values: Sequence[float], quantile: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * weight


__all__ = [
    "MetricsError",
    "MetricsResult",
    "PairedResult",
    "SampleMetrics",
    "clean_artifacts",
    "cluster_bootstrap_ci",
    "dehyphenate_paragraph",
    "naive_bootstrap_ci",
    "normalize_paragraph_text",
    "normalize_text",
    "paired_bootstrap",
    "run_metrics",
    "score",
]
