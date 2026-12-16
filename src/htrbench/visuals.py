"""Deterministic visual figures with BRESSAY crops and qualitative predictions."""

from __future__ import annotations

import hashlib
import json
import re
import zlib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import cv2
import pyarrow.parquet as pq  # type: ignore[import-untyped]

from htrbench.metrics import SampleMetrics, normalize_text, score

DEFAULT_SEED = 42
DEFAULT_OUTPUT = Path("paper/generated/visuals")
LEVEL_ORDER = ("words", "lines", "paragraphs", "pages")
LEVEL_TITLES = {
    "words": "Palavras",
    "lines": "Linhas",
    "paragraphs": "Parágrafos",
    "pages": "Página",
}
QWEN_RUN = "zs-v2-qwen-8b-lines-gpu"
PADDLE_RUN = "zs-v2-paddleocr-lines-gpu"
LICENSE_POLICIES = ("auto", "restrictive")

BRESSAY_TERMS_AUDIT: dict[str, Any] = {
    "dataset": "BRESSAY",
    "source": "BRESSAY README.md - Terms of Usage",
    "source_sha256": "1301f45054cb4c1f311456f767b021cbe02652aba9342664b108706d03c287af",
    "checked_on": "2026-12-16",
    "terms": (
        "The BRESSAY dataset may be used for non-commercial research and teaching "
        "purposes only. If you are publishing scientific work based on the BRESSAY "
        "dataset, we request you to include a reference to our paper:"
    ),
    "verdict": "allowed_noncommercial_with_citation",
    "image_reproduction": (
        "recortes mínimos embutidos nos PDFs gerados; sem redistribuir o dataset"
    ),
    "citations": [
        (
            "Neto, A.F.S., Bezerra, B.L.D., Araujo, S.S., Souza, W.M.A.S., Alves, K.F., "
            "Oliveira, M.F., Lins, S.V.S., Hazin, H.J.F., Rocha, P.H.V., Toselli, A.H.: "
            "BRESSAY: A Brazilian Portuguese Dataset for Offline Handwritten Text "
            "Recognition. ICDAR, Springer (2024)."
        ),
        (
            "Neto, A.F.S., Bezerra, B.L.D., Araujo, S.S., Souza, W.M.A.S., Alves, K.F., "
            "Oliveira, M.F., Lins, S.V.S., Hazin, H.J.F., Rocha, P.H.V., Toselli, A.H.: "
            "ICDAR 2024 Competition on Handwritten Text Recognition in Brazilian Essays "
            "- BRESSAY. ICDAR, Springer (2024)."
        ),
    ],
    "doc": "docs/termos-imagens-bressay.md",
}

_ILLEGIBLE = re.compile(r"@@\?*@@")
_DEFAULT_COLORS: dict[str, tuple[float, float, float]] = {
    "dark": (0.10, 0.10, 0.10),
    "gray": (0.40, 0.40, 0.40),
    "lightgray": (0.78, 0.78, 0.78),
    "panel": (0.97, 0.97, 0.97),
    "blue": (0.12, 0.32, 0.62),
    "red": (0.65, 0.12, 0.12),
}

_LEVEL_CRITERION = (
    "um recorte limpo por nível (words, lines, paragraphs, pages), split test, "
    "ordem determinística seed=42, desempate estável por sample_id/page/image, "
    "evitando página e escritor repetidos quando há alternativa"
)
_QUALITATIVE_CRITERIA = {
    "success": (
        "run Qwen 8B linhas: EM=1 e EM@80%=1; referência e predição não vazias "
        "após normalização; sem trecho ilegível"
    ),
    "long_line_collapse": (
        "run PaddleOCR linhas: referência >=120 caracteres, EM=0 e predição "
        "normalizada <=20% da referência, sem trecho ilegível"
    ),
    "vlm_hallucination": (
        "run Qwen 8B linhas: EM=0, EM@80%=0, similaridade <=0.35, predição não "
        "vazia, referência curta (<120) e sem trecho ilegível"
    ),
    "illegible": "run Qwen 8B linhas: referência contém anotação ilegível @@?*@@",
    "em_vs_em80": (
        "run Qwen 8B linhas: EM=0 e EM@80%=1 (similaridade >=0.80), predição não "
        "vazia e sem trecho ilegível"
    ),
}
_QUALITATIVE_LABELS = {
    "success": "Acerto — Qwen 8B (linhas)",
    "long_line_collapse": "Colapso de linha longa — PaddleOCR",
    "vlm_hallucination": "Alucinação/erro do VLM — Qwen 8B",
    "illegible": "Trecho ilegível — não é acerto",
    "em_vs_em80": "Diferença EM × EM@80% (EM=0, EM@80%=1)",
}
_SELECTION_NOTE = (
    "seeded-rank(sha256 seed=42 + critério + sample_id); "
    "desempate por sample_id/page/image; evita página/escritor repetido"
)


class VisualsError(Exception):
    """Raised when visual figures cannot be selected or generated."""


@dataclass(frozen=True)
class VisualsResult:
    """Outcome of a successful ``visuals build`` run."""

    figures: int
    fallback: bool
    output: Path
    manifest: Path


@dataclass(frozen=True)
class _Sample:
    sample_id: str
    level: str
    page: str
    writer: str
    image: str
    text: str
    source: str


@dataclass(frozen=True)
class _PredictionRow:
    sample_id: str
    reference: str
    prediction: str


@dataclass(frozen=True)
class _Example:
    kind: str
    label: str
    run_id: str
    source: str
    sample: _Sample
    reference: str
    prediction: str
    metrics: SampleMetrics
    repeat_reason: str | None


@dataclass(frozen=True)
class _Raster:
    width: int
    height: int
    rgb: bytes


def build_visuals(
    dataset_root: str | Path,
    results_dir: str | Path,
    output_dir: str | Path,
    *,
    samples_path: str | Path | None = None,
    page_samples_path: str | Path | None = None,
    seed: int = DEFAULT_SEED,
    license_policy: str = "auto",
) -> VisualsResult:
    """Generate the level-sample and qualitative-example PDFs plus manifest."""
    if license_policy not in LICENSE_POLICIES:
        raise VisualsError(
            f"unknown license policy '{license_policy}' (expected 'auto' or 'restrictive')"
        )
    dataset_root_path = Path(dataset_root)
    results_root = Path(results_dir)
    samples = (
        Path(samples_path)
        if samples_path is not None
        else results_root / "zero-shot" / "samples.jsonl"
    )
    page_samples = (
        Path(page_samples_path)
        if page_samples_path is not None
        else results_root / "page-samples.jsonl"
    )
    fallback = license_policy == "restrictive"
    license_record = _license_record(license_policy)

    by_level = _load_samples(samples, page_samples)
    level_selections = _select_level_samples(by_level, seed=seed)

    prediction_rows: dict[str, dict[str, _PredictionRow]] = {}
    for run_id in sorted({QWEN_RUN, PADDLE_RUN}):
        prediction_rows[run_id] = _load_predictions(run_id, results_root, "lines", by_level)
    examples = _select_qualitative(by_level, prediction_rows, results_root, seed=seed)

    level_pdf = _render_level_samples(
        level_selections,
        fallback=fallback,
        dataset_root=dataset_root_path,
        license_record=license_record,
        seed=seed,
    )
    qualitative_pdf = _render_qualitative(
        examples,
        fallback=fallback,
        dataset_root=dataset_root_path,
        license_record=license_record,
        seed=seed,
    )

    built = {
        "level-samples.pdf": level_pdf,
        "qualitative-examples.pdf": qualitative_pdf,
    }
    manifest = _build_manifest(
        built=built,
        seed=seed,
        fallback=fallback,
        license_record=license_record,
        samples_path=samples,
        page_samples_path=page_samples,
        results_root=results_root,
        level_selections=level_selections,
        examples=examples,
    )
    manifest_bytes = (
        json.dumps(manifest, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    for name, data in built.items():
        (output / name).write_bytes(data)
    (output / "manifest.json").write_bytes(manifest_bytes)
    return VisualsResult(
        figures=len(built),
        fallback=fallback,
        output=output,
        manifest=output / "manifest.json",
    )


def _license_record(policy: str) -> dict[str, Any]:
    record = dict(BRESSAY_TERMS_AUDIT)
    if policy == "restrictive":
        record.update(
            {
                "policy": "restrictive",
                "verdict": "restrictive_fallback",
                "image_reproduction": "fallback esquemático/tabela sem imagens do dataset",
                "dataset_images_used": False,
                "fallback_mode": "schematic_no_dataset_images",
            }
        )
    else:
        record.update(
            {
                "policy": "auto",
                "dataset_images_used": True,
                "fallback_mode": None,
            }
        )
    return record


def _writer_for(page: str) -> str:
    prefix = page.split("-", 1)[0]
    return prefix or page


def _load_jsonl_entries(path: Path, *, label: str) -> list[Mapping[str, Any]]:
    if not path.is_file():
        raise VisualsError(f"{label} sample file not found: '{path}'")
    entries: list[Mapping[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line_number, raw in enumerate(handle, start=1):
                line = raw.strip()
                if not line:
                    continue
                try:
                    parsed = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise VisualsError(
                        f"invalid JSON on line {line_number} of {label} sample file '{path}'"
                    ) from exc
                if not isinstance(parsed, Mapping):
                    raise VisualsError(
                        f"line {line_number} of {label} sample file '{path}' is not an object"
                    )
                entries.append(cast("Mapping[str, Any]", parsed))
    except OSError as exc:
        raise VisualsError(f"cannot read {label} sample file '{path}': {exc}") from exc
    if not entries:
        raise VisualsError(f"{label} sample file '{path}' is empty")
    return entries


def _load_samples(samples_path: Path, page_samples_path: Path) -> dict[str, list[_Sample]]:
    by_level: dict[str, list[_Sample]] = {level: [] for level in LEVEL_ORDER}
    seen: set[tuple[str, str]] = set()
    for source, label in ((samples_path, "samples"), (page_samples_path, "page-samples")):
        for entry in _load_jsonl_entries(source, label=label):
            sample = _parse_sample(entry, source, label)
            key = (sample.level, sample.sample_id)
            if key in seen:
                raise VisualsError(
                    f"duplicate sample '{sample.sample_id}' at level '{sample.level}' in '{source}'"
                )
            seen.add(key)
            by_level[sample.level].append(sample)
    return by_level


def _parse_sample(entry: Mapping[str, Any], source: Path, label: str) -> _Sample:
    required = ("sample_id", "level", "page", "image", "text")
    for field in required:
        value = entry.get(field)
        if not isinstance(value, str) or (field != "text" and not value.strip()):
            raise VisualsError(f"{label} sample in '{source}' has invalid or missing '{field}'")
    sample_id = str(entry["sample_id"])
    level = str(entry["level"])
    if level not in LEVEL_ORDER:
        raise VisualsError(
            f"{label} sample '{sample_id}' in '{source}' has unknown level '{level}'"
        )
    page = str(entry["page"])
    raw_writer = entry.get("writer")
    writer = (
        raw_writer.strip()
        if isinstance(raw_writer, str) and raw_writer.strip()
        else _writer_for(page)
    )
    return _Sample(
        sample_id=sample_id,
        level=level,
        page=page,
        writer=writer,
        image=str(entry["image"]),
        text=str(entry["text"]),
        source=str(source),
    )


def _load_predictions(
    run_id: str,
    results_root: Path,
    level: str,
    by_level: Mapping[str, list[_Sample]],
) -> dict[str, _PredictionRow]:
    predictions_path = results_root / run_id / "predictions.parquet"
    if not predictions_path.is_file():
        raise VisualsError(f"missing prediction run '{run_id}': expected '{predictions_path}'")
    try:
        raw_rows = pq.read_table(predictions_path).to_pylist()
    except Exception as exc:
        raise VisualsError(
            f"cannot read predictions for run '{run_id}' ({predictions_path}): {exc}"
        ) from exc
    if not isinstance(raw_rows, list) or not raw_rows:
        raise VisualsError(f"run '{run_id}' has no prediction rows ({predictions_path})")
    rows: dict[str, _PredictionRow] = {}
    for raw in raw_rows:
        if not isinstance(raw, Mapping):
            raise VisualsError(f"run '{run_id}' has an invalid prediction row ({predictions_path})")
        sample_id = raw.get("sample_id")
        reference = raw.get("reference")
        prediction = raw.get("prediction")
        if not isinstance(sample_id, str) or not sample_id:
            raise VisualsError(f"run '{run_id}' has a prediction row without sample_id")
        if not isinstance(reference, str) or not isinstance(prediction, str):
            raise VisualsError(
                f"run '{run_id}' prediction for sample '{sample_id}' has invalid text fields"
            )
        if sample_id in rows:
            raise VisualsError(f"run '{run_id}' has duplicate predictions for sample '{sample_id}'")
        rows[sample_id] = _PredictionRow(
            sample_id=sample_id,
            reference=reference,
            prediction=prediction,
        )
    expected = {sample.sample_id: sample for sample in by_level.get(level, [])}
    if not expected:
        raise VisualsError(f"no sample metadata for level '{level}' to join with run '{run_id}'")
    for sample_id in sorted(expected):
        if sample_id not in rows:
            sample = expected[sample_id]
            raise VisualsError(
                f"run '{run_id}' has no prediction for sample '{sample_id}' "
                f"(expected in '{predictions_path}'; source '{sample.source}')"
            )
    for sample_id in sorted(rows):
        if sample_id not in expected:
            raise VisualsError(
                f"sample '{sample_id}' from run '{run_id}' is missing from sample source "
                f"'{next(iter(expected.values())).source}'"
            )
    return rows


def _rank(seed: int, tag: str, sample_id: str) -> str:
    payload = f"{seed}:{tag}:{sample_id}".encode()
    return hashlib.sha256(payload).hexdigest()


def _ordered_candidates(candidates: list[_Sample], *, seed: int, tag: str) -> list[_Sample]:
    return sorted(
        candidates,
        key=lambda sample: (
            _rank(seed, tag, sample.sample_id),
            sample.sample_id,
            sample.page,
            sample.image,
        ),
    )


def _choose(
    candidates: list[_Sample],
    *,
    used_pages: set[str],
    used_writers: set[str],
    used_ids: set[str],
    seed: int,
    tag: str,
) -> tuple[_Sample, str | None]:
    ordered = _ordered_candidates(candidates, seed=seed, tag=tag)
    for sample in ordered:
        if sample.sample_id in used_ids:
            continue
        if sample.page not in used_pages and sample.writer not in used_writers:
            return sample, None
    for sample in ordered:
        if sample.sample_id in used_ids:
            continue
        conflicts: list[str] = []
        if sample.page in used_pages:
            conflicts.append("page")
        if sample.writer in used_writers:
            conflicts.append("writer")
        if conflicts:
            reason = "repeated " + "/".join(conflicts) + " no alternative"
            return sample, reason
    raise VisualsError(f"no candidate left for '{tag}' after excluding repeated samples")


def _contains_illegible(text: str) -> bool:
    return _ILLEGIBLE.search(text) is not None


def _select_level_samples(
    by_level: Mapping[str, list[_Sample]], *, seed: int
) -> list[tuple[_Sample, str | None]]:
    used_pages: set[str] = set()
    used_writers: set[str] = set()
    used_ids: set[str] = set()
    selections: list[tuple[_Sample, str | None]] = []
    for level in LEVEL_ORDER:
        candidates = [
            sample
            for sample in by_level.get(level, [])
            if normalize_text(sample.text) and not _contains_illegible(sample.text)
        ]
        if not candidates:
            raise VisualsError(f"no clean non-empty sample for level '{level}' in sample sources")
        try:
            sample, reason = _choose(
                candidates,
                used_pages=used_pages,
                used_writers=used_writers,
                used_ids=used_ids,
                seed=seed,
                tag=f"level:{level}",
            )
        except VisualsError as exc:
            raise VisualsError(str(exc) + f" (level '{level}')") from exc
        selections.append((sample, reason))
        used_pages.add(sample.page)
        used_writers.add(sample.writer)
        used_ids.add(sample.sample_id)
    return selections


def _matches_case(kind: str, reference: str, prediction: str, metrics: SampleMetrics) -> bool:
    norm_reference = normalize_text(reference)
    norm_prediction = normalize_text(prediction)
    if kind == "success":
        return (
            metrics.em == 1.0
            and metrics.em80 == 1.0
            and not metrics.has_illegible
            and bool(norm_reference)
            and bool(norm_prediction)
        )
    if kind == "long_line_collapse":
        return (
            metrics.em == 0.0
            and not metrics.has_illegible
            and len(reference.strip()) >= 120
            and len(norm_prediction) <= 0.2 * max(len(norm_reference), 1)
        )
    if kind == "vlm_hallucination":
        return (
            metrics.em == 0.0
            and metrics.em80 == 0.0
            and not metrics.has_illegible
            and bool(norm_prediction)
            and 20 <= len(reference.strip()) < 120
            and metrics.similarity <= 0.35
        )
    if kind == "illegible":
        return metrics.has_illegible
    if kind == "em_vs_em80":
        return (
            metrics.em == 0.0
            and metrics.em80 == 1.0
            and not metrics.has_illegible
            and bool(norm_reference)
            and bool(norm_prediction)
        )
    raise VisualsError(f"unknown qualitative case '{kind}'")


def _case_run(kind: str) -> str:
    if kind == "long_line_collapse":
        return PADDLE_RUN
    return QWEN_RUN


def _select_qualitative(
    by_level: Mapping[str, list[_Sample]],
    prediction_rows: Mapping[str, dict[str, _PredictionRow]],
    results_root: Path,
    *,
    seed: int,
) -> list[_Example]:
    samples_by_id = {sample.sample_id: sample for sample in by_level.get("lines", [])}
    used_pages: set[str] = set()
    used_writers: set[str] = set()
    used_ids: set[str] = set()
    examples: list[_Example] = []
    for kind in _QUALITATIVE_CRITERIA:
        run_id = _case_run(kind)
        rows = prediction_rows[run_id]
        source = str(results_root / run_id / "predictions.parquet")
        candidates: list[_Sample] = []
        for sample_id, row in rows.items():
            sample = samples_by_id.get(sample_id)
            if sample is None:
                continue
            metrics = score(row.reference, row.prediction)
            if _matches_case(kind, row.reference, row.prediction, metrics):
                candidates.append(sample)
        if not candidates:
            raise VisualsError(
                f"no candidate for '{kind}' in run '{run_id}' (source '{source}'); "
                f"criteria: {_QUALITATIVE_CRITERIA[kind]}"
            )
        try:
            sample, reason = _choose(
                candidates,
                used_pages=used_pages,
                used_writers=used_writers,
                used_ids=used_ids,
                seed=seed,
                tag=f"qualitative:{kind}",
            )
        except VisualsError as exc:
            raise VisualsError(
                f"no candidate for '{kind}' in run '{run_id}' (source '{source}'): {exc}"
            ) from exc
        row = rows[sample.sample_id]
        metrics = score(row.reference, row.prediction)
        examples.append(
            _Example(
                kind=kind,
                label=_QUALITATIVE_LABELS[kind],
                run_id=run_id,
                source=source,
                sample=sample,
                reference=row.reference,
                prediction=row.prediction,
                metrics=metrics,
                repeat_reason=reason,
            )
        )
        used_pages.add(sample.page)
        used_writers.add(sample.writer)
        used_ids.add(sample.sample_id)
    return examples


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


def _wrap_text(text: str, max_chars: int) -> list[str]:
    normalized = " ".join(text.split())
    if not normalized:
        return [""]
    if max_chars <= 0:
        return [normalized]
    words = normalized.split(" ")
    lines: list[str] = []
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
    return lines


def _fit_text(text: str, width: float, size: float, max_lines: int) -> list[str]:
    max_chars = max(1, int(width / (size * 0.5)))
    lines = _wrap_text(text, max_chars)
    if len(lines) <= max_lines:
        return lines
    trimmed = lines[:max_lines]
    last = trimmed[-1]
    if len(last) + 3 > max_chars:
        last = last[: max(1, max_chars - 3)].rstrip()
    trimmed[-1] = last + "..."
    return trimmed


class _PdfBuilder:
    def __init__(self, width: float, height: float) -> None:
        self.width = width
        self.height = height
        self.ops: list[str] = []
        self.images: list[_Raster] = []

    def text(
        self,
        x: float,
        y: float,
        text: str,
        *,
        size: float,
        bold: bool = False,
        anchor: str = "left",
        color: tuple[float, float, float] = _DEFAULT_COLORS["dark"],
    ) -> None:
        if size < 7.0:
            raise VisualsError(f"font size {size} is below the 7pt minimum")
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

    def rect(
        self,
        x: float,
        y: float,
        width: float,
        height: float,
        *,
        fill: tuple[float, float, float] | None = None,
        stroke: tuple[float, float, float] | None = None,
        line_width: float = 0.5,
    ) -> None:
        parts: list[str] = []
        if fill is not None:
            parts.append(f"{fill[0]:.3f} {fill[1]:.3f} {fill[2]:.3f} rg")
        if stroke is not None:
            parts.append(f"{stroke[0]:.3f} {stroke[1]:.3f} {stroke[2]:.3f} RG {line_width:.2f} w")
        operator = "B" if fill is not None and stroke is not None else "f" if fill else "S"
        parts.append(f"{x:.2f} {y:.2f} {width:.2f} {height:.2f} re {operator}")
        self.ops.append(" ".join(parts))

    def line(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        *,
        color: tuple[float, float, float] = _DEFAULT_COLORS["lightgray"],
        width: float = 0.5,
    ) -> None:
        r, g, b = color
        self.ops.append(
            f"{r:.3f} {g:.3f} {b:.3f} RG {width:.2f} w {x1:.2f} {y1:.2f} m {x2:.2f} {y2:.2f} l S"
        )

    def image(self, x: float, y: float, width: float, height: float, raster: _Raster) -> None:
        self.images.append(raster)
        name = f"Im{len(self.images)}"
        self.ops.append(f"q {width:.2f} 0 0 {height:.2f} {x:.2f} {y:.2f} cm /{name} Do Q")

    def build(self, *, title: str, subject: str, keywords: str) -> bytes:
        stream = ("\n".join(self.ops) + "\n").encode("latin-1")
        resource = "<< /Font << /F1 5 0 R /F2 6 0 R >>"
        if self.images:
            names = " ".join(
                f"/Im{index} {7 + index} 0 R" for index in range(1, len(self.images) + 1)
            )
            resource += f" /XObject << {names} >>"
        resource += " >>"
        page_object = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {self.width:.2f} {self.height:.2f}] "
            f"/Resources {resource} /Contents 4 0 R >>"
        ).encode("latin-1")
        objects: list[bytes] = [
            b"<< /Type /Catalog /Pages 2 0 R >>",
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            page_object,
            (
                b"<< /Length "
                + str(len(stream)).encode("ascii")
                + b" >>\nstream\n"
                + stream
                + b"endstream\n"
            ),
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
            (
                b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold "
                b"/Encoding /WinAnsiEncoding >>"
            ),
            (
                f"<< /Title ({_pdf_escape(title)}) /Subject ({_pdf_escape(subject)}) "
                f"/Keywords ({_pdf_escape(keywords)}) /Creator (htrbench) "
                "/Producer (htrbench visuals build) >>"
            ).encode("latin-1"),
        ]
        for raster in self.images:
            compressed = zlib.compress(raster.rgb, 9)
            objects.append(
                (
                    f"<< /Type /XObject /Subtype /Image /Width {raster.width} "
                    f"/Height {raster.height} /ColorSpace /DeviceRGB "
                    f"/BitsPerComponent 8 /Filter /FlateDecode "
                    f"/Length {len(compressed)} >>\nstream\n"
                ).encode("ascii")
                + compressed
                + b"\nendstream\n"
            )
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


def _load_raster(
    dataset_root: Path,
    sample: _Sample,
    *,
    max_width: int,
    max_height: int,
) -> _Raster:
    image_path = dataset_root / sample.image
    if not image_path.is_file():
        raise VisualsError(
            f"dataset image not found: '{image_path}' (sample '{sample.sample_id}'); "
            "BRESSAY is not versioned: run 'htrbench data fetch' or pass --dataset-root"
        )
    image: Any = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None or not hasattr(image, "shape") or image.size == 0 or image.ndim != 3:
        raise VisualsError(
            f"dataset image is missing or corrupted: '{image_path}' "
            f"(sample '{sample.sample_id}'); BRESSAY is not versioned: "
            "run 'htrbench data fetch' or pass --dataset-root"
        )
    height, width = int(image.shape[0]), int(image.shape[1])
    if width <= 0 or height <= 0:
        raise VisualsError(
            f"dataset image is missing or corrupted: '{image_path}' "
            f"(sample '{sample.sample_id}'); BRESSAY is not versioned: "
            "run 'htrbench data fetch' or pass --dataset-root"
        )
    scale = min(1.0, max_width / width, max_height / height)
    if scale < 1.0:
        new_width = max(1, int(round(width * scale)))
        new_height = max(1, int(round(height * scale)))
        image = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)
        width, height = new_width, new_height
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    raw = bytes(rgb.tobytes())
    return _Raster(width=width, height=height, rgb=raw)


def _draw_image_box(
    pdf: _PdfBuilder,
    *,
    box_x: float,
    box_y: float,
    box_w: float,
    box_h: float,
    sample: _Sample,
    dataset_root: Path,
    fallback: bool,
) -> None:
    if fallback:
        pdf.rect(
            box_x,
            box_y,
            box_w,
            box_h,
            fill=_DEFAULT_COLORS["panel"],
            stroke=_DEFAULT_COLORS["lightgray"],
        )
        lines = _fit_text("Fallback sem imagens do dataset", box_w - 8, 8.0, 3)
        y = box_y + box_h / 2 + (len(lines) - 1) * 4.5
        for line in lines:
            pdf.text(
                box_x + box_w / 2,
                y,
                line,
                size=8.0,
                anchor="center",
                color=_DEFAULT_COLORS["gray"],
            )
            y -= 9.0
        return
    max_pixels_w = max(1, int(round(box_w * 2.5)))
    max_pixels_h = max(1, int(round(box_h * 2.5)))
    raster = _load_raster(
        dataset_root,
        sample,
        max_width=max_pixels_w,
        max_height=max_pixels_h,
    )
    scale = min(box_w / raster.width, box_h / raster.height, 4.0)
    draw_w = raster.width * scale
    draw_h = raster.height * scale
    x = box_x + (box_w - draw_w) / 2
    y = box_y + (box_h - draw_h) / 2
    pdf.rect(
        box_x,
        box_y,
        box_w,
        box_h,
        fill=(1.0, 1.0, 1.0),
        stroke=_DEFAULT_COLORS["lightgray"],
    )
    pdf.image(x, y, draw_w, draw_h, raster)


def _draw_footer(
    pdf: _PdfBuilder,
    text: str,
    *,
    width: float,
    margin: float,
) -> float:
    lines = _fit_text(text, width - 2 * margin, 7.0, 3)
    for index, line in enumerate(lines):
        pdf.text(
            margin,
            14.0 + (len(lines) - 1 - index) * 8.5,
            line,
            size=7.0,
            color=_DEFAULT_COLORS["gray"],
        )
    return 14.0 + len(lines) * 8.5 + 6.0


def _render_level_samples(
    selections: list[tuple[_Sample, str | None]],
    *,
    fallback: bool,
    dataset_root: Path,
    license_record: Mapping[str, Any],
    seed: int,
) -> bytes:
    width, height = 595.0, 842.0
    margin = 22.0
    pdf = _PdfBuilder(width, height)
    title = "Amostras do BRESSAY nos quatro níveis com gabarito"
    pdf.text(width / 2, height - 26, title, size=12.0, bold=True, anchor="center")
    pdf.text(
        width / 2,
        height - 40,
        f"seed {seed} · recorte e gabarito por nível",
        size=8.5,
        anchor="center",
        color=_DEFAULT_COLORS["gray"],
    )
    if fallback:
        footer = (
            "Fallback sem imagens do dataset (termos restritivos). "
            "Fontes e seleção registradas em manifest.json."
        )
    else:
        footer = (
            "BRESSAY (não versionado): recortes mínimos embutidos apenas neste PDF; "
            "uso não comercial/ensino; citar Neto et al. (ICDAR 2024). "
            f"Fonte: {license_record['source']}."
        )
    footer_top = _draw_footer(pdf, footer, width=width, margin=margin)
    top = height - 52.0
    bottom = footer_top
    panel_height = (top - bottom) / len(selections)
    for index, (sample, reason) in enumerate(selections):
        panel_bottom = top - (index + 1) * panel_height
        rect_y = panel_bottom + 3.0
        rect_h = panel_height - 6.0
        pdf.rect(
            margin,
            rect_y,
            width - 2 * margin,
            rect_h,
            stroke=_DEFAULT_COLORS["lightgray"],
        )
        header_y = rect_y + rect_h - 13.0
        pdf.text(
            margin + 8,
            header_y,
            f"Nível: {LEVEL_TITLES[sample.level]}",
            size=10.0,
            bold=True,
        )
        meta = f"{sample.sample_id} · pág. {sample.page} · escritor {sample.writer}"
        if reason:
            meta += f" · {reason}"
        pdf.text(
            width - margin - 8,
            header_y,
            meta,
            size=7.0,
            anchor="right",
            color=_DEFAULT_COLORS["gray"],
        )
        box_top = header_y - 8.0
        box_bottom = rect_y + 8.0
        box_h = box_top - box_bottom
        box_x = margin + 8.0
        box_w = 225.0
        _draw_image_box(
            pdf,
            box_x=box_x,
            box_y=box_bottom,
            box_w=box_w,
            box_h=box_h,
            sample=sample,
            dataset_root=dataset_root,
            fallback=fallback,
        )
        text_x = box_x + box_w + 12.0
        text_w = width - margin - 8.0 - text_x
        text_top = box_top
        pdf.text(
            text_x,
            text_top - 4.0,
            "Gabarito:",
            size=8.5,
            bold=True,
            color=_DEFAULT_COLORS["blue"],
        )
        body_size = 8.2
        line_height = 9.5
        first_y = text_top - 16.0
        max_lines = max(1, int((first_y - box_bottom) / line_height) + 1)
        lines = _fit_text(sample.text, text_w, body_size, max_lines)
        y = first_y
        for line in lines:
            pdf.text(text_x, y, line, size=body_size)
            y -= line_height
    keywords = f"htrbench visuals; seed:{seed}; source:{license_record['source']}"
    subject = "BRESSAY level samples; " + " ".join(
        f"sample:{sample.sample_id}" for sample, _ in selections
    )
    return pdf.build(
        title=title,
        subject=subject,
        keywords=keywords,
    )


def _render_qualitative(
    examples: list[_Example],
    *,
    fallback: bool,
    dataset_root: Path,
    license_record: Mapping[str, Any],
    seed: int,
) -> bytes:
    width, height = 595.0, 842.0
    margin = 22.0
    pdf = _PdfBuilder(width, height)
    title = "Exemplos qualitativos de predição — BRESSAY"
    pdf.text(width / 2, height - 26, title, size=12.0, bold=True, anchor="center")
    pdf.text(
        width / 2,
        height - 40,
        f"seed {seed} · acerto e falhas típicas rotulados com gabarito e predição",
        size=8.5,
        anchor="center",
        color=_DEFAULT_COLORS["gray"],
    )
    if fallback:
        footer = (
            "Fallback sem imagens do dataset (termos restritivos). "
            "Critérios, runs e seleção registrados em manifest.json."
        )
    else:
        footer = (
            f"Fontes: {license_record['source']} · recortes mínimos embutidos apenas neste PDF; "
            "uso não comercial/ensino; citar Neto et al. (ICDAR 2024)."
        )
    footer_top = _draw_footer(pdf, footer, width=width, margin=margin)
    top = height - 52.0
    bottom = footer_top
    row_height = (top - bottom) / len(examples)
    for index, example in enumerate(examples):
        row_bottom = top - (index + 1) * row_height
        rect_y = row_bottom + 3.0
        rect_h = row_height - 6.0
        pdf.rect(
            margin,
            rect_y,
            width - 2 * margin,
            rect_h,
            stroke=_DEFAULT_COLORS["lightgray"],
        )
        header_y = rect_y + rect_h - 12.0
        pdf.text(margin + 8, header_y, example.label, size=9.0, bold=True)
        right_meta = f"{example.run_id} · {example.sample.sample_id} · pág. {example.sample.page}"
        if example.repeat_reason:
            right_meta += f" · {example.repeat_reason}"
        pdf.text(
            width - margin - 8,
            header_y,
            right_meta,
            size=7.0,
            anchor="right",
            color=_DEFAULT_COLORS["gray"],
        )
        box_top = header_y - 7.0
        box_bottom = rect_y + 6.0
        box_h = box_top - box_bottom
        box_x = margin + 7.0
        box_w = 185.0
        _draw_image_box(
            pdf,
            box_x=box_x,
            box_y=box_bottom,
            box_w=box_w,
            box_h=box_h,
            sample=example.sample,
            dataset_root=dataset_root,
            fallback=fallback,
        )
        text_x = box_x + box_w + 10.0
        text_w = width - margin - 7.0 - text_x
        y = box_top - 3.0
        pdf.text(
            text_x,
            y,
            "Gabarito:",
            size=7.5,
            bold=True,
            color=_DEFAULT_COLORS["blue"],
        )
        body_size = 7.8
        line_height = 9.2
        for line in _fit_text(example.reference, text_w, body_size, 3):
            y -= line_height
            pdf.text(text_x, y, line, size=body_size)
        y -= line_height + 4.0
        pdf.text(
            text_x,
            y,
            "Predição:",
            size=7.5,
            bold=True,
            color=_DEFAULT_COLORS["blue"],
        )
        for line in _fit_text(example.prediction or "(vazia)", text_w, body_size, 3):
            y -= line_height
            pdf.text(text_x, y, line, size=body_size)
        y -= line_height + 4.0
        metrics_text = (
            f"EM={example.metrics.em:.3f}  EM@80%={example.metrics.em80:.3f}  "
            f"similaridade={example.metrics.similarity:.3f}"
        )
        if example.metrics.has_illegible:
            metrics_text += "  ilegível"
        color = _DEFAULT_COLORS["blue"] if example.kind == "success" else _DEFAULT_COLORS["dark"]
        pdf.text(text_x, y, metrics_text, size=7.2, color=color)
    runs = sorted({example.run_id for example in examples})
    subject = "BRESSAY qualitative examples; runs:" + ",".join(runs)
    keywords = f"htrbench visuals; seed:{seed}; source:{license_record['source']}; " + " ".join(
        f"sample:{example.sample.sample_id}" for example in examples
    )
    return pdf.build(title=title, subject=subject, keywords=keywords)


def _build_manifest(
    *,
    built: Mapping[str, bytes],
    seed: int,
    fallback: bool,
    license_record: Mapping[str, Any],
    samples_path: Path,
    page_samples_path: Path,
    results_root: Path,
    level_selections: list[tuple[_Sample, str | None]],
    examples: list[_Example],
) -> dict[str, Any]:
    level_entries = [
        {
            "level": sample.level,
            "sample_id": sample.sample_id,
            "page": sample.page,
            "writer": sample.writer,
            "image": sample.image,
            "reference": sample.text,
            "source": sample.source,
            "criterion": _LEVEL_CRITERION,
            "selection": _SELECTION_NOTE,
            "repeat_reason": reason,
        }
        for sample, reason in level_selections
    ]
    example_entries = [
        {
            "kind": example.kind,
            "label": example.label,
            "run": example.run_id,
            "source": example.source,
            "level": example.sample.level,
            "sample_id": example.sample.sample_id,
            "page": example.sample.page,
            "writer": example.sample.writer,
            "image": example.sample.image,
            "image_omitted": example.sample.image if fallback else None,
            "reference": example.reference,
            "prediction": example.prediction,
            "em": example.metrics.em,
            "em80": example.metrics.em80,
            "similarity": example.metrics.similarity,
            "has_illegible": example.metrics.has_illegible,
            "criterion": _QUALITATIVE_CRITERIA[example.kind],
            "selection": _SELECTION_NOTE,
            "repeat_reason": example.repeat_reason,
        }
        for example in examples
    ]
    run_ids = sorted({example.run_id for example in examples})
    prediction_sources = {
        run_id: str(results_root / run_id / "predictions.parquet") for run_id in run_ids
    }
    qualitative_criteria = {kind: _QUALITATIVE_CRITERIA[kind] for kind in _QUALITATIVE_CRITERIA}
    return {
        "version": 1,
        "generator": "htrbench visuals build",
        "seed": seed,
        "fallback": fallback,
        "license": dict(license_record),
        "artifacts": [
            {
                "id": "level-samples",
                "type": "figure",
                "kind": "level_samples",
                "title": "Amostras do BRESSAY nos quatro níveis com gabarito",
                "path": "level-samples.pdf",
                "sha256": hashlib.sha256(built["level-samples.pdf"]).hexdigest(),
                "criterion": _LEVEL_CRITERION,
                "sources": {
                    "samples": str(samples_path),
                    "page_samples": str(page_samples_path),
                },
                "source_runs": [],
                "selections": level_entries,
            },
            {
                "id": "qualitative-examples",
                "type": "figure",
                "kind": "qualitative_examples",
                "title": "Exemplos qualitativos de predição — BRESSAY",
                "path": "qualitative-examples.pdf",
                "sha256": hashlib.sha256(built["qualitative-examples.pdf"]).hexdigest(),
                "criterion": (
                    "cinco casos rotulados (acerto, colapso de linha longa do PaddleOCR, "
                    "alucinação/erro do VLM, trecho ilegível e diferença EM vs EM@80%), "
                    "cada um com critério explícito, run/fonte registrados, seed=42 e "
                    "desempate determinístico; evita página/escritor repetido quando há "
                    "alternativa"
                ),
                "criteria": qualitative_criteria,
                "sources": {
                    "samples": str(samples_path),
                    "predictions": prediction_sources,
                },
                "source_runs": run_ids,
                "selections": example_entries,
            },
        ],
    }


__all__ = [
    "BRESSAY_TERMS_AUDIT",
    "DEFAULT_OUTPUT",
    "DEFAULT_SEED",
    "LICENSE_POLICIES",
    "LEVEL_ORDER",
    "PADDLE_RUN",
    "QWEN_RUN",
    "VisualsError",
    "VisualsResult",
    "build_visuals",
]
