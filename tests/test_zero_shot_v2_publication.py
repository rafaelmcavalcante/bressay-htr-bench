"""Audit the published zero-shot v2 protocol and tables (issue #51).

The v2 aggregate is only publishable if every number in the protocol note can
be traced back to a committed run manifest.  These tests parse the two marked
tables in ``docs/protocolo-zero-shot-v2.md`` and cross-check each cell against
``results/zero-shot-v2`` and the frozen v1 re-score.  They also guard the ADR
record (0016 plus the 0010/0014 amendments) that explains the protocol change.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS = REPO_ROOT / "results"
DOC = REPO_ROOT / "docs" / "protocolo-zero-shot-v2.md"
ADR_0016 = REPO_ROOT / "docs" / "adr" / "0016-normalizacao-bressay-e-ilegiveis.md"
ADR_0010 = REPO_ROOT / "docs" / "adr" / "0010-granularidade-por-arquitetura.md"
ADR_0014 = REPO_ROOT / "docs" / "adr" / "0014-ferramentas-desenvolvimento.md"

V2_AGGREGATE = RESULTS / "zero-shot-v2"
V1_RESCORED = RESULTS / "zero-shot-v1-rescored"

MODELS = ("paddleocr", "trocr", "qwen-4b", "qwen-8b")
LEVELS = ("words", "lines", "paragraphs")
STRATA = ("all", "no_illegible")
DEVICES = ("cpu", "gpu")

V1_DEVICE = {"paddleocr": "cpu", "trocr": "gpu", "qwen-4b": "gpu", "qwen-8b": "gpu"}
DISPLAY_MODEL = {
    "PaddleOCR": "paddleocr",
    "TrOCR": "trocr",
    "Qwen 4B": "qwen-4b",
    "Qwen 8B": "qwen-8b",
}
DISPLAY_LEVEL = {"palavra": "words", "linha": "lines", "parágrafo": "paragraphs"}
MANIFEST_MODEL = {
    "paddleocr": "paddleocr",
    "trocr": "trocr",
    "qwen-4b": "qwen",
    "qwen-8b": "qwen",
}
CHECKPOINT = {
    "paddleocr": "PP-OCRv6_medium_rec",
    "trocr": "microsoft/trocr-large-handwritten",
    "qwen-4b": "Qwen/Qwen3-VL-4B-Instruct",
    "qwen-8b": "Qwen/Qwen3-VL-8B-Instruct",
}
RUN_MODE = {
    ("paddleocr", "words"): "rec",
    ("paddleocr", "lines"): "rec",
    ("paddleocr", "paragraphs"): "pipeline",
    ("trocr", "words"): "line",
    ("trocr", "lines"): "line",
    ("trocr", "paragraphs"): "pipeline",
    ("qwen-4b", "words"): "vlm",
    ("qwen-4b", "lines"): "vlm",
    ("qwen-4b", "paragraphs"): "vlm",
    ("qwen-8b", "words"): "vlm",
    ("qwen-8b", "lines"): "vlm",
    ("qwen-8b", "paragraphs"): "vlm",
}

MAIN_HEADER = [
    "Modelo",
    "Nível",
    "Device",
    "Estrato",
    "Modo",
    "n",
    "EM (IC 95%)",
    "EM@80 (IC 95%)",
    "CER (IC 95%)",
    "Run",
]
V1_HEADER = [*MAIN_HEADER[:-1], "Origem"]
METRIC_CELLS = {
    "EM (IC 95%)": "em",
    "EM@80 (IC 95%)": "em80",
    "CER (IC 95%)": "cer",
}

_CELL = re.compile(
    r"^(?P<estimate>-?\d+\.\d{3}) "
    r"\((?P<low>-?\d+\.\d{3})[–-](?P<high>-?\d+\.\d{3})\)$"
)
_SHA = re.compile(r"^[0-9a-f]{40}$")


def _doc() -> str:
    assert DOC.is_file(), f"missing protocol note: {DOC}"
    return DOC.read_text(encoding="utf-8")


def _cells(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def _row_key(row: dict[str, str]) -> tuple[str, str, str, str]:
    model = DISPLAY_MODEL.get(row["Modelo"])
    level = DISPLAY_LEVEL.get(row["Nível"])
    assert model is not None, f"unknown model label {row['Modelo']!r} in the published table"
    assert level is not None, f"unknown level label {row['Nível']!r} in the published table"
    return model, level, row["Device"], row["Estrato"]


def _run_id(value: str) -> str:
    return value.strip("`").strip()


def _table(name: str) -> tuple[list[str], list[dict[str, str]]]:
    text = _doc()
    marker = f"<!-- table: {name} -->"
    assert marker in text, f"{DOC} is missing the '{name}' table marker"

    collected: list[str] = []
    started = False
    for line in text.split(marker, 1)[1].splitlines():
        stripped = line.strip()
        if stripped.startswith("|"):
            started = True
            collected.append(stripped)
        elif started:
            break

    assert len(collected) >= 2, f"table '{name}' has no header"
    header = _cells(collected[0])
    separator = collected[1].replace("|", "").replace("-", "").replace(":", "").strip()
    assert separator == "", f"table '{name}' has a malformed separator row"
    rows = [_cells(line) for line in collected[2:]]
    for row in rows:
        assert len(row) == len(header), f"table '{name}' has a ragged row: {row!r}"
    return header, [dict(zip(header, row, strict=True)) for row in rows]


def _published_cell(value: str, where: str) -> tuple[float, float, float]:
    match = _CELL.fullmatch(value)
    assert match is not None, f"{where}: expected 'estimate (low–high)', got {value!r}"
    return (
        float(match.group("estimate")),
        float(match.group("low")),
        float(match.group("high")),
    )


def _summary_rows(path: Path) -> list[dict[str, str]]:
    assert path.is_file(), f"missing published aggregate: {path}"
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows, f"published aggregate is empty: {path}"
    keys = [(row["model"], row["level"], row["device"], row["stratum"]) for row in rows]
    assert len(keys) == len(set(keys)), f"duplicate (model, level, device, stratum) in {path}"
    return rows


def _summary_row(
    rows: list[dict[str, str]],
    model: str,
    level: str,
    device: str,
    stratum: str,
    source: str,
) -> dict[str, str]:
    matches = [
        row
        for row in rows
        if row["model"] == model
        and row["level"] == level
        and row["device"] == device
        and row["stratum"] == stratum
    ]
    assert len(matches) == 1, (
        f"{source}: expected one row for {model}/{level}/{device}/{stratum}, got {len(matches)}"
    )
    return matches[0]


def _manifest(run_id: str) -> dict:
    path = RESULTS / run_id / "manifest.json"
    assert path.is_file(), f"published run {run_id} has no manifest: {path}"
    return json.loads(path.read_text(encoding="utf-8"))


def _predictions(run_id: str) -> Path:
    path = RESULTS / run_id / "predictions.parquet"
    assert path.is_file(), f"published run {run_id} has no predictions: {path}"
    return path


def _aggregate_manifest() -> dict:
    path = V2_AGGREGATE / "manifest.json"
    assert path.is_file(), f"missing v2 aggregate manifest: {path}"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    for key in ("commit", "seed", "config", "hardware", "strata", "samples", "models"):
        assert manifest.get(key), f"v2 aggregate manifest is missing {key!r}"
    return manifest


def _rescored_manifest() -> dict:
    path = V1_RESCORED / "manifest.json"
    assert path.is_file(), f"missing v1 re-score manifest: {path}"
    return json.loads(path.read_text(encoding="utf-8"))


def _aggregate_run_ids(manifest: dict, model: str) -> dict[str, dict]:
    return {Path(run["path"]).name: run for run in manifest["models"][model]["runs"]}


def _stratum_metrics(manifest: dict, model: str, level: str, device: str, stratum: str) -> dict:
    return manifest["models"][model]["levels"][level]["devices"][device]["strata"][stratum][
        "metrics"
    ]


def _assert_manifest_provenance(run_id: str, manifest: dict) -> None:
    assert _SHA.fullmatch(str(manifest.get("commit", ""))), (
        f"run {run_id}: manifest commit must be a 40-char sha, got {manifest.get('commit')!r}"
    )
    assert manifest.get("seed") == 42, f"run {run_id}: manifest seed must be 42"
    assert manifest.get("config"), f"run {run_id}: manifest has no config block"
    assert manifest.get("hardware"), f"run {run_id}: manifest has no hardware block"


def _assert_v2_run(run_id: str, model: str, level: str, device: str) -> dict:
    aggregate = _aggregate_manifest()
    assert run_id in _aggregate_run_ids(aggregate, model), (
        f"published row {model}/{level}/{device} points to {run_id!r}, "
        "but the v2 aggregate does not list that run"
    )
    _predictions(run_id)
    manifest = _manifest(run_id)
    _assert_manifest_provenance(run_id, manifest)
    assert manifest.get("device") == device, f"run {run_id}: device must be {device!r}"
    assert manifest.get("engine"), f"run {run_id}: manifest has no engine"
    assert manifest.get("level") == level, f"run {run_id}: level must be {level!r}"
    assert manifest.get("model") == MANIFEST_MODEL[model], (
        f"run {run_id}: model must be {MANIFEST_MODEL[model]!r}"
    )
    assert manifest.get("checkpoint") == CHECKPOINT[model], (
        f"run {run_id}: checkpoint must be {CHECKPOINT[model]!r}"
    )
    assert manifest.get("mode") == RUN_MODE[(model, level)], (
        f"run {run_id}: mode must be {RUN_MODE[(model, level)]!r}"
    )
    return manifest


def _assert_v1_run(run_id: str, model: str, level: str, device: str) -> dict:
    rescored = _rescored_manifest()
    assert run_id in _aggregate_run_ids(rescored, model), (
        f"v1 sensitivity row {model}/{level}/{device} points to {run_id!r}, "
        "but the re-score aggregate does not list that run"
    )
    _predictions(run_id)
    manifest = _manifest(run_id)
    _assert_manifest_provenance(run_id, manifest)
    hardware = manifest.get("hardware")
    kind = hardware.get("kind") if isinstance(hardware, dict) else None
    assert manifest.get("device", kind) == device, (
        f"v1 run {run_id}: device must be {device!r} (direct field or hardware.kind)"
    )
    assert manifest.get("level") == level, f"v1 run {run_id}: level must be {level!r}"
    assert manifest.get("model") == MANIFEST_MODEL[model], (
        f"v1 run {run_id}: model must be {MANIFEST_MODEL[model]!r}"
    )
    assert manifest.get("checkpoint") == CHECKPOINT[model], (
        f"v1 run {run_id}: checkpoint must be {CHECKPOINT[model]!r}"
    )
    return manifest


def _assert_published_numbers(
    row: dict[str, str],
    summary_row: dict[str, str],
    manifest_metrics: dict,
    where: str,
) -> None:
    assert row["n"] == summary_row["samples"], f"{where}: n must be {summary_row['samples']}"
    assert row["Modo"] == summary_row["mode"], f"{where}: mode must be {summary_row['mode']!r}"
    for column, metric in METRIC_CELLS.items():
        estimate, low, high = _published_cell(row[column], f"{where}/{column}")
        block = manifest_metrics[metric]
        assert float(summary_row[metric]) == pytest.approx(block["estimate"], abs=1e-12), (
            f"{where}/{metric}: summary.csv does not match the manifest"
        )
        assert estimate == pytest.approx(block["estimate"], abs=0.0006), (
            f"{where}/{metric}: published estimate {estimate} != {block['estimate']}"
        )
        assert low == pytest.approx(block["ci95"][0], abs=0.0006), (
            f"{where}/{metric}: published CI low {low} != {block['ci95'][0]}"
        )
        assert high == pytest.approx(block["ci95"][1], abs=0.0006), (
            f"{where}/{metric}: published CI high {high} != {block['ci95'][1]}"
        )


def _expected_v2_cells() -> list[tuple[str, str, str]]:
    cells: list[tuple[str, str, str]] = []
    for level in LEVELS:
        for device in DEVICES:
            cells.append(("paddleocr", level, device))
    for model in ("trocr", "qwen-4b", "qwen-8b"):
        for level in LEVELS:
            cells.append((model, level, "gpu"))
    return cells


def _expected_v1_cells() -> list[tuple[str, str, str]]:
    return [(model, level, V1_DEVICE[model]) for model in MODELS for level in LEVELS]


def _v2_run_id(model: str, level: str, device: str) -> str:
    if model == "paddleocr":
        return f"zs-v2-paddleocr-{level}-{device}"
    return f"zs-v2-{model}-{level}-{device}"


def _v1_run_id(model: str, level: str) -> str:
    return f"zs-{model}-{level}"


def test_protocol_document_exists() -> None:
    assert DOC.is_file(), f"the v2 publication must have a protocol note at {DOC}"


def test_protocol_explains_the_move_from_v1_to_v2() -> None:
    text = _doc()
    assert "## Por que os números mudaram" in text, (
        "the protocol must explain why the v2 numbers changed from v1"
    )
    for term in (
        "normalização",
        "geração",
        "Paddle",
        "engine",
        "ilegível",
        "vazias",
        "device",
        "estrato",
    ):
        assert term in text, f"the protocol explanation must mention {term!r}"
    for artifact in (
        "results/zero-shot/",
        "results/zero-shot-v1-rescored/",
        "results/zero-shot-v2/",
    ):
        assert artifact in text, f"the protocol must point to {artifact}"


def test_adr_0016_records_normalization_and_illegible_policy() -> None:
    assert ADR_0016.is_file(), f"missing ADR 0016 at {ADR_0016}"
    text = ADR_0016.read_text(encoding="utf-8")
    assert text.startswith("# 0016"), "ADR 0016 must keep the numbered title"
    for section in ("## Decisão", "## Consequências"):
        assert section in text, f"ADR 0016 is missing section {section!r}"
    for term in (
        "##",
        "$$",
        "--",
        "@@",
        "dehyphen",
        "has_illegible",
        "no_illegible",
        "stratum=all",
        "vazias",
    ):
        assert term in text, f"ADR 0016 must record {term!r}"


def test_adr_0010_and_0014_are_amended_for_v2() -> None:
    marker = "## Emenda (2026-12-10)"
    for path, terms in (
        (ADR_0010, ("0016", "v2", "device", "estrato")),
        (ADR_0014, ("test_zero_shot_v2_publication", "auditoria", "manifest")),
    ):
        assert path.is_file(), f"missing ADR at {path}"
        text = path.read_text(encoding="utf-8")
        assert marker in text, f"{path.name} is missing the v2 amendment ({marker!r})"
        amendment = text[text.index(marker) :]
        for term in terms:
            assert term in amendment, f"{path.name} v2 amendment must mention {term!r}"


def test_main_table_has_device_and_stratum_columns() -> None:
    header, _rows = _table("zero-shot-v2-main")
    assert header == MAIN_HEADER, (
        "the main table must distinguish device and stratum with the agreed columns"
    )


def test_main_table_covers_every_v2_cell_once() -> None:
    header, rows = _table("zero-shot-v2-main")
    assert header == MAIN_HEADER
    keys = [_row_key(row) for row in rows]
    expected = [
        (model, level, device, stratum)
        for model, level, device in _expected_v2_cells()
        for stratum in STRATA
    ]
    assert len(keys) == len(set(keys)), (
        "the main table has a duplicated (model, level, device, stratum)"
    )
    assert set(keys) == set(expected), (
        "the main table does not cover every v2 cell/stratum; "
        f"missing={sorted(set(expected) - set(keys))}, extra={sorted(set(keys) - set(expected))}"
    )


def test_every_main_table_number_matches_its_manifest() -> None:
    _header, rows = _table("zero-shot-v2-main")
    summary = _summary_rows(V2_AGGREGATE / "summary.csv")
    aggregate = _aggregate_manifest()

    for row in rows:
        model, level, device, stratum = _row_key(row)
        where = f"{model}/{level}/{device}/{stratum}"
        summary_row = _summary_row(summary, model, level, device, stratum, "v2 summary")
        metrics = _stratum_metrics(aggregate, model, level, device, stratum)
        _assert_published_numbers(row, summary_row, metrics, where)
        _assert_v2_run(_run_id(row["Run"]), model, level, device)


def test_no_v2_aggregate_row_is_missing_from_the_main_table() -> None:
    header, rows = _table("zero-shot-v2-main")
    assert header == MAIN_HEADER
    published = {_row_key(row) for row in rows}
    summary = _summary_rows(V2_AGGREGATE / "summary.csv")
    aggregate_keys = {
        (row["model"], row["level"], row["device"], row["stratum"]) for row in summary
    }
    assert published == aggregate_keys, (
        "every published v2 number must appear in the main table exactly once; "
        f"missing from table={sorted(aggregate_keys - published)}, "
        f"not in summary={sorted(published - aggregate_keys)}"
    )


def test_v1_sensitivity_table_sits_next_to_the_main_table() -> None:
    text = _doc()
    main_at = text.find("<!-- table: zero-shot-v2-main -->")
    v1_at = text.find("<!-- table: v1-sensitivity -->")
    assert main_at != -1 and v1_at != -1, "both marked tables must exist"
    assert main_at < v1_at, "the v1 sensitivity table must sit after the main v2 table"

    header, rows = _table("v1-sensitivity")
    assert header == V1_HEADER
    keys = [_row_key(row) for row in rows]
    expected = [
        (model, level, device, stratum)
        for model, level, device in _expected_v1_cells()
        for stratum in STRATA
    ]
    assert len(keys) == len(set(keys)), "the v1 table has a duplicated key"
    assert set(keys) == set(expected), (
        "the v1 sensitivity table does not cover every re-scored cell; "
        f"missing={sorted(set(expected) - set(keys))}, extra={sorted(set(keys) - set(expected))}"
    )


def test_every_v1_sensitivity_row_has_an_origin_manifest() -> None:
    _header, rows = _table("v1-sensitivity")
    summary = _summary_rows(V1_RESCORED / "summary.csv")
    rescored = _rescored_manifest()

    for row in rows:
        model, level, device, stratum = _row_key(row)
        where = f"v1 {model}/{level}/{device}/{stratum}"
        summary_row = _summary_row(summary, model, level, device, stratum, "v1 re-score")
        metrics = _stratum_metrics(rescored, model, level, device, stratum)
        _assert_published_numbers(row, summary_row, metrics, where)
        expected_origin = _v1_run_id(model, level)
        assert _run_id(row["Origem"]) == expected_origin, (
            f"{where}: the origin run must be {expected_origin!r}, got {row['Origem']!r}"
        )
        _assert_v1_run(expected_origin, model, level, device)


def test_no_v1_rescored_row_is_missing_from_the_sensitivity_table() -> None:
    header, rows = _table("v1-sensitivity")
    assert header == V1_HEADER
    published = {_row_key(row) for row in rows}
    summary = _summary_rows(V1_RESCORED / "summary.csv")
    aggregate_keys = {
        (row["model"], row["level"], row["device"], row["stratum"]) for row in summary
    }
    assert published == aggregate_keys, (
        "every re-scored v1 number must appear in the sensitivity table exactly once; "
        f"missing from table={sorted(aggregate_keys - published)}, "
        f"not in summary={sorted(published - aggregate_keys)}"
    )
