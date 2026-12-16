"""Audit the committed paper artifacts and figures.yaml catalog (issue #20)."""

from __future__ import annotations

import json
import re
from pathlib import Path

from htrbench.figures import build_artifacts, load_catalog

REPO_ROOT = Path(__file__).resolve().parent.parent
CATALOG_PATH = REPO_ROOT / "figures.yaml"
RESULTS = REPO_ROOT / "results"
GENERATED = REPO_ROOT / "paper" / "generated"

TRAINING_RUNS = {
    "ft-paddle-rec",
    "ft-qwen-4b-controlada-freeze_vit",
    "ft-qwen-4b-controlada-lora_llm",
    "ft-qwen-8b-controlada-freeze_vit",
    "ft-qwen-8b-melhor-esforco-freeze_vit",
}
GENERAL_KINDS = {
    "general_metrics",
    "accuracy_cost",
    "preprocessing_effect",
    "resolution_effect",
    "zero_shot_vs_adapted",
}


def test_catalog_lists_five_training_curves_and_five_general_families() -> None:
    catalog = load_catalog(CATALOG_PATH)
    training = [spec for spec in catalog.figures if spec.kind == "training_curve"]
    assert {run for spec in training for run in spec.runs} == TRAINING_RUNS
    assert all("trocr" not in spec.id.lower() for spec in training)
    assert all("trocr" not in run.lower() for spec in training for run in spec.runs)
    general = {spec.kind for spec in catalog.figures if spec.kind != "training_curve"}
    assert general == GENERAL_KINDS
    assert {spec.kind for spec in catalog.tables} == GENERAL_KINDS
    for spec in catalog.figures:
        if spec.kind != "training_curve":
            assert spec.runs, f"figure '{spec.id}' must map to source runs"
    for spec in catalog.tables:
        assert spec.runs, f"table '{spec.id}' must map to source runs"


def test_committed_generated_artifacts_exist_and_record_sources() -> None:
    catalog = load_catalog(CATALOG_PATH)
    manifest = json.loads((GENERATED / "manifest.json").read_text(encoding="utf-8"))
    entries = {(item["type"], item["id"]): item for item in manifest["artifacts"]}
    assert len(catalog.figures) == 10
    assert len(catalog.tables) == 5
    for spec in catalog.figures:
        pdf = GENERATED / "figures" / f"{spec.id}.pdf"
        wrapper = GENERATED / "figures" / f"{spec.id}.tex"
        assert pdf.is_file(), f"missing generated figure: {pdf}"
        assert wrapper.is_file(), f"missing generated figure source: {wrapper}"
        entry = entries[("figure", spec.id)]
        assert entry["source_runs"], f"figure '{spec.id}' has no source runs"
        assert "figure" == entry["type"]
        assert spec.kind == entry["kind"]
        wrapper_text = wrapper.read_text(encoding="utf-8")
        pdf_text = pdf.read_bytes().decode("latin-1")
        assert "% source-runs:" in wrapper_text
        assert "source-runs:" in pdf_text
        assert pdf.read_bytes().startswith(b"%PDF-1.4")
        for run in entry["source_runs"]:
            assert run in wrapper_text, f"figure '{spec.id}' source text misses '{run}'"
            assert run in pdf_text, f"figure '{spec.id}' PDF metadata misses '{run}'"
            manifest_path = RESULTS / run / "manifest.json"
            assert manifest_path.is_file(), (
                f"figure '{spec.id}' cites missing result '{run}' ({manifest_path})"
            )
    for spec in catalog.tables:
        tex = GENERATED / "tables" / f"{spec.id}.tex"
        assert tex.is_file(), f"missing generated table: {tex}"
        entry = entries[("table", spec.id)]
        assert entry["source_runs"], f"table '{spec.id}' has no source runs"
        tex_text = tex.read_text(encoding="utf-8")
        assert "% source-runs:" in tex_text
        for run in entry["source_runs"]:
            assert run in tex_text, f"table '{spec.id}' source misses '{run}'"


def test_general_figures_use_zero_shot_v2_and_training_curves_use_history() -> None:
    catalog = load_catalog(CATALOG_PATH)
    manifest = json.loads((GENERATED / "manifest.json").read_text(encoding="utf-8"))
    entries = {item["id"]: item for item in manifest["artifacts"]}
    for spec in catalog.figures:
        if spec.kind in {"general_metrics", "accuracy_cost", "zero_shot_vs_adapted"}:
            assert "zero-shot-v2" in entries[spec.id]["source_runs"]
        if spec.kind == "training_curve":
            assert spec.runs[0] in entries[spec.id]["source_runs"]
            assert (RESULTS / spec.runs[0] / "history.jsonl").is_file()
    assert not any(
        spec.kind == "training_curve" and "trocr" in spec.id.lower() for spec in catalog.figures
    )


def test_regenerating_from_versioned_results_matches_committed_files(
    tmp_path: Path,
) -> None:
    output = tmp_path / "generated"
    build_artifacts(CATALOG_PATH, RESULTS, output)
    committed = sorted(
        path.relative_to(GENERATED)
        for path in GENERATED.rglob("*")
        if path.is_file() and path.relative_to(GENERATED).parts[0] != "visuals"
    )
    regenerated = sorted(path.relative_to(output) for path in output.rglob("*") if path.is_file())
    assert regenerated == committed, "regenerated artifact set differs from committed set"
    for relative in committed:
        assert (GENERATED / relative).read_bytes() == (output / relative).read_bytes(), (
            f"committed artifact '{relative}' is stale; run `htrbench figures build`"
        )
    visuals = GENERATED / "visuals"
    assert (visuals / "manifest.json").is_file()
    assert (visuals / "level-samples.pdf").is_file()
    assert (visuals / "qualitative-examples.pdf").is_file()


def _decode_pdf_text(raw: str) -> str:
    out = bytearray()
    index = 0
    while index < len(raw):
        char = raw[index]
        if char != "\\":
            out.extend(char.encode("latin-1"))
            index += 1
            continue
        index += 1
        if index >= len(raw):
            break
        nxt = raw[index]
        if nxt in "01234567":
            end = index + 1
            while end < len(raw) and end < index + 3 and raw[end] in "01234567":
                end += 1
            out.append(int(raw[index:end], 8))
            index = end
        else:
            out.extend(nxt.encode("latin-1"))
            index += 1
    return out.decode("cp1252")


def _visible_pdf_text(pdf: bytes) -> tuple[float, float, str, list[float]]:
    decoded = pdf.decode("latin-1")
    media = re.search(r"/MediaBox \[0 0 ([\d.]+) ([\d.]+)\]", decoded)
    assert media is not None
    stream_match = re.search(r"stream\n(.*?)\nendstream", decoded, re.S)
    assert stream_match is not None
    stream = stream_match.group(1)
    pattern = re.compile(
        r"BT /(F\d) ([\d.]+) Tf ([\d.-]+) ([\d.-]+) Td \(((?:\\.|[^\\)])*)\) Tj ET"
    )
    texts: list[str] = []
    sizes: list[float] = []
    for match in pattern.finditer(stream):
        _font, size, _x, _y, raw = match.groups()
        texts.append(_decode_pdf_text(raw))
        sizes.append(float(size))
    return float(media.group(1)), float(media.group(2)), " ".join(texts), sizes


def _strip_tex_comments(text: str) -> str:
    lines: list[str] = []
    for line in text.splitlines():
        match = re.search(r"(?<!\\)%", line)
        if match is not None:
            line = line[: match.start()]
        if line.strip():
            lines.append(line)
    return "\n".join(lines)


def _printable_table(visible: str) -> str:
    stripped = re.sub(r"\\setlength\{[^}]*\}\{[^}]*\}", "", visible)
    stripped = re.sub(r"\\(?:label|begin|end)\{[^}]*\}", "", stripped)
    return stripped.replace("\\%", "%")


def test_committed_figures_and_tables_follow_print_contract() -> None:
    catalog = load_catalog(CATALOG_PATH)
    manifest = json.loads((GENERATED / "manifest.json").read_text(encoding="utf-8"))
    entries = {(item["type"], item["id"]): item for item in manifest["artifacts"]}

    for spec in catalog.figures:
        pdf = (GENERATED / "figures" / f"{spec.id}.pdf").read_bytes()
        wrapper = (GENERATED / "figures" / f"{spec.id}.tex").read_text(encoding="utf-8")
        caption_match = re.search(r"\\caption\{([^\n]*)\}", wrapper)
        assert caption_match is not None
        caption = caption_match.group(1).replace("\\%", "%")
        assert not re.search(r"\\?#\d+", caption), f"{spec.id}: issue number in caption"
        assert "IC 95%" in caption
        assert re.search(r"\bn = ", caption), f"{spec.id}: caption lacks n"
        wide = spec.kind != "training_curve"
        assert ("\\begin{figure*}" in wrapper) == wide
        width, height, visible, sizes = _visible_pdf_text(pdf)
        assert width == (516.0 if wide else 252.0)
        assert min(sizes) >= 7.0, f"{spec.id}: font below 7 pt"
        assert "Fontes:" not in visible
        assert "source-runs" not in visible
        assert spec.title not in visible
        assert "%" in visible
        assert not re.search(r"\d+\.\d(?!\d)", visible), f"{spec.id}: dot decimal"
        for forbidden in (
            r"\bw\b",
            r"\bl\b",
            r"\bp\b",
            r"\bzs\b",
            r"\bPad\b",
            r"\bQ4B\b",
            r"\bQ8B\w*\b",
            r"train_loss",
            r"val_loss",
        ):
            assert not re.search(forbidden, visible), f"{spec.id}: leaks {forbidden}"
        for run in entries[("figure", spec.id)]["source_runs"]:
            assert run not in visible, f"{spec.id}: visible run id {run}"
            assert run in wrapper
            assert run in pdf.decode("latin-1")

    for spec in catalog.tables:
        raw = (GENERATED / "tables" / f"{spec.id}.tex").read_text(encoding="utf-8")
        visible = _strip_tex_comments(raw)
        printable = _printable_table(visible)
        caption_match = re.search(r"\\caption\{([^\n]*)\}", raw)
        assert caption_match is not None
        caption = caption_match.group(1).replace("\\%", "%")
        assert not re.search(r"\\?#\d+", caption), f"{spec.id}: issue number in caption"
        assert "IC 95%" in caption
        assert re.search(r"\bn = ", caption), f"{spec.id}: caption lacks n"
        assert "Execução" not in printable
        assert "\\texttt{" not in printable
        assert re.search(r"\d,\d", printable), f"{spec.id}: no comma decimals"
        assert "%" in printable, f"{spec.id}: no percent formatting"
        assert not re.search(r"\d+\.\d(?!\d)", printable), f"{spec.id}: dot decimal"
        for run in entries[("table", spec.id)]["source_runs"]:
            assert run not in visible, f"{spec.id}: visible run id {run}"
            assert run in raw
        for code in (
            "paddleocr",
            "qwen-4b",
            "qwen-8b",
            "words",
            "lines",
            "paragraphs",
            "preprocessing",
            "resolution",
            "none",
            "basic",
            "complete",
            "low",
            "default",
            "high",
            "zs",
        ):
            assert not re.search(rf"(?<![A-Za-z0-9]){re.escape(code)}(?![A-Za-z0-9])", printable), (
                f"{spec.id}: leaks internal code '{code}'"
            )
