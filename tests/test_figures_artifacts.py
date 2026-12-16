"""Audit the committed paper artifacts and figures.yaml catalog (issue #20)."""

from __future__ import annotations

import json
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
