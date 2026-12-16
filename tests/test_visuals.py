"""Tests for the visual BRESSAY figures (issue #79)."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from htrbench.visuals import VisualsError, build_visuals

REPO_ROOT = Path(__file__).resolve().parent.parent
QWEN_RUN = "zs-v2-qwen-8b-lines-gpu"
PADDLE_RUN = "zs-v2-paddleocr-lines-gpu"
EXPECTED_KINDS = [
    "success",
    "long_line_collapse",
    "vlm_hallucination",
    "illegible",
    "em_vs_em80",
]


def write_png(path: Path, width: int, height: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = np.full((height, width, 3), 245, dtype=np.uint8)
    image[: max(1, height // 8), :] = 20
    image[max(1, height // 2), :] = 80
    image[:, : max(1, width // 16)] = 30
    assert cv2.imwrite(str(path), image)


def line_record(
    sample_id: str, page: str, reference: str, qwen: str, paddle: str
) -> dict[str, Any]:
    return {
        "sample_id": sample_id,
        "level": "lines",
        "split": "test",
        "page": page,
        "image": f"data/lines/{page}/{sample_id}.png",
        "text": reference,
        "_qwen": qwen,
        "_paddle": paddle,
    }


def make_fixture(tmp_path: Path, variant: str = "default") -> dict[str, Path]:
    root = tmp_path / "bressay"
    results = tmp_path / "results"
    results.mkdir(parents=True)

    words = [
        {
            "sample_id": "w-1",
            "level": "words",
            "split": "test",
            "page": "1001-001",
            "image": "data/words/1001-001/w-1.png",
            "text": "alpha",
        },
        {
            "sample_id": "w-2",
            "level": "words",
            "split": "test",
            "page": "1002-001",
            "image": "data/words/1002-001/w-2.png",
            "text": "beta",
        },
    ]
    paragraphs = [
        {
            "sample_id": "p-1",
            "level": "paragraphs",
            "split": "test",
            "page": "1003-001",
            "image": "data/paragraphs/1003-001/p-1.png",
            "text": "Este é um parágrafo de exemplo com gabarito longo o bastante.",
        }
    ]
    pages = [
        {
            "sample_id": "page-1",
            "level": "pages",
            "split": "test",
            "page": "1004-001",
            "image": "data/pages/1004-001/page-1.png",
            "text": "Página de exemplo com gabarito para a figura de níveis.",
        }
    ]

    success_page = "2001-001"
    success_lines = [
        line_record(
            "L-S1",
            success_page,
            "uma linha correta de exemplo",
            "uma linha correta de exemplo",
            "uma linha correta de exemplo",
        )
    ]
    if variant == "no_clean_success":
        success_lines = []
    elif variant == "tie":
        success_lines = [
            line_record("L-S1", success_page, "linha correta exemplo", "linha correta exemplo", ""),
            line_record(
                "L-S2", "4002-001", "outra linha correta exemplo", "outra linha correta exemplo", ""
            ),
        ]
    elif variant in {"repeat_alt", "repeat_only"}:
        success_lines = [
            line_record("L-S1", "3001-001", "linha correta exemplo", "linha correta exemplo", "")
        ]

    lines = [
        *success_lines,
        line_record("L-E1", "2003-001", "   ", "", ""),
        line_record(
            "L-I1",
            "2004-001",
            "texto legível @@???@@ fim",
            "texto legível fim",
            "texto legível fim",
        ),
        line_record("L-L1", "2005-001", "linha longa de exemplo " * 7, "", ""),
        line_record(
            "L-H1",
            "2006-001",
            "A educação transforma a sociedade brasileira.",
            "zzz zzz zzz zzz zzz zzz",
            "zzz",
        ),
    ]
    if variant == "repeat_alt":
        lines.extend(
            [
                line_record(
                    "L-M1a",
                    "3001-002",
                    "educação brasileira contemporânea",
                    "educação brasileira contemporâne",
                    "",
                ),
                line_record(
                    "L-M1b",
                    "3002-001",
                    "formação acadêmica brasileira",
                    "formação acadêmica brasileir",
                    "",
                ),
            ]
        )
    elif variant == "repeat_only":
        lines.append(
            line_record(
                "L-M1",
                "3001-002",
                "educação brasileira contemporânea",
                "educação brasileira contemporâne",
                "",
            )
        )
    else:
        lines.append(
            line_record(
                "L-M1",
                "2007-001",
                "educação brasileira contemporânea",
                "educação brasileira contemporâne",
                "",
            )
        )

    all_records = [*words, *lines, *paragraphs, *pages]
    for record in all_records:
        suffix = record["level"]
        if suffix == "words":
            write_png(root / record["image"], 24, 14)
        elif suffix == "lines":
            write_png(root / record["image"], 90, 16)
        elif suffix == "paragraphs":
            write_png(root / record["image"], 110, 70)
        else:
            write_png(root / record["image"], 110, 130)

    def public(record: dict[str, Any]) -> dict[str, Any]:
        return {key: value for key, value in record.items() if not key.startswith("_")}

    samples_path = results / "zero-shot" / "samples.jsonl"
    samples_path.parent.mkdir(parents=True, exist_ok=True)
    sample_entries = [*words, *lines, *paragraphs]
    samples_path.write_text(
        "".join(json.dumps(public(entry), ensure_ascii=False) + "\n" for entry in sample_entries),
        encoding="utf-8",
    )
    page_samples_path = results / "page-samples.jsonl"
    page_samples_path.write_text(
        "".join(json.dumps(entry, ensure_ascii=False) + "\n" for entry in pages),
        encoding="utf-8",
    )

    for run_id, key in ((QWEN_RUN, "_qwen"), (PADDLE_RUN, "_paddle")):
        run_dir = results / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        rows = [
            {
                "sample_id": entry["sample_id"],
                "page": entry["page"],
                "level": "lines",
                "split": "test",
                "reference": entry["text"],
                "prediction": entry[key],
                "status": "ok",
                "error": "",
            }
            for entry in lines
        ]
        pq.write_table(pa.Table.from_pylist(rows), run_dir / "predictions.parquet")
        (run_dir / "manifest.json").write_text(
            json.dumps({"command": "benchmark", "run_id": run_id, "level": "lines"}),
            encoding="utf-8",
        )

    return {
        "dataset_root": root,
        "results": results,
        "samples": samples_path,
        "page_samples": page_samples_path,
        "output": tmp_path / "out",
    }


def run_build(fixture: dict[str, Path], output: Path | None = None, **kwargs: Any) -> Path:
    target = output or fixture["output"]
    build_visuals(
        fixture["dataset_root"],
        fixture["results"],
        target,
        samples_path=fixture["samples"],
        page_samples_path=fixture["page_samples"],
        **kwargs,
    )
    return target


def manifest_for(output: Path) -> dict[str, Any]:
    return json.loads((output / "manifest.json").read_text(encoding="utf-8"))


def artifact(manifest: dict[str, Any], figure_id: str) -> dict[str, Any]:
    return next(item for item in manifest["artifacts"] if item["id"] == figure_id)


def content_stream(pdf_bytes: bytes) -> bytes:
    for match in re.finditer(rb"\d+ 0 obj\n(.*?)\nendobj\n", pdf_bytes, re.S):
        body = match.group(1)
        if b"stream\n" in body and b"/Subtype /Image" not in body and b"/Filter" not in body:
            return body.split(b"stream\n", 1)[1].rsplit(b"endstream", 1)[0]
    raise AssertionError("PDF has no content stream")


def font_sizes(pdf_bytes: bytes) -> list[float]:
    return [
        float(value) for value in re.findall(rb"/F[12] ([0-9.]+) Tf", content_stream(pdf_bytes))
    ]


def test_build_visuals_generates_deterministic_pdfs_and_auditable_manifest(
    tmp_path: Path,
) -> None:
    fixture = make_fixture(tmp_path)
    out1 = run_build(fixture, tmp_path / "out1", seed=42)
    out2 = run_build(fixture, tmp_path / "out2", seed=42)

    files1 = sorted(p.relative_to(out1) for p in out1.rglob("*") if p.is_file())
    files2 = sorted(p.relative_to(out2) for p in out2.rglob("*") if p.is_file())
    assert files1 == files2
    assert files1 == [
        Path("level-samples.pdf"),
        Path("manifest.json"),
        Path("qualitative-examples.pdf"),
    ]
    for relative in files1:
        assert (out1 / relative).read_bytes() == (out2 / relative).read_bytes()

    manifest = manifest_for(out1)
    assert manifest["seed"] == 42
    assert manifest["fallback"] is False
    license_info = manifest["license"]
    assert license_info["dataset"] == "BRESSAY"
    assert "Terms of Usage" in license_info["source"]
    assert len(license_info["source_sha256"]) == 64
    assert license_info["verdict"] == "allowed_noncommercial_with_citation"
    assert license_info["dataset_images_used"] is True
    assert license_info["fallback_mode"] is None
    assert len(license_info["citations"]) >= 2
    assert license_info["doc"] == "docs/termos-imagens-bressay.md"

    ids = [item["id"] for item in manifest["artifacts"]]
    assert ids == ["level-samples", "qualitative-examples"]
    for item in manifest["artifacts"]:
        pdf_path = out1 / item["path"]
        pdf_bytes = pdf_path.read_bytes()
        assert pdf_bytes.startswith(b"%PDF-1.4")
        assert item["sha256"] == hashlib.sha256(pdf_bytes).hexdigest()
        assert min(font_sizes(pdf_bytes)) >= 7.0

    level_item = artifact(manifest, "level-samples")
    assert "criterion" in level_item and level_item["criterion"]
    assert level_item["sources"]["samples"] == str(fixture["samples"])
    assert level_item["sources"]["page_samples"] == str(fixture["page_samples"])
    level_selections = level_item["selections"]
    assert [entry["level"] for entry in level_selections] == [
        "words",
        "lines",
        "paragraphs",
        "pages",
    ]
    for entry in level_selections:
        for field in ("sample_id", "page", "writer", "image", "reference", "source", "selection"):
            assert entry[field]
        assert (fixture["dataset_root"] / entry["image"]).is_file()
        assert entry["reference"].strip()
        assert "@@" not in entry["reference"]

    qualitative = artifact(manifest, "qualitative-examples")
    assert qualitative["source_runs"] == sorted([QWEN_RUN, PADDLE_RUN])
    selections = qualitative["selections"]
    assert [entry["kind"] for entry in selections] == EXPECTED_KINDS
    by_kind = {entry["kind"]: entry for entry in selections}
    for entry in selections:
        for field in (
            "run",
            "source",
            "sample_id",
            "page",
            "writer",
            "image",
            "reference",
            "prediction",
            "selection",
        ):
            assert field in entry and entry[field] is not None
        assert (fixture["dataset_root"] / entry["image"]).is_file()

    success = by_kind["success"]
    assert success["run"] == QWEN_RUN
    assert success["em"] == 1.0
    assert success["has_illegible"] is False
    assert success["reference"].strip() and success["prediction"].strip()

    long_line = by_kind["long_line_collapse"]
    assert long_line["run"] == PADDLE_RUN
    assert len(long_line["reference"]) >= 120
    assert len(long_line["prediction"].strip()) <= 0.2 * len(long_line["reference"])
    assert long_line["em"] == 0.0

    vlm = by_kind["vlm_hallucination"]
    assert vlm["run"] == QWEN_RUN
    assert vlm["em"] == 0.0 and vlm["em80"] == 0.0
    assert vlm["prediction"].strip()
    assert vlm["has_illegible"] is False

    illegible = by_kind["illegible"]
    assert illegible["has_illegible"] is True
    assert "@@???@@" in illegible["reference"]

    em80 = by_kind["em_vs_em80"]
    assert em80["em"] == 0.0 and em80["em80"] == 1.0
    assert em80["similarity"] >= 0.8

    level_pdf = (out1 / "level-samples.pdf").read_bytes()
    qualitative_pdf = (out1 / "qualitative-examples.pdf").read_bytes()
    assert level_pdf.count(b"/Subtype /Image") >= 4
    assert qualitative_pdf.count(b"/Subtype /Image") >= 5
    assert success["sample_id"].encode("ascii") in qualitative_pdf


def test_selection_never_uses_empty_or_illegible_reference_as_success(
    tmp_path: Path,
) -> None:
    fixture = make_fixture(tmp_path / "default")
    out = run_build(fixture)
    manifest = manifest_for(out)
    success = next(
        entry
        for entry in artifact(manifest, "qualitative-examples")["selections"]
        if entry["kind"] == "success"
    )
    assert success["sample_id"] == "L-S1"

    fixture = make_fixture(tmp_path / "only_empty", variant="no_clean_success")
    with pytest.raises(VisualsError) as excinfo:
        run_build(fixture)
    message = str(excinfo.value)
    assert "success" in message
    assert QWEN_RUN in message


def test_selection_avoids_repeated_page_and_writer_when_alternative(
    tmp_path: Path,
) -> None:
    fixture = make_fixture(tmp_path, variant="repeat_alt")
    out = run_build(fixture)
    selections = artifact(manifest_for(out), "qualitative-examples")["selections"]
    em80 = next(entry for entry in selections if entry["kind"] == "em_vs_em80")
    assert em80["sample_id"] == "L-M1b"
    assert em80["page"] == "3002-001"
    assert em80["writer"] == "3002"
    assert em80["repeat_reason"] is None
    pages = [entry["page"] for entry in selections]
    writers = [entry["writer"] for entry in selections]
    assert len(pages) == len(set(pages))
    assert len(writers) == len(set(writers))


def test_selection_records_reason_when_repeat_is_unavoidable(tmp_path: Path) -> None:
    fixture = make_fixture(tmp_path, variant="repeat_only")
    out = run_build(fixture)
    selections = artifact(manifest_for(out), "qualitative-examples")["selections"]
    em80 = next(entry for entry in selections if entry["kind"] == "em_vs_em80")
    assert em80["sample_id"] == "L-M1"
    assert em80["repeat_reason"]
    assert "writer" in em80["repeat_reason"] or "page" in em80["repeat_reason"]


def test_tie_break_is_deterministic_with_seed(tmp_path: Path) -> None:
    fixture = make_fixture(tmp_path, variant="tie")
    first = manifest_for(run_build(fixture, tmp_path / "out1", seed=42))
    second = manifest_for(run_build(fixture, tmp_path / "out2", seed=42))
    first_success = next(
        entry
        for entry in artifact(first, "qualitative-examples")["selections"]
        if entry["kind"] == "success"
    )
    second_success = next(
        entry
        for entry in artifact(second, "qualitative-examples")["selections"]
        if entry["kind"] == "success"
    )
    assert first_success["sample_id"] in {"L-S1", "L-S2"}
    assert first_success["sample_id"] == second_success["sample_id"]
    assert first_success["selection"] == second_success["selection"]


def test_missing_run_fails_explicitly(tmp_path: Path) -> None:
    fixture = make_fixture(tmp_path)
    shutil.rmtree(fixture["results"] / PADDLE_RUN)
    with pytest.raises(VisualsError) as excinfo:
        run_build(fixture)
    message = str(excinfo.value)
    assert PADDLE_RUN in message
    assert "predictions.parquet" in message


def test_missing_prediction_fails_explicitly_naming_sample_and_run(tmp_path: Path) -> None:
    fixture = make_fixture(tmp_path)
    predictions_path = fixture["results"] / QWEN_RUN / "predictions.parquet"
    table = pq.read_table(predictions_path).to_pylist()
    filtered = [row for row in table if row["sample_id"] != "L-H1"]
    pq.write_table(pa.Table.from_pylist(filtered), predictions_path)
    with pytest.raises(VisualsError) as excinfo:
        run_build(fixture)
    message = str(excinfo.value)
    assert QWEN_RUN in message
    assert "L-H1" in message
    assert str(fixture["samples"]) in message


@pytest.mark.parametrize("mode", ["missing", "corrupt"])
def test_missing_or_corrupt_dataset_image_fails_explicitly(tmp_path: Path, mode: str) -> None:
    fixture = make_fixture(tmp_path)
    image_path = fixture["dataset_root"] / "data" / "lines" / "2001-001" / "L-S1.png"
    if mode == "missing":
        image_path.unlink()
    else:
        image_path.write_bytes(b"not a valid png")
    with pytest.raises(VisualsError) as excinfo:
        run_build(fixture)
    message = str(excinfo.value)
    assert str(image_path) in message
    assert "data fetch" in message
    assert "dataset" in message.lower()


def test_restrictive_license_policy_uses_fallback_without_dataset_images(
    tmp_path: Path,
) -> None:
    fixture = make_fixture(tmp_path)
    out = tmp_path / "fallback"
    build_visuals(
        tmp_path / "nonexistent-dataset",
        fixture["results"],
        out,
        samples_path=fixture["samples"],
        page_samples_path=fixture["page_samples"],
        seed=42,
        license_policy="restrictive",
    )
    manifest = manifest_for(out)
    assert manifest["fallback"] is True
    license_info = manifest["license"]
    assert license_info["policy"] == "restrictive"
    assert license_info["verdict"] == "restrictive_fallback"
    assert license_info["fallback_mode"] == "schematic_no_dataset_images"
    assert license_info["dataset_images_used"] is False
    for name in ("level-samples.pdf", "qualitative-examples.pdf"):
        pdf_bytes = (out / name).read_bytes()
        assert pdf_bytes.startswith(b"%PDF-1.4")
        assert b"/Subtype /Image" not in pdf_bytes
        assert b"Fallback" in content_stream(pdf_bytes)
        assert min(font_sizes(pdf_bytes)) >= 7.0


def test_unknown_license_policy_fails_explicitly(tmp_path: Path) -> None:
    fixture = make_fixture(tmp_path)
    with pytest.raises(VisualsError) as excinfo:
        run_build(fixture, license_policy="maybe")
    assert "license" in str(excinfo.value).lower()


def test_cli_visuals_build_generates_artifacts(tmp_path: Path) -> None:
    fixture = make_fixture(tmp_path)
    output = tmp_path / "cli-out"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "htrbench",
            "visuals",
            "build",
            "--dataset-root",
            str(fixture["dataset_root"]),
            "--results",
            str(fixture["results"]),
            "--samples",
            str(fixture["samples"]),
            "--page-samples",
            str(fixture["page_samples"]),
            "--output",
            str(output),
            "--seed",
            "42",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=REPO_ROOT,
    )
    assert result.returncode == 0, result.stderr
    assert "manifest" in result.stdout
    assert "Traceback" not in result.stdout + result.stderr
    manifest = manifest_for(output)
    assert manifest["seed"] == 42
    assert (output / "level-samples.pdf").is_file()
    assert (output / "qualitative-examples.pdf").is_file()


def test_committed_visual_artifacts_and_license_note_are_auditable() -> None:
    license_doc = REPO_ROOT / "docs" / "termos-imagens-bressay.md"
    assert license_doc.is_file()
    note = license_doc.read_text(encoding="utf-8")
    assert "Terms of Usage" in note
    assert "não comercial" in note
    assert "fallback" in note.lower()

    visuals_dir = REPO_ROOT / "paper" / "generated" / "visuals"
    manifest_text = (visuals_dir / "manifest.json").read_text(encoding="utf-8")
    assert "/home/" not in manifest_text
    manifest = json.loads(manifest_text)
    assert manifest["seed"] == 42
    assert manifest["fallback"] is False
    license_info = manifest["license"]
    assert license_info["dataset_images_used"] is True
    assert license_info["verdict"] == "allowed_noncommercial_with_citation"
    assert len(license_info["source_sha256"]) == 64
    assert license_info["doc"] == "docs/termos-imagens-bressay.md"

    files = sorted(p.name for p in visuals_dir.iterdir() if p.is_file())
    assert files == ["level-samples.pdf", "manifest.json", "qualitative-examples.pdf"]

    level_item = artifact(manifest, "level-samples")
    qualitative = artifact(manifest, "qualitative-examples")
    for item in (level_item, qualitative):
        pdf_path = visuals_dir / item["path"]
        pdf_bytes = pdf_path.read_bytes()
        assert pdf_bytes.startswith(b"%PDF-1.4")
        assert item["sha256"] == hashlib.sha256(pdf_bytes).hexdigest()
        assert pdf_bytes.count(b"/Subtype /Image") >= 4
        assert min(font_sizes(pdf_bytes)) >= 7.0

    assert [entry["level"] for entry in level_item["selections"]] == [
        "words",
        "lines",
        "paragraphs",
        "pages",
    ]
    assert [entry["kind"] for entry in qualitative["selections"]] == EXPECTED_KINDS
    assert qualitative["source_runs"] == sorted([QWEN_RUN, PADDLE_RUN])
