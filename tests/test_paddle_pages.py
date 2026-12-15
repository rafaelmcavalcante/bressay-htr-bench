"""Whole-page contract tests for the Paddle pipeline (issue #19).

Extends ``tests/test_paddle.py`` — which owns the fake ``paddleocr`` modules,
the synthetic index builder and the cost-config helper — without duplicating
its page-pipeline tests. The focus here is the issue #19 additions:

- the page cost contract: a page is one image, so ``per_1000_pages`` uses a
  factor of 1.0 and ``cost_per_page`` is reported explicitly, regardless of
  the 446 ``crops_per_page`` configured in ``configs/custo.yaml``;
- an explicit ``crops_per_page`` is rejected at page level (a page is never
  the crop fallback);
- page rows are scored with the paragraph dehyphenation rule;
- the whole-page pipeline must reject ready crop images (``data/words/`` …)
  before writing any artifacts — the acceptance criterion that fails if the
  end-to-end experiment is accidentally fed pre-cut crops.

All engine paths go through the fake pipeline module returned by a
monkeypatched ``_import_paddleocr``; no test requires paddleocr installed,
downloads models, or touches the network.
"""

import json
from pathlib import Path

import cv2
import pyarrow.parquet as pq
import pytest
from test_paddle import (
    build_crop,
    build_index,
    make_pipeline_module,
    read_manifest,
    write_cost_config,
)

PRICE = 2.19


class TestPageCostContract:
    def test_page_cost_uses_one_image_per_page_and_ignores_the_configured_crops_per_page(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        import htrbench.paddle as paddle_module

        monkeypatch.setattr(
            paddle_module, "_import_paddleocr", lambda: make_pipeline_module(texts=["linha um"])
        )
        index, root, _ = build_index(tmp_path, n=0, pages=2)
        cost_path = write_cost_config(tmp_path / "custo.yaml", crops_per_page=446.0)
        output = tmp_path / "out"

        result = paddle_module.run_benchmark(
            index,
            root,
            output,
            level="pages",
            pipeline=True,
            det_checkpoint="FAKE-DET",
            samples=2,
            seed=42,
            device="cpu",
            cost_config=cost_path,
        )

        assert result.ok == 2
        assert result.errors == 0
        manifest = read_manifest(output)
        p50 = manifest["latency"]["p50_seconds"]
        assert manifest["per_1000_pages"]["seconds"] == pytest.approx(p50 * 1000.0, rel=1e-9), (
            "a page is one image: per_1000_pages must use a factor of 1.0 and ignore "
            f"the configured crops_per_page ({446})"
        )
        assert manifest["per_1000_pages"]["usd"] == pytest.approx(
            p50 * 1000.0 * PRICE / 3600.0, rel=1e-9
        ), "usd must price the per-1000-pages seconds at the configured GPU-hour rate"

        cost_per_page = manifest["cost_per_page"]
        assert cost_per_page["seconds"] == pytest.approx(p50, rel=1e-9), (
            "cost_per_page.seconds must equal the page latency p50"
        )
        assert cost_per_page["usd"] == pytest.approx(p50 * PRICE / 3600.0, rel=1e-9)
        assert cost_per_page["energy_joules"] == "N/A", "a CPU run has no energy reading"

    def test_explicit_crops_per_page_is_rejected_at_page_level(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        import htrbench.paddle as paddle_module

        monkeypatch.setattr(paddle_module, "_import_paddleocr", lambda: make_pipeline_module())
        index, root, _ = build_index(tmp_path, n=0, pages=2)
        cost_path = write_cost_config(tmp_path / "custo.yaml", crops_per_page=446.0)
        output = tmp_path / "out"

        with pytest.raises(paddle_module.BenchmarkError):
            paddle_module.run_benchmark(
                index,
                root,
                output,
                level="pages",
                pipeline=True,
                det_checkpoint="FAKE-DET",
                samples=2,
                seed=42,
                device="cpu",
                cost_config=cost_path,
                crops_per_page=2.0,
            )

        assert not (output / "manifest.json").exists(), (
            "a rejected run must not write any artifacts"
        )
        assert not (output / "predictions.parquet").exists()


class TestPageParagraphScoring:
    def test_page_rows_are_scored_with_the_paragraph_dehyphenation_rule(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        import htrbench.paddle as paddle_module

        monkeypatch.setattr(
            paddle_module, "_import_paddleocr", lambda: make_pipeline_module(texts=["amplamente"])
        )
        index, root, _ = build_index(tmp_path, n=0, pages=2)
        entries = [json.loads(line) for line in index.read_text(encoding="utf-8").splitlines()]
        for entry in entries:
            entry["text"] = "am-\nplamente"
        index.write_text("\n".join(json.dumps(entry) for entry in entries) + "\n", encoding="utf-8")
        cost_path = write_cost_config(tmp_path / "custo.yaml")

        paddle_module.run_benchmark(
            index,
            root,
            tmp_path / "out",
            level="pages",
            pipeline=True,
            det_checkpoint="FAKE-DET",
            samples=2,
            seed=42,
            device="cpu",
            cost_config=cost_path,
        )

        rows = pq.read_table(tmp_path / "out" / "predictions.parquet").to_pylist()
        assert len(rows) == 2
        assert all(row["em"] == 1.0 for row in rows), (
            "the page reference 'am-\\nplamente' vs prediction 'amplamente' must "
            "match exactly under the paragraph dehyphenation rule"
        )
        assert all(row["cer"] == 0.0 for row in rows)
        manifest = read_manifest(tmp_path / "out")
        assert manifest["config"]["metrics_rule"] == "paragraph_dehyphenation"


class TestPageReadyCropGuard:
    def test_page_entry_pointing_to_a_ready_crop_raises_before_writing_artifacts(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        import htrbench.paddle as paddle_module

        monkeypatch.setattr(paddle_module, "_import_paddleocr", lambda: make_pipeline_module())
        index, root, entries = build_index(tmp_path, n=0, pages=2)
        victim = entries[0]
        crop_rel = f"data/words/{victim['page']}/{victim['sample_id']}.png"
        crop_path = root / crop_rel
        crop_path.parent.mkdir(parents=True, exist_ok=True)
        assert cv2.imwrite(str(crop_path), build_crop(seed=9))
        victim["image"] = crop_rel
        index.write_text("\n".join(json.dumps(entry) for entry in entries) + "\n", encoding="utf-8")
        cost_path = write_cost_config(tmp_path / "custo.yaml")
        output = tmp_path / "out"

        with pytest.raises(paddle_module.BenchmarkError) as excinfo:
            paddle_module.run_benchmark(
                index,
                root,
                output,
                level="pages",
                pipeline=True,
                det_checkpoint="FAKE-DET",
                samples=2,
                seed=42,
                device="cpu",
                cost_config=cost_path,
            )

        message = str(excinfo.value)
        assert victim["sample_id"] in message, (
            f"the error must name the offending sample id, got: {message!r}"
        )
        assert "recorte" in message.lower() or "crop" in message.lower(), (
            f"the error must say the input is a ready crop, got: {message!r}"
        )
        assert not (output / "manifest.json").exists(), (
            "the guard must fire before any artifact is written"
        )
        assert not (output / "predictions.parquet").exists()

    def test_sample_file_with_only_crop_level_entries_is_rejected(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        import htrbench.paddle as paddle_module

        monkeypatch.setattr(paddle_module, "_import_paddleocr", lambda: make_pipeline_module())
        index, root, _ = build_index(tmp_path, n=2, level="words")
        cost_path = write_cost_config(tmp_path / "custo.yaml")
        output = tmp_path / "out"

        with pytest.raises(paddle_module.BenchmarkError) as excinfo:
            paddle_module.run_benchmark(
                index,
                root,
                output,
                level="pages",
                pipeline=True,
                det_checkpoint="FAKE-DET",
                seed=42,
                device="cpu",
                cost_config=cost_path,
                samples_file=index,
            )

        message = str(excinfo.value)
        assert "recorte" in message.lower() or "crop" in message.lower(), (
            f"a crop-only sample file must fail cleanly naming the crop problem, got: {message!r}"
        )
        assert not (output / "manifest.json").exists()
        assert not (output / "predictions.parquet").exists()
