"""Black-box tests for the ``htrbench.appendix`` seam (issue #19).

The appendix aggregates the full 88,776-sample test set for the adapted
Paddle recognizer and the zero-shot TrOCR, plus the 199-page end-to-end run.
All tests here run against small synthetic fixtures built at runtime in
``tmp_path`` (2 pages × words/lines/paragraphs, one illegible and one empty
reference); the committed real artifacts are audited separately in
``tests/test_appendix_artifacts.py``.

Layers exercised:

- the public constants and the 6-run plan (``APPENDIX_RUNS``);
- ``build_command`` / ``build_page_command`` (the exact commands the molab
  runs will execute);
- ``load_page_samples`` (whole pages in, ready crops out with a named error);
- ``aggregate_appendix`` on the synthetic fixture: manifest/summary contract,
  ADR 0016 strata, subsample comparison, cost comparison, and every error
  path (missing sample/page, zero-shot violations, adaptation violations,
  missing/duplicate cells);
- the ``htrbench appendix`` CLI (help and the clean error path).
"""

import json
import math
import re
from collections.abc import Sequence
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from test_cli import run_module

PADDLE_CHECKPOINT = "PP-OCRv6_medium_rec"
TROCR_CHECKPOINT = "microsoft/trocr-large-handwritten"
TRAIN_RUN_ID = "ft-paddle-rec"
TRAIN_SHA = "ab" * 32
COMMIT = "c1" * 20
PRICE = 2.19
PAGE_P50 = 1.5
CROP_P50 = {"words": 0.05, "lines": 0.02, "paragraphs": 0.30}

LEVELS = ("words", "lines", "paragraphs")
MODELS = ("paddleocr", "trocr")
METRIC_KEYS = ("em", "em80", "cer", "wer", "levenshtein", "similarity")
SUMMARY_HEADER = (
    "model,level,mode,stratum,samples,discarded,"
    "em,em_ci_low,em_ci_high,em80,em80_ci_low,em80_ci_high,"
    "cer,cer_ci_low,cer_ci_high,wer,wer_ci_low,wer_ci_high,"
    "levenshtein,levenshtein_ci_low,levenshtein_ci_high,"
    "similarity,similarity_ci_low,similarity_ci_high"
)

PREDICTION_SCHEMA = pa.schema(
    [
        ("sample_id", pa.string()),
        ("page", pa.string()),
        ("level", pa.string()),
        ("split", pa.string()),
        ("reference", pa.string()),
        ("prediction", pa.string()),
        ("status", pa.string()),
    ]
)

PREDICTION_OVERRIDES = {
    # dehyphenated paragraph prediction: EM 1.0 under the paragraph rule
    "paragraphs-001": "texto amplamente publicado",
    # one imperfect word prediction keeps the aggregates non-trivial
    "words-004": "texto de referência words-004 extra",
}


# ---------------------------------------------------------------------------
# Synthetic fixture
# ---------------------------------------------------------------------------


def full_test_set_entries() -> list[dict]:
    """The full test-set universe: 8 samples over two pages.

    words-002 carries the ADR 0016 illegible marker, words-003 a fully empty
    reference (discarded), both lines samples are illegible so the lines
    ``no_illegible`` stratum is empty, paragraphs-001 has the hyphen break.
    """
    entries: list[dict] = []

    def add(level: str, index: int, page: str, text: str) -> None:
        sample_id = f"{level}-{index:03d}"
        entries.append(
            {
                "sample_id": sample_id,
                "level": level,
                "page": page,
                "split": "test",
                "image": f"data/{level}/{page}/{sample_id}.png",
                "text": text,
            }
        )

    add("words", 1, "p001", "texto de referência words-001")
    add("words", 2, "p001", "texto de referência words-002 @@?@@")
    add("words", 3, "p002", "")
    add("words", 4, "p002", "texto de referência words-004")
    add("lines", 1, "p001", "texto de referência lines-001 @@?@@")
    add("lines", 2, "p002", "texto de referência lines-002 @@?@@")
    add("paragraphs", 1, "p001", "texto am-\nplamente publicado")
    add("paragraphs", 2, "p002", "texto de referência paragraphs-002")
    return entries


def main_sample_entries() -> list[dict]:
    """The 2,400-style subsample: a subset of the test set."""
    wanted = {"words-001", "words-004", "lines-001", "paragraphs-001"}
    return [entry for entry in full_test_set_entries() if entry["sample_id"] in wanted]


def page_sample_entries() -> list[dict]:
    return [
        {
            "sample_id": "p001",
            "page": "p001",
            "level": "pages",
            "split": "test",
            "image": "data/pages/p001/p001.png",
            "text": "texto am-\nplamente publicado",
        },
        {
            "sample_id": "p002",
            "page": "p002",
            "level": "pages",
            "split": "test",
            "image": "data/pages/p002/p002.png",
            "text": "texto da página p002",
        },
    ]


def write_jsonl(path: Path, entries: Sequence[dict]) -> Path:
    path.write_text("\n".join(json.dumps(entry) for entry in entries) + "\n", encoding="utf-8")
    return path


def training_manifest_data() -> dict:
    return {
        "command": "train",
        "run_id": TRAIN_RUN_ID,
        "seed": 42,
        "commit": COMMIT,
        "checkpoint": PADDLE_CHECKPOINT,
        "weights": {
            "sha256": TRAIN_SHA,
            "base_checkpoint": PADDLE_CHECKPOINT,
            "path": "export",
        },
        "adaptation": {
            "run_id": TRAIN_RUN_ID,
            "base_checkpoint": PADDLE_CHECKPOINT,
            "method": "full",
            "seed": 42,
        },
    }


def run_weights() -> dict:
    return {
        "sha256": TRAIN_SHA,
        "base_checkpoint": PADDLE_CHECKPOINT,
        "path": "results/ft-paddle-rec/export",
    }


def run_adaptation() -> dict:
    return {
        "run_id": TRAIN_RUN_ID,
        "base_checkpoint": PADDLE_CHECKPOINT,
        "method": "full",
        "seed": 42,
    }


def write_appendix_run(path: Path, model: str, level: str, entries: Sequence[dict]) -> Path:
    """One appendix run directory (manifest.json + predictions.parquet)."""
    path.mkdir(parents=True, exist_ok=True)
    is_paddle = model == "paddleocr"
    mode = "pipeline" if level == "paragraphs" else ("rec" if is_paddle else "line")
    rows = [
        {
            "sample_id": entry["sample_id"],
            "page": entry["page"],
            "level": entry["level"],
            "split": entry["split"],
            "reference": entry["text"],
            "prediction": PREDICTION_OVERRIDES.get(entry["sample_id"], entry["text"]),
            "status": "ok",
        }
        for entry in entries
    ]
    pq.write_table(
        pa.Table.from_pylist(rows, schema=PREDICTION_SCHEMA), path / "predictions.parquet"
    )
    checkpoint = PADDLE_CHECKPOINT if is_paddle else TROCR_CHECKPOINT
    config: dict = {
        "checkpoint": checkpoint,
        "level": level,
        "split": "test",
        "seed": 42,
        "sample_file": "results/test-set.jsonl",
    }
    manifest: dict = {
        "command": "benchmark",
        "model": model,
        "checkpoint": checkpoint,
        "mode": mode,
        "level": level,
        "split": "test",
        "seed": 42,
        "commit": COMMIT,
        "experiment": "adapted" if is_paddle else "zero-shot",
        "config": config,
        "hardware": {"kind": "gpu", "name": "test-gpu", "cpu_count": 8},
        "device": "gpu",
        "latency": {
            "p50_seconds": CROP_P50[level],
            "p95_seconds": CROP_P50[level] * 2.0,
            "total_seconds": CROP_P50[level] * len(entries),
            "samples": len(entries),
            "throughput_images_per_second": 1.0 / CROP_P50[level],
        },
        "pricing": {
            "price_per_gpu_hour": PRICE,
            "currency": "USD",
            "source": "test market price",
            "consulted": "2026-12-06",
        },
        "per_1000_pages": {
            "seconds": CROP_P50[level] * 1000.0,
            "usd": CROP_P50[level] * 1000.0 * PRICE / 3600.0,
            "energy_joules": 5000.0,
        },
    }
    if is_paddle:
        config["model_dir"] = "results/ft-paddle-rec/export"
        manifest["weights"] = run_weights()
        manifest["adaptation"] = run_adaptation()
    if mode == "pipeline":
        manifest["pipeline"] = {"detector": True, "recognizer": True}
    (path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return path


def write_page_run(path: Path, entries: Sequence[dict]) -> Path:
    """The end-to-end page run: Paddle pipeline over whole pages."""
    path.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "sample_id": entry["sample_id"],
            "page": entry["page"],
            "level": entry["level"],
            "split": entry["split"],
            "reference": entry["text"],
            "prediction": PREDICTION_OVERRIDES.get(entry["sample_id"], entry["text"]),
            "status": "ok",
        }
        for entry in entries
    ]
    pq.write_table(
        pa.Table.from_pylist(rows, schema=PREDICTION_SCHEMA), path / "predictions.parquet"
    )
    manifest = {
        "command": "benchmark",
        "model": "paddleocr",
        "checkpoint": PADDLE_CHECKPOINT,
        "mode": "pipeline",
        "level": "pages",
        "split": "test",
        "seed": 42,
        "commit": COMMIT,
        "experiment": "adapted",
        "engine": "paddle",
        "pipeline": {"detector": True, "recognizer": True},
        "config": {
            "checkpoint": PADDLE_CHECKPOINT,
            "level": "pages",
            "split": "test",
            "seed": 42,
            "model_dir": "results/ft-paddle-rec/export",
            "sample_file": "results/page-samples.jsonl",
        },
        "hardware": {"kind": "gpu", "name": "test-gpu", "cpu_count": 8},
        "device": "gpu",
        "latency": {
            "p50_seconds": PAGE_P50,
            "p95_seconds": PAGE_P50 * 1.1,
            "total_seconds": PAGE_P50 * len(entries),
            "samples": len(entries),
            "throughput_images_per_second": len(entries) / (PAGE_P50 * len(entries)),
        },
        "energy": {
            "j_per_image": 125.0,
            "total_joules": 125.0 * len(entries),
            "samples": len(entries),
        },
        "pricing": {
            "price_per_gpu_hour": PRICE,
            "currency": "USD",
            "source": "test market price",
            "consulted": "2026-12-06",
        },
        "per_1000_pages": {
            "seconds": PAGE_P50 * 1000.0,
            "usd": PAGE_P50 * 1000.0 * PRICE / 3600.0,
            "energy_joules": 125.0 * 1000.0,
        },
        "samples": len(entries),
        "counts": {"total": len(entries), "ok": len(entries), "errors": 0},
        "weights": run_weights(),
        "adaptation": run_adaptation(),
    }
    (path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return path


def build_fixture(tmp_path: Path) -> dict:
    """Build every input ``aggregate_appendix`` needs; return its paths."""
    entries = full_test_set_entries()
    test_set = write_jsonl(tmp_path / "test-set.jsonl", entries)
    main_samples = write_jsonl(tmp_path / "main-samples.jsonl", main_sample_entries())
    page_samples = write_jsonl(tmp_path / "page-samples.jsonl", page_sample_entries())
    training_manifest = tmp_path / "training-manifest.json"
    training_manifest.write_text(json.dumps(training_manifest_data()), encoding="utf-8")

    runs_root = tmp_path / "runs"
    runs: dict[str, list[Path]] = {}
    for model in MODELS:
        for level in LEVELS:
            level_entries = [e for e in entries if e["level"] == level]
            write_appendix_run(
                runs_root / model / f"appendix-{model}-{level}", model, level, level_entries
            )
        runs[model] = [runs_root / model]

    page_run = write_page_run(tmp_path / "page-paddle-adapted", page_sample_entries())
    return {
        "entries": entries,
        "test_set": test_set,
        "main_samples": main_samples,
        "page_samples": page_samples,
        "page_run": page_run,
        "training_manifest": training_manifest,
        "runs": runs,
        "runs_root": runs_root,
    }


def aggregate_into(fx: dict, output: Path, **kwargs) -> object:
    from htrbench.appendix import aggregate_appendix

    return aggregate_appendix(
        fx["runs"],
        fx["test_set"],
        fx["main_samples"],
        fx["page_samples"],
        fx["page_run"],
        output,
        training_manifest=fx["training_manifest"],
        seed=42,
        resamples=50,
        **kwargs,
    )


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_summary(path: Path) -> tuple[list[str], list[list[str]]]:
    rows = list(__import__("csv").reader(path.read_text(encoding="utf-8").splitlines()))
    return rows[0], rows[1:]


def is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def flag_value(command: list[str], flag: str) -> str:
    assert flag in command, f"command {command} is missing {flag}"
    index = command.index(flag)
    return command[index + 1]


@pytest.fixture(scope="module")
def aggregated(tmp_path_factory) -> dict:
    """One aggregate over the shared synthetic fixture, built once."""
    tmp = tmp_path_factory.mktemp("appendix-aggregate")
    fx = build_fixture(tmp)
    output = tmp / "appendix"
    result = aggregate_into(fx, output)
    return {
        "fx": fx,
        "result": result,
        "output": output,
        "manifest": read_json(output / "manifest.json"),
        "summary": read_summary(output / "summary.csv"),
    }


# ---------------------------------------------------------------------------
# 1. Constants and the 6-run plan
# ---------------------------------------------------------------------------


class TestConstantsAndRunPlan:
    def test_public_constants_pin_the_appendix_plan(self) -> None:
        from htrbench.appendix import (
            APPENDIX_LEVELS,
            APPENDIX_MODELS,
            PADDLE_CHECKPOINT,
            PAGE_RUN_ID,
            TEST_PAGES,
            TEST_SET_COUNTS,
            TEST_SET_TOTAL,
            TROCR_CHECKPOINT,
        )

        assert PADDLE_CHECKPOINT == "PP-OCRv6_medium_rec"
        assert TROCR_CHECKPOINT == "microsoft/trocr-large-handwritten"
        assert APPENDIX_LEVELS == ("words", "lines", "paragraphs")
        assert APPENDIX_MODELS == ("paddleocr", "trocr")
        assert TEST_SET_COUNTS == {"words": 82026, "lines": 5916, "paragraphs": 834}
        assert TEST_SET_TOTAL == 88776
        assert TEST_PAGES == 199
        assert PAGE_RUN_ID == "page-paddle-adapted"

    def test_appendix_runs_are_exactly_six_entries_in_canonical_order(self) -> None:
        from htrbench.appendix import APPENDIX_RUNS

        assert len(APPENDIX_RUNS) == 6
        assert [spec.run_id for spec in APPENDIX_RUNS] == [
            f"appendix-{model}-{level}" for model in MODELS for level in LEVELS
        ]
        for spec in APPENDIX_RUNS:
            assert spec.model in MODELS
            assert spec.level in LEVELS
            assert spec.pipeline is (spec.level == "paragraphs"), (
                f"{spec.run_id}: pipeline only at paragraphs"
            )
            assert spec.adapted is (spec.model == "paddleocr"), (
                f"{spec.run_id}: only the Paddle runs are adapted"
            )
            if spec.model == "paddleocr":
                assert spec.checkpoint == PADDLE_CHECKPOINT
            else:
                assert spec.checkpoint == TROCR_CHECKPOINT, (
                    "TrOCR is zero-shot: microsoft/trocr-large-handwritten, never a "
                    "fine-tuned checkpoint"
                )


# ---------------------------------------------------------------------------
# 2. build_command / build_page_command
# ---------------------------------------------------------------------------


class TestBuildCommand:
    def test_paddle_rec_run_uses_the_paddle_venv_and_the_adapted_export(
        self, tmp_path: Path
    ) -> None:
        from htrbench.appendix import APPENDIX_RUNS, build_command

        spec = next(s for s in APPENDIX_RUNS if s.run_id == "appendix-paddleocr-words")
        command = build_command(tmp_path, spec)

        assert command[:3] == [str(tmp_path / ".venv-paddle" / "bin" / "python"), "-m", "htrbench"]
        assert command[3:5] == ["benchmark", "--model"]
        assert flag_value(command, "--model") == "paddleocr"
        assert flag_value(command, "--level") == "words"
        assert flag_value(command, "--sample-file") == "results/test-set.jsonl"
        assert flag_value(command, "--output") == "results/appendix-paddleocr-words"
        assert flag_value(command, "--index") == "data/bressay-index.jsonl", (
            "the benchmark command must point at the whole BRESSAY index"
        )
        assert flag_value(command, "--root") == "data/bressay"
        assert flag_value(command, "--device") == "gpu"
        assert flag_value(command, "--cost-config") == "configs/custo.yaml"
        assert flag_value(command, "--checkpoint") == PADDLE_CHECKPOINT
        assert flag_value(command, "--model-dir") == "results/ft-paddle-rec/export"
        assert flag_value(command, "--engine") == "paddle"
        assert command[command.index("--input-shape") + 1 : command.index("--input-shape") + 4] == [
            "3",
            "48",
            "320",
        ]
        assert "--pipeline" not in command, "words runs the isolated recognizer"
        assert "--crops-per-page" not in command

    def test_paddle_paragraph_pipeline_run_carries_the_pipeline_flag(self, tmp_path: Path) -> None:
        from htrbench.appendix import APPENDIX_RUNS, build_command

        spec = next(s for s in APPENDIX_RUNS if s.run_id == "appendix-paddleocr-paragraphs")
        command = build_command(tmp_path, spec)

        assert command[0] == str(tmp_path / ".venv-paddle" / "bin" / "python")
        assert "--pipeline" in command
        assert flag_value(command, "--level") == "paragraphs"

    def test_trocr_words_run_uses_the_main_venv_and_the_zero_shot_checkpoint(
        self, tmp_path: Path
    ) -> None:
        from htrbench.appendix import APPENDIX_RUNS, build_command

        spec = next(s for s in APPENDIX_RUNS if s.run_id == "appendix-trocr-words")
        command = build_command(tmp_path, spec)

        assert command[0] == str(tmp_path / ".venv" / "bin" / "python"), (
            "TrOCR words/lines run in the main venv, not the Paddle one"
        )
        assert flag_value(command, "--model") == "trocr"
        assert flag_value(command, "--checkpoint") == TROCR_CHECKPOINT
        assert flag_value(command, "--index") == "data/bressay-index.jsonl"
        assert flag_value(command, "--root") == "data/bressay"
        assert "--pipeline" not in command
        assert "--model-dir" not in command and "--engine" not in command, (
            "the zero-shot TrOCR must not reference the adapted Paddle export"
        )

    def test_trocr_paragraph_pipeline_run_uses_the_paddle_venv(self, tmp_path: Path) -> None:
        from htrbench.appendix import APPENDIX_RUNS, build_command

        spec = next(s for s in APPENDIX_RUNS if s.run_id == "appendix-trocr-paragraphs")
        command = build_command(tmp_path, spec)

        assert command[0] == str(tmp_path / ".venv-paddle" / "bin" / "python"), (
            "any pipeline run needs the Paddle venv for the detector"
        )
        assert "--pipeline" in command
        assert flag_value(command, "--checkpoint") == TROCR_CHECKPOINT

    def test_build_page_command_is_the_whole_page_run_without_crops_per_page(
        self, tmp_path: Path
    ) -> None:
        from htrbench.appendix import build_page_command

        command = build_page_command(tmp_path)

        assert command[0] == str(tmp_path / ".venv-paddle" / "bin" / "python")
        assert command[1:4] == ["-m", "htrbench", "benchmark"]
        assert flag_value(command, "--model") == "paddleocr"
        assert flag_value(command, "--level") == "pages"
        assert "--pipeline" in command
        assert flag_value(command, "--model-dir") == "results/ft-paddle-rec/export"
        assert flag_value(command, "--engine") == "paddle"
        assert flag_value(command, "--checkpoint") == PADDLE_CHECKPOINT
        assert command[command.index("--input-shape") + 1 : command.index("--input-shape") + 4] == [
            "3",
            "48",
            "320",
        ]
        assert flag_value(command, "--sample-file") == "results/page-samples.jsonl"
        assert flag_value(command, "--output") == "results/page-paddle-adapted"
        assert flag_value(command, "--index") == "data/bressay-index.jsonl", (
            "the whole-page run must resolve page images from the BRESSAY index"
        )
        assert flag_value(command, "--root") == "data/bressay"
        assert flag_value(command, "--device") == "gpu"
        assert flag_value(command, "--cost-config") == "configs/custo.yaml"
        assert "--crops-per-page" not in command, (
            "a page is one image: the cost factor must stay 1.0"
        )


# ---------------------------------------------------------------------------
# 3. load_page_samples
# ---------------------------------------------------------------------------


class TestLoadPageSamples:
    def test_accepts_whole_page_test_entries(self, tmp_path: Path) -> None:
        from htrbench.appendix import load_page_samples

        path = write_jsonl(tmp_path / "page-samples.jsonl", page_sample_entries())

        loaded = load_page_samples(path)

        assert [entry["sample_id"] for entry in loaded] == ["p001", "p002"]

    def test_rejects_a_crop_entry_naming_the_sample_id_and_level(self, tmp_path: Path) -> None:
        from htrbench.appendix import AppendixError, load_page_samples

        entries = page_sample_entries()
        entries[1] = {
            "sample_id": "0442-W03",
            "page": "0442",
            "level": "words",
            "split": "test",
            "image": "data/words/0442/0442-W03.png",
            "text": "palavra recortada",
        }
        path = write_jsonl(tmp_path / "crops.jsonl", entries)

        with pytest.raises(AppendixError) as excinfo:
            load_page_samples(path)

        message = str(excinfo.value)
        assert "0442-W03" in message, f"the error must name the sample id, got: {message!r}"
        assert "words" in message, f"the error must name the level, got: {message!r}"
        assert "recorte" in message.lower() or "crop" in message.lower(), (
            f"the error must say it is a crop, not a whole page, got: {message!r}"
        )

    @pytest.mark.parametrize(
        "mutation",
        ["duplicate", "missing-file", "empty-file", "wrong-split", "missing-field"],
    )
    def test_rejects_invalid_sample_files(self, tmp_path: Path, mutation: str) -> None:
        from htrbench.appendix import AppendixError, load_page_samples

        entries = page_sample_entries()
        if mutation == "duplicate":
            entries = entries + [entries[0]]
            path = write_jsonl(tmp_path / "pages.jsonl", entries)
        elif mutation == "missing-file":
            path = tmp_path / "absent.jsonl"
        elif mutation == "empty-file":
            path = tmp_path / "pages.jsonl"
            path.write_text("", encoding="utf-8")
        elif mutation == "wrong-split":
            entries[0]["split"] = "training"
            path = write_jsonl(tmp_path / "pages.jsonl", entries)
        else:
            del entries[0]["image"]
            path = write_jsonl(tmp_path / "pages.jsonl", entries)

        with pytest.raises(AppendixError):
            load_page_samples(path)


# ---------------------------------------------------------------------------
# 4. aggregate_appendix — outputs and contract
# ---------------------------------------------------------------------------


class TestAggregateOutputs:
    def test_result_and_output_files_follow_the_contract(self, aggregated) -> None:
        from htrbench.appendix import AppendixResult

        _fx, result, output = aggregated["fx"], aggregated["result"], aggregated["output"]

        assert isinstance(result, AppendixResult)
        assert result.models == 2
        assert result.samples == 8, "the aggregate must cover the full synthetic test set"
        assert result.output == output
        assert result.manifest == output / "manifest.json"
        assert result.summary == output / "summary.csv"
        assert result.manifest.is_file()
        assert result.summary.is_file()

    def test_manifest_records_provenance_samples_and_expected_counts(self, aggregated) -> None:
        manifest = aggregated["manifest"]

        assert manifest["command"] == "appendix"
        assert re.fullmatch(r"[0-9a-f]{40}", str(manifest["commit"]))
        assert manifest["seed"] == 42
        assert manifest["resamples"] == 50
        assert manifest["bootstrap"] == "cluster_page"
        assert manifest["strata"] == ["all", "no_illegible"]

        assert manifest["samples"]["count"] == 8
        assert manifest["samples"]["counts"] == {"words": 4, "lines": 2, "paragraphs": 2}
        assert manifest["main_samples"]["count"] == 4
        assert manifest["expected"]["counts"] == {
            "words": 82026,
            "lines": 5916,
            "paragraphs": 834,
        }
        assert manifest["expected"]["total"] == 88776
        assert manifest["expected"]["pages"] == 199

    def test_manifest_models_separate_adapted_paddle_from_zero_shot_trocr(self, aggregated) -> None:
        manifest = aggregated["manifest"]

        assert set(manifest["models"]) == set(MODELS)
        paddle = manifest["models"]["paddleocr"]
        assert paddle["checkpoint"] == PADDLE_CHECKPOINT
        assert paddle["adapted"] is True
        assert paddle["weights"]["sha256"] == TRAIN_SHA
        assert paddle["adaptation"]["run_id"] == TRAIN_RUN_ID
        assert set(paddle["levels"]) == set(LEVELS)
        assert paddle["runs"]

        trocr = manifest["models"]["trocr"]
        assert trocr["checkpoint"] == TROCR_CHECKPOINT, (
            "the manifest must register the explicit zero-shot TrOCR checkpoint"
        )
        assert trocr["zero_shot"] is True
        assert trocr["adapted"] is False
        assert "weights" not in trocr and "adaptation" not in trocr, (
            "the TrOCR aggregate entry must not carry weights/adaptation blocks"
        )
        assert set(trocr["levels"]) == set(LEVELS)
        assert trocr["runs"]

    def test_level_entries_carry_mode_discarded_and_strata(self, aggregated) -> None:
        manifest = aggregated["manifest"]

        for model in MODELS:
            for level in LEVELS:
                entry = manifest["models"][model]["levels"][level]
                assert entry["mode"] == ("pipeline" if level == "paragraphs" else "isolated")
                assert isinstance(entry["discarded"], int)
                for stratum in ("all", "no_illegible"):
                    block = entry["strata"][stratum]
                    assert isinstance(block["samples"], int)
                    if block["samples"] == 0:
                        assert block["metrics"] is None
                    else:
                        assert set(block["metrics"]) == set(METRIC_KEYS)
                        for _metric, values in block["metrics"].items():
                            assert is_number(values["estimate"])
                            assert len(values["ci95"]) == 2
                            assert all(is_number(v) for v in values["ci95"])

    def test_summary_csv_has_the_exact_header_and_twelve_ordered_rows(self, aggregated) -> None:
        header, rows = aggregated["summary"]

        assert ",".join(header) == SUMMARY_HEADER
        expected_keys = [
            (model, level, stratum)
            for model in MODELS
            for level in LEVELS
            for stratum in ("all", "no_illegible")
        ]
        assert len(rows) == 12
        assert [(row[0], row[1], row[3]) for row in rows] == expected_keys
        for row in rows:
            assert row[2] == ("pipeline" if row[1] == "paragraphs" else "isolated")

    def test_summary_rows_match_the_manifest_values(self, aggregated) -> None:
        manifest, (_header, rows) = aggregated["manifest"], aggregated["summary"]

        for row in rows:
            model, level, stratum = row[0], row[1], row[3]
            block = manifest["models"][model]["levels"][level]["strata"][stratum]
            if block["samples"] == 0:
                assert all(cell == "N/A" for cell in row[6:]), (
                    "an empty stratum must render N/A metric cells in summary.csv"
                )
                continue
            assert row[4] == str(block["samples"])
            assert row[5] == str(block["discarded"])
            for offset, metric in enumerate(METRIC_KEYS):
                values = block["metrics"][metric]
                assert float(row[6 + offset * 3]) == pytest.approx(values["estimate"])
                assert float(row[7 + offset * 3]) == pytest.approx(values["ci95"][0])
                assert float(row[8 + offset * 3]) == pytest.approx(values["ci95"][1])


# ---------------------------------------------------------------------------
# 5. aggregate_appendix — ADR 0016, subsample comparison, cost comparison
# ---------------------------------------------------------------------------


class TestAggregatePolicyBlocks:
    def test_strata_follow_the_adr_0016_policy(self, aggregated) -> None:
        manifest = aggregated["manifest"]

        words = manifest["models"]["paddleocr"]["levels"]["words"]
        assert words["discarded"] == 1, "the fully empty reference must be counted as discarded"
        assert words["strata"]["all"]["samples"] == 3
        assert words["strata"]["no_illegible"]["samples"] == 2, (
            "no_illegible must exclude the @@?@@ sample"
        )

        lines = manifest["models"]["paddleocr"]["levels"]["lines"]
        assert lines["strata"]["all"]["samples"] == 2
        assert lines["strata"]["no_illegible"]["samples"] == 0
        assert lines["strata"]["no_illegible"]["metrics"] is None

        for model in MODELS:
            paragraphs = manifest["models"][model]["levels"]["paragraphs"]
            assert paragraphs["strata"]["all"]["metrics"]["em"]["estimate"] == pytest.approx(1.0), (
                "the dehyphenated paragraph prediction must be an exact match"
            )

    def test_subsample_comparison_covers_every_cell_and_names_the_interval(
        self, aggregated
    ) -> None:
        manifest = aggregated["manifest"]

        entries = manifest["subsample_comparison"]
        assert len(entries) == 2 * 3 * 6
        seen = {(entry["model"], entry["level"], entry["metric"]) for entry in entries}
        assert seen == {
            (model, level, metric) for model in MODELS for level in LEVELS for metric in METRIC_KEYS
        }
        for entry in entries:
            assert entry["stratum"] == "all"
            assert is_number(entry["full_estimate"])
            assert len(entry["full_ci95"]) == 2
            assert is_number(entry["subsample_estimate"])
            assert len(entry["subsample_ci95"]) == 2
            assert entry["difference"] == pytest.approx(
                entry["subsample_estimate"] - entry["full_estimate"]
            )
            assert isinstance(entry["within_full_ci"], bool)
            assert isinstance(entry["samples_full"], int)
            assert isinstance(entry["samples_subsample"], int)

        words_em = next(
            entry
            for entry in entries
            if (entry["model"], entry["level"], entry["metric"]) == ("paddleocr", "words", "em")
        )
        assert words_em["samples_full"] == 3
        assert words_em["samples_subsample"] == 2

        assert isinstance(manifest["subsample_discussion"], str)
        assert manifest["subsample_discussion"].strip(), (
            "the comparison must be discussed in the manifest"
        )

    def test_cost_comparison_derives_per_page_costs_and_explains_the_divergence(
        self, aggregated
    ) -> None:
        manifest = aggregated["manifest"]
        cost = manifest["cost_comparison"]

        end_to_end = cost["end_to_end"]
        assert end_to_end["run_id"] == "page-paddle-adapted"
        assert end_to_end["pages"] == 2
        assert end_to_end["seconds_per_page"] == pytest.approx(PAGE_P50)
        assert end_to_end["usd_per_page"] == pytest.approx(
            PAGE_P50 * 1000.0 * PRICE / 3600.0 / 1000.0
        )
        assert is_number(end_to_end["energy_joules_per_page"])
        assert end_to_end["per_1000_pages"]["seconds"] == pytest.approx(PAGE_P50 * 1000.0)

        derived = cost["derived_by_crop"]
        assert set(derived) == set(LEVELS)
        crops_per_page = {"words": 4 / 2, "lines": 2 / 2, "paragraphs": 2 / 2}
        for level in LEVELS:
            block = derived[level]
            assert block["crops_per_page"] == pytest.approx(crops_per_page[level]), (
                "crops_per_page must be the level count divided by the distinct pages "
                "in the test set"
            )
            assert block["seconds_per_crop"] == pytest.approx(CROP_P50[level])
            assert block["seconds_per_page"] == pytest.approx(
                CROP_P50[level] * crops_per_page[level]
            )
            assert block["usd_per_page"] == pytest.approx(
                CROP_P50[level] * crops_per_page[level] * PRICE / 3600.0
            )
            assert block["ratio_to_end_to_end"] == pytest.approx(
                block["seconds_per_page"] / end_to_end["seconds_per_page"]
            )

        assert isinstance(cost["explanation"], str)
        assert cost["explanation"].strip(), (
            "the end-to-end vs derived divergence must be explained in the manifest"
        )


# ---------------------------------------------------------------------------
# 6. aggregate_appendix — error paths
# ---------------------------------------------------------------------------


class TestAggregateErrors:
    def test_missing_sample_raises_error_naming_the_count_and_first_id(
        self, tmp_path: Path
    ) -> None:
        from htrbench.appendix import AppendixError

        fx = build_fixture(tmp_path)
        run_dir = fx["runs_root"] / "paddleocr" / "appendix-paddleocr-words"
        table = pq.read_table(run_dir / "predictions.parquet")
        victim = "words-004"
        rows = [row for row in table.to_pylist() if row["sample_id"] != victim]
        pq.write_table(
            pa.Table.from_pylist(rows, schema=PREDICTION_SCHEMA),
            run_dir / "predictions.parquet",
        )

        with pytest.raises(AppendixError) as excinfo:
            aggregate_into(fx, tmp_path / "out")

        message = str(excinfo.value)
        assert re.search(r"1 sample\(s\) missing", message), (
            f"the error must name the missing count, got: {message!r}"
        )
        assert victim in message, f"the error must name the first missing id, got: {message!r}"

    def test_missing_page_raises_error_naming_the_count_and_first_id(self, tmp_path: Path) -> None:
        from htrbench.appendix import AppendixError

        fx = build_fixture(tmp_path)
        run_dir = fx["page_run"]
        table = pq.read_table(run_dir / "predictions.parquet")
        victim = "p002"
        rows = [row for row in table.to_pylist() if row["sample_id"] != victim]
        pq.write_table(
            pa.Table.from_pylist(rows, schema=PREDICTION_SCHEMA),
            run_dir / "predictions.parquet",
        )

        with pytest.raises(AppendixError) as excinfo:
            aggregate_into(fx, tmp_path / "out")

        message = str(excinfo.value)
        assert re.search(r"1 .*missing", message), (
            f"the error must name the missing page count, got: {message!r}"
        )
        assert victim in message, f"the error must name the first missing page, got: {message!r}"

    @pytest.mark.parametrize(
        "mutation", ["weights", "adaptation", "adapted-checkpoint", "adapted-experiment"]
    )
    def test_trocr_zero_shot_contract_violations_are_rejected(
        self, tmp_path: Path, mutation: str
    ) -> None:
        from htrbench.appendix import AppendixError

        fx = build_fixture(tmp_path)
        run_dir = fx["runs_root"] / "trocr" / "appendix-trocr-words"
        manifest = read_json(run_dir / "manifest.json")
        if mutation == "weights":
            manifest["weights"] = run_weights()
        elif mutation == "adaptation":
            manifest["adaptation"] = run_adaptation()
        elif mutation == "adapted-checkpoint":
            manifest["checkpoint"] = PADDLE_CHECKPOINT
        else:
            manifest["experiment"] = "adapted"
        (run_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

        with pytest.raises(AppendixError) as excinfo:
            aggregate_into(fx, tmp_path / "out")

        message = str(excinfo.value)
        assert "trocr" in message.lower(), f"the error must name the model, got: {message!r}"
        assert "zero-shot" in message.lower(), (
            f"the error must say the TrOCR runs are zero-shot, got: {message!r}"
        )

    @pytest.mark.parametrize(
        "mutation", ["drop-weights", "drop-adaptation", "wrong-sha", "wrong-base", "wrong-run-id"]
    )
    def test_paddle_adaptation_contract_violations_are_rejected(
        self, tmp_path: Path, mutation: str
    ) -> None:
        from htrbench.appendix import AppendixError

        fx = build_fixture(tmp_path)
        run_dir = fx["runs_root"] / "paddleocr" / "appendix-paddleocr-lines"
        manifest = read_json(run_dir / "manifest.json")
        if mutation == "drop-weights":
            del manifest["weights"]
        elif mutation == "drop-adaptation":
            del manifest["adaptation"]
        elif mutation == "wrong-sha":
            manifest["weights"]["sha256"] = "ff" * 32
        elif mutation == "wrong-base":
            manifest["weights"]["base_checkpoint"] = "PP-OCRv5_mobile_rec"
        else:
            manifest["adaptation"]["run_id"] = "some-other-training-run"
        (run_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

        with pytest.raises(AppendixError) as excinfo:
            aggregate_into(fx, tmp_path / "out")

        assert "appendix-paddleocr-lines" in str(excinfo.value) or "paddleocr" in str(
            excinfo.value
        ), f"the error must name the offending run, got: {excinfo.value!r}"

    def test_a_missing_model_level_cell_is_rejected_naming_it(self, tmp_path: Path) -> None:
        from htrbench.appendix import AppendixError

        fx = build_fixture(tmp_path)
        missing = fx["runs_root"] / "trocr" / "appendix-trocr-lines"
        for artifact in ("manifest.json", "predictions.parquet"):
            (missing / artifact).unlink()
        missing.rmdir()

        with pytest.raises(AppendixError) as excinfo:
            aggregate_into(fx, tmp_path / "out")

        message = str(excinfo.value)
        assert "trocr" in message and "lines" in message, (
            f"the error must name the missing (model, level) cell, got: {message!r}"
        )

    def test_a_duplicated_model_level_cell_is_rejected_naming_it(self, tmp_path: Path) -> None:
        from htrbench.appendix import AppendixError

        fx = build_fixture(tmp_path)
        duplicate = fx["runs_root"] / "paddleocr" / "appendix-paddleocr-words-copy"
        entries = [e for e in full_test_set_entries() if e["level"] == "words"]
        write_appendix_run(duplicate, "paddleocr", "words", entries)

        with pytest.raises(AppendixError) as excinfo:
            aggregate_into(fx, tmp_path / "out")

        message = str(excinfo.value)
        assert "paddleocr" in message and "words" in message, (
            f"the error must name the duplicated (model, level) cell, got: {message!r}"
        )


# ---------------------------------------------------------------------------
# 7. CLI
# ---------------------------------------------------------------------------


class TestAppendixCli:
    def test_help_lists_the_aggregate_subcommand(self) -> None:
        result = run_module("appendix", "--help")

        assert result.returncode == 0, result.stderr
        assert "aggregate" in result.stdout
        assert "Traceback" not in result.stdout + result.stderr

    def test_aggregate_help_lists_the_required_options(self) -> None:
        result = run_module("appendix", "aggregate", "--help")

        assert result.returncode == 0, result.stderr
        for option in (
            "--run",
            "--test-set",
            "--main-samples",
            "--page-samples",
            "--page-run",
            "--training-manifest",
            "--output",
            "--seed",
            "--resamples",
        ):
            assert option in result.stdout, f"aggregate --help must list {option}"

    def test_aggregate_error_path_exits_one_without_traceback(self, tmp_path: Path) -> None:
        result = run_module(
            "appendix",
            "aggregate",
            "--run",
            f"paddleocr={tmp_path / 'no-such-runs'}",
            "--test-set",
            str(tmp_path / "no-test-set.jsonl"),
            "--main-samples",
            str(tmp_path / "no-main.jsonl"),
            "--page-samples",
            str(tmp_path / "no-pages.jsonl"),
            "--page-run",
            str(tmp_path / "no-page-run"),
            "--training-manifest",
            str(tmp_path / "no-training.json"),
            "--output",
            str(tmp_path / "out"),
        )

        assert result.returncode == 1
        combined = result.stdout + result.stderr
        assert "Traceback" not in combined, "AppendixError must not surface a traceback"
        assert result.stderr.startswith("htrbench appendix aggregate: "), (
            "the error must be printed as 'htrbench appendix aggregate: <error>'"
        )
