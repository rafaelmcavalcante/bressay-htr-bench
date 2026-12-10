"""Black-box tests for the zero-shot evaluation (issues #12, #38 and #49).

Three layers are exercised:

- The ``htrbench.evaluate`` public seam (``EvaluateError``, ``EvaluateResult``,
  ``REQUIRED_MODELS``, ``APPLICABLE_LEVELS``, ``evaluate``) against small
  synthetic fixtures built at runtime in ``tmp_path``: a samples JSONL with
  words/lines/paragraphs ids — including illegible (``@@?@@``) and fully empty
  references — and run directories (``predictions.parquet`` +
  ``manifest.json``).  Since issue #49 every model covers all three levels,
  runs carry a resolvable ``device`` (explicit ``manifest["device"]`` with the
  ``manifest["hardware"]["kind"]`` fallback), PaddleOCR may contribute CPU and
  GPU runs at the same level, and each ``(model, level, device)`` cell is
  scored on two strata (``all`` and ``no_illegible``).
- The ``htrbench evaluate`` CLI subcommand, run as ``python -m htrbench`` with
  the same subprocess harness as ``test_cli.py``.
- The benchmark ``--sample-file`` / ``samples_file`` support and the
  provenance helper ``htrbench.provenance.current_commit``, tested through the
  injected-transcriber paths of the three benchmark modules.

The evaluation only needs ``htrbench.metrics`` (score, cluster_bootstrap_ci,
paired_bootstrap); the tests recompute expected aggregates with those public
functions instead of reimplementing formulas.
"""

import csv
import json
import math
import re
from collections.abc import Sequence
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from test_cli import run_module
from test_paddle import FakeTranscriber, build_index, write_cost_config

REPO_ROOT = Path(__file__).resolve().parent.parent

CHECKPOINTS = {
    "paddleocr": "PP-OCRv6_medium_rec",
    "trocr": "microsoft/trocr-large-handwritten",
    "qwen-4b": "Qwen/Qwen3-VL-4B-Instruct",
    "qwen-8b": "Qwen/Qwen3-VL-8B-Instruct",
}

MODEL_LEVELS = {
    "paddleocr": ("words", "lines", "paragraphs"),
    "trocr": ("words", "lines", "paragraphs"),
    "qwen-4b": ("words", "lines", "paragraphs"),
    "qwen-8b": ("words", "lines", "paragraphs"),
}

SAMPLE_COUNTS = {"words": 5, "lines": 4, "paragraphs": 3}
TOTAL_SAMPLES = sum(SAMPLE_COUNTS.values())
LEVEL_ORDER = ("words", "lines", "paragraphs")
MODEL_ORDER = ("paddleocr", "trocr", "qwen-4b", "qwen-8b")
STRATA_ORDER = ("all", "no_illegible")

METRIC_KEYS = ("em", "em80", "cer", "wer", "levenshtein", "similarity")

SUMMARY_HEADER = (
    "model,level,mode,device,stratum,samples,discarded,"
    "em,em_ci_low,em_ci_high,em80,em80_ci_low,em80_ci_high,"
    "cer,cer_ci_low,cer_ci_high,wer,wer_ci_low,wer_ci_high,"
    "levenshtein,levenshtein_ci_low,levenshtein_ci_high,"
    "similarity,similarity_ci_low,similarity_ci_high"
)

SUMMARY_COLUMNS = SUMMARY_HEADER.split(",")

PREDICTION_SCHEMA = pa.schema(
    [
        ("sample_id", pa.string()),
        ("page", pa.string()),
        ("level", pa.string()),
        ("split", pa.string()),
        ("reference", pa.string()),
        ("prediction", pa.string()),
    ]
)

# The paddleocr lines run carries one imperfect prediction so the aggregate is
# not trivially 1.0 everywhere.
IMPERFECT_SAMPLE = "lines-002"
IMPERFECT_PREDICTION = "texto de referência lines-002 extra"

# Paragraph reference with a hyphen + line break, the BRESSAY dehyphenation
# case (issue #38): scoring it with paragraph=True against a dehyphenated
# prediction must give EM 1, while the plain word/line score gives 0.
HYPHEN_REFERENCE = "texto am-\nplamente publicado"
HYPHEN_SAMPLE = "paragraphs-001"

PARAGRAPH_PREDICTIONS: dict[str, dict[str, str]] = {
    "paddleocr": {HYPHEN_SAMPLE: "texto amplamente publicado"},
    "qwen-4b": {HYPHEN_SAMPLE: "texto amplamente publicado"},
    "qwen-8b": {HYPHEN_SAMPLE: "texto amplamente publicado"},
    # TrOCR misrecognizes the dehyphenated word, so its normalized paragraph EM
    # differs from the other models and the paired comparison is non-trivial.
    "trocr": {HYPHEN_SAMPLE: "texto amplamentemente publicado"},
}

# Issue #49 fixtures: one illegible reference per level (marker @@?@@ on an
# otherwise evaluable text) and fully empty references on words and lines.
ILLEGIBLE_SAMPLES = {"words": "words-004", "lines": "lines-003", "paragraphs": "paragraphs-003"}
EMPTY_SAMPLES = {"words": "words-005", "lines": "lines-004"}

# Expected (model, level, device) strata counts for the synthetic fixture:
# discarded = fully empty references, excluded from both strata.
EXPECTED_STRATA_COUNTS = {
    "words": {"all": 4, "no_illegible": 3, "discarded": 1},
    "lines": {"all": 3, "no_illegible": 2, "discarded": 1},
    "paragraphs": {"all": 3, "no_illegible": 2, "discarded": 0},
}

# Aggregate discarded report over the synthetic fixture.
EXPECTED_DISCARDED = {"total": 2, "by_level": {"words": 1, "lines": 1, "paragraphs": 0}}


# ---------------------------------------------------------------------------
# Synthetic fixtures: samples JSONL and run directories
# ---------------------------------------------------------------------------


def sample_text(sample_id: str, level: str) -> str:
    """Raw reference text for one synthetic sample."""
    if sample_id == HYPHEN_SAMPLE:
        return HYPHEN_REFERENCE
    if sample_id in EMPTY_SAMPLES.values():
        return ""
    if sample_id == ILLEGIBLE_SAMPLES[level]:
        return f"texto de referência {sample_id} @@?@@"
    return f"texto de referência {sample_id}"


def write_samples_jsonl(tmp_path: Path) -> tuple[Path, list[dict]]:
    """Write the synthetic main sample set; return (path, entries)."""
    entries: list[dict] = []
    for level in LEVEL_ORDER:
        for i in range(1, SAMPLE_COUNTS[level] + 1):
            sample_id = f"{level}-{i:03d}"
            entries.append(
                {
                    "sample_id": sample_id,
                    "level": level,
                    "page": f"page{(i - 1) // 2 + 1:02d}",
                    "split": "test",
                    "text": sample_text(sample_id, level),
                }
            )
    path = tmp_path / "main-samples.jsonl"
    path.write_text("\n".join(json.dumps(entry) for entry in entries) + "\n", encoding="utf-8")
    return path, entries


def default_run_mode(model: str, level: str) -> str:
    """The mode a real benchmark manifest would carry for this cell."""
    if level == "paragraphs":
        return "pipeline" if model in ("paddleocr", "trocr") else "vlm"
    return {"paddleocr": "rec", "trocr": "line"}.get(model, "vlm")


def write_run_dir(
    path: Path,
    model: str,
    level: str,
    entries: Sequence[dict],
    *,
    checkpoint: str | None = None,
    prediction_for: dict[str, str] | None = None,
    manifest_overrides: dict | None = None,
    drop_fields: Sequence[str] = (),
    mode: str | None = None,
    device: str | None = None,
    hardware_kind: str = "cpu",
) -> Path:
    """Write one run directory (predictions.parquet + manifest.json).

    ``device`` writes the explicit ``manifest["device"]`` field; when ``None``
    the manifest carries no device and evaluation must fall back to
    ``manifest["hardware"]["kind"]``.
    """
    path.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "sample_id": entry["sample_id"],
            "page": entry["page"],
            "level": entry["level"],
            "split": entry["split"],
            "reference": entry["text"],
            "prediction": (prediction_for or {}).get(entry["sample_id"], entry["text"]),
        }
        for entry in entries
    ]
    pq.write_table(
        pa.Table.from_pylist(rows, schema=PREDICTION_SCHEMA), path / "predictions.parquet"
    )

    manifest: dict = {
        "model": model,
        "checkpoint": checkpoint if checkpoint is not None else CHECKPOINTS[model],
        "mode": mode if mode is not None else default_run_mode(model, level),
        "level": level,
        "split": "test",
        "seed": 42,
        "commit": "f" * 40,
        "config": {
            "cost_config": "configs/custo.yaml",
            "checkpoint": checkpoint if checkpoint is not None else CHECKPOINTS[model],
            "level": level,
            "split": "test",
            "seed": 42,
        },
        "hardware": {"kind": hardware_kind, "name": f"test-{hardware_kind}", "cpu_count": 4},
    }
    if device is not None:
        manifest["device"] = device
    manifest.update(manifest_overrides or {})
    for field in drop_fields:
        manifest.pop(field, None)
    (path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return path


def device_run_dir(run_paths: dict[str, Path], model: str, level: str, device: str) -> Path:
    """The run directory written for one (model, level, device) cell."""
    return run_paths[model] / f"{level}-{device}"


def build_full_fixture(
    tmp_path: Path, *, paddle_devices: Sequence[str] = ("cpu",)
) -> tuple[Path, list[dict], dict[str, Path]]:
    """Build the samples file plus run trees for all four models.

    PaddleOCR gets one run per requested device (explicit ``device`` field);
    the other models get a single run with no ``device`` field and
    ``hardware.kind=gpu`` so resolution must fall back to hardware.  Returns
    (samples path, entries, mapping of canonical model id to its run parent
    directory, whose subdirectories hold one run per level and device).
    """
    samples_path, entries = write_samples_jsonl(tmp_path)
    by_level = {level: [e for e in entries if e["level"] == level] for level in SAMPLE_COUNTS}
    runs_root = tmp_path / "runs"
    run_paths: dict[str, Path] = {}
    for model, levels in MODEL_LEVELS.items():
        run_paths[model] = runs_root / model
        devices = paddle_devices if model == "paddleocr" else ("gpu",)
        for level in levels:
            for device in devices:
                prediction_for: dict[str, str] = {}
                if model == "paddleocr" and level == "lines" and device == "cpu":
                    prediction_for[IMPERFECT_SAMPLE] = IMPERFECT_PREDICTION
                if level == "paragraphs":
                    prediction_for.update(PARAGRAPH_PREDICTIONS[model])
                if model == "paddleocr":
                    write_run_dir(
                        device_run_dir(run_paths, model, level, device),
                        model,
                        level,
                        by_level[level],
                        prediction_for=prediction_for,
                        device=device,
                        hardware_kind=device,
                    )
                else:
                    write_run_dir(
                        device_run_dir(run_paths, model, level, device),
                        model,
                        level,
                        by_level[level],
                        prediction_for=prediction_for,
                        device=None,
                        hardware_kind="gpu",
                    )
    return samples_path, entries, run_paths


def run_manifest(path: Path) -> dict:
    return json.loads((path / "manifest.json").read_text(encoding="utf-8"))


def run_rows(path: Path) -> dict[str, dict]:
    """Return the run's parquet rows keyed by sample_id."""
    table = pq.read_table(path / "predictions.parquet")
    return {row["sample_id"]: row for row in table.to_pylist()}


def read_summary(path: Path) -> tuple[list[str], list[list[str]]]:
    reader = list(csv.reader(path.read_text(encoding="utf-8").splitlines()))
    return reader[0], reader[1:]


def is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def expected_summary_keys(paddle_devices: Sequence[str] = ("cpu",)) -> list[tuple[str, ...]]:
    """The (model, level, device, stratum) rows summary.csv must contain, in order."""
    keys: list[tuple[str, ...]] = []
    for model in MODEL_ORDER:
        devices = paddle_devices if model == "paddleocr" else ("gpu",)
        for level in LEVEL_ORDER:
            for device in devices:
                for stratum in STRATA_ORDER:
                    keys.append((model, level, device, stratum))
    return keys


def strata_entry(manifest: dict, model: str, level: str, device: str, stratum: str) -> dict:
    return manifest["models"][model]["levels"][level]["devices"][device]["strata"][stratum]


def evaluable_split(rows: Sequence[dict], *, paragraph: bool) -> tuple[list[dict], list[dict]]:
    """Split run rows into evaluable samples and the no_illegible subset."""
    from htrbench.metrics import normalize_paragraph_text, normalize_text, score

    normalize = normalize_paragraph_text if paragraph else normalize_text
    evaluable = [row for row in rows if normalize(row["reference"])]
    no_illegible = [
        row
        for row in evaluable
        if not score(row["reference"], row["prediction"], paragraph=paragraph).has_illegible
    ]
    return evaluable, no_illegible


# ---------------------------------------------------------------------------
# 1. Public seam constants
# ---------------------------------------------------------------------------


class TestSeamConstants:
    def test_required_models_maps_the_four_canonical_ids_to_their_checkpoints(self) -> None:
        from htrbench.evaluate import REQUIRED_MODELS

        assert REQUIRED_MODELS == CHECKPOINTS

    def test_applicable_levels_matches_model_granularity(self) -> None:
        from htrbench.evaluate import APPLICABLE_LEVELS

        assert APPLICABLE_LEVELS == MODEL_LEVELS

    def test_evaluate_error_is_an_exception(self) -> None:
        from htrbench.evaluate import EvaluateError

        assert issubclass(EvaluateError, Exception)


# ---------------------------------------------------------------------------
# 2. Successful aggregation of four complete model result sets
# ---------------------------------------------------------------------------


class TestEvaluateSuccess:
    def test_result_fields_and_output_files(self, tmp_path: Path) -> None:
        from htrbench.evaluate import EvaluateResult, evaluate

        samples_path, _, run_paths = build_full_fixture(tmp_path)
        output = tmp_path / "eval-out"

        result = evaluate(
            {model: [path] for model, path in run_paths.items()},
            samples_path,
            output,
        )

        assert isinstance(result, EvaluateResult)
        assert result.models == 4
        assert result.samples == TOTAL_SAMPLES
        assert Path(result.output) == output
        assert Path(result.summary) == output / "summary.csv"
        assert (output / "manifest.json").exists()
        assert (output / "summary.csv").exists()

    def test_aggregate_manifest_records_provenance_and_sample_set(self, tmp_path: Path) -> None:
        from htrbench.evaluate import evaluate

        samples_path, _, run_paths = build_full_fixture(tmp_path)

        result = evaluate(
            {model: [path] for model, path in run_paths.items()},
            samples_path,
            tmp_path / "eval-out",
        )

        manifest = json.loads((result.output / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["command"] == "evaluate"
        assert manifest["experiment"] == "zero-shot"
        assert manifest["seed"] == 42
        assert manifest["resamples"] == 2000
        assert manifest["bootstrap"] == "cluster_page"
        assert manifest["samples"]["count"] == TOTAL_SAMPLES
        assert manifest["samples"]["levels"] == SAMPLE_COUNTS
        assert "main-samples.jsonl" in manifest["samples"]["path"]
        assert manifest["strata"] == ["all", "no_illegible"], (
            "the aggregate manifest must declare the two strata of issue #49"
        )

    def test_aggregate_manifest_records_discarded_empty_references(self, tmp_path: Path) -> None:
        from htrbench.evaluate import evaluate

        samples_path, _, run_paths = build_full_fixture(tmp_path)

        result = evaluate(
            {model: [path] for model, path in run_paths.items()},
            samples_path,
            tmp_path / "eval-out",
        )

        manifest = json.loads((result.output / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["discarded"]["empty_reference"] == EXPECTED_DISCARDED, (
            "fully empty references must be counted per level and in total"
        )

    def test_aggregate_manifest_models_carry_source_manifest_provenance(
        self, tmp_path: Path
    ) -> None:
        from htrbench.evaluate import evaluate

        samples_path, _, run_paths = build_full_fixture(tmp_path)

        result = evaluate(
            {model: [path] for model, path in run_paths.items()},
            samples_path,
            tmp_path / "eval-out",
        )

        manifest = json.loads((result.output / "manifest.json").read_text(encoding="utf-8"))
        assert set(manifest["models"]) == set(CHECKPOINTS)
        paddle = manifest["models"]["paddleocr"]
        assert paddle["checkpoint"] == CHECKPOINTS["paddleocr"]
        run_entry = paddle["runs"][0]
        for key in (
            "path",
            "manifest",
            "samples",
            "device",
            "commit",
            "seed",
            "config",
            "hardware",
        ):
            assert key in run_entry, f"run entry must carry {key!r} from the source manifest"
        assert run_entry["device"] == "cpu", "the explicit manifest device must be reported"
        assert run_entry["commit"] == "f" * 40
        assert run_entry["seed"] == 42
        assert run_entry["config"]["cost_config"] == "configs/custo.yaml"
        assert run_entry["hardware"]["kind"] == "cpu"

        trocr_entry = manifest["models"]["trocr"]["runs"][0]
        assert trocr_entry["device"] == "gpu", (
            "without an explicit device the run must fall back to hardware.kind"
        )

    def test_aggregate_manifest_groups_levels_by_device(self, tmp_path: Path) -> None:
        from htrbench.evaluate import evaluate

        samples_path, _, run_paths = build_full_fixture(tmp_path)

        result = evaluate(
            {model: [path] for model, path in run_paths.items()},
            samples_path,
            tmp_path / "eval-out",
        )

        manifest = json.loads((result.output / "manifest.json").read_text(encoding="utf-8"))
        paddle_words = manifest["models"]["paddleocr"]["levels"]["words"]
        assert "N/A" not in (paddle_words,), "no level may remain N/A in the complete fixture"
        cpu_block = paddle_words["devices"]["cpu"]
        assert cpu_block["mode"] == "isolated"
        assert cpu_block["discarded"] == EXPECTED_STRATA_COUNTS["words"]["discarded"]
        assert set(cpu_block["strata"]) == {"all", "no_illegible"}

        trocr_paragraphs = manifest["models"]["trocr"]["levels"]["paragraphs"]
        assert set(trocr_paragraphs["devices"]) == {"gpu"}, (
            "trocr must be grouped under the hardware-fallback gpu device"
        )

    def test_aggregate_levels_have_all_six_metrics_with_ci_for_every_stratum(
        self, tmp_path: Path
    ) -> None:
        from htrbench.evaluate import evaluate

        samples_path, _, run_paths = build_full_fixture(tmp_path)

        result = evaluate(
            {model: [path] for model, path in run_paths.items()},
            samples_path,
            tmp_path / "eval-out",
        )

        manifest = json.loads((result.output / "manifest.json").read_text(encoding="utf-8"))
        for model in MODEL_ORDER:
            for level in LEVEL_ORDER:
                level_entry = manifest["models"][model]["levels"][level]
                assert level_entry != "N/A", (
                    f"since issue #38 every model covers {level}; {model} must not be N/A"
                )
                for device, device_block in level_entry["devices"].items():
                    for stratum, stratum_block in device_block["strata"].items():
                        assert stratum in STRATA_ORDER
                        assert set(stratum_block["metrics"]) == set(METRIC_KEYS)
                        for metric in METRIC_KEYS:
                            block = stratum_block["metrics"][metric]
                            assert is_number(block["estimate"])
                            assert len(block["ci95"]) == 2
                            assert all(is_number(bound) for bound in block["ci95"])
                            assert (
                                block["ci95"][0] <= block["estimate"] <= block["ci95"][1]
                                or block["ci95"][0] == block["ci95"][1]
                            ), (
                                f"{model}/{level}/{device}/{stratum}/{metric}: CI must bracket "
                                "the estimate or degenerate"
                            )

    def test_metrics_are_recomputed_from_reference_and_prediction(self, tmp_path: Path) -> None:
        from htrbench.evaluate import evaluate
        from htrbench.metrics import cluster_bootstrap_ci, score

        samples_path, _, run_paths = build_full_fixture(tmp_path)
        seed, resamples = 42, 2000

        result = evaluate(
            {model: [path] for model, path in run_paths.items()},
            samples_path,
            tmp_path / "eval-out",
            seed=seed,
            resamples=resamples,
        )

        manifest = json.loads((result.output / "manifest.json").read_text(encoding="utf-8"))

        trocr_rows = run_rows(device_run_dir(run_paths, "trocr", "lines", "gpu"))
        evaluable, _ = evaluable_split(list(trocr_rows.values()), paragraph=False)
        trocr_lines = manifest["models"]["trocr"]["levels"]["lines"]["devices"]["gpu"]["strata"][
            "all"
        ]
        assert trocr_lines["samples"] == len(evaluable)
        em_values = [score(row["reference"], row["prediction"]).em for row in evaluable]
        pages = [row["page"] for row in evaluable]
        assert trocr_lines["metrics"]["em"]["estimate"] == pytest.approx(
            sum(em_values) / len(em_values)
        )
        low, high = cluster_bootstrap_ci(
            em_values, pages, seed=seed, resamples=resamples, confidence=0.95
        )
        assert trocr_lines["metrics"]["em"]["ci95"] == pytest.approx([low, high])

        paddle_rows = run_rows(device_run_dir(run_paths, "paddleocr", "lines", "cpu"))
        paddle_lines = manifest["models"]["paddleocr"]["levels"]["lines"]["devices"]["cpu"][
            "strata"
        ]["all"]
        evaluable_paddle, _ = evaluable_split(list(paddle_rows.values()), paragraph=False)
        paddle_em = [score(row["reference"], row["prediction"]).em for row in evaluable_paddle]
        assert paddle_lines["metrics"]["em"]["estimate"] == pytest.approx(
            sum(paddle_em) / len(paddle_em)
        )
        assert paddle_lines["metrics"]["em"]["estimate"] < 1.0, (
            "the imperfect prediction must lower the aggregate EM"
        )

    def test_strata_split_evaluable_samples_and_report_discards(self, tmp_path: Path) -> None:
        from htrbench.evaluate import evaluate
        from htrbench.metrics import score

        samples_path, _, run_paths = build_full_fixture(tmp_path)

        result = evaluate(
            {model: [path] for model, path in run_paths.items()},
            samples_path,
            tmp_path / "eval-out",
        )

        manifest = json.loads((result.output / "manifest.json").read_text(encoding="utf-8"))
        for model in MODEL_ORDER:
            for level in LEVEL_ORDER:
                paragraph = level == "paragraphs"
                for device, block in manifest["models"][model]["levels"][level]["devices"].items():
                    rows = list(run_rows(device_run_dir(run_paths, model, level, device)).values())
                    evaluable, no_illegible = evaluable_split(rows, paragraph=paragraph)
                    assert block["discarded"] == len(rows) - len(evaluable), (
                        f"{model}/{level}/{device}: discarded must count only fully empty "
                        "references"
                    )
                    assert block["strata"]["all"]["samples"] == len(evaluable), (
                        f"{model}/{level}/{device}: stratum all must include every evaluable sample"
                    )
                    assert block["strata"]["no_illegible"]["samples"] == len(no_illegible), (
                        f"{model}/{level}/{device}: stratum no_illegible must exclude exactly "
                        "the @@?@@-marked samples"
                    )
                    for stratum, subset in (
                        ("all", evaluable),
                        ("no_illegible", no_illegible),
                    ):
                        em_values = [
                            score(row["reference"], row["prediction"], paragraph=paragraph).em
                            for row in subset
                        ]
                        estimate = strata_entry(manifest, model, level, device, stratum)["metrics"][
                            "em"
                        ]["estimate"]
                        assert estimate == pytest.approx(sum(em_values) / len(em_values)), (
                            f"{model}/{level}/{device}/{stratum}: stratum metrics must be "
                            "computed on exactly that stratum's samples"
                        )

    def test_expected_strata_and_discard_counts_per_level(self, tmp_path: Path) -> None:
        from htrbench.evaluate import evaluate

        samples_path, _, run_paths = build_full_fixture(tmp_path)

        result = evaluate(
            {model: [path] for model, path in run_paths.items()},
            samples_path,
            tmp_path / "eval-out",
        )

        manifest = json.loads((result.output / "manifest.json").read_text(encoding="utf-8"))
        for level, expected in EXPECTED_STRATA_COUNTS.items():
            block = manifest["models"]["paddleocr"]["levels"][level]["devices"]["cpu"]
            assert block["discarded"] == expected["discarded"]
            assert block["strata"]["all"]["samples"] == expected["all"]
            assert block["strata"]["no_illegible"]["samples"] == expected["no_illegible"]


# ---------------------------------------------------------------------------
# 2b. Device resolution and CPU/GPU coexistence (issue #49)
# ---------------------------------------------------------------------------


class TestDeviceResolution:
    def test_paddle_cpu_and_gpu_runs_are_accepted_at_the_same_level(self, tmp_path: Path) -> None:
        from htrbench.evaluate import EvaluateResult, evaluate

        samples_path, _, run_paths = build_full_fixture(tmp_path, paddle_devices=("cpu", "gpu"))
        output = tmp_path / "eval-out"

        result = evaluate(
            {model: [path] for model, path in run_paths.items()},
            samples_path,
            output,
        )

        assert isinstance(result, EvaluateResult)
        assert result.models == 4
        assert (output / "summary.csv").exists()

        _, rows = read_summary(result.summary)
        paddle_rows = [row for row in rows if row[0] == "paddleocr"]
        paddle_devices = {row[3] for row in paddle_rows}
        assert paddle_devices == {"cpu", "gpu"}, (
            "Paddle must contribute one device cell for cpu and one for gpu"
        )

    def test_paddle_cpu_and_gpu_cells_keep_independent_metrics(self, tmp_path: Path) -> None:
        from htrbench.evaluate import evaluate

        samples_path, _, run_paths = build_full_fixture(tmp_path, paddle_devices=("cpu", "gpu"))

        result = evaluate(
            {model: [path] for model, path in run_paths.items()},
            samples_path,
            tmp_path / "eval-out",
        )

        manifest = json.loads((result.output / "manifest.json").read_text(encoding="utf-8"))
        lines = manifest["models"]["paddleocr"]["levels"]["lines"]["devices"]
        cpu_em = lines["cpu"]["strata"]["all"]["metrics"]["em"]["estimate"]
        gpu_em = lines["gpu"]["strata"]["all"]["metrics"]["em"]["estimate"]
        assert cpu_em == pytest.approx(2.0 / 3.0), "the imperfect prediction belongs to the cpu run"
        assert gpu_em == pytest.approx(1.0), "the gpu run has exact predictions"
        assert cpu_em != gpu_em, "cpu and gpu cells must be scored as separate groups"

    def test_explicit_device_wins_over_hardware_kind(self, tmp_path: Path) -> None:
        from htrbench.evaluate import evaluate

        samples_path, entries, run_paths = build_full_fixture(tmp_path)
        words = [entry for entry in entries if entry["level"] == "words"]
        write_run_dir(
            device_run_dir(run_paths, "paddleocr", "words", "cpu"),
            "paddleocr",
            "words",
            words,
            device="gpu",
            hardware_kind="cpu",
        )

        result = evaluate(
            {model: [path] for model, path in run_paths.items()},
            samples_path,
            tmp_path / "eval-out",
        )

        _, rows = read_summary(result.summary)
        keys = {(row[0], row[1], row[3]) for row in rows}
        assert ("paddleocr", "words", "gpu") in keys, (
            "an explicit manifest['device']='gpu' must win over hardware.kind='cpu'"
        )
        assert ("paddleocr", "words", "cpu") not in keys

    def test_device_is_unknown_when_no_source_matches(self, tmp_path: Path) -> None:
        from htrbench.evaluate import evaluate

        samples_path, entries, run_paths = build_full_fixture(tmp_path)
        words = [entry for entry in entries if entry["level"] == "words"]
        write_run_dir(
            device_run_dir(run_paths, "trocr", "words", "gpu"),
            "trocr",
            "words",
            words,
            device=None,
            hardware_kind="tpu",
        )

        result = evaluate(
            {model: [path] for model, path in run_paths.items()},
            samples_path,
            tmp_path / "eval-out",
        )

        _, rows = read_summary(result.summary)
        keys = {(row[0], row[1], row[3]) for row in rows}
        assert ("trocr", "words", "unknown") in keys, (
            "a run with neither device nor a cpu/gpu hardware kind must resolve to 'unknown'"
        )


class TestDuplicateRuns:
    def test_two_runs_for_the_same_model_level_device_raise_duplicate_error(
        self, tmp_path: Path
    ) -> None:
        from htrbench.evaluate import EvaluateError, evaluate

        samples_path, entries, run_paths = build_full_fixture(
            tmp_path, paddle_devices=("cpu", "gpu")
        )
        lines = [entry for entry in entries if entry["level"] == "lines"]
        repeated = write_run_dir(
            tmp_path / "runs" / "paddleocr-lines-gpu-repeat",
            "paddleocr",
            "lines",
            lines,
            device="gpu",
            hardware_kind="gpu",
        )

        with pytest.raises(EvaluateError) as excinfo:
            evaluate(
                {"paddleocr": [run_paths["paddleocr"], repeated]}
                | {model: [path] for model, path in run_paths.items() if model != "paddleocr"},
                samples_path,
                tmp_path / "eval-out",
                resamples=10,
            )

        message = str(excinfo.value).lower()
        assert "duplicate" in message
        assert "paddleocr" in message
        assert "lines" in message
        assert "gpu" in message, (
            f"the error must cite the colliding (model, level, device), got: {excinfo.value}"
        )

    def test_runs_resolved_to_the_same_device_by_hardware_fallback_collide(
        self, tmp_path: Path
    ) -> None:
        from htrbench.evaluate import EvaluateError, evaluate

        samples_path, entries, run_paths = build_full_fixture(tmp_path)
        lines = [entry for entry in entries if entry["level"] == "lines"]
        fallback = write_run_dir(
            tmp_path / "runs" / "paddleocr-lines-fallback",
            "paddleocr",
            "lines",
            lines,
            device=None,
            hardware_kind="cpu",
        )

        with pytest.raises(EvaluateError) as excinfo:
            evaluate(
                {"paddleocr": [run_paths["paddleocr"], fallback]}
                | {model: [path] for model, path in run_paths.items() if model != "paddleocr"},
                samples_path,
                tmp_path / "eval-out",
                resamples=10,
            )

        message = str(excinfo.value).lower()
        assert "duplicate" in message
        assert "paddleocr" in message
        assert "lines" in message
        assert "cpu" in message, (
            f"a hardware fallback to cpu must collide with the explicit cpu run, "
            f"got: {excinfo.value}"
        )


class TestCoveragePerDevice:
    def test_coverage_is_validated_per_device_not_across_devices(self, tmp_path: Path) -> None:
        from htrbench.evaluate import EvaluateError, evaluate

        samples_path, entries, run_paths = build_full_fixture(
            tmp_path, paddle_devices=("cpu", "gpu")
        )
        words = [entry for entry in entries if entry["level"] == "words"]
        write_run_dir(
            device_run_dir(run_paths, "paddleocr", "words", "cpu"),
            "paddleocr",
            "words",
            words[:-1],
            device="cpu",
            hardware_kind="cpu",
        )

        with pytest.raises(EvaluateError) as excinfo:
            evaluate(
                {model: [path] for model, path in run_paths.items()},
                samples_path,
                tmp_path / "eval-out",
                resamples=10,
            )

        message = str(excinfo.value)
        assert "paddleocr" in message
        assert "words" in message
        assert "1" in message, "the error must report the number of missing samples"
        assert "missing" in message.lower(), (
            "the gpu run must not compensate the cpu run's missing sample"
        )


# ---------------------------------------------------------------------------
# 2c. Empty strata must degrade gracefully, never crash the aggregate
# ---------------------------------------------------------------------------


class TestEmptyStrata:
    def _rewrite_samples(self, tmp_path: Path, entries: list[dict]) -> Path:
        path = tmp_path / "main-samples.jsonl"
        path.write_text("\n".join(json.dumps(entry) for entry in entries) + "\n", encoding="utf-8")
        return path

    def _rewrite_level_runs(
        self, run_paths: dict[str, Path], model: str, level: str, entries: list[dict]
    ) -> None:
        device = "cpu" if model == "paddleocr" else "gpu"
        write_run_dir(
            device_run_dir(run_paths, model, level, device),
            model,
            level,
            entries,
            device=device if model == "paddleocr" else None,
            hardware_kind=device,
        )

    def _device_of(self, model: str) -> str:
        return "cpu" if model == "paddleocr" else "gpu"

    def test_level_with_only_empty_references_yields_empty_strata(self, tmp_path: Path) -> None:
        from htrbench.evaluate import evaluate

        samples_path, entries, run_paths = build_full_fixture(tmp_path)
        for entry in entries:
            if entry["level"] == "words":
                entry["text"] = ""
        samples_path = self._rewrite_samples(tmp_path, entries)
        words = [entry for entry in entries if entry["level"] == "words"]
        for model in MODEL_ORDER:
            self._rewrite_level_runs(run_paths, model, "words", words)

        result = evaluate(
            {model: [path] for model, path in run_paths.items()},
            samples_path,
            tmp_path / "eval-out",
        )

        manifest = json.loads((result.output / "manifest.json").read_text(encoding="utf-8"))
        for model in MODEL_ORDER:
            device = self._device_of(model)
            block = manifest["models"][model]["levels"]["words"]["devices"][device]
            assert block["discarded"] == SAMPLE_COUNTS["words"], (
                f"{model}/words: every run row has an empty reference and must be discarded"
            )
            for stratum in STRATA_ORDER:
                stratum_block = block["strata"][stratum]
                assert stratum_block["samples"] == 0
                assert stratum_block["metrics"] is None, (
                    f"{model}/words/{stratum}: an empty stratum must report metrics=None "
                    "instead of crashing the bootstrap"
                )
        assert manifest["discarded"]["empty_reference"] == {
            "total": SAMPLE_COUNTS["words"] + 1,
            "by_level": {"words": SAMPLE_COUNTS["words"], "lines": 1, "paragraphs": 0},
        }, "the discarded report must keep coming from the (rewritten) sample file"

        _, rows = read_summary(result.summary)
        by_key = {(row[0], row[1], row[3], row[4]): row for row in rows}
        for model in MODEL_ORDER:
            device = self._device_of(model)
            for stratum in STRATA_ORDER:
                row = by_key[(model, "words", device, stratum)]
                assert row[SUMMARY_COLUMNS.index("samples")] == "0"
                assert row[SUMMARY_COLUMNS.index("discarded")] == str(SAMPLE_COUNTS["words"])
                for metric in METRIC_KEYS:
                    col = SUMMARY_COLUMNS.index(metric)
                    assert all(cell == "N/A" for cell in row[col : col + 3]), (
                        f"{model}/words/{stratum}: every metric cell of an empty stratum "
                        f"must be N/A, got {row[col : col + 3]!r}"
                    )

    def test_level_with_only_illegible_references_leaves_no_illegible_empty(
        self, tmp_path: Path
    ) -> None:
        from htrbench.evaluate import evaluate

        samples_path, entries, run_paths = build_full_fixture(tmp_path)
        for entry in entries:
            if entry["level"] == "paragraphs":
                entry["text"] = f"texto de referência {entry['sample_id']} @@?@@"
        samples_path = self._rewrite_samples(tmp_path, entries)
        paragraphs = [entry for entry in entries if entry["level"] == "paragraphs"]
        for model in MODEL_ORDER:
            self._rewrite_level_runs(run_paths, model, "paragraphs", paragraphs)

        result = evaluate(
            {model: [path] for model, path in run_paths.items()},
            samples_path,
            tmp_path / "eval-out",
        )

        manifest = json.loads((result.output / "manifest.json").read_text(encoding="utf-8"))
        for model in MODEL_ORDER:
            device = self._device_of(model)
            block = manifest["models"][model]["levels"]["paragraphs"]["devices"][device]
            assert block["discarded"] == 0, (
                f"{model}/paragraphs: @@?@@-marked references are evaluable, not discarded"
            )
            all_block = block["strata"]["all"]
            assert all_block["samples"] == SAMPLE_COUNTS["paragraphs"]
            assert is_number(all_block["metrics"]["em"]["estimate"]), (
                f"{model}/paragraphs/all: the non-empty stratum must keep numeric metrics"
            )
            empty = block["strata"]["no_illegible"]
            assert empty["samples"] == 0
            assert empty["metrics"] is None
            assert empty.get("raw") is None, (
                f"{model}/paragraphs/no_illegible: an empty stratum must not carry a raw "
                "sensitivity block"
            )
        assert manifest["discarded"]["empty_reference"] == EXPECTED_DISCARDED, (
            "no sample became empty, so the discarded report must stay unchanged"
        )

        _, rows = read_summary(result.summary)
        by_key = {(row[0], row[1], row[3], row[4]): row for row in rows}
        for model in MODEL_ORDER:
            device = self._device_of(model)
            row_all = by_key[(model, "paragraphs", device, "all")]
            assert is_number(float(row_all[SUMMARY_COLUMNS.index("em")]))
            row_empty = by_key[(model, "paragraphs", device, "no_illegible")]
            assert row_empty[SUMMARY_COLUMNS.index("samples")] == "0"
            for metric in METRIC_KEYS:
                col = SUMMARY_COLUMNS.index(metric)
                assert all(cell == "N/A" for cell in row_empty[col : col + 3]), (
                    f"{model}/paragraphs/no_illegible: every metric cell of the empty "
                    f"stratum must be N/A, got {row_empty[col : col + 3]!r}"
                )


# ---------------------------------------------------------------------------
# 3. Paired comparisons
# ---------------------------------------------------------------------------


class TestPairedComparisons:
    def test_paired_comparisons_cover_every_comparable_pair_per_device_and_stratum(
        self, tmp_path: Path
    ) -> None:
        from htrbench.evaluate import evaluate

        samples_path, _, run_paths = build_full_fixture(tmp_path, paddle_devices=("cpu", "gpu"))
        seed, resamples = 42, 2000

        result = evaluate(
            {model: [path] for model, path in run_paths.items()},
            samples_path,
            tmp_path / "eval-out",
            seed=seed,
            resamples=resamples,
        )

        manifest = json.loads((result.output / "manifest.json").read_text(encoding="utf-8"))
        paired = manifest["paired"]
        found = {
            (entry["level"], entry["device"], entry["stratum"], frozenset((entry["a"], entry["b"])))
            for entry in paired
        }
        expected: set[tuple[str, str, str, frozenset[str]]] = set()
        for level in LEVEL_ORDER:
            for device, models in (("cpu", ["paddleocr"]), ("gpu", list(MODEL_ORDER))):
                if len(models) < 2:
                    continue
                for stratum in STRATA_ORDER:
                    for i, first in enumerate(models):
                        for second in models[i + 1 :]:
                            expected.add((level, device, stratum, frozenset((first, second))))
        assert found == expected, (
            "every model pair needs a paired test per (level, device, stratum); "
            f"missing={expected - found}, extra={found - expected}"
        )

        for entry in paired:
            for key in (
                "level",
                "device",
                "stratum",
                "a",
                "b",
                "metric",
                "samples",
                "estimate",
                "ci95",
                "p_value",
                "indistinguishable",
            ):
                assert key in entry, f"paired entries must carry {key!r}"
            assert entry["metric"] == "em"
            assert entry["stratum"] in STRATA_ORDER
            assert is_number(entry["estimate"])
            assert len(entry["ci95"]) == 2
            assert all(is_number(bound) for bound in entry["ci95"])
            assert is_number(entry["p_value"])
            assert isinstance(entry["indistinguishable"], bool)

    def test_paired_comparison_is_computed_on_the_stratum_samples(self, tmp_path: Path) -> None:
        from htrbench.evaluate import evaluate
        from htrbench.metrics import paired_bootstrap, score

        samples_path, _, run_paths = build_full_fixture(tmp_path, paddle_devices=("cpu", "gpu"))
        seed, resamples = 42, 2000

        result = evaluate(
            {model: [path] for model, path in run_paths.items()},
            samples_path,
            tmp_path / "eval-out",
            seed=seed,
            resamples=resamples,
        )

        manifest = json.loads((result.output / "manifest.json").read_text(encoding="utf-8"))
        comparison = next(
            entry
            for entry in manifest["paired"]
            if (entry["level"], entry["device"], entry["stratum"]) == ("lines", "gpu", "all")
            and {entry["a"], entry["b"]} == {"paddleocr", "trocr"}
        )
        rows_a = run_rows(device_run_dir(run_paths, "paddleocr", "lines", "gpu"))
        rows_b = run_rows(device_run_dir(run_paths, "trocr", "lines", "gpu"))
        evaluable, _ = evaluable_split(list(rows_a.values()), paragraph=False)
        assert comparison["samples"] == len(evaluable), (
            "the paired comparison must cover the stratum's evaluable samples"
        )
        differences = [
            score(rows_b[row["sample_id"]]["reference"], rows_b[row["sample_id"]]["prediction"]).em
            - score(row["reference"], row["prediction"]).em
            for row in evaluable
        ]
        expected_result = paired_bootstrap(differences, seed=seed, resamples=resamples)
        assert comparison["estimate"] == pytest.approx(expected_result.estimate)
        assert comparison["ci95"] == pytest.approx(
            [expected_result.ci_low, expected_result.ci_high]
        )
        assert comparison["p_value"] == pytest.approx(expected_result.p_value)
        assert comparison["indistinguishable"] == expected_result.indistinguishable

        no_illegible = next(
            entry
            for entry in manifest["paired"]
            if (entry["level"], entry["device"], entry["stratum"])
            == ("lines", "gpu", "no_illegible")
            and {entry["a"], entry["b"]} == {"paddleocr", "trocr"}
        )
        no_il_rows, _ = evaluable_split(list(rows_a.values()), paragraph=False)
        no_il_rows = [
            row
            for row in no_il_rows
            if not score(row["reference"], row["prediction"]).has_illegible
        ]
        assert no_illegible["samples"] == len(no_il_rows), (
            "the no_illegible paired comparison must exclude exactly the @@?@@-marked samples"
        )
        differences = [
            score(rows_b[row["sample_id"]]["reference"], rows_b[row["sample_id"]]["prediction"]).em
            - score(row["reference"], row["prediction"]).em
            for row in no_il_rows
        ]
        expected_result = paired_bootstrap(differences, seed=seed, resamples=resamples)
        assert no_illegible["estimate"] == pytest.approx(expected_result.estimate)

    def test_paragraph_paired_comparisons_use_dehyphenation(self, tmp_path: Path) -> None:
        from htrbench.evaluate import evaluate
        from htrbench.metrics import paired_bootstrap, score

        samples_path, _, run_paths = build_full_fixture(tmp_path, paddle_devices=("cpu", "gpu"))
        seed, resamples = 42, 2000

        result = evaluate(
            {model: [path] for model, path in run_paths.items()},
            samples_path,
            tmp_path / "eval-out",
            seed=seed,
            resamples=resamples,
        )

        manifest = json.loads((result.output / "manifest.json").read_text(encoding="utf-8"))
        comparison = next(
            entry
            for entry in manifest["paired"]
            if (entry["level"], entry["device"], entry["stratum"])
            == ("paragraphs", "gpu", "no_illegible")
            and {entry["a"], entry["b"]} == {"paddleocr", "trocr"}
        )
        rows_a = run_rows(device_run_dir(run_paths, "paddleocr", "paragraphs", "gpu"))
        rows_b = run_rows(device_run_dir(run_paths, "trocr", "paragraphs", "gpu"))
        _, no_illegible = evaluable_split(list(rows_a.values()), paragraph=True)
        differences = [
            score(
                rows_b[row["sample_id"]]["reference"],
                rows_b[row["sample_id"]]["prediction"],
                paragraph=True,
            ).em
            - score(row["reference"], row["prediction"], paragraph=True).em
            for row in no_illegible
        ]
        expected_result = paired_bootstrap(differences, seed=seed, resamples=resamples)
        assert comparison["samples"] == len(no_illegible), (
            "the no_illegible paired comparison must exclude the @@?@@-marked sample"
        )
        assert comparison["estimate"] == pytest.approx(expected_result.estimate), (
            "paragraph paired comparisons must score both sides with paragraph=True "
            "(dehyphenation); a plain-scored implementation would differ here"
        )


# ---------------------------------------------------------------------------
# 4. summary.csv
# ---------------------------------------------------------------------------


class TestSummaryCsv:
    def test_header_and_one_row_per_model_level_device_stratum_in_order(
        self, tmp_path: Path
    ) -> None:
        from htrbench.evaluate import evaluate

        samples_path, _, run_paths = build_full_fixture(tmp_path)

        result = evaluate(
            {model: [path] for model, path in run_paths.items()},
            samples_path,
            tmp_path / "eval-out",
        )

        header, rows = read_summary(result.summary)
        assert header == SUMMARY_COLUMNS, (
            "the summary header must be exactly the agreed column list, with device and "
            "stratum between mode and samples"
        )
        assert [(row[0], row[1], row[3], row[4]) for row in rows] == expected_summary_keys(), (
            "one row per (model, level, device, stratum), models in canonical order, "
            "stratum 'all' before 'no_illegible'"
        )

    def test_each_combination_appears_exactly_once(self, tmp_path: Path) -> None:
        from htrbench.evaluate import evaluate

        samples_path, _, run_paths = build_full_fixture(tmp_path, paddle_devices=("cpu", "gpu"))

        result = evaluate(
            {model: [path] for model, path in run_paths.items()},
            samples_path,
            tmp_path / "eval-out",
        )

        header, rows = read_summary(result.summary)
        assert header == SUMMARY_COLUMNS
        keys = [(row[0], row[1], row[3], row[4]) for row in rows]
        assert len(keys) == len(set(keys)), "no (model, level, device, stratum) may repeat"
        assert keys == expected_summary_keys(("cpu", "gpu")), (
            "with two paddle devices the summary must stay ordered: model, level, "
            "device (alphabetical), stratum"
        )

    def test_mode_column_distinguishes_isolated_from_pipeline(self, tmp_path: Path) -> None:
        from htrbench.evaluate import evaluate

        samples_path, _, run_paths = build_full_fixture(tmp_path)

        result = evaluate(
            {model: [path] for model, path in run_paths.items()},
            samples_path,
            tmp_path / "eval-out",
        )

        header, rows = read_summary(result.summary)
        assert header[2] == "mode"
        mode_by_key = {(row[0], row[1], row[3]): row[2] for row in rows}
        for model, device in (("paddleocr", "cpu"), ("trocr", "gpu")):
            assert mode_by_key[(model, "paragraphs", device)] == "pipeline", (
                f"{model} paragraphs must be labelled mode=pipeline"
            )
            assert mode_by_key[(model, "words", device)] == "isolated"
            assert mode_by_key[(model, "lines", device)] == "isolated"
        for model in ("qwen-4b", "qwen-8b"):
            assert mode_by_key[(model, "paragraphs", "gpu")] == "isolated", (
                f"{model} paragraphs stay isolated (vlm), never pipeline"
            )
            assert mode_by_key[(model, "words", "gpu")] == "isolated"
            assert mode_by_key[(model, "lines", "gpu")] == "isolated"

    def test_no_na_cells_remain(self, tmp_path: Path) -> None:
        from htrbench.evaluate import evaluate

        samples_path, _, run_paths = build_full_fixture(tmp_path)

        result = evaluate(
            {model: [path] for model, path in run_paths.items()},
            samples_path,
            tmp_path / "eval-out",
        )

        _, rows = read_summary(result.summary)
        for row in rows:
            assert "N/A" not in row, (
                f"no cell may remain N/A now that paragraphs are covered: {row!r}"
            )

    def test_samples_and_discarded_columns_match_the_manifest(self, tmp_path: Path) -> None:
        from htrbench.evaluate import evaluate

        samples_path, _, run_paths = build_full_fixture(tmp_path, paddle_devices=("cpu", "gpu"))

        result = evaluate(
            {model: [path] for model, path in run_paths.items()},
            samples_path,
            tmp_path / "eval-out",
        )

        header, rows = read_summary(result.summary)
        manifest = json.loads((result.output / "manifest.json").read_text(encoding="utf-8"))
        samples_col = SUMMARY_COLUMNS.index("samples")
        discarded_col = SUMMARY_COLUMNS.index("discarded")
        for row in rows:
            block = strata_entry(manifest, row[0], row[1], row[3], row[4])
            assert row[samples_col] == str(block["samples"]), (
                f"the samples column must mirror the stratum count for {row!r}"
            )
            device_block = manifest["models"][row[0]]["levels"][row[1]]["devices"][row[3]]
            assert row[discarded_col] == str(device_block["discarded"]), (
                f"the discarded column must mirror the per-device discard count for {row!r}"
            )

    def test_numeric_cells_match_the_aggregated_metrics(self, tmp_path: Path) -> None:
        from htrbench.evaluate import evaluate

        samples_path, _, run_paths = build_full_fixture(tmp_path)

        result = evaluate(
            {model: [path] for model, path in run_paths.items()},
            samples_path,
            tmp_path / "eval-out",
        )

        _, rows = read_summary(result.summary)
        by_key = {(row[0], row[1], row[3], row[4]): row for row in rows}

        trocr_words = by_key[("trocr", "words", "gpu", "all")]
        assert trocr_words[SUMMARY_COLUMNS.index("samples")] == str(
            EXPECTED_STRATA_COUNTS["words"]["all"]
        )
        assert float(trocr_words[SUMMARY_COLUMNS.index("em")]) == 1.0, (
            "trocr words predictions are exact matches"
        )
        for metric in METRIC_KEYS:
            col = SUMMARY_COLUMNS.index(metric)
            assert is_number(float(trocr_words[col]))
            assert is_number(float(trocr_words[col + 1]))
            assert is_number(float(trocr_words[col + 2]))

        paddle_lines = by_key[("paddleocr", "lines", "cpu", "all")]
        assert float(paddle_lines[SUMMARY_COLUMNS.index("em")]) == pytest.approx(2.0 / 3.0), (
            "one imperfect prediction among three evaluable lines must give EM 2/3"
        )
        paddle_lines_no_il = by_key[("paddleocr", "lines", "cpu", "no_illegible")]
        assert float(paddle_lines_no_il[SUMMARY_COLUMNS.index("em")]) == pytest.approx(0.5), (
            "the no_illegible stratum drops the illegible line, leaving EM 1/2"
        )


# ---------------------------------------------------------------------------
# 4b. Paragraph scoring and mode validation (issues #38/#49)
# ---------------------------------------------------------------------------


class TestParagraphScoring:
    def test_paddle_and_trocr_paragraph_metrics_use_dehyphenation(self, tmp_path: Path) -> None:
        from htrbench.evaluate import evaluate

        samples_path, _, run_paths = build_full_fixture(tmp_path)

        result = evaluate(
            {model: [path] for model, path in run_paths.items()},
            samples_path,
            tmp_path / "eval-out",
        )

        manifest = json.loads((result.output / "manifest.json").read_text(encoding="utf-8"))
        # PaddleOCR's paragraph prediction for the hyphen sample is the exact
        # dehyphenated reference, so paragraph=True gives EM 1.0 on both
        # strata. TrOCR's fixture prediction mis-spells the dehyphenated word
        # ("amplamentemente"), so the hyphen sample misses: stratum all is 2/3
        # and no_illegible is 1/2.
        paddle_em = manifest["models"]["paddleocr"]["levels"]["paragraphs"]["devices"]["cpu"][
            "strata"
        ]["all"]["metrics"]["em"]["estimate"]
        assert paddle_em == pytest.approx(1.0), (
            "paddleocr paragraph EM must be computed with paragraph=True "
            f"(dehyphenation), got {paddle_em!r}"
        )
        trocr_all = manifest["models"]["trocr"]["levels"]["paragraphs"]["devices"]["gpu"]["strata"][
            "all"
        ]["metrics"]["em"]["estimate"]
        assert trocr_all == pytest.approx(2.0 / 3.0), (
            "trocr paragraph EM must be computed with paragraph=True: the dehyphenated "
            f"reference matches two of three samples, got {trocr_all!r}"
        )
        trocr_no_il = manifest["models"]["trocr"]["levels"]["paragraphs"]["devices"]["gpu"][
            "strata"
        ]["no_illegible"]["metrics"]["em"]["estimate"]
        assert trocr_no_il == pytest.approx(0.5), (
            "the no_illegible paragraph stratum drops the illegible sample, leaving 1/2"
        )

    def test_qwen_paragraph_cells_are_rescored_with_paragraph_normalization(
        self, tmp_path: Path
    ) -> None:
        from htrbench.evaluate import evaluate

        samples_path, _, run_paths = build_full_fixture(tmp_path)

        result = evaluate(
            {model: [path] for model, path in run_paths.items()},
            samples_path,
            tmp_path / "eval-out",
        )

        manifest = json.loads((result.output / "manifest.json").read_text(encoding="utf-8"))
        for model in ("qwen-4b", "qwen-8b"):
            for stratum in STRATA_ORDER:
                em = manifest["models"][model]["levels"]["paragraphs"]["devices"]["gpu"]["strata"][
                    stratum
                ]["metrics"]["em"]["estimate"]
                assert em == pytest.approx(1.0), (
                    f"{model} paragraph cells must be re-scored with paragraph=True, "
                    f"got {em!r} in stratum {stratum}"
                )

    def test_paragraph_strata_record_the_raw_sensitivity(self, tmp_path: Path) -> None:
        from htrbench.evaluate import evaluate

        samples_path, _, run_paths = build_full_fixture(tmp_path)

        result = evaluate(
            {model: [path] for model, path in run_paths.items()},
            samples_path,
            tmp_path / "eval-out",
        )

        manifest = json.loads((result.output / "manifest.json").read_text(encoding="utf-8"))
        devices_by_model = {"paddleocr": "cpu", "trocr": "gpu", "qwen-4b": "gpu", "qwen-8b": "gpu"}
        expected_raw_em = {"all": pytest.approx(2.0 / 3.0), "no_illegible": pytest.approx(0.5)}
        for model in MODEL_ORDER:
            device = devices_by_model[model]
            device_block = manifest["models"][model]["levels"]["paragraphs"]["devices"][device]
            for stratum in STRATA_ORDER:
                stratum_block = device_block["strata"][stratum]
                raw = stratum_block.get("raw")
                assert isinstance(raw, dict) and raw, (
                    f"{model}/paragraphs/{stratum} must record the raw/un-normalized "
                    "sensitivity next to the normalized metrics"
                )
                assert set(raw) == set(METRIC_KEYS)
                for metric in METRIC_KEYS:
                    block = raw[metric]
                    assert is_number(block["estimate"]), f"{model}/raw/{metric}"
                    assert len(block["ci95"]) == 2
                    assert all(is_number(bound) for bound in block["ci95"])
                assert raw["em"]["estimate"] == expected_raw_em[stratum], (
                    f"{model}/paragraphs/{stratum}: raw EM must score the hyphen sample "
                    "with paragraph=False (the dehyphenated prediction misses), "
                    f"got {raw['em']['estimate']!r}"
                )

    def test_word_and_line_cells_keep_the_plain_scoring(self, tmp_path: Path) -> None:
        from htrbench.evaluate import evaluate

        samples_path, _, run_paths = build_full_fixture(tmp_path)

        result = evaluate(
            {model: [path] for model, path in run_paths.items()},
            samples_path,
            tmp_path / "eval-out",
        )

        manifest = json.loads((result.output / "manifest.json").read_text(encoding="utf-8"))
        paddle_lines = manifest["models"]["paddleocr"]["levels"]["lines"]["devices"]["cpu"][
            "strata"
        ]["all"]["metrics"]
        assert paddle_lines["em"]["estimate"] == pytest.approx(2.0 / 3.0), (
            "word/line cells must keep the plain word/line scoring"
        )


class TestAggregateMode:
    def test_aggregate_manifest_records_mode_per_device(self, tmp_path: Path) -> None:
        from htrbench.evaluate import evaluate

        samples_path, _, run_paths = build_full_fixture(tmp_path)

        result = evaluate(
            {model: [path] for model, path in run_paths.items()},
            samples_path,
            tmp_path / "eval-out",
        )

        manifest = json.loads((result.output / "manifest.json").read_text(encoding="utf-8"))
        for model, device in (("paddleocr", "cpu"), ("trocr", "gpu")):
            devices = manifest["models"][model]["levels"]
            assert devices["paragraphs"]["devices"][device]["mode"] == "pipeline"
            assert devices["words"]["devices"][device]["mode"] == "isolated"
            assert devices["lines"]["devices"][device]["mode"] == "isolated"
        for model in ("qwen-4b", "qwen-8b"):
            devices = manifest["models"][model]["levels"]
            assert devices["paragraphs"]["devices"]["gpu"]["mode"] == "isolated"
            assert devices["words"]["devices"]["gpu"]["mode"] == "isolated"


class TestParagraphModeValidation:
    @pytest.mark.parametrize("bad_mode", ["rec", "line", "vlm"])
    def test_paragraph_run_with_a_recognizer_mode_is_rejected(
        self, tmp_path: Path, bad_mode: str
    ) -> None:
        from htrbench.evaluate import EvaluateError, evaluate

        samples_path, entries, run_paths = build_full_fixture(tmp_path)
        paragraphs = [entry for entry in entries if entry["level"] == "paragraphs"]
        write_run_dir(
            device_run_dir(run_paths, "paddleocr", "paragraphs", "cpu"),
            "paddleocr",
            "paragraphs",
            paragraphs,
            mode=bad_mode,
            device="cpu",
            hardware_kind="cpu",
        )

        with pytest.raises(EvaluateError) as excinfo:
            evaluate(
                {model: [path] for model, path in run_paths.items()},
                samples_path,
                tmp_path / "eval-out",
                resamples=10,
            )

        message = str(excinfo.value).lower()
        assert "paddleocr" in message
        assert "paragraph" in message
        assert "pipeline" in message, (
            f"the error must say the paragraph run needs mode=pipeline, got: {excinfo.value}"
        )

    @pytest.mark.parametrize("bad_mode", ["pipeline", "rec", "line"])
    def test_qwen_paragraph_run_with_a_non_vlm_mode_is_rejected(
        self, tmp_path: Path, bad_mode: str
    ) -> None:
        from htrbench.evaluate import EvaluateError, evaluate

        samples_path, entries, run_paths = build_full_fixture(tmp_path)
        paragraphs = [entry for entry in entries if entry["level"] == "paragraphs"]
        write_run_dir(
            device_run_dir(run_paths, "qwen-4b", "paragraphs", "gpu"),
            "qwen-4b",
            "paragraphs",
            paragraphs,
            mode=bad_mode,
            device=None,
            hardware_kind="gpu",
        )

        with pytest.raises(EvaluateError) as excinfo:
            evaluate(
                {model: [path] for model, path in run_paths.items()},
                samples_path,
                tmp_path / "eval-out",
                resamples=10,
            )

        message = str(excinfo.value).lower()
        assert "qwen-4b" in message
        assert bad_mode in message

    def test_run_without_mode_is_rejected(self, tmp_path: Path) -> None:
        from htrbench.evaluate import EvaluateError, evaluate

        samples_path, entries, run_paths = build_full_fixture(tmp_path)
        paragraph_entries = [entry for entry in entries if entry["level"] == "paragraphs"]
        write_run_dir(
            device_run_dir(run_paths, "paddleocr", "paragraphs", "cpu"),
            "paddleocr",
            "paragraphs",
            paragraph_entries,
            drop_fields=("mode",),
            device="cpu",
            hardware_kind="cpu",
        )

        with pytest.raises(EvaluateError) as excinfo:
            evaluate(
                {model: [path] for model, path in run_paths.items()},
                samples_path,
                tmp_path / "eval-out",
                resamples=10,
            )

        assert "mode" in str(excinfo.value).lower()

    @pytest.mark.parametrize(
        ("model", "level", "device"),
        [("paddleocr", "words", "cpu"), ("paddleocr", "lines", "cpu"), ("trocr", "lines", "gpu")],
    )
    def test_word_or_line_run_with_pipeline_mode_is_rejected(
        self, tmp_path: Path, model: str, level: str, device: str
    ) -> None:
        from htrbench.evaluate import EvaluateError, evaluate

        samples_path, entries, run_paths = build_full_fixture(tmp_path)
        level_entries = [entry for entry in entries if entry["level"] == level]
        write_run_dir(
            device_run_dir(run_paths, model, level, device),
            model,
            level,
            level_entries,
            mode="pipeline",
            device=device,
            hardware_kind=device,
        )

        with pytest.raises(EvaluateError) as excinfo:
            evaluate(
                {model_name: [path] for model_name, path in run_paths.items()},
                samples_path,
                tmp_path / "eval-out",
                resamples=10,
            )

        message = str(excinfo.value).lower()
        assert model in message
        assert level in message
        assert "pipeline" in message, (
            "the error must say the pipeline mode is invalid at word/line level"
        )


# ---------------------------------------------------------------------------
# 5. Validation errors
# ---------------------------------------------------------------------------


class TestMissingModel:
    @pytest.mark.parametrize("model", MODEL_ORDER)
    def test_missing_canonical_model_raises_naming_it(self, tmp_path: Path, model: str) -> None:
        from htrbench.evaluate import EvaluateError, evaluate

        samples_path, _, run_paths = build_full_fixture(tmp_path)
        runs = {m: [path] for m, path in run_paths.items() if m != model}

        with pytest.raises(EvaluateError) as excinfo:
            evaluate(runs, samples_path, tmp_path / "eval-out", resamples=10)

        assert model in str(excinfo.value)


class TestCoverageHole:
    def test_missing_sample_in_a_model_level_device_raises(self, tmp_path: Path) -> None:
        from htrbench.evaluate import EvaluateError, evaluate

        samples_path, entries, run_paths = build_full_fixture(tmp_path)
        words = [entry for entry in entries if entry["level"] == "words"]
        write_run_dir(
            device_run_dir(run_paths, "paddleocr", "words", "cpu"),
            "paddleocr",
            "words",
            words[:-1],
            device="cpu",
            hardware_kind="cpu",
        )

        with pytest.raises(EvaluateError) as excinfo:
            evaluate(
                {model: [path] for model, path in run_paths.items()},
                samples_path,
                tmp_path / "eval-out",
                resamples=10,
            )

        message = str(excinfo.value)
        assert "paddleocr" in message
        assert "words" in message
        assert "1" in message, "the error must report the number of missing samples"

    def test_extra_sample_in_a_model_level_device_raises(self, tmp_path: Path) -> None:
        from htrbench.evaluate import EvaluateError, evaluate

        samples_path, entries, run_paths = build_full_fixture(tmp_path)
        words = [entry for entry in entries if entry["level"] == "words"]
        extra = dict(words[0], sample_id="words-999", text="texto extra")
        write_run_dir(
            device_run_dir(run_paths, "paddleocr", "words", "cpu"),
            "paddleocr",
            "words",
            [*words, extra],
            device="cpu",
            hardware_kind="cpu",
        )

        with pytest.raises(EvaluateError) as excinfo:
            evaluate(
                {model: [path] for model, path in run_paths.items()},
                samples_path,
                tmp_path / "eval-out",
                resamples=10,
            )

        message = str(excinfo.value)
        assert "paddleocr" in message
        assert "words" in message


class TestDuplicateSampleId:
    def test_duplicate_sample_id_within_one_run_raises(self, tmp_path: Path) -> None:
        from htrbench.evaluate import EvaluateError, evaluate

        samples_path, _, run_paths = build_full_fixture(tmp_path)
        # A duplicate sample_id inside a single run (one parquet carrying the
        # same row twice) is always invalid — unlike two runs for the same
        # model/level on different devices, which are separate groups.
        run_dir = device_run_dir(run_paths, "paddleocr", "words", "cpu")
        table = pq.read_table(run_dir / "predictions.parquet")
        pq.write_table(
            pa.concat_tables([table, table.slice(0, 1)]), run_dir / "predictions.parquet"
        )

        with pytest.raises(EvaluateError) as excinfo:
            evaluate(
                {model: [path] for model, path in run_paths.items()},
                samples_path,
                tmp_path / "eval-out",
                resamples=10,
            )

        message = str(excinfo.value).lower()
        assert "duplicate" in message
        assert "paddleocr" in message
        assert "words" in message


class TestSourceManifestFields:
    @pytest.mark.parametrize("field", ("commit", "seed", "config", "hardware"))
    def test_missing_or_empty_source_manifest_field_raises_naming_field_and_file(
        self, tmp_path: Path, field: str
    ) -> None:
        from htrbench.evaluate import EvaluateError, evaluate

        samples_path, entries, run_paths = build_full_fixture(tmp_path)
        words = [entry for entry in entries if entry["level"] == "words"]
        write_run_dir(
            device_run_dir(run_paths, "qwen-4b", "words", "gpu"),
            "qwen-4b",
            "words",
            words,
            drop_fields=(field,),
            device=None,
            hardware_kind="gpu",
        )

        with pytest.raises(EvaluateError) as excinfo:
            evaluate(
                {model: [path] for model, path in run_paths.items()},
                samples_path,
                tmp_path / "eval-out",
                resamples=10,
            )

        message = str(excinfo.value)
        assert field in message, "the error must name the offending field"
        assert "manifest.json" in message, "the error must name the offending file"


class TestCheckpointMismatch:
    def test_run_with_wrong_checkpoint_raises(self, tmp_path: Path) -> None:
        from htrbench.evaluate import EvaluateError, evaluate

        samples_path, entries, run_paths = build_full_fixture(tmp_path)
        words = [entry for entry in entries if entry["level"] == "words"]
        write_run_dir(
            device_run_dir(run_paths, "qwen-4b", "words", "gpu"),
            "qwen-4b",
            "words",
            words,
            checkpoint=CHECKPOINTS["qwen-8b"],
            device=None,
            hardware_kind="gpu",
        )

        with pytest.raises(EvaluateError) as excinfo:
            evaluate(
                {model: [path] for model, path in run_paths.items()},
                samples_path,
                tmp_path / "eval-out",
                resamples=10,
            )

        assert CHECKPOINTS["qwen-4b"] in str(excinfo.value)


# ---------------------------------------------------------------------------
# 6. CLI: htrbench evaluate
# ---------------------------------------------------------------------------


class TestCliEvaluate:
    def test_help_lists_evaluate(self) -> None:
        result = run_module("--help")

        assert result.returncode == 0, result.stderr
        assert "evaluate" in result.stdout

    def test_full_evaluation_exits_zero_and_prints_model_and_sample_counts(
        self, tmp_path: Path
    ) -> None:
        from htrbench.evaluate import evaluate as _evaluate  # noqa: F401

        samples_path, _, run_paths = build_full_fixture(tmp_path)
        output = tmp_path / "eval-out"

        result = run_module(
            "evaluate",
            "--samples",
            str(samples_path),
            "--output",
            str(output),
            "--run",
            f"paddleocr={run_paths['paddleocr']}",
            "--run",
            f"trocr={run_paths['trocr']}",
            "--run",
            f"qwen-4b={run_paths['qwen-4b']}",
            "--run",
            f"qwen-8b={run_paths['qwen-8b']}",
        )

        assert result.returncode == 0, result.stderr
        combined = result.stdout + result.stderr
        assert "Traceback" not in combined
        assert re.search(r"\b4\b", result.stdout), "the summary must print the model count"
        assert re.search(rf"\b{TOTAL_SAMPLES}\b", result.stdout), (
            "the summary must print the sample count"
        )
        assert (output / "manifest.json").exists()
        assert (output / "summary.csv").exists()

    def test_missing_model_exits_one_naming_it_without_traceback(self, tmp_path: Path) -> None:
        samples_path, _, run_paths = build_full_fixture(tmp_path)

        result = run_module(
            "evaluate",
            "--samples",
            str(samples_path),
            "--output",
            str(tmp_path / "eval-out"),
            "--run",
            f"paddleocr={run_paths['paddleocr']}",
            "--run",
            f"trocr={run_paths['trocr']}",
            "--run",
            f"qwen-4b={run_paths['qwen-4b']}",
        )

        assert result.returncode == 1
        assert "qwen-8b" in result.stderr
        assert "Traceback" not in result.stdout + result.stderr

    def test_invalid_run_syntax_exits_non_zero_naming_run_without_traceback(
        self, tmp_path: Path
    ) -> None:
        samples_path, _, run_paths = build_full_fixture(tmp_path)

        result = run_module(
            "evaluate",
            "--samples",
            str(samples_path),
            "--output",
            str(tmp_path / "eval-out"),
            "--run",
            f"paddleocr={run_paths['paddleocr']}",
            "--run",
            str(run_paths["trocr"]),
        )

        assert result.returncode != 0
        combined = result.stdout + result.stderr
        assert "--run" in combined, "the error must name the offending option"
        assert "Traceback" not in combined


# ---------------------------------------------------------------------------
# 7. Benchmark --sample-file / samples_file support
# ---------------------------------------------------------------------------


def write_sample_file(path: Path, entries: Sequence[dict], indices: Sequence[int]) -> list[dict]:
    chosen = [entries[index] for index in indices]
    path.write_text("\n".join(json.dumps(entry) for entry in chosen) + "\n", encoding="utf-8")
    return chosen


class TestPaddleSampleFile:
    def test_samples_file_selects_file_entries_in_order_and_ignores_samples(
        self, tmp_path: Path
    ) -> None:
        from htrbench.paddle import run_benchmark

        index, root, entries = build_index(tmp_path, n=30, extras=True)
        cost_path = write_cost_config(tmp_path / "custo.yaml")
        chosen = write_sample_file(tmp_path / "picked.jsonl", entries, (5, 1, 9, 3, 7, 31))
        assert chosen[-1]["split"] == "training", (
            "the fixture must include a non-matching split entry to prove filtering"
        )

        result = run_benchmark(
            index,
            root,
            tmp_path / "out",
            level="lines",
            samples=20,
            seed=42,
            device="cpu",
            cost_config=cost_path,
            transcriber=FakeTranscriber(),
            samples_file=tmp_path / "picked.jsonl",
        )

        assert result.images == 5, "--samples must be ignored in favor of the sample file"
        table = pq.read_table(tmp_path / "out" / "predictions.parquet")
        ids = table.column("sample_id").to_pylist()
        assert ids == [entry["sample_id"] for entry in chosen if entry["split"] == "test"]

        manifest = run_manifest(tmp_path / "out")
        assert str(manifest["config"]["sample_file"]) == str(tmp_path / "picked.jsonl")
        assert manifest["config"]["samples"] == 5, (
            "the config must record the number of selected samples, not the --samples default"
        )
        assert manifest["samples"] == 5, (
            "the top-level samples field must match the selected sample count"
        )
        assert manifest["device"] == "cpu"
        assert manifest["engine"] == "transformers"
        assert manifest["generation"]["applicable"] is False
        assert manifest["generation"]["limit_reached"] is None

    def test_sample_file_without_matching_entries_raises_benchmark_error(
        self, tmp_path: Path
    ) -> None:
        from htrbench.paddle import BenchmarkError, run_benchmark

        index, root, entries = build_index(tmp_path, n=5)
        cost_path = write_cost_config(tmp_path / "custo.yaml")
        chosen = [entry for entry in entries if entry["level"] == "words"]
        sample_file = tmp_path / "wrong-level.jsonl"
        sample_file.write_text(
            "\n".join(json.dumps(entry) for entry in chosen) + "\n", encoding="utf-8"
        )

        with pytest.raises(BenchmarkError) as excinfo:
            run_benchmark(
                index,
                root,
                tmp_path / "out",
                level="lines",
                samples=5,
                seed=42,
                device="cpu",
                cost_config=cost_path,
                transcriber=FakeTranscriber(),
                samples_file=sample_file,
            )

        assert "picked" in str(excinfo.value) or "sample file" in str(excinfo.value).lower()


class TestTrocrSampleFile:
    def test_samples_file_selects_file_entries_in_order_and_records_it_in_config(
        self, tmp_path: Path
    ) -> None:
        from htrbench.trocr import run_benchmark

        index, root, entries = build_index(tmp_path, n=10)
        cost_path = write_cost_config(tmp_path / "custo.yaml")
        chosen = write_sample_file(tmp_path / "picked.jsonl", entries, (7, 2, 4))

        run_benchmark(
            index,
            root,
            tmp_path / "out",
            level="lines",
            samples=20,
            seed=42,
            device="cpu",
            cost_config=cost_path,
            transcriber=FakeTranscriber(),
            samples_file=tmp_path / "picked.jsonl",
        )

        ids = (
            pq.read_table(tmp_path / "out" / "predictions.parquet").column("sample_id").to_pylist()
        )
        assert ids == [entry["sample_id"] for entry in chosen]
        manifest = run_manifest(tmp_path / "out")
        assert str(manifest["config"]["sample_file"]) == str(tmp_path / "picked.jsonl")
        assert manifest["config"]["samples"] == 3, (
            "the config must record the number of selected samples, not the --samples default"
        )
        assert manifest["samples"] == 3, (
            "the top-level samples field must match the selected sample count"
        )
        assert manifest["device"] == "cpu"
        assert manifest["engine"] == "transformers"
        assert manifest["generation"]["applicable"] is True


class TestQwenSampleFile:
    def test_samples_file_selects_file_entries_in_order_and_records_it_in_config(
        self, tmp_path: Path
    ) -> None:
        from htrbench.qwen import run_benchmark

        index, root, entries = build_index(tmp_path, n=10)
        cost_path = write_cost_config(tmp_path / "custo.yaml")
        chosen = write_sample_file(tmp_path / "picked.jsonl", entries, (4, 0, 8))

        run_benchmark(
            index,
            root,
            tmp_path / "out",
            level="lines",
            samples=20,
            seed=42,
            device="cpu",
            allow_cpu=True,
            cost_config=cost_path,
            transcriber=FakeTranscriber(),
            samples_file=tmp_path / "picked.jsonl",
        )

        ids = (
            pq.read_table(tmp_path / "out" / "predictions.parquet").column("sample_id").to_pylist()
        )
        assert ids == [entry["sample_id"] for entry in chosen]
        manifest = run_manifest(tmp_path / "out")
        assert str(manifest["config"]["sample_file"]) == str(tmp_path / "picked.jsonl")
        assert manifest["config"]["samples"] == 3, (
            "the config must record the number of selected samples, not the --samples default"
        )
        assert manifest["samples"] == 3, (
            "the top-level samples field must match the selected sample count"
        )
        assert manifest["device"] == "cpu"
        assert manifest["engine"] == "transformers"
        assert manifest["generation"]["applicable"] is True

    def test_paragraph_rows_use_dehyphenation(self, tmp_path: Path) -> None:
        from htrbench.qwen import run_benchmark

        index, root, entries = build_index(tmp_path, n=1, level="paragraphs")
        entries[0]["text"] = "guarda-\nroupa"
        index.write_text(json.dumps(entries[0]) + "\n", encoding="utf-8")
        cost_path = write_cost_config(tmp_path / "custo.yaml")

        run_benchmark(
            index,
            root,
            tmp_path / "out",
            level="paragraphs",
            samples=1,
            seed=42,
            device="cpu",
            allow_cpu=True,
            cost_config=cost_path,
            transcriber=FakeTranscriber(default="guardaroupa"),
        )

        row = pq.read_table(tmp_path / "out" / "predictions.parquet").to_pylist()[0]
        assert row["em"] == 1.0, (
            "the paragraph reference must be dehyphenated before scoring, so "
            "'guarda-\\nroupa' matches 'guardaroupa'"
        )
        assert row["cer"] == 0.0
        manifest = run_manifest(tmp_path / "out")
        assert manifest["config"]["metrics_rule"] == "paragraph_dehyphenation"


# ---------------------------------------------------------------------------
# 8. Provenance: current_commit and manifest provenance
# ---------------------------------------------------------------------------


class TestProvenance:
    def test_current_commit_returns_a_40_hex_sha_inside_this_repo(self) -> None:
        from htrbench.provenance import current_commit

        commit = current_commit()

        assert isinstance(commit, str)
        assert re.fullmatch(r"[0-9a-f]{40}", commit), (
            f"current_commit must return the 40-char HEAD sha, got {commit!r}"
        )

    def test_benchmark_manifests_record_commit_and_config(self, tmp_path: Path) -> None:
        import htrbench.paddle as paddle_module
        import htrbench.qwen as qwen_module
        import htrbench.trocr as trocr_module
        from htrbench.provenance import current_commit

        index, root, _ = build_index(tmp_path, n=3)
        cost_path = write_cost_config(tmp_path / "custo.yaml")

        paddle_module.run_benchmark(
            index,
            root,
            tmp_path / "out-paddle",
            level="lines",
            samples=3,
            seed=42,
            device="cpu",
            cost_config=cost_path,
            transcriber=FakeTranscriber(),
        )
        trocr_module.run_benchmark(
            index,
            root,
            tmp_path / "out-trocr",
            level="lines",
            samples=3,
            seed=42,
            device="cpu",
            cost_config=cost_path,
            transcriber=FakeTranscriber(),
        )
        qwen_module.run_benchmark(
            index,
            root,
            tmp_path / "out-qwen",
            level="lines",
            samples=3,
            seed=42,
            device="cpu",
            allow_cpu=True,
            cost_config=cost_path,
            transcriber=FakeTranscriber(),
        )

        for name, checkpoint in (
            ("out-paddle", paddle_module._REC_CHECKPOINT),
            ("out-trocr", trocr_module.TROCR_CHECKPOINT),
            ("out-qwen", qwen_module.QWEN_CHECKPOINT),
        ):
            manifest = run_manifest(tmp_path / name)
            assert manifest["commit"] == current_commit(), (
                f"{name} manifest must record the current commit"
            )
            config = manifest["config"]
            assert isinstance(config, dict) and config, "config must be a non-empty dict"
            assert str(config["cost_config"]) == str(cost_path), (
                "config must record the cost config argument as given"
            )
            assert str(config["checkpoint"]) == checkpoint
            assert config["level"] == "lines"
            assert config["split"] == "test"
            assert config["seed"] == 42


# ---------------------------------------------------------------------------
# Adapted runs: checkpoint + weights + adaptation (issue #39)
# ---------------------------------------------------------------------------


def add_adapted_weights(
    run_path: Path,
    *,
    base_checkpoint: str,
    sha256: str | None = None,
    with_adaptation: bool = True,
    with_weights: bool = True,
) -> dict:
    """Attach the adapted-run contract to one fixture run manifest."""
    import hashlib

    manifest_path = run_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    weights_dir = run_path / "weights"
    weights_dir.mkdir(exist_ok=True)
    weights_file = weights_dir / "model.json"
    weights_file.write_text('{"adapted": true}\n', encoding="utf-8")
    digest = sha256 or hashlib.sha256(weights_file.read_bytes()).hexdigest()
    if with_weights:
        manifest["weights"] = {
            "path": "weights/model.json",
            "sha256": digest,
            "base_checkpoint": base_checkpoint,
            "url": None,
        }
    if with_adaptation:
        manifest["adaptation"] = {
            "method": "full",
            "base_checkpoint": base_checkpoint,
            "seed": 42,
            "run_id": "ft-001",
        }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return manifest


class TestAdaptedRuns:
    def test_accepts_an_adapted_run_and_does_not_label_it_zero_shot(self, tmp_path: Path) -> None:
        from htrbench.evaluate import evaluate

        samples_path, _, run_paths = build_full_fixture(tmp_path)
        checkpoint = CHECKPOINTS["paddleocr"]
        adapted = device_run_dir(run_paths, "paddleocr", "lines", "cpu")
        add_adapted_weights(adapted, base_checkpoint=checkpoint)

        result = evaluate(
            {model: [path] for model, path in run_paths.items()},
            samples_path,
            tmp_path / "eval-out",
            resamples=10,
        )
        aggregate = json.loads((result.output / "manifest.json").read_text(encoding="utf-8"))

        assert aggregate["experiment"] == "mixed"
        assert aggregate["models"]["paddleocr"]["adapted"] is True
        runs = aggregate["models"]["paddleocr"]["runs"]
        assert any(run["adapted"] for run in runs)
        assert any(run["weights"]["base_checkpoint"] == checkpoint for run in runs)

    def test_rejects_weights_that_belong_to_another_checkpoint(self, tmp_path: Path) -> None:
        from htrbench.evaluate import EvaluateError, evaluate

        samples_path, _, run_paths = build_full_fixture(tmp_path)
        adapted = device_run_dir(run_paths, "paddleocr", "lines", "cpu")
        add_adapted_weights(adapted, base_checkpoint=CHECKPOINTS["qwen-4b"])

        with pytest.raises(EvaluateError) as excinfo:
            evaluate(
                {model: [path] for model, path in run_paths.items()},
                samples_path,
                tmp_path / "eval-out",
                resamples=10,
            )

        message = str(excinfo.value)
        assert CHECKPOINTS["paddleocr"] in message
        assert CHECKPOINTS["qwen-4b"] in message

    def test_rejects_a_weights_hash_that_does_not_match_the_file(self, tmp_path: Path) -> None:
        from htrbench.evaluate import EvaluateError, evaluate

        samples_path, _, run_paths = build_full_fixture(tmp_path)
        adapted = device_run_dir(run_paths, "paddleocr", "lines", "cpu")
        add_adapted_weights(adapted, base_checkpoint=CHECKPOINTS["paddleocr"], sha256="0" * 64)

        with pytest.raises(EvaluateError) as excinfo:
            evaluate(
                {model: [path] for model, path in run_paths.items()},
                samples_path,
                tmp_path / "eval-out",
                resamples=10,
            )

        assert "weights" in str(excinfo.value).lower()
        assert "checksum" in str(excinfo.value).lower() or "sha256" in str(excinfo.value).lower()

    def test_rejects_adaptation_without_weights(self, tmp_path: Path) -> None:
        from htrbench.evaluate import EvaluateError, evaluate

        samples_path, _, run_paths = build_full_fixture(tmp_path)
        adapted = device_run_dir(run_paths, "paddleocr", "lines", "cpu")
        add_adapted_weights(adapted, base_checkpoint=CHECKPOINTS["paddleocr"], with_weights=False)

        with pytest.raises(EvaluateError) as excinfo:
            evaluate(
                {model: [path] for model, path in run_paths.items()},
                samples_path,
                tmp_path / "eval-out",
                resamples=10,
            )

        assert "weights" in str(excinfo.value).lower()

    def test_rejects_weights_without_adaptation(self, tmp_path: Path) -> None:
        from htrbench.evaluate import EvaluateError, evaluate

        samples_path, _, run_paths = build_full_fixture(tmp_path)
        adapted = device_run_dir(run_paths, "paddleocr", "lines", "cpu")
        add_adapted_weights(
            adapted, base_checkpoint=CHECKPOINTS["paddleocr"], with_adaptation=False
        )

        with pytest.raises(EvaluateError) as excinfo:
            evaluate(
                {model: [path] for model, path in run_paths.items()},
                samples_path,
                tmp_path / "eval-out",
                resamples=10,
            )

        assert "adaptation" in str(excinfo.value).lower()
