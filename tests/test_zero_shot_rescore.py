"""Audit of the versioned v1 re-scored artifact (issue #49).

The v1 zero-shot predictions are re-scored with the new normalization — no
inference is rerun — into ``results/zero-shot-v1-rescored/``.  These tests
audit that artifact against the agreed schema and prove it is reproducible
from the v1 parquets by calling ``evaluate`` over ``results/zs-*`` into
``tmp_path`` and comparing the tables.

``results/zero-shot/`` stays frozen (covered by ``test_zero_shot_results.py``);
the re-scored table is a sensitivity analysis, not a replacement of the
published v1 numbers.
"""

import csv
import json
import math
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
RESCORE_DIR = RESULTS_DIR / "zero-shot-v1-rescored"
V1_SAMPLES_PATH = RESULTS_DIR / "zero-shot" / "samples.jsonl"

MODEL_ORDER = ("paddleocr", "trocr", "qwen-4b", "qwen-8b")
LEVEL_ORDER = ("words", "lines", "paragraphs")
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

# The existing v1 run directories; the artifact must point at these.
V1_RUN_DIRS: dict[str, tuple[str, ...]] = {
    "paddleocr": ("zs-paddleocr-words", "zs-paddleocr-lines", "zs-paddleocr-paragraphs"),
    "trocr": ("zs-trocr-words", "zs-trocr-lines", "zs-trocr-paragraphs"),
    "qwen-4b": ("zs-qwen-4b-words", "zs-qwen-4b-lines", "zs-qwen-4b-paragraphs"),
    "qwen-8b": ("zs-qwen-8b-words", "zs-qwen-8b-lines", "zs-qwen-8b-paragraphs"),
}

# The v1 runs carry no manifest["device"]; resolution must fall back to
# manifest["hardware"]["kind"].
EXPECTED_DEVICE = {"paddleocr": "cpu", "trocr": "gpu", "qwen-4b": "gpu", "qwen-8b": "gpu"}

# Same sample set for every model: (stratum samples, discarded empty refs).
EXPECTED_COUNTS = {
    "words": {"all": 995, "no_illegible": 995, "discarded": 5},
    "lines": {"all": 999, "no_illegible": 988, "discarded": 1},
    "paragraphs": {"all": 400, "no_illegible": 379, "discarded": 0},
}
EXPECTED_DISCARDED = {
    "empty_reference": {"total": 6, "by_level": {"words": 5, "lines": 1, "paragraphs": 0}}
}


def read_summary() -> tuple[list[str], list[list[str]]]:
    path = RESCORE_DIR / "summary.csv"
    reader = list(csv.reader(path.read_text(encoding="utf-8").splitlines()))
    return reader[0], reader[1:]


def read_manifest() -> dict:
    return json.loads((RESCORE_DIR / "manifest.json").read_text(encoding="utf-8"))


def artifact_seed() -> int:
    manifest = read_manifest()
    seed = manifest.get("seed", 42)
    return int(seed) if isinstance(seed, int) else 42


def is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def public_cells(row: list[str]) -> list[str]:
    """Row cells excluding the bootstrap CI bounds (re-sampling dependent)."""
    return [
        cell
        for index, cell in enumerate(row)
        if not SUMMARY_COLUMNS[index].endswith(("_ci_low", "_ci_high"))
    ]


def expected_summary_keys() -> list[tuple[str, str, str, str]]:
    keys: list[tuple[str, str, str, str]] = []
    for model in MODEL_ORDER:
        for level in LEVEL_ORDER:
            for stratum in STRATA_ORDER:
                keys.append((model, level, EXPECTED_DEVICE[model], stratum))
    return keys


def strata_entry(manifest: dict, model: str, level: str, device: str, stratum: str) -> dict:
    return manifest["models"][model]["levels"][level]["devices"][device]["strata"][stratum]


def v1_runs_mapping() -> dict[str, list[Path]]:
    return {
        model: [RESULTS_DIR / name for name in names]
        for model, names in V1_RUN_DIRS.items()
    }


class TestRescoredArtifactExists:
    def test_summary_file_exists(self) -> None:
        assert (RESCORE_DIR / "summary.csv").is_file(), (
            f"the v1 re-scored artifact must exist at {RESCORE_DIR / 'summary.csv'}"
        )

    def test_manifest_file_exists(self) -> None:
        assert (RESCORE_DIR / "manifest.json").is_file(), (
            f"the v1 re-scored artifact must exist at {RESCORE_DIR / 'manifest.json'}"
        )

    def test_published_v1_artifact_is_untouched(self) -> None:
        assert (RESULTS_DIR / "zero-shot" / "summary.csv").is_file()
        manifest = json.loads((RESULTS_DIR / "zero-shot" / "manifest.json").read_text())
        assert manifest["experiment"] == "zero-shot"
        assert "strata" not in manifest, (
            "the frozen v1 aggregate must keep the old schema; the strata aggregate "
            "belongs to the re-scored artifact"
        )


class TestRescoredSummary:
    def test_header_is_the_agreed_column_list(self) -> None:
        header, _rows = read_summary()

        assert header == SUMMARY_COLUMNS

    def test_one_row_per_model_level_device_stratum(self) -> None:
        _header, rows = read_summary()

        keys = [(row[0], row[1], row[3], row[4]) for row in rows]
        assert keys == expected_summary_keys(), (
            "the re-scored table must have 24 rows: 4 models x 3 levels x 2 strata, "
            "Paddle on cpu and Qwen/TrOCR on gpu (hardware fallback)"
        )

    def test_stratum_sample_and_discard_counts(self) -> None:
        _header, rows = read_summary()
        samples_col = SUMMARY_COLUMNS.index("samples")
        discarded_col = SUMMARY_COLUMNS.index("discarded")

        for row in rows:
            level, stratum = row[1], row[4]
            expected = EXPECTED_COUNTS[level]
            assert row[samples_col] == str(expected[stratum]), (
                f"{row[0]}/{level}/{stratum}: samples must be {expected[stratum]}, "
                f"got {row[samples_col]!r}"
            )
            assert row[discarded_col] == str(expected["discarded"]), (
                f"{row[0]}/{level}: discarded must be {expected['discarded']}, "
                f"got {row[discarded_col]!r}"
            )

    def test_metric_cells_are_numeric_with_ci(self) -> None:
        _header, rows = read_summary()

        for row in rows:
            for metric in METRIC_KEYS:
                col = SUMMARY_COLUMNS.index(metric)
                assert is_number(float(row[col])), f"{row[0]}/{row[1]}/{metric} estimate"
                low, high = float(row[col + 1]), float(row[col + 2])
                assert is_number(low) and is_number(high)
                assert low <= high or low == high, f"{row[0]}/{row[1]}/{metric} CI order"


class TestRescoredManifest:
    def test_declares_strata_and_discarded_report(self) -> None:
        manifest = read_manifest()

        assert manifest["command"] == "evaluate"
        assert manifest["experiment"] == "zero-shot"
        assert manifest["strata"] == ["all", "no_illegible"]
        assert manifest["discarded"] == EXPECTED_DISCARDED, (
            "the aggregate must report 6 discarded empty references by level"
        )

    def test_models_are_grouped_by_device_with_strata_metrics(self) -> None:
        manifest = read_manifest()

        assert set(manifest["models"]) == set(MODEL_ORDER)
        for model in MODEL_ORDER:
            model_entry = manifest["models"][model]
            assert model_entry["checkpoint"]
            for level in LEVEL_ORDER:
                level_entry = model_entry["levels"][level]
                assert level_entry != "N/A"
                assert set(level_entry["devices"]) == {EXPECTED_DEVICE[model]}, (
                    f"{model}/{level}: expected only device {EXPECTED_DEVICE[model]}"
                )
                device_block = level_entry["devices"][EXPECTED_DEVICE[model]]
                expected = EXPECTED_COUNTS[level]
                assert device_block["discarded"] == expected["discarded"]
                assert set(device_block["strata"]) == set(STRATA_ORDER)
                for stratum in STRATA_ORDER:
                    stratum_block = device_block["strata"][stratum]
                    assert stratum_block["samples"] == expected[stratum]
                    assert set(stratum_block["metrics"]) == set(METRIC_KEYS)
                    for metric in METRIC_KEYS:
                        block = stratum_block["metrics"][metric]
                        assert is_number(block["estimate"])
                        assert len(block["ci95"]) == 2
                        assert all(is_number(bound) for bound in block["ci95"])

    def test_runs_point_to_existing_v1_runs_without_device_field(self) -> None:
        manifest = read_manifest()

        for model in MODEL_ORDER:
            runs = manifest["models"][model]["runs"]
            assert len(runs) == 3, f"{model} must list its three v1 runs"
            run_names = {Path(run["path"]).name for run in runs}
            assert run_names == set(V1_RUN_DIRS[model]), (
                f"{model} runs must point at the existing v1 runs {V1_RUN_DIRS[model]}, "
                f"got {sorted(run_names)}"
            )
            for run in runs:
                run_path = Path(run["path"])
                assert run_path.is_dir(), f"the v1 run must exist on disk: {run_path}"
                assert (run_path / "predictions.parquet").is_file()
                assert (run_path / "manifest.json").is_file()
                source = json.loads((run_path / "manifest.json").read_text(encoding="utf-8"))
                assert "device" not in source, (
                    "v1 run manifests carry no device field; the device must come from "
                    "the hardware fallback"
                )
                assert run["device"] == EXPECTED_DEVICE[model]
                assert run["hardware"]["kind"] == EXPECTED_DEVICE[model]

    def test_paired_comparisons_carry_device_and_stratum(self) -> None:
        manifest = read_manifest()

        paired = manifest["paired"]
        assert paired, "the re-scored aggregate must include paired comparisons"
        for entry in paired:
            for key in ("level", "device", "stratum", "a", "b", "metric"):
                assert key in entry, f"paired entries must carry {key!r}"
            assert entry["device"] == "gpu"
            assert entry["stratum"] in STRATA_ORDER


class TestRescoredReproducibility:
    def test_artifact_is_reproducible_from_the_v1_parquets(self, tmp_path: Path) -> None:
        from htrbench.evaluate import evaluate

        assert (RESCORE_DIR / "summary.csv").is_file(), (
            f"the v1 re-scored artifact must exist at {RESCORE_DIR}"
        )
        artifact_header, artifact_rows = read_summary()
        artifact_manifest = read_manifest()

        result = evaluate(
            v1_runs_mapping(),
            V1_SAMPLES_PATH,
            tmp_path / "rescored-regen",
            seed=artifact_seed(),
            resamples=200,
        )

        regen_header, regen_rows = read_summary(result.summary)
        assert regen_header == artifact_header == SUMMARY_COLUMNS

        key = lambda row: (row[0], row[1], row[3], row[4])  # noqa: E731
        regen_by_key = {key(row): public_cells(row) for row in regen_rows}
        artifact_by_key = {key(row): public_cells(row) for row in artifact_rows}
        assert set(artifact_by_key) == set(expected_summary_keys()), (
            "the artifact table must cover every (model, level, device, stratum) once"
        )
        assert artifact_by_key == regen_by_key, (
            "the committed re-scored table must be reproducible from the v1 parquets "
            "with the new normalization (metric estimates, mode, device, stratum, "
            "samples and discarded counts must match; CI bounds are excluded because "
            "the regeneration uses fewer bootstrap resamples)"
        )

        regen_manifest = json.loads(
            (result.output / "manifest.json").read_text(encoding="utf-8")
        )
        assert regen_manifest["discarded"] == artifact_manifest["discarded"]
        for model in MODEL_ORDER:
            for level in LEVEL_ORDER:
                device = EXPECTED_DEVICE[model]
                for stratum in STRATA_ORDER:
                    artifact_block = strata_entry(
                        artifact_manifest, model, level, device, stratum
                    )
                    regen_block = strata_entry(regen_manifest, model, level, device, stratum)
                    assert regen_block["samples"] == artifact_block["samples"], (
                        f"{model}/{level}/{device}/{stratum}: stratum samples must match"
                    )
                    for metric in METRIC_KEYS:
                        assert regen_block["metrics"][metric]["estimate"] == pytest.approx(
                            artifact_block["metrics"][metric]["estimate"]
                        ), f"{model}/{level}/{device}/{stratum}/{metric}: estimate"
