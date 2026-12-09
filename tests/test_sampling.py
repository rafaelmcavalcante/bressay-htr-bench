"""Black-box tests for evaluation sampling (issue #5).

``htrbench data sample`` is exercised as a subprocess (``python -m
htrbench``) against a synthetic JSONL index built at runtime in
``tmp_path`` — no dataset tree, no network. The command must draw, from
the test split and a seed: the 2400-sample main set (1000 words, 1000
lines, 400 paragraphs), the 800-sample ablation subset, the end-to-end
pages set (all test pages), and a manifest recording seed, counts and
per-level distinct page counts.
"""

import json
import re
from pathlib import Path
from typing import Any

import pytest
from test_cli import run_module

# Fixture layout: every page gets 12 words, 12 lines, 5 paragraphs and one
# "pages"-level sample. Test-split targets (1000/1000/400 and 333/333/134)
# must be met with room to spare; training/validation pages exist only to
# prove they are never sampled.
TEST_PAGES = 150
OTHER_PAGES = {"training": 40, "validation": 20}
PER_PAGE = {"words": 12, "lines": 12, "paragraphs": 5}

MAIN_COUNTS = {"words": 1000, "lines": 1000, "paragraphs": 400}
ABLATION_COUNTS = {"words": 333, "lines": 333, "paragraphs": 134}
SET_FILES = ("main.jsonl", "ablation.jsonl", "pages.jsonl", "manifest.json")

INDEX_KEYS = {"level", "split", "page", "sample_id", "image", "text"}

SampleKey = tuple[str, str, str]  # (level, page, sample_id)


# ---------------------------------------------------------------------------
# Synthetic index builder
# ---------------------------------------------------------------------------


def build_index(path: Path, pages_per_split: dict[str, int]) -> list[dict[str, str]]:
    """Write a synthetic JSONL index and return its entries in order."""
    entries: list[dict[str, str]] = []
    for split, n_pages in pages_per_split.items():
        for i in range(n_pages):
            page = f"{split[:2]}-{i:03d}"
            for level, count in PER_PAGE.items():
                for j in range(count):
                    entries.append(
                        {
                            "level": level,
                            "split": split,
                            "page": page,
                            "sample_id": f"{page}-{level[0].upper()}{j:02d}",
                            "image": f"data/{level}/{page}/{j:02d}.png",
                            "text": f"transcripts/{level}/{page}/{j:02d}.txt",
                        }
                    )
            entries.append(
                {
                    "level": "pages",
                    "split": split,
                    "page": page,
                    "sample_id": page,
                    "image": f"pages/{page}.png",
                    "text": f"transcripts/pages/{page}.txt",
                }
            )
    path.write_text(
        "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in entries),
        encoding="utf-8",
    )
    return entries


@pytest.fixture
def index_entries(tmp_path: Path) -> list[dict[str, str]]:
    return build_index(
        tmp_path / "index.jsonl",
        {"test": TEST_PAGES, **OTHER_PAGES},
    )


@pytest.fixture
def index_path(index_entries: list[dict[str, str]], tmp_path: Path) -> Path:
    return tmp_path / "index.jsonl"


def run_sample(index: Path, output: Path, seed: int, *extra: str) -> Any:
    return run_module(
        "data",
        "sample",
        "--index",
        str(index),
        "--seed",
        str(seed),
        "--output",
        str(output),
        *extra,
    )


# ---------------------------------------------------------------------------
# JSONL / manifest readers
# ---------------------------------------------------------------------------


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def key_of(entry: dict) -> SampleKey:
    return (entry["level"], entry["page"], entry["sample_id"])


def count_by_level(entries: list[dict]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for entry in entries:
        counts[entry["level"]] = counts.get(entry["level"], 0) + 1
    return counts


def distinct_pages(entries: list[dict], level: str) -> int:
    return len({e["page"] for e in entries if e["level"] == level})


def read_manifest(output: Path) -> dict:
    return json.loads((output / "manifest.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# 1. Command exists and produces the three sets and the manifest
# ---------------------------------------------------------------------------


class TestSampleCommand:
    def test_sample_is_listed_under_data_help(self) -> None:
        result = run_module("data", "--help")

        assert result.returncode == 0, result.stderr
        # "sample" also occurs in other commands' help text, so check the
        # usage line's subcommand choices explicitly.
        choices = re.search(r"\{([^}]*)\}", result.stdout)
        assert choices is not None, result.stdout
        assert "sample" in choices.group(1).split(",")

    def test_sample_help_exits_zero_without_unknown_command_error(self) -> None:
        result = run_module("data", "sample", "--help")

        assert result.returncode == 0, result.stderr
        combined = result.stdout + result.stderr
        assert "invalid choice" not in combined
        assert "Traceback" not in combined

    def test_sample_produces_all_set_files_and_exits_zero(
        self, index_path: Path, tmp_path: Path
    ) -> None:
        output = tmp_path / "out"

        result = run_sample(index_path, output, seed=7)

        assert result.returncode == 0, result.stderr
        assert "Traceback" not in result.stdout + result.stderr
        for name in SET_FILES:
            assert (output / name).is_file(), f"missing {name}"


# ---------------------------------------------------------------------------
# 2. Main set: exact counts per level, test split only, faithful entries
# ---------------------------------------------------------------------------


class TestMainSet:
    def test_main_has_exact_counts_per_level(self, index_path: Path, tmp_path: Path) -> None:
        output = tmp_path / "out"

        result = run_sample(index_path, output, seed=7)

        assert result.returncode == 0, result.stderr
        main = read_jsonl(output / "main.jsonl")
        assert count_by_level(main) == MAIN_COUNTS

    def test_main_entries_all_come_from_test_split(
        self, index_entries: list[dict], index_path: Path, tmp_path: Path
    ) -> None:
        output = tmp_path / "out"
        test_pages = {e["page"] for e in index_entries if e["split"] == "test"}

        result = run_sample(index_path, output, seed=7)

        assert result.returncode == 0, result.stderr
        for entry in read_jsonl(output / "main.jsonl"):
            assert entry["split"] == "test"
            assert entry["page"] in test_pages

    def test_main_entries_are_unchanged_index_objects(
        self, index_entries: list[dict], index_path: Path, tmp_path: Path
    ) -> None:
        output = tmp_path / "out"
        index_by_key = {key_of(e): e for e in index_entries}

        result = run_sample(index_path, output, seed=7)

        assert result.returncode == 0, result.stderr
        main = read_jsonl(output / "main.jsonl")
        assert len({key_of(e) for e in main}) == len(main)
        for entry in main:
            assert set(entry) == INDEX_KEYS
            assert entry == index_by_key[key_of(entry)]


# ---------------------------------------------------------------------------
# 3. Ablation set: 800 stratified samples, subset of main
# ---------------------------------------------------------------------------


class TestAblationSet:
    def test_ablation_has_exact_stratified_counts(self, index_path: Path, tmp_path: Path) -> None:
        output = tmp_path / "out"

        result = run_sample(index_path, output, seed=7)

        assert result.returncode == 0, result.stderr
        ablation = read_jsonl(output / "ablation.jsonl")
        assert len(ablation) == 800
        assert count_by_level(ablation) == ABLATION_COUNTS

    def test_ablation_is_subset_of_main(self, index_path: Path, tmp_path: Path) -> None:
        output = tmp_path / "out"

        result = run_sample(index_path, output, seed=7)

        assert result.returncode == 0, result.stderr
        main_keys = {key_of(e) for e in read_jsonl(output / "main.jsonl")}
        ablation_keys = {key_of(e) for e in read_jsonl(output / "ablation.jsonl")}
        assert ablation_keys <= main_keys


# ---------------------------------------------------------------------------
# 4. Pages set: exactly the test-split pages
# ---------------------------------------------------------------------------


class TestPagesSet:
    def test_pages_set_is_exactly_the_test_split_pages(
        self, index_entries: list[dict], index_path: Path, tmp_path: Path
    ) -> None:
        output = tmp_path / "out"
        test_pages = {e["page"] for e in index_entries if e["split"] == "test"}

        result = run_sample(index_path, output, seed=7)

        assert result.returncode == 0, result.stderr
        pages = read_jsonl(output / "pages.jsonl")
        assert count_by_level(pages) == {"pages": len(test_pages)}
        assert {e["page"] for e in pages} == test_pages
        for entry in pages:
            assert entry["split"] == "test"


# ---------------------------------------------------------------------------
# 5. & 6. Determinism: same seed -> byte-identical; different seed -> different
# ---------------------------------------------------------------------------


class TestDeterminism:
    def test_same_seed_produces_byte_identical_files(
        self, index_path: Path, tmp_path: Path
    ) -> None:
        out_a = tmp_path / "out-a"
        out_b = tmp_path / "out-b"

        assert run_sample(index_path, out_a, seed=42).returncode == 0
        assert run_sample(index_path, out_b, seed=42).returncode == 0

        for name in SET_FILES:
            assert (out_a / name).read_bytes() == (out_b / name).read_bytes(), name

    def test_different_seed_produces_different_main_set_and_manifest_seed(
        self, index_path: Path, tmp_path: Path
    ) -> None:
        out_a = tmp_path / "out-a"
        out_b = tmp_path / "out-b"

        assert run_sample(index_path, out_a, seed=1).returncode == 0
        assert run_sample(index_path, out_b, seed=2).returncode == 0

        main_a = {key_of(e) for e in read_jsonl(out_a / "main.jsonl")}
        main_b = {key_of(e) for e in read_jsonl(out_b / "main.jsonl")}
        assert main_a != main_b, "seed was ignored: same main set for seeds 1 and 2"
        assert read_manifest(out_a)["seed"] == 1
        assert read_manifest(out_b)["seed"] == 2


# ---------------------------------------------------------------------------
# 7. Manifest contents
# ---------------------------------------------------------------------------


class TestManifest:
    def test_manifest_records_seed_split_counts_and_distinct_pages(
        self, index_entries: list[dict], index_path: Path, tmp_path: Path
    ) -> None:
        output = tmp_path / "out"

        result = run_sample(index_path, output, seed=99)

        assert result.returncode == 0, result.stderr
        manifest = read_manifest(output)
        main = read_jsonl(output / "main.jsonl")
        ablation = read_jsonl(output / "ablation.jsonl")

        assert manifest["seed"] == 99
        assert manifest["split"] == "test"

        assert manifest["main"]["counts"] == MAIN_COUNTS
        for level in MAIN_COUNTS:
            assert manifest["main"]["distinct_pages"][level] == distinct_pages(main, level)

        assert manifest["ablation"]["counts"] == ABLATION_COUNTS
        for level in ABLATION_COUNTS:
            assert manifest["ablation"]["distinct_pages"][level] == distinct_pages(ablation, level)

        n_test_pages = len({e["page"] for e in index_entries if e["split"] == "test"})
        assert manifest["pages"]["count"] == n_test_pages
        assert manifest["pages"]["distinct_pages"] == n_test_pages

    def test_manifest_does_not_leak_output_path(self, index_path: Path, tmp_path: Path) -> None:
        output = tmp_path / "out"

        result = run_sample(index_path, output, seed=7)

        assert result.returncode == 0, result.stderr
        raw = (output / "manifest.json").read_text(encoding="utf-8")
        assert str(output) not in raw
        assert str(tmp_path) not in raw


# ---------------------------------------------------------------------------
# 8. Sampling is page-based: selections span many pages
# ---------------------------------------------------------------------------


class TestSamplingByPage:
    def test_main_words_span_many_distinct_pages(self, index_path: Path, tmp_path: Path) -> None:
        output = tmp_path / "out"

        result = run_sample(index_path, output, seed=7)

        assert result.returncode == 0, result.stderr
        words = [e for e in read_jsonl(output / "main.jsonl") if e["level"] == "words"]
        assert len({e["page"] for e in words}) > 50, (
            "main word samples concentrate on few pages; sampling should be by page"
        )


# ---------------------------------------------------------------------------
# 9. Insufficient index -> clean failure
# ---------------------------------------------------------------------------


class TestInsufficientSamples:
    def test_index_without_enough_samples_fails_with_clear_error(self, tmp_path: Path) -> None:
        small = tmp_path / "small-index.jsonl"
        build_index(small, {"test": 5, "training": 2})
        output = tmp_path / "out"

        result = run_sample(small, output, seed=7)

        assert result.returncode != 0
        combined = result.stdout + result.stderr
        assert "Traceback" not in combined
        assert "invalid choice" not in combined, "the 'data sample' subcommand is missing"
        assert re.search(r"not enough|insufficient|unavailable", combined, re.IGNORECASE), (
            "error should name the insufficient samples or the requested target"
        )


# ---------------------------------------------------------------------------
# 10. --json output for scripts
# ---------------------------------------------------------------------------


class TestJsonOutput:
    def test_json_flag_prints_one_object_with_result_fields(
        self, index_path: Path, tmp_path: Path
    ) -> None:
        output = tmp_path / "out"

        result = run_sample(index_path, output, 7, "--json")

        assert result.returncode == 0, result.stderr
        assert result.stderr == ""
        assert result.stdout.count("\n") == 1, result.stdout
        payload = json.loads(result.stdout)
        assert payload == {
            "main": sum(MAIN_COUNTS.values()),
            "ablation": sum(ABLATION_COUNTS.values()),
            "pages": TEST_PAGES,
            "output": str(output),
        }

    def test_default_text_line_is_unchanged_without_json(
        self, index_path: Path, tmp_path: Path
    ) -> None:
        output = tmp_path / "out"

        result = run_sample(index_path, output, seed=7)

        assert result.returncode == 0, result.stderr
        assert result.stderr == ""
        assert result.stdout == (
            f"htrbench data sample: {sum(MAIN_COUNTS.values())} main, "
            f"{sum(ABLATION_COUNTS.values())} ablation, "
            f"{TEST_PAGES} pages at {output}\n"
        )

    def test_json_flag_failure_prints_error_without_json(self, tmp_path: Path) -> None:
        small = tmp_path / "small-index.jsonl"
        build_index(small, {"test": 5, "training": 2})
        output = tmp_path / "out"

        result = run_sample(small, output, 7, "--json")

        assert result.returncode == 1
        assert result.stdout == ""
        assert result.stderr != ""
        assert "Traceback" not in result.stderr
