"""Black-box tests for the BRESSAY data acquisition and index (issue #4).

``htrbench data fetch`` / ``htrbench data stats`` are exercised as
subprocesses (``python -m htrbench``). No mocking; the JSONL index is read
as an external artifact. Synthetic dataset zips are built at runtime in
``tmp_path`` — no network, no committed binary fixtures.
"""

import hashlib
import io
import json
import os
import re
import shutil
import sys
import types
import zipfile
from pathlib import Path

import pytest
import yaml
from test_cli import run_module

from htrbench.dataset import fetch

# page id -> (split, n_words, n_lines, n_paragraphs); every page also gets one
# "pages"-level sample. Counts differ per page so that a bug mixing samples
# across pages/splits shows up in the stats.
PAGE_PLAN: dict[str, tuple[str, int, int, int]] = {
    "0101-001": ("training", 3, 2, 1),
    "0102-002": ("training", 2, 1, 1),
    "0203-003": ("validation", 1, 1, 1),
    "0304-004": ("test", 4, 2, 2),
}

EXPECTED_STATS = {
    "training": {"words": 5, "lines": 3, "paragraphs": 2, "pages": 2},
    "validation": {"words": 1, "lines": 1, "paragraphs": 1, "pages": 1},
    "test": {"words": 4, "lines": 2, "paragraphs": 2, "pages": 1},
}

INDEX_KEYS = {"level", "split", "page", "sample_id", "image", "text"}


# ---------------------------------------------------------------------------
# Synthetic dataset builders
# ---------------------------------------------------------------------------


def transcript_for(page: str, level: str, index: int) -> str:
    return f"texto de {level} {index} da página {page} — acentuação ção"


def build_dataset_tree(base: Path) -> Path:
    """Create the extracted dataset layout under ``base/bressay``."""
    root = base / "bressay"
    for page, (_split, n_words, n_lines, n_paragraphs) in PAGE_PLAN.items():
        counts = {"words": n_words, "lines": n_lines, "paragraphs": n_paragraphs, "pages": 1}
        for level, count in counts.items():
            directory = root / "data" / level / page
            directory.mkdir(parents=True, exist_ok=True)
            for i in range(1, count + 1):
                sample_id = f"{page}-{level[0].upper()}{i:02d}"
                (directory / f"{sample_id}.png").write_bytes(b"PNG")
                (directory / f"{sample_id}.txt").write_text(
                    transcript_for(page, level, i) + "\n", encoding="utf-8"
                )
    sets_dir = root / "sets"
    sets_dir.mkdir(parents=True, exist_ok=True)
    for split in ("training", "validation", "test"):
        pages = sorted(p for p, (s, *_) in PAGE_PLAN.items() if s == split)
        (sets_dir / f"{split}.txt").write_text("\n".join(pages) + "\n", encoding="utf-8")
    (root / "README.md").write_text("synthetic BRESSAY\n", encoding="utf-8")
    return root


def build_dataset_zip(tmp_path: Path) -> tuple[Path, str]:
    """Zip the synthetic dataset with a single top-level ``bressay/`` directory
    (same layout as the official source); return (path, sha256 of the zip)."""
    build_dataset_tree(tmp_path / "tree")
    zip_path = tmp_path / "source" / "bressay.zip"
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w") as zf:
        for path in sorted((tmp_path / "tree").rglob("*")):
            if path.is_file():
                arcname = Path("bressay") / path.relative_to(tmp_path / "tree")
                zf.writestr(arcname.as_posix(), path.read_bytes())
    return zip_path, hashlib.sha256(zip_path.read_bytes()).hexdigest()


def corrupt_zip(tmp_path: Path) -> Path:
    """A syntactically valid zip whose content differs from the good one."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        zf.writestr("bressay/README.md", "different bytes entirely\n")
    path = tmp_path / "source" / "corrupt.zip"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(buffer.getvalue())
    return path


def write_dataset_config(
    tmp_path: Path,
    *,
    sha256: str | None,
    url: str | None = None,
    archive: str = "cache/bressay.zip",
    root: str = "dataset/bressay",
    index: str = "index/bressay-index.jsonl",
) -> tuple[Path, Path, Path, Path]:
    """Write a dataset YAML (paths resolved relative to the YAML directory) and
    return (config path, cached archive, extracted root, index)."""
    path = tmp_path / "dataset.yaml"
    path.write_text(
        yaml.safe_dump(
            {"url": url, "sha256": sha256, "archive": archive, "root": root, "index": index}
        ),
        encoding="utf-8",
    )
    base = path.parent
    return path, base / archive, base / root, base / index


def read_index(index_path: Path) -> list[dict]:
    lines = index_path.read_text(encoding="utf-8").splitlines()
    assert lines, "index file is empty"
    return [json.loads(line) for line in lines]


# ---------------------------------------------------------------------------
# Command surface
# ---------------------------------------------------------------------------


class TestCommandSurface:
    def test_data_help_lists_fetch_and_stats(self) -> None:
        result = run_module("data", "--help")

        assert result.returncode == 0, result.stderr
        for name in ("fetch", "stats"):
            assert name in result.stdout


# ---------------------------------------------------------------------------
# fetch: first run, idempotence, checksum
# ---------------------------------------------------------------------------


class TestFetchFirstRun:
    def test_first_run_downloads_validates_extracts_and_indexes(self, tmp_path: Path) -> None:
        source, digest = build_dataset_zip(tmp_path)
        config, archive, root, index = write_dataset_config(tmp_path, sha256=digest)

        result = run_module("data", "fetch", "--config", str(config), "--archive", str(source))

        assert result.returncode == 0, result.stdout + result.stderr
        assert "Traceback" not in result.stdout + result.stderr
        assert archive.is_file()
        assert (root / "data").is_dir()
        assert (root / "sets" / "training.txt").is_file()
        assert index.is_file()
        # Every .txt sample of the synthetic dataset is indexed exactly once.
        entries = read_index(index)
        expected_samples = {
            (level, p.stem)
            for level in ("words", "lines", "paragraphs", "pages")
            for p in (root / "data" / level).rglob("*.txt")
        }
        assert sorted((e["level"], e["sample_id"]) for e in entries) == sorted(expected_samples)


class TestDriveDownload:
    def test_fetch_uses_the_current_gdown_api(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The Google Drive adapter must match the installed gdown signature.

        gdown 6 removed ``fuzzy``; the fake below exposes the 6.x signature, so
        forwarding ``fuzzy`` fails before the archive is written.
        """
        source, digest = build_dataset_zip(tmp_path)
        url = "https://drive.google.com/file/d/FAKE/view?usp=sharing"
        config, archive, root, index = write_dataset_config(tmp_path, sha256=digest, url=url)
        calls: dict[str, object] = {}

        def fake_download(url=None, output=None, quiet=False):
            calls["url"] = url
            calls["output"] = output
            calls["quiet"] = quiet
            assert output is not None
            shutil.copyfile(source, output)
            return output

        monkeypatch.setitem(sys.modules, "gdown", types.SimpleNamespace(download=fake_download))

        result = fetch(config)

        assert result.skipped is False
        assert archive.is_file()
        assert (root / "data").is_dir()
        assert index.is_file()
        assert calls["url"] == url
        assert calls["quiet"] is True
        assert str(calls["output"]).endswith(".part")


class TestFetchIdempotence:
    def test_second_run_does_not_download_and_leaves_index_untouched(self, tmp_path: Path) -> None:
        source, digest = build_dataset_zip(tmp_path)
        config, archive, root, index = write_dataset_config(tmp_path, sha256=digest)
        first = run_module("data", "fetch", "--config", str(config), "--archive", str(source))
        assert first.returncode == 0, first.stdout + first.stderr

        index_bytes = index.read_bytes()
        index_mtime_ns = index.stat().st_mtime_ns
        source.unlink()  # proof that the second run needs no download source

        second = run_module("data", "fetch", "--config", str(config))

        assert second.returncode == 0, second.stdout + second.stderr
        assert "Traceback" not in second.stdout + second.stderr
        assert archive.is_file()
        assert (root / "data").is_dir()
        assert index.read_bytes() == index_bytes
        assert index.stat().st_mtime_ns == index_mtime_ns


class TestChecksumMismatch:
    def test_wrong_checksum_aborts_with_clear_message_and_no_artifacts(
        self, tmp_path: Path
    ) -> None:
        source, _ = build_dataset_zip(tmp_path)
        config, _archive, root, index = write_dataset_config(tmp_path, sha256="0" * 64)

        result = run_module("data", "fetch", "--config", str(config), "--archive", str(source))

        assert result.returncode != 0
        combined = result.stdout + result.stderr
        # Word-boundary match: the tmp_path directory name may embed the test
        # name (which contains "checksum"), so a bare substring match could
        # pass on an unrelated argparse error.
        assert re.search(r"\bchecksum\b", combined, re.IGNORECASE)
        assert "Traceback" not in combined
        assert not index.exists()
        assert not (root / "sets").exists()

    def test_guard_mismatch_never_indexes_a_valid_archive(self, tmp_path: Path) -> None:
        # The archive below is a perfectly good dataset zip: the only reason
        # this run must fail is checksum validation. If validation were
        # removed, fetch would succeed and write the index, failing this test.
        source, _ = build_dataset_zip(tmp_path)
        config, _archive, _root, index = write_dataset_config(tmp_path, sha256="f" * 64)

        result = run_module("data", "fetch", "--config", str(config), "--archive", str(source))

        assert result.returncode != 0
        # The failure must be a checksum rejection, not some other error.
        assert re.search(r"\bchecksum\b", result.stdout + result.stderr, re.IGNORECASE)
        assert not index.exists()


class TestChecksumRegistration:
    def test_missing_sha256_is_recorded_then_enforced(self, tmp_path: Path) -> None:
        source, digest = build_dataset_zip(tmp_path)
        config, archive, root, index = write_dataset_config(tmp_path, sha256=None)

        first = run_module("data", "fetch", "--config", str(config), "--archive", str(source))
        assert first.returncode == 0, first.stdout + first.stderr
        registered = yaml.safe_load(config.read_text(encoding="utf-8"))
        assert registered["sha256"] == digest
        assert index.is_file()

        # Force a re-fetch against a different archive: the registered digest
        # must now reject it.
        index.unlink()
        shutil.rmtree(root)
        archive.unlink(missing_ok=True)
        other = corrupt_zip(tmp_path)

        second = run_module("data", "fetch", "--config", str(config), "--archive", str(other))

        assert second.returncode != 0
        assert re.search(r"\bchecksum\b", second.stdout + second.stderr, re.IGNORECASE)
        assert "Traceback" not in second.stdout + second.stderr
        assert not index.exists()


class TestExistingRootSafety:
    def test_fetch_refuses_to_replace_a_root_that_is_not_a_dataset(self, tmp_path: Path) -> None:
        source, digest = build_dataset_zip(tmp_path)
        config, _archive, root, index = write_dataset_config(tmp_path, sha256=digest)
        root.mkdir(parents=True)
        sentinel = root / "notes.txt"
        sentinel.write_text("personal notes\n", encoding="utf-8")

        result = run_module("data", "fetch", "--config", str(config), "--archive", str(source))

        assert result.returncode != 0
        combined = result.stdout + result.stderr
        assert "Traceback" not in combined
        # Clear enough to act on: name the root and say it already exists.
        lowered = combined.lower()
        assert "root" in lowered
        assert "exist" in lowered
        assert sentinel.read_text(encoding="utf-8") == "personal notes\n"
        assert not index.exists()


# ---------------------------------------------------------------------------
# Index invariants
# ---------------------------------------------------------------------------


class TestIndexInvariants:
    def test_index_entries_match_split_page_image_and_text(self, tmp_path: Path) -> None:
        source, digest = build_dataset_zip(tmp_path)
        config, _archive, root, index = write_dataset_config(tmp_path, sha256=digest)

        result = run_module("data", "fetch", "--config", str(config), "--archive", str(source))
        assert result.returncode == 0, result.stdout + result.stderr

        entries = read_index(index)
        split_of_page = {page: split for page, (split, *_) in PAGE_PLAN.items()}

        # Exactly these keys, no more, no less.
        assert all(set(entry) == INDEX_KEYS for entry in entries)

        # Every .txt sample appears exactly once.
        seen = [(e["level"], e["sample_id"]) for e in entries]
        assert len(seen) == len(set(seen))
        expected_samples = {
            (level, p.stem)
            for level in ("words", "lines", "paragraphs", "pages")
            for p in (root / "data" / level).rglob("*.txt")
        }
        assert set(seen) == expected_samples

        for entry in entries:
            assert entry["split"] == split_of_page[entry["page"]]
            assert entry["level"] in ("words", "lines", "paragraphs", "pages")
            image = root / entry["image"]
            assert image.is_file(), entry["image"]
            assert image.stem == entry["sample_id"]
            assert entry["page"] == image.parent.name
            assert entry["image"] == image.relative_to(root).as_posix()
            txt = image.with_suffix(".txt")
            assert entry["text"] == txt.read_text(encoding="utf-8").rstrip("\n")


# ---------------------------------------------------------------------------
# stats
# ---------------------------------------------------------------------------


class TestStatsJson:
    def test_json_stats_reports_exact_per_split_per_level_counts(self, tmp_path: Path) -> None:
        source, digest = build_dataset_zip(tmp_path)
        config, _archive, _root, index = write_dataset_config(tmp_path, sha256=digest)
        fetch = run_module("data", "fetch", "--config", str(config), "--archive", str(source))
        assert fetch.returncode == 0, fetch.stdout + fetch.stderr

        result = run_module("data", "stats", "--index", str(index), "--json")

        assert result.returncode == 0, result.stdout + result.stderr
        stats = json.loads(result.stdout)  # stdout is a single JSON object
        assert stats == {"splits": EXPECTED_STATS}


class TestStatsHumanOutput:
    def test_human_stats_names_splits_and_numbers(self, tmp_path: Path) -> None:
        source, digest = build_dataset_zip(tmp_path)
        config, _archive, _root, index = write_dataset_config(tmp_path, sha256=digest)
        fetch = run_module("data", "fetch", "--config", str(config), "--archive", str(source))
        assert fetch.returncode == 0, fetch.stdout + fetch.stderr

        result = run_module("data", "stats", "--index", str(index))

        assert result.returncode == 0, result.stdout + result.stderr
        output = result.stdout + result.stderr
        for split in EXPECTED_STATS:
            assert split in output
        for numbers in EXPECTED_STATS.values():
            for count in numbers.values():
                assert str(count) in output


# ---------------------------------------------------------------------------
# Real dataset (opt-in; no download, index built from the local extraction)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    os.environ.get("BRESSAY_ROOT") is None,
    reason="requires BRESSAY_ROOT pointing at the extracted BRESSAY dataset",
)
class TestRealDatasetStats:
    def test_official_split_and_level_counts(self, tmp_path: Path) -> None:
        root = Path(os.environ["BRESSAY_ROOT"]).resolve()
        config, _archive, _root, index = write_dataset_config(
            tmp_path,
            sha256=None,
            url=None,
            archive="cache/unused-bressay.zip",
            root=str(root),
            index="index/bressay-index.jsonl",
        )

        fetch = run_module("data", "fetch", "--config", str(config))
        assert fetch.returncode == 0, fetch.stdout + fetch.stderr
        assert "Traceback" not in fetch.stdout + fetch.stderr
        assert index.is_file()

        result = run_module("data", "stats", "--index", str(index), "--json")
        assert result.returncode == 0, result.stdout + result.stderr
        stats = json.loads(result.stdout)["splits"]

        assert stats["test"] == {
            "words": 82_026,
            "lines": 5_916,
            "paragraphs": 834,
            "pages": 199,
        }
        assert stats["training"]["pages"] == 647
        assert stats["validation"]["pages"] == 154
