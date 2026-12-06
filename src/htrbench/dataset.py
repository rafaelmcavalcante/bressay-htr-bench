"""BRESSAY acquisition, extraction, indexing, and statistics."""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import shutil
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast
from urllib.parse import urlparse
from urllib.request import urlopen

import yaml

SPLITS = ("training", "validation", "test")
LEVELS = ("words", "lines", "paragraphs", "pages")

_CHUNK_SIZE = 1024 * 1024
_ALLOWED_KEYS = frozenset(("url", "sha256", "archive", "root", "index"))


class DatasetError(Exception):
    """Raised when dataset acquisition, extraction, or indexing fails."""


@dataclass(frozen=True)
class DatasetConfig:
    """Resolved dataset configuration; every path is absolute."""

    path: Path
    url: str | None
    sha256: str | None
    archive: Path
    root: Path
    index: Path


@dataclass(frozen=True)
class FetchResult:
    """Outcome of a successful ``data fetch``."""

    index: Path
    samples: int
    skipped: bool


def load_dataset_config(path: str | Path) -> DatasetConfig:
    """Load and validate a dataset YAML config, resolving paths against it."""
    config_path = Path(path).resolve()
    try:
        text = config_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise DatasetError(f"cannot read dataset config '{config_path}': {exc}") from exc

    try:
        raw = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise DatasetError(f"invalid YAML in '{config_path}': {exc}") from exc

    if not isinstance(raw, dict):
        raise DatasetError(f"dataset config root must be a mapping in '{config_path}'")
    data = cast("dict[str, Any]", raw)

    unknown = sorted(str(key) for key in data if key not in _ALLOWED_KEYS)
    if unknown:
        raise DatasetError(f"unknown dataset config key '{unknown[0]}'")

    base = config_path.parent
    return DatasetConfig(
        path=config_path,
        url=_optional_string(data, "url"),
        sha256=_optional_string(data, "sha256"),
        archive=_required_path(data, "archive", base),
        root=_required_path(data, "root", base),
        index=_required_path(data, "index", base),
    )


def fetch(config_path: str | Path, archive_source: str | Path | None = None) -> FetchResult:
    """Acquire, extract, and index the dataset described by ``config_path``."""
    config = load_dataset_config(config_path)

    if config.index.is_file():
        return FetchResult(index=config.index, samples=0, skipped=True)

    if not (config.root / "data").is_dir():
        if config.archive.is_file():
            computed = _sha256_file(config.archive)
            _verify_or_register(config, computed)
        elif archive_source is not None:
            computed = _copy_atomic(Path(archive_source), config.archive)
            _verify_or_register(config, computed)
        elif config.url is not None:
            computed = _download(config.url, config.archive)
            _verify_or_register(config, computed)
        else:
            raise DatasetError(
                f"no archive available for '{config.root}' and no download URL configured"
            )
        _extract_zip(config.archive, config.root)

    samples = _build_index(config.root, config.index)
    return FetchResult(index=config.index, samples=samples, skipped=False)


def compute_stats(index_path: str | Path) -> dict[str, dict[str, int]]:
    """Count indexed samples per split and per level."""
    index = Path(index_path)
    if not index.is_file():
        raise DatasetError(f"index not found: '{index}'")

    stats = {split: {level: 0 for level in LEVELS} for split in SPLITS}
    with index.open("r", encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DatasetError(f"invalid JSON on line {line_number} of '{index}'") from exc
            if not isinstance(entry, dict):
                raise DatasetError(f"line {line_number} of '{index}' is not an object")
            split = entry.get("split")
            level = entry.get("level")
            if not isinstance(split, str) or split not in stats:
                raise DatasetError(f"unknown split {split!r} on line {line_number} of '{index}'")
            if not isinstance(level, str) or level not in LEVELS:
                raise DatasetError(f"unknown level {level!r} on line {line_number} of '{index}'")
            stats[split][level] += 1
    return stats


def _optional_string(data: dict[str, Any], key: str) -> str | None:
    value = data.get(key)
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise DatasetError(f"dataset config key '{key}' must be a non-empty string")
    return value


def _required_path(data: dict[str, Any], key: str, base: Path) -> Path:
    value = data.get(key)
    if not isinstance(value, str) or not value.strip():
        raise DatasetError(f"dataset config key '{key}' must be a non-empty path")
    path = Path(value)
    return path if path.is_absolute() else base / path


def _verify_or_register(config: DatasetConfig, computed: str) -> None:
    expected = config.sha256
    if expected is None:
        _record_sha256(config.path, computed)
        return
    if computed.lower() != expected.lower():
        raise DatasetError(
            f"checksum mismatch for '{config.archive}': "
            f"expected {expected.lower()}, got {computed.lower()}"
        )


def _record_sha256(config_path: Path, digest: str) -> None:
    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise DatasetError(f"cannot read dataset config '{config_path}': {exc}") from exc
    except yaml.YAMLError as exc:
        raise DatasetError(f"invalid YAML in '{config_path}': {exc}") from exc
    if not isinstance(raw, dict):
        raise DatasetError(f"dataset config root must be a mapping in '{config_path}'")
    data = cast("dict[str, Any]", raw)
    data["sha256"] = digest
    _write_text_atomic(
        config_path,
        yaml.safe_dump(data, sort_keys=False, allow_unicode=True),
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _copy_atomic(source: Path, destination: Path) -> str:
    if not source.is_file():
        raise DatasetError(f"archive not found: '{source}'")
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        dir=destination.parent, prefix=f".{destination.name}.", suffix=".part"
    )
    temp_path = Path(temp_name)
    digest = hashlib.sha256()
    try:
        with os.fdopen(fd, "wb") as out, source.open("rb") as src:
            for chunk in iter(lambda: src.read(_CHUNK_SIZE), b""):
                digest.update(chunk)
                out.write(chunk)
        os.replace(temp_path, destination)
    except BaseException:
        temp_path.unlink(missing_ok=True)
        raise
    return digest.hexdigest()


def _download(url: str, destination: Path) -> str:
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        dir=destination.parent, prefix=f".{destination.name}.", suffix=".part"
    )
    os.close(fd)
    temp_path = Path(temp_name)
    try:
        if _is_drive_url(url):
            _download_with_gdown(url, temp_path)
        else:
            with urlopen(url) as response, temp_path.open("wb") as out:
                for chunk in iter(lambda: response.read(_CHUNK_SIZE), b""):
                    out.write(chunk)
        if not temp_path.is_file() or temp_path.stat().st_size == 0:
            raise DatasetError(f"download from '{url}' produced no data")
        digest = _sha256_file(temp_path)
        os.replace(temp_path, destination)
    except BaseException:
        temp_path.unlink(missing_ok=True)
        raise
    return digest


def _is_drive_url(url: str) -> bool:
    host = urlparse(url).netloc.lower()
    return host.endswith("drive.google.com") or host.endswith("docs.google.com")


def _download_with_gdown(url: str, destination: Path) -> None:
    try:
        gdown = cast("Any", importlib.import_module("gdown"))
    except ImportError as exc:
        raise DatasetError(
            "gdown is required to download Google Drive URLs; install project dependencies"
        ) from exc
    gdown.download(url, str(destination), quiet=True, fuzzy=True)


def _extract_zip(archive: Path, root: Path) -> None:
    root.parent.mkdir(parents=True, exist_ok=True)
    temp_root = Path(tempfile.mkdtemp(dir=root.parent, prefix=f".{root.name}.extract."))
    try:
        with zipfile.ZipFile(archive) as bundle:
            base = temp_root.resolve()
            for member in bundle.infolist():
                target = (temp_root / member.filename).resolve()
                if target != base and base not in target.parents:
                    raise DatasetError(f"unsafe path in archive '{archive}': {member.filename}")
            bundle.extractall(temp_root)
        content = _dataset_content_root(temp_root)
        if root.exists():
            if root.is_dir():
                shutil.rmtree(root)
            else:
                root.unlink()
        shutil.move(str(content), str(root))
    except BaseException:
        shutil.rmtree(temp_root, ignore_errors=True)
        raise
    shutil.rmtree(temp_root, ignore_errors=True)


def _dataset_content_root(temp_root: Path) -> Path:
    current = temp_root
    while not ((current / "data").is_dir() and (current / "sets").is_dir()):
        entries = list(current.iterdir())
        if len(entries) != 1 or not entries[0].is_dir():
            break
        current = entries[0]
    return current


def _read_splits(root: Path) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for split in SPLITS:
        path = root / "sets" / f"{split}.txt"
        if not path.is_file():
            raise DatasetError(f"dataset root '{root}' is missing '{path.name}'")
        for line in path.read_text(encoding="utf-8").splitlines():
            page = line.strip()
            if not page:
                continue
            previous = mapping.get(page)
            if previous is not None and previous != split:
                raise DatasetError(
                    f"page '{page}' appears in both '{previous}' and '{split}' splits"
                )
            mapping[page] = split
    return mapping


def _build_index(root: Path, index: Path) -> int:
    splits = _read_splits(root)
    entries: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()

    for level in LEVELS:
        level_root = root / "data" / level
        if not level_root.is_dir():
            raise DatasetError(f"dataset root '{root}' is missing 'data/{level}'")
        for transcript in sorted(level_root.rglob("*.txt")):
            page = transcript.parent.name
            split = splits.get(page)
            if split is None:
                raise DatasetError(f"page '{page}' from level '{level}' is not in any split")
            image = transcript.with_suffix(".png")
            if not image.is_file():
                raise DatasetError(f"missing image for transcript '{transcript}'")
            key = (level, transcript.stem)
            if key in seen:
                raise DatasetError(f"duplicate sample '{level}/{transcript.stem}'")
            seen.add(key)
            entries.append(
                {
                    "level": level,
                    "split": split,
                    "page": page,
                    "sample_id": transcript.stem,
                    "image": image.relative_to(root).as_posix(),
                    "text": transcript.read_text(encoding="utf-8").rstrip("\n"),
                }
            )

    lines = "".join(
        json.dumps(entry, ensure_ascii=False, sort_keys=True) + "\n" for entry in entries
    )
    _write_text_atomic(index, lines)
    return len(entries)


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".part")
    temp_path = Path(temp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as out:
            out.write(text)
        os.replace(temp_path, path)
    except BaseException:
        temp_path.unlink(missing_ok=True)
        raise
