"""Shared training harness: data manifest, labels, checkpoints and history.

The harness is the single implementation of the training data and artifact
contract consumed by the PaddleOCR, TrOCR and Qwen fine-tuning tickets
(#13-#17). The model-specific training loops stay in those tickets; this
module owns the parts that must be identical across them:

- deterministic sampling of the line crops from the ``training`` split, with
  no overlap with ``validation``, ``test`` or the evaluation sample file;
- BRESSAY label cleanup with the same artifact rule as ``normalize_text``;
- the exact inference image preparation (Paddle 48x320, TrOCR letterbox 384);
- the adapted-run checkpoint contract (``checkpoint`` + ``weights`` +
  ``adaptation``);
- the per-epoch ``history.jsonl`` and the training manifest hashes;
- export before the manifest is written.

``run_training(..., smoke=True)`` exercises the whole pipeline without a model
so the data manifest, label cleanup, image loading, history and export can be
tested in minutes. The real model backends are delivered by #13/#14.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import shutil
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, cast

import cv2
import numpy as np
import numpy.typing as npt
import yaml

from htrbench import paddle, preprocess, trocr
from htrbench.cost import CostError, detect_hardware
from htrbench.dataset import _write_text_atomic
from htrbench.metrics import clean_artifacts, score
from htrbench.provenance import current_commit

TRAIN_SPLIT = "training"
TRAIN_LEVEL = "lines"
TRAIN_LEVELS = ("words", "lines", "paragraphs")
DEFAULT_SAMPLES = 30_000
DEFAULT_SEED = 42
DEFAULT_VALIDATION_SAMPLES = 256

_PARAGRAPH_HYPHEN = re.compile(r"(\w)-[ \t]*\r?\n[ \t]*")

EPOCH_FIELDS = (
    "epoch",
    "train_loss",
    "val_loss",
    "val_cer",
    "val_accuracy",
    "lr",
    "epoch_seconds",
    "gpu_hours_cumulative",
)

_MODELS = ("paddleocr", "trocr", "qwen")
_VARIANT_ALIASES = {
    "": "none",
    "none": "none",
    "sem": "none",
    "basic": "basic",
    "basico": "basic",
    "básico": "basic",
    "full": "full",
    "completo": "full",
}


class TrainingError(Exception):
    """Raised when training data, configuration, or artifacts are invalid."""


@dataclass(frozen=True)
class DataManifest:
    """Resolved training (and optional validation) sample manifest."""

    samples_path: Path
    manifest_path: Path | None
    entries: tuple[dict[str, Any], ...]
    sha256: str
    seed: int
    split: str
    level: str
    count: int
    max_label_length: int
    root: str | None
    label_cleanup: dict[str, Any]
    validation_path: Path | None = None
    validation_sha256: str | None = None
    validation_entries: tuple[dict[str, Any], ...] = ()
    validation_count: int = 0
    levels: dict[str, Any] = field(default_factory=dict)
    mix: dict[str, Any] | None = None


@dataclass(frozen=True)
class TrainingConfig:
    """A validated versioned training config and its content hash."""

    path: Path
    sha256: str
    model: str
    base_checkpoint: str
    data: dict[str, Any]
    training: dict[str, Any]
    export: dict[str, Any]
    raw: dict[str, Any]


@dataclass(frozen=True)
class TrainingResult:
    """Outcome of a successful training run."""

    run_id: str
    output: Path
    manifest: Path
    history: Path
    weights: Path
    epochs: tuple[dict[str, Any], ...]


class Trainer(Protocol):
    """Model-specific training seam consumed by the shared harness."""

    def train_epoch(self, epoch: int) -> float: ...

    def validate(self, epoch: int) -> tuple[float, list[tuple[str, str]]]: ...

    def save_checkpoint(self, epoch: int) -> Path: ...

    def load_checkpoint(self, epoch: int | None) -> None: ...

    def export(self) -> Path: ...

    def gpu_hours(self) -> float: ...

    def should_stop(self) -> bool: ...

    def describe(self) -> dict[str, Any]: ...


TrainerFactory = Callable[
    [TrainingConfig, Sequence[dict[str, Any]], Sequence[dict[str, Any]], Path, str, int, int],
    Trainer,
]


# ---------------------------------------------------------------------------
# Labels and image preparation
# ---------------------------------------------------------------------------


def clean_label(text: str, *, paragraph: bool = False) -> str:
    """Remove BRESSAY artifacts from a training label, preserving case.

    This is the case-preserving counterpart of ``metrics.normalize_text``: the
    same line-bounded artifact rule, but without lowercasing or punctuation
    changes. ``paragraph=True`` also dehyphenates words split by a line break,
    the BRESSAY paragraph convention; word and line labels never dehyphenate.
    """
    if paragraph:
        text = _PARAGRAPH_HYPHEN.sub(r"\1", text)
    return " ".join(clean_artifacts(text).split())


def _canonical_variant(variant: str | None) -> str:
    key = (variant or "none").strip()
    if key not in _VARIANT_ALIASES:
        raise TrainingError(f"unknown preprocessing variant '{variant}'")
    return _VARIANT_ALIASES[key]


def _apply_variant(image: npt.NDArray[np.uint8], variant: str | None) -> npt.NDArray[np.uint8]:
    canonical = _canonical_variant(variant)
    if canonical == "none":
        return image
    return preprocess.preprocess_image(image, canonical)


def prepare_paddle_image(
    image: npt.NDArray[np.uint8],
    input_shape: tuple[int, int, int] = paddle.DEFAULT_INPUT_SHAPE,
    *,
    variant: str | None = "none",
) -> npt.NDArray[np.uint8]:
    """Prepare a line crop exactly like PaddleOCR inference, then training."""
    return paddle.prepare_line_image(_apply_variant(image, variant), input_shape)


def prepare_trocr_image(
    image: npt.NDArray[np.uint8], *, variant: str | None = "none"
) -> npt.NDArray[np.uint8]:
    """Prepare a line crop exactly like TrOCR inference (letterbox 384)."""
    return trocr.preprocess_image(_apply_variant(image, variant))


def _prepare_for_model(
    model: str, image: npt.NDArray[np.uint8], input_shape: tuple[int, int, int], variant: str
) -> npt.NDArray[np.uint8]:
    if model == "paddleocr":
        return prepare_paddle_image(image, input_shape, variant=variant)
    if model in ("trocr", "qwen"):
        return prepare_trocr_image(image, variant=variant)
    raise TrainingError(f"unknown model '{model}'")


# ---------------------------------------------------------------------------
# Hashing and JSONL helpers
# ---------------------------------------------------------------------------


def hash_file(path: str | Path) -> str:
    """Return the sha256 of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hash_path(path: str | Path) -> str:
    """Return a stable sha256 for a file or for every file under a directory."""
    target = Path(path)
    if target.is_file():
        return hash_file(target)
    digest = hashlib.sha256()
    for child in sorted(target.rglob("*")):
        if not child.is_file():
            continue
        digest.update(child.relative_to(target).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(child.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    text = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)
    _write_text_atomic(path, text)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    try:
        is_file = path.is_file()
    except OSError as exc:
        raise TrainingError(f"cannot read '{path}': {exc.strerror or exc}") from exc
    if not is_file:
        raise TrainingError(f"file not found: '{path}'")
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError as exc:
                raise TrainingError(f"invalid JSON on line {line_number} of '{path}'") from exc
            if not isinstance(entry, dict):
                raise TrainingError(f"line {line_number} of '{path}' is not an object")
            rows.append(cast("dict[str, Any]", entry))
    return rows


def _read_index(index: Path) -> list[dict[str, Any]]:
    return _read_jsonl(index)


# ---------------------------------------------------------------------------
# Training data manifest
# ---------------------------------------------------------------------------


def prepare_training_data(
    index_path: str | Path,
    output_dir: str | Path,
    *,
    samples: int = DEFAULT_SAMPLES,
    seed: int = DEFAULT_SEED,
    level: str | None = None,
    mix: Mapping[str, int] | None = None,
    validation_mix: Mapping[str, int] | None = None,
    max_repeat: int = 1,
    split: str = TRAIN_SPLIT,
    eval_samples: str | Path | None = None,
    root: str | Path | None = None,
    validation_samples: int | None = None,
    validation_split: str = "validation",
    max_text_length: int | None = None,
) -> DataManifest:
    """Draw deterministic training (and validation) samples from the index.

    The singular path (``level``, or the ``lines`` default) keeps its original
    contract. ``mix`` draws one deterministic sample per configured level,
    repeating up to ``max_repeat`` copies when a level has fewer unique cleaned
    samples than requested; it never rebalances a level silently.
    """
    if samples < 1:
        raise TrainingError("samples must be at least 1")
    if validation_samples is not None and validation_samples < 0:
        raise TrainingError("validation_samples must not be negative")
    if isinstance(max_repeat, bool) or not isinstance(max_repeat, int) or max_repeat < 1:
        raise TrainingError("max_repeat must be an integer >= 1")
    if level is not None and mix is not None:
        raise TrainingError("'level' and 'mix' are mutually exclusive")
    if mix is None and validation_mix is not None:
        raise TrainingError("'validation_mix' is only valid together with 'mix'")

    entries = _read_index(Path(index_path))
    output = Path(output_dir)
    eval_ids, eval_pages = _eval_exclusions(eval_samples)
    non_training_ids: set[str] = {
        str(entry.get("sample_id"))
        for entry in entries
        if entry.get("split") != split and entry.get("sample_id")
    }
    excluded_ids = non_training_ids | eval_ids
    excluded_pages = _pages_of_other_splits(entries, split) | eval_pages

    if mix is not None:
        return _prepare_mixed_data(
            entries,
            output,
            samples=samples,
            seed=seed,
            mix=mix,
            validation_mix=validation_mix,
            max_repeat=max_repeat,
            split=split,
            excluded_ids=excluded_ids,
            excluded_pages=excluded_pages,
            root=root,
            validation_split=validation_split,
            max_text_length=max_text_length,
        )

    resolved_level = level or TRAIN_LEVEL
    candidates = [
        entry
        for entry in entries
        if entry.get("split") == split and entry.get("level") == resolved_level
    ]
    selected, stats = _select_training_entries(
        candidates,
        target=samples,
        seed=seed,
        excluded_ids=excluded_ids,
        excluded_pages=excluded_pages,
        split=split,
    )
    rows = [_training_row(entry, seed, split, resolved_level) for entry in selected]
    rows.sort(key=lambda row: str(row["sample_id"]))

    samples_path = output / "samples.jsonl"
    _write_jsonl(samples_path, rows)
    digest = hash_file(samples_path)

    validation_rows: list[dict[str, Any]] = []
    validation_path: Path | None = None
    validation_digest: str | None = None
    if validation_samples:
        validation_rows = _select_validation_rows(
            entries,
            split_name=validation_split,
            level=resolved_level,
            seed=seed,
            target=validation_samples,
        )
        validation_path = output / "validation.jsonl"
        _write_jsonl(validation_path, validation_rows)
        validation_digest = hash_file(validation_path)

    label_cleanup = {
        "rule": "bressay_artifacts",
        "changed": stats["changed"],
        "removed_empty": stats["removed_empty"],
        "excluded": stats["excluded"],
        "examples": stats["examples"],
    }
    meta: dict[str, Any] = {
        "command": "data train-sample",
        "split": split,
        "level": resolved_level,
        "seed": seed,
        "requested": samples,
        "count": len(rows),
        "sha256": digest,
        "path": "samples.jsonl",
        "max_label_length": max((len(str(row["label"])) for row in rows), default=0),
        "label_cleanup": label_cleanup,
        "root": str(root) if root is not None else None,
        "excluded_ids": len(excluded_ids),
        "excluded_pages": len(excluded_pages),
    }
    if validation_path is not None:
        meta["validation"] = {
            "path": "validation.jsonl",
            "count": len(validation_rows),
            "sha256": validation_digest,
        }
    manifest_path = output / "manifest.json"
    _write_text_atomic(
        manifest_path,
        json.dumps(meta, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )

    return DataManifest(
        samples_path=samples_path,
        manifest_path=manifest_path,
        entries=tuple(rows),
        sha256=digest,
        seed=seed,
        split=split,
        level=resolved_level,
        count=len(rows),
        max_label_length=int(meta["max_label_length"]),
        root=str(root) if root is not None else None,
        label_cleanup=label_cleanup,
        validation_path=validation_path,
        validation_sha256=validation_digest,
        validation_entries=tuple(validation_rows),
        validation_count=len(validation_rows),
    )


def _prepare_mixed_data(
    entries: Sequence[dict[str, Any]],
    output: Path,
    *,
    samples: int,
    seed: int,
    mix: Mapping[str, int],
    validation_mix: Mapping[str, int] | None,
    max_repeat: int,
    split: str,
    excluded_ids: set[str],
    excluded_pages: set[str],
    root: str | Path | None,
    validation_split: str,
    max_text_length: int | None,
) -> DataManifest:
    requested_mix = _validate_mix(mix, "mix")
    if samples != sum(requested_mix.values()):
        raise TrainingError(
            f"'samples' ({samples}) must equal the sum of 'mix' ({sum(requested_mix.values())})"
        )
    requested_validation: dict[str, int] | None = None
    if validation_mix is not None:
        requested_validation = _validate_mix(validation_mix, "validation_mix")
        if set(requested_validation) != set(requested_mix):
            raise TrainingError(
                "'validation_mix' must have exactly the same levels as 'mix': "
                f"expected {sorted(requested_mix)}, got {sorted(requested_validation)}"
            )

    if max_text_length is not None:
        _check_candidate_labels(entries, split, set(requested_mix), max_text_length)

    rows: list[dict[str, Any]] = []
    levels_block: dict[str, Any] = {}
    aggregate_changed = 0
    aggregate_removed = 0
    aggregate_excluded = 0
    aggregate_examples: list[dict[str, str]] = []

    for index, level in enumerate(TRAIN_LEVELS):
        if level not in requested_mix:
            continue
        requested = requested_mix[level]
        candidates = [
            entry
            for entry in entries
            if entry.get("split") == split and entry.get("level") == level
        ]
        selected, stats = _select_training_entries(
            candidates,
            target=requested,
            seed=seed + index,
            excluded_ids=excluded_ids,
            excluded_pages=excluded_pages,
            split=split,
            require_target=False,
        )
        unique = len(selected)
        if requested > 0 and requested > unique * max_repeat:
            raise TrainingError(
                f"level '{level}' requested {requested} samples but only {unique} unique "
                f"cleaned samples are available (max_repeat={max_repeat}); "
                "the harness never rebalances a level silently"
            )

        level_rows: list[dict[str, Any]] = []
        for position in range(requested):
            entry = selected[position % unique]
            copy = position // unique + 1
            level_rows.append(_training_row(entry, seed + index, split, level, copy=copy))
        rows.extend(level_rows)

        max_label_length = max(
            (len(str(row["label"])) for row in level_rows),
            default=0,
        )
        levels_block[level] = {
            "requested": requested,
            "count": len(level_rows),
            "unique": unique,
            "repeat": (len(level_rows) / unique) if unique else 0.0,
            "share": (len(level_rows) / samples) if samples else 0.0,
            "max_label_length": max_label_length,
            "label_cleanup": {"rule": "bressay_artifacts", **stats},
        }
        aggregate_changed += int(stats["changed"])
        aggregate_removed += int(stats["removed_empty"])
        aggregate_excluded += int(stats["excluded"])
        for example in stats["examples"]:
            if len(aggregate_examples) < 5:
                aggregate_examples.append(example)

    rows.sort(
        key=lambda row: (
            TRAIN_LEVELS.index(str(row["level"])),
            str(row["sample_id"]),
            int(row.get("copy", 1)),
        )
    )
    samples_path = output / "samples.jsonl"
    _write_jsonl(samples_path, rows)
    digest = hash_file(samples_path)

    validation_rows: list[dict[str, Any]] = []
    validation_path: Path | None = None
    validation_digest: str | None = None
    validation_levels: dict[str, int] = {}
    if requested_validation is not None:
        for index, level in enumerate(TRAIN_LEVELS):
            if level not in requested_validation:
                continue
            try:
                level_rows = _select_validation_rows(
                    entries,
                    split_name=validation_split,
                    level=level,
                    seed=seed + index,
                    target=requested_validation[level],
                    require_target=True,
                )
            except TrainingError as exc:
                raise TrainingError(f"mixed validation level '{level}': {exc}") from exc
            validation_rows.extend(level_rows)
            validation_levels[level] = len(level_rows)
        validation_rows.sort(
            key=lambda row: (
                TRAIN_LEVELS.index(str(row["level"])),
                str(row["sample_id"]),
            )
        )
        validation_path = output / "validation.jsonl"
        _write_jsonl(validation_path, validation_rows)
        validation_digest = hash_file(validation_path)

    label_cleanup = {
        "rule": "bressay_artifacts",
        "changed": aggregate_changed,
        "removed_empty": aggregate_removed,
        "excluded": aggregate_excluded,
        "examples": aggregate_examples,
    }
    meta: dict[str, Any] = {
        "command": "data train-sample",
        "split": split,
        "level": "mix",
        "seed": seed,
        "requested": samples,
        "count": len(rows),
        "sha256": digest,
        "path": "samples.jsonl",
        "max_label_length": max((len(str(row["label"])) for row in rows), default=0),
        "label_cleanup": label_cleanup,
        "mix": requested_mix,
        "levels": levels_block,
        "root": str(root) if root is not None else None,
        "excluded_ids": len(excluded_ids),
        "excluded_pages": len(excluded_pages),
    }
    if validation_path is not None:
        meta["validation"] = {
            "path": "validation.jsonl",
            "count": len(validation_rows),
            "sha256": validation_digest,
            "levels": validation_levels,
            "requested": requested_validation,
        }
    manifest_path = output / "manifest.json"
    _write_text_atomic(
        manifest_path,
        json.dumps(meta, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )

    return DataManifest(
        samples_path=samples_path,
        manifest_path=manifest_path,
        entries=tuple(rows),
        sha256=digest,
        seed=seed,
        split=split,
        level="mix",
        count=len(rows),
        max_label_length=int(meta["max_label_length"]),
        root=str(root) if root is not None else None,
        label_cleanup=label_cleanup,
        validation_path=validation_path,
        validation_sha256=validation_digest,
        validation_entries=tuple(validation_rows),
        validation_count=len(validation_rows),
        levels=levels_block,
        mix=requested_mix,
    )


def _validate_mix(mix: Mapping[str, int], name: str) -> dict[str, int]:
    if not isinstance(mix, Mapping) or not mix:
        raise TrainingError(f"'{name}' must be a non-empty mapping of level counts")
    validated: dict[str, int] = {}
    for level, count in mix.items():
        if level not in TRAIN_LEVELS:
            raise TrainingError(
                f"'{name}' has unknown level '{level}'; expected one of: {', '.join(TRAIN_LEVELS)}"
            )
        if not isinstance(count, int) or isinstance(count, bool) or count < 0:
            raise TrainingError(f"'{name}.{level}' must be a non-negative integer")
        validated[str(level)] = int(count)
    return validated


def _check_candidate_labels(
    entries: Sequence[dict[str, Any]],
    split: str,
    levels: set[str],
    limit: int,
) -> None:
    for entry in entries:
        if entry.get("split") != split or entry.get("level") not in levels:
            continue
        level = str(entry.get("level", ""))
        label = clean_label(str(entry.get("text", "")), paragraph=level == "paragraphs")
        if len(label) > limit:
            raise TrainingError(
                f"training label '{entry.get('sample_id')}' at level '{level}' has "
                f"{len(label)} characters, above max_text_length {limit}; "
                "the harness refuses to truncate labels"
            )


def _pages_of_other_splits(entries: Sequence[dict[str, Any]], split: str) -> set[str]:
    return {
        str(entry.get("page"))
        for entry in entries
        if entry.get("split") != split and entry.get("page")
    }


def load_data_manifest(path: str | Path) -> DataManifest:
    """Load and validate a previously written training data manifest."""
    target = Path(path)
    if target.is_dir():
        samples_path = target / "samples.jsonl"
        manifest_path: Path | None = target / "manifest.json"
    else:
        samples_path = target
        sibling = target.with_name("manifest.json")
        manifest_path = sibling if sibling.is_file() else None

    rows = _read_jsonl(samples_path)
    for row in rows:
        for key in ("sample_id", "page", "split", "seed", "level", "image", "label"):
            if key not in row:
                raise TrainingError(f"data manifest entry is missing '{key}'")
        if not str(row["label"]).strip():
            raise TrainingError(
                f"data manifest entry '{row['sample_id']}' has an empty label after cleanup"
            )
    if not rows:
        raise TrainingError(f"data manifest '{samples_path}' has no samples")

    meta: dict[str, Any] = {}
    if manifest_path is not None and manifest_path.is_file():
        try:
            raw_meta = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise TrainingError(f"cannot read data manifest '{manifest_path}': {exc}") from exc
        if not isinstance(raw_meta, dict):
            raise TrainingError(f"data manifest '{manifest_path}' must be an object")
        meta = cast("dict[str, Any]", raw_meta)

    digest = hash_file(samples_path)
    expected = meta.get("sha256")
    if isinstance(expected, str) and expected and expected.lower() != digest:
        raise TrainingError(
            f"data manifest checksum mismatch for '{samples_path}': "
            f"declared {expected}, got {digest}"
        )

    validation_path: Path | None = None
    validation_entries: tuple[dict[str, Any], ...] = ()
    validation_digest: str | None = None
    validation_meta = meta.get("validation")
    if isinstance(validation_meta, dict):
        raw_path = validation_meta.get("path")
        if isinstance(raw_path, str) and raw_path:
            validation_path = samples_path.parent / raw_path
            validation_entries = tuple(_read_jsonl(validation_path))
            validation_digest = hash_file(validation_path)
            declared = validation_meta.get("sha256")
            if isinstance(declared, str) and declared and declared.lower() != validation_digest:
                raise TrainingError(
                    f"validation manifest checksum mismatch for '{validation_path}'"
                )

    cleanup = meta.get("label_cleanup")
    return DataManifest(
        samples_path=samples_path,
        manifest_path=manifest_path,
        entries=tuple(rows),
        sha256=digest,
        seed=int(meta.get("seed", rows[0]["seed"])),
        split=str(meta.get("split", rows[0]["split"])),
        level=str(meta.get("level", rows[0]["level"])),
        count=len(rows),
        max_label_length=int(
            meta.get(
                "max_label_length",
                max(len(str(row["label"])) for row in rows),
            )
        ),
        root=meta.get("root") if isinstance(meta.get("root"), str) else None,
        label_cleanup=cast("dict[str, Any]", cleanup) if isinstance(cleanup, dict) else {},
        validation_path=validation_path,
        validation_sha256=validation_digest,
        validation_entries=validation_entries,
        validation_count=len(validation_entries),
        levels=(
            cast("dict[str, Any]", meta["levels"]) if isinstance(meta.get("levels"), dict) else {}
        ),
        mix=cast("dict[str, Any]", meta["mix"]) if isinstance(meta.get("mix"), dict) else None,
    )


def _eval_exclusions(path: str | Path | None) -> tuple[set[str], set[str]]:
    if path is None:
        return set(), set()
    ids: set[str] = set()
    pages: set[str] = set()
    for entry in _read_jsonl(Path(path)):
        sample_id = entry.get("sample_id")
        if isinstance(sample_id, str) and sample_id:
            ids.add(sample_id)
        page = entry.get("page")
        if isinstance(page, str) and page:
            pages.add(page)
    return ids, pages


def _select_training_entries(
    candidates: Sequence[dict[str, Any]],
    *,
    target: int,
    seed: int,
    excluded_ids: set[str],
    split: str,
    excluded_pages: set[str] | None = None,
    require_target: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    pages_excluded = excluded_pages or set()
    by_page: dict[str, list[dict[str, Any]]] = {}
    seen_ids: set[str] = set()
    duplicates = 0
    for entry in candidates:
        sample_id = str(entry.get("sample_id", ""))
        if not sample_id:
            raise TrainingError("index entry has no sample_id")
        if sample_id in seen_ids:
            duplicates += 1
            continue
        seen_ids.add(sample_id)
        by_page.setdefault(str(entry.get("page", "")), []).append(entry)

    pages = sorted(by_page)
    rng = random.Random(seed)
    rng.shuffle(pages)
    queues: list[deque[dict[str, Any]]] = []
    for page in pages:
        page_entries = sorted(by_page[page], key=lambda entry: str(entry["sample_id"]))
        rng.shuffle(page_entries)
        queues.append(deque(page_entries))

    selected: list[dict[str, Any]] = []
    changed = 0
    removed_empty = 0
    excluded = duplicates + sum(
        1
        for entry in candidates
        if str(entry.get("sample_id", "")) in excluded_ids
        or str(entry.get("page", "")) in pages_excluded
    )
    examples: list[dict[str, str]] = []
    while len(selected) < target:
        progressed = False
        for queue in queues:
            while queue:
                progressed = True
                entry = queue.popleft()
                sample_id = str(entry["sample_id"])
                if (
                    entry.get("split") != split
                    or sample_id in excluded_ids
                    or str(entry.get("page", "")) in pages_excluded
                ):
                    continue
                raw = str(entry.get("text", ""))
                level = str(entry.get("level", ""))
                label = clean_label(raw, paragraph=level == "paragraphs")
                if not label:
                    removed_empty += 1
                    continue
                if label != raw:
                    changed += 1
                    if len(examples) < 5:
                        examples.append({"sample_id": sample_id, "before": raw, "after": label})
                selected.append(entry)
                break
            if len(selected) >= target:
                break
        if not progressed:
            break

    if require_target and len(selected) < target:
        raise TrainingError(
            f"not enough cleaned '{split}' samples: need {target}, found {len(selected)}"
        )
    return selected, {
        "changed": changed,
        "removed_empty": removed_empty,
        "excluded": excluded,
        "examples": examples,
    }


def _training_row(
    entry: dict[str, Any],
    seed: int,
    split: str,
    level: str,
    *,
    copy: int | None = None,
) -> dict[str, Any]:
    raw = str(entry.get("text", ""))
    label = clean_label(raw, paragraph=level == "paragraphs")
    row = {
        "sample_id": str(entry["sample_id"]),
        "page": str(entry.get("page", "")),
        "split": split,
        "seed": seed,
        "level": level,
        "image": str(entry.get("image", "")),
        "label": label,
        "label_changed": label != raw,
        "label_length": len(label),
    }
    if copy is not None:
        row["copy"] = copy
    return row


def _select_validation_rows(
    entries: Sequence[dict[str, Any]],
    *,
    split_name: str,
    level: str,
    seed: int,
    target: int,
    require_target: bool = False,
) -> list[dict[str, Any]]:
    candidates = [
        entry
        for entry in entries
        if entry.get("split") == split_name and entry.get("level") == level
    ]
    selected, _ = _select_training_entries(
        candidates,
        target=min(target, len(candidates)) if not require_target else target,
        seed=seed + 1,
        excluded_ids=set(),
        split=split_name,
        require_target=require_target,
    )
    rows = [_training_row(entry, seed + 1, split_name, level) for entry in selected]
    rows.sort(key=lambda row: str(row["sample_id"]))
    return rows


# ---------------------------------------------------------------------------
# Training config
# ---------------------------------------------------------------------------


def load_training_config(path: str | Path) -> TrainingConfig:
    """Load and validate one versioned fine-tuning config."""
    config_path = Path(path)
    try:
        text = config_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise TrainingError(
            f"cannot read training config '{config_path}': {exc.strerror or exc}"
        ) from exc
    try:
        raw = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise TrainingError(f"invalid YAML in '{config_path}': {exc}") from exc
    if not isinstance(raw, dict):
        raise TrainingError(f"training config '{config_path}' must be a mapping")
    data = cast("dict[str, Any]", raw)

    model = data.get("model")
    if not isinstance(model, str) or model not in _MODELS:
        raise TrainingError(f"training config '{config_path}' has no known 'model'")
    base_checkpoint = data.get("base_checkpoint")
    if not isinstance(base_checkpoint, str) or not base_checkpoint.strip():
        raise TrainingError(f"training config '{config_path}' has no 'base_checkpoint'")

    config_data = data.get("data")
    if not isinstance(config_data, dict):
        raise TrainingError(f"training config '{config_path}' has no 'data' mapping")
    data_block = cast("dict[str, Any]", config_data)
    samples = data_block.get("samples", DEFAULT_SAMPLES)
    if not isinstance(samples, int) or isinstance(samples, bool) or samples < 1:
        raise TrainingError("training config 'data.samples' must be a positive integer")
    seed = data_block.get("seed", DEFAULT_SEED)
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise TrainingError("training config 'data.seed' must be an integer")
    for key in ("max_text_length_margin", "max_target_length_margin"):
        margin = data_block.get(key)
        if margin is None:
            continue
        if not isinstance(margin, int) or isinstance(margin, bool) or margin < 0:
            raise TrainingError(f"training config 'data.{key}' must be a non-negative integer")

    training_raw = data.get("training")
    if not isinstance(training_raw, dict):
        raise TrainingError(f"training config '{config_path}' has no 'training' mapping")
    training = cast("dict[str, Any]", training_raw)
    epochs = training.get("epochs")
    if not isinstance(epochs, int) or isinstance(epochs, bool) or epochs < 1:
        raise TrainingError("training config 'training.epochs' must be a positive integer")
    learning_rate = training.get("learning_rate")
    if not isinstance(learning_rate, (int, float)) or isinstance(learning_rate, bool):
        raise TrainingError("training config 'training.learning_rate' must be a number")
    if float(learning_rate) <= 0.0:
        raise TrainingError("training config 'training.learning_rate' must be positive")
    batch_size = training.get("batch_size")
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
        raise TrainingError("training config 'training.batch_size' must be a positive integer")

    export_raw = data.get("export")
    if not isinstance(export_raw, dict):
        raise TrainingError(f"training config '{config_path}' has no 'export' mapping")
    export = cast("dict[str, Any]", export_raw)
    if not isinstance(export.get("format"), str) or not export["format"].strip():
        raise TrainingError("training config 'export.format' must be a non-empty string")

    cleanup = data_block.get("label_cleanup")
    if cleanup is not None and cleanup != "bressay_artifacts":
        raise TrainingError(
            f"training config '{config_path}' uses unsupported label_cleanup {cleanup!r}"
        )

    return TrainingConfig(
        path=config_path,
        sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
        model=model,
        base_checkpoint=base_checkpoint,
        data=data_block,
        training=training,
        export=export,
        raw=data,
    )


# ---------------------------------------------------------------------------
# Training runner
# ---------------------------------------------------------------------------


def run_training(
    config_path: str | Path,
    output_dir: str | Path,
    *,
    index_path: str | Path | None = None,
    data_manifest: str | Path | None = None,
    eval_samples: str | Path | None = None,
    root: str | Path | None = None,
    smoke: bool = False,
    resume: bool = False,
    force: bool = False,
    device: str = "auto",
    run_id: str | None = None,
    weights_url: str | None = None,
    smoke_steps: int = 8,
    epochs_override: int | None = None,
    max_steps: int | None = None,
    vision: str | None = None,
    trainer_factory: TrainerFactory | None = None,
) -> TrainingResult:
    """Run the shared training pipeline and write the run artifacts."""
    config = load_training_config(config_path)
    if vision is not None and config.model != "qwen":
        raise TrainingError(
            f"vision override '{vision}' is only valid with the qwen training backend, "
            f"not '{config.model}'"
        )
    if epochs_override is not None and epochs_override < 1:
        raise TrainingError("epochs_override must be at least 1")
    if max_steps is not None and max_steps < 1:
        raise TrainingError("max_steps must be at least 1")
    output = Path(output_dir)
    run_id = run_id or output.name
    if smoke_steps < 1:
        raise TrainingError("smoke_steps must be at least 1")

    manifest_path = output / "manifest.json"
    if force:
        _clear_run_artifacts(output, keep_data=data_manifest is not None)
    elif manifest_path.exists() and not resume:
        raise TrainingError(
            f"output '{output}' already contains a completed run; pass force=True "
            "to start over or resume=True to continue"
        )

    output.mkdir(parents=True, exist_ok=True)
    log = _RunLog(output / "run.log")
    exit_path = output / "run.exit"
    exit_path.unlink(missing_ok=True)

    try:
        data = _resolve_data(
            config,
            output,
            index_path=index_path,
            data_manifest=data_manifest,
            eval_samples=eval_samples,
            root=root,
        )
        root_path = Path(root) if root is not None else Path(data.root or "data/bressay")
        observed = max(
            [data.max_label_length]
            + [len(str(row.get("label", ""))) for row in data.validation_entries]
        )
        limit = _label_limit(config, observed)
        if data.max_label_length > limit:
            raise TrainingError(
                f"labels up to {data.max_label_length} characters exceed the configured "
                f"limit {limit}; the harness refuses to truncate labels silently"
            )
        _check_validation_labels(data, limit)

        trainer = _build_trainer(
            config,
            data,
            root_path,
            output,
            device,
            smoke,
            smoke_steps,
            trainer_factory,
            epochs_override=epochs_override,
            max_steps=max_steps,
            vision=vision,
        )
        history_path = output / "history.jsonl"
        records: list[dict[str, Any]] = []
        start_epoch = 1
        resumed_from_epoch: int | None = None
        resumed_from_step: int | None = None
        resumed_from_batch: int | None = None
        gpu_offset = 0.0
        state: dict[str, Any] | None = None
        resume_state_getter = getattr(trainer, "resume_state", None)
        if resume and callable(resume_state_getter):
            state = resume_state_getter()
        if resume and state is not None:
            if history_path.is_file():
                records = _read_jsonl(history_path)
            checkpoint_epoch = int(state["epoch"])
            raw_gpu = state.get("gpu_hours_cumulative")
            if raw_gpu is not None:
                gpu_offset = _gpu_offset(raw_gpu)
            elif records:
                gpu_offset = _gpu_offset(records[-1].get("gpu_hours_cumulative", 0.0))
            if bool(state.get("epoch_complete", True)):
                resumed_from_epoch = checkpoint_epoch
                start_epoch = checkpoint_epoch + 1
            else:
                resumed_from_epoch = checkpoint_epoch - 1
                start_epoch = checkpoint_epoch
                resumed_from_step = int(state["global_step"])
                resumed_from_batch = int(state["batch_in_epoch"])
            trainer.load_checkpoint(checkpoint_epoch)
            log.write(f"resume from checkpoint epoch {checkpoint_epoch}")
        elif resume and history_path.is_file():
            records = _read_jsonl(history_path)
            if records:
                resumed_from_epoch = int(records[-1]["epoch"])
                start_epoch = resumed_from_epoch + 1
                gpu_offset = _gpu_offset(records[-1].get("gpu_hours_cumulative", 0.0))
                trainer.load_checkpoint(resumed_from_epoch)
                log.write(f"resume from epoch {resumed_from_epoch}")
        else:
            records = []
            history_path.unlink(missing_ok=True)

        offset_setter = getattr(trainer, "set_gpu_offset", None)
        if callable(offset_setter):
            offset_setter(gpu_offset)

        epochs = int(epochs_override or config.training["epochs"])
        learning_rate = float(config.training["learning_rate"])
        early_stopped = False
        for epoch in range(start_epoch, epochs + 1):
            started = time.perf_counter()
            log.write(f"epoch {epoch}/{epochs} start")
            train_loss = trainer.train_epoch(epoch)
            val_loss, predictions = trainer.validate(epoch)
            val_cer, val_accuracy = _score_predictions(predictions)
            elapsed = time.perf_counter() - started
            lr_getter = getattr(trainer, "current_lr", None)
            current_lr = lr_getter() if callable(lr_getter) else None
            record_lr = float(current_lr) if current_lr is not None else learning_rate
            record: dict[str, Any] = {
                "epoch": epoch,
                "train_loss": float(train_loss),
                "val_loss": float(val_loss),
                "val_cer": val_cer,
                "val_accuracy": val_accuracy,
                "lr": record_lr,
                "epoch_seconds": elapsed,
                "gpu_hours_cumulative": trainer.gpu_hours() + gpu_offset,
            }
            train_loss_by_level = getattr(trainer, "last_train_loss_by_level", None)
            val_by_level = getattr(trainer, "last_val_by_level", None)
            selection = getattr(trainer, "last_selection", None)
            selection_metric = getattr(trainer, "last_selection_metric", None)
            if train_loss_by_level is not None:
                record["train_loss_by_level"] = dict(train_loss_by_level)
            if val_by_level is not None:
                record["val_by_level"] = dict(val_by_level)
            if selection is not None:
                record["selection"] = dict(selection)
            if selection_metric is not None:
                record["selection_metric"] = str(selection_metric)
            records.append(record)
            trainer.save_checkpoint(epoch)
            _append_jsonl(history_path, record)
            log.write(
                f"epoch {epoch}/{epochs} train_loss={train_loss:.6f} "
                f"val_loss={val_loss:.6f} val_cer={val_cer:.6f}"
            )
            if getattr(trainer, "should_stop", lambda: False)():
                early_stopped = True
                log.write(f"early stopping after epoch {epoch} with no validation improvement")
                break

        weights_path = trainer.export()
        log.write(f"export {_relative(weights_path, output)}")
        history_sha = hash_file(history_path)
        weights = _weights_record(weights_path, output, config.base_checkpoint, weights_url)
        final = _final_losses(records)
        manifest = _training_manifest(
            config,
            data,
            output,
            run_id,
            records,
            history_sha,
            weights,
            final,
            trainer.gpu_hours() + gpu_offset,
            device,
            weights_url,
            resumed_from_epoch,
            epochs=epochs,
            vision=vision,
            resumed_from_step=resumed_from_step,
            resumed_from_batch=resumed_from_batch,
            val_by_level=getattr(trainer, "last_val_by_level", None),
            selection=getattr(trainer, "last_selection", None),
            selection_metric=getattr(trainer, "last_selection_metric", None),
        )
        manifest["early_stopped"] = early_stopped
        if epochs_override is not None:
            manifest["epochs_override"] = epochs_override
        if max_steps is not None:
            manifest["max_steps"] = max_steps
        describe = getattr(trainer, "describe", None)
        if callable(describe):
            manifest["backend"] = describe()
        _write_text_atomic(
            manifest_path,
            json.dumps(manifest, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True)
            + "\n",
        )
        _write_text_atomic(exit_path, "0\n")
        log.write("done")
        return TrainingResult(
            run_id=run_id,
            output=output,
            manifest=manifest_path,
            history=history_path,
            weights=weights_path,
            epochs=tuple(records),
        )
    except Exception:
        _write_text_atomic(exit_path, "1\n")
        raise
    finally:
        log.close()


def _resolve_data(
    config: TrainingConfig,
    output: Path,
    *,
    index_path: str | Path | None,
    data_manifest: str | Path | None,
    eval_samples: str | Path | None,
    root: str | Path | None,
) -> DataManifest:
    if data_manifest is not None:
        return load_data_manifest(data_manifest)
    if index_path is None:
        raise TrainingError("training needs either index_path or data_manifest")
    data = config.data
    mix = data.get("mix")
    if isinstance(mix, dict):
        validation_mix = data.get("validation")
        explicit_limit = data.get("max_text_length", data.get("max_target_length"))
        max_text_length = (
            explicit_limit
            if isinstance(explicit_limit, int) and not isinstance(explicit_limit, bool)
            else None
        )
        return prepare_training_data(
            index_path,
            output / "data",
            samples=int(data.get("samples", DEFAULT_SAMPLES)),
            seed=int(data.get("seed", DEFAULT_SEED)),
            mix={str(key): int(value) for key, value in mix.items()},
            validation_mix=(
                {str(key): int(value) for key, value in validation_mix.items()}
                if isinstance(validation_mix, dict)
                else None
            ),
            max_repeat=int(data.get("max_repeat", 1)),
            split=str(data.get("split", TRAIN_SPLIT)),
            eval_samples=eval_samples,
            root=root,
            validation_split=str(data.get("validation_split", "validation")),
            max_text_length=max_text_length,
        )
    return prepare_training_data(
        index_path,
        output / "data",
        samples=int(data.get("samples", DEFAULT_SAMPLES)),
        seed=int(data.get("seed", DEFAULT_SEED)),
        level=str(data.get("level", TRAIN_LEVEL)),
        split=str(data.get("split", TRAIN_SPLIT)),
        eval_samples=eval_samples,
        root=root,
        validation_samples=int(data.get("validation_samples", DEFAULT_VALIDATION_SAMPLES)),
        validation_split=str(data.get("validation_split", "validation")),
    )


def _label_limit(config: TrainingConfig, max_label_length: int) -> int:
    data = config.data
    explicit = data.get("max_text_length", data.get("max_target_length"))
    if isinstance(explicit, int) and not isinstance(explicit, bool):
        return explicit
    margin = data.get("max_text_length_margin", data.get("max_target_length_margin", 0))
    if not isinstance(margin, int) or isinstance(margin, bool):
        margin = 0
    return max_label_length + margin


def _check_validation_labels(data: DataManifest, limit: int) -> None:
    for row in data.validation_entries:
        length = len(str(row.get("label", "")))
        if length > limit:
            raise TrainingError(
                f"validation label '{row.get('sample_id')}' has {length} characters, "
                f"above the configured limit {limit}; labels are never truncated"
            )


def _build_trainer(
    config: TrainingConfig,
    data: DataManifest,
    root: Path,
    output: Path,
    device: str,
    smoke: bool,
    smoke_steps: int,
    factory: TrainerFactory | None,
    *,
    epochs_override: int | None = None,
    max_steps: int | None = None,
    vision: str | None = None,
) -> Trainer:
    if factory is not None:
        return factory(
            config,
            data.entries,
            data.validation_entries,
            root,
            device,
            smoke_steps,
            int(epochs_override or config.training["epochs"]),
        )
    if not smoke:
        if config.model == "paddleocr":
            from htrbench.paddle_training import build_paddle_trainer

            if not data.validation_entries:
                raise TrainingError(
                    "real fine-tuning needs the validation split for checkpoint selection"
                )
            return build_paddle_trainer(
                config,
                data,
                root,
                output,
                device,
                epochs=epochs_override,
                max_steps=max_steps,
            )
        if config.model == "qwen":
            from htrbench import qwen_training

            if not data.validation_entries:
                raise TrainingError(
                    "real fine-tuning needs the validation split for checkpoint selection"
                )
            return qwen_training.build_qwen_trainer(
                config,
                data,
                root,
                output,
                device,
                vision=vision,
                epochs=epochs_override,
                max_steps=max_steps,
            )
        raise TrainingError(
            f"the real '{config.model}' training backend is delivered by #14-#17; "
            "use smoke=True (the --smoke CLI flag) to exercise the shared harness"
        )
    input_shape_raw = config.training.get("input_shape", list(paddle.DEFAULT_INPUT_SHAPE))
    if (
        not isinstance(input_shape_raw, (list, tuple))
        or len(input_shape_raw) != 3
        or not all(
            isinstance(value, int) and not isinstance(value, bool) for value in input_shape_raw
        )
    ):
        raise TrainingError("training.input_shape must be three integers (C H W)")
    input_shape = (int(input_shape_raw[0]), int(input_shape_raw[1]), int(input_shape_raw[2]))
    variant = str(config.data.get("preprocess", "none"))
    return _SmokeTrainer(
        model=config.model,
        config_sha256=config.sha256,
        data_sha256=data.sha256,
        train_entries=data.entries,
        validation_entries=data.validation_entries,
        root=root,
        output=output,
        device=device,
        steps=smoke_steps,
        input_shape=input_shape,
        variant=variant,
    )


def _gpu_offset(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise TrainingError("gpu_hours_cumulative must be numeric") from exc


def _score_predictions(predictions: Sequence[tuple[str, str]]) -> tuple[float, float]:
    if not predictions:
        return 0.0, 0.0
    scored = [score(reference, prediction) for reference, prediction in predictions]
    return (
        sum(item.cer for item in scored) / len(scored),
        sum(item.em for item in scored) / len(scored),
    )


def _final_losses(records: Sequence[dict[str, Any]]) -> dict[str, float]:
    if not records:
        return {
            "train_loss": 0.0,
            "val_loss": 0.0,
            "val_cer": 0.0,
            "val_accuracy": 0.0,
        }
    last = records[-1]
    return {
        "train_loss": float(last["train_loss"]),
        "val_loss": float(last["val_loss"]),
        "val_cer": float(last["val_cer"]),
        "val_accuracy": float(last["val_accuracy"]),
    }


def _training_manifest(
    config: TrainingConfig,
    data: DataManifest,
    output: Path,
    run_id: str,
    records: Sequence[dict[str, Any]],
    history_sha: str,
    weights: dict[str, Any],
    final: dict[str, float],
    gpu_hours: float,
    device: str,
    weights_url: str | None,
    resumed_from_epoch: int | None,
    *,
    epochs: int,
    vision: str | None = None,
    resumed_from_step: int | None = None,
    resumed_from_batch: int | None = None,
    val_by_level: dict[str, Any] | None = None,
    selection: dict[str, Any] | None = None,
    selection_metric: str | None = None,
) -> dict[str, Any]:
    try:
        hardware = detect_hardware(device)
        hardware_block: dict[str, Any] = {
            "kind": hardware.kind,
            "name": hardware.name,
            "cpu_count": hardware.cpu_count,
            "ram_peak_bytes": (
                hardware.ram_peak_bytes if hardware.ram_peak_bytes is not None else "N/A"
            ),
            "vram_peak_bytes": (
                hardware.vram_peak_bytes if hardware.vram_peak_bytes is not None else "N/A"
            ),
        }
        hardware_kind = hardware.kind
    except CostError as exc:
        raise TrainingError(str(exc)) from exc

    data_block: dict[str, Any] = {
        "manifest": _relative(data.manifest_path, output) if data.manifest_path else None,
        "samples": _relative(data.samples_path, output),
        "sha256": data.sha256,
        "count": data.count,
        "max_label_length": data.max_label_length,
        "root": data.root,
        "label_cleanup": data.label_cleanup,
    }
    if data.validation_path is not None:
        data_block["validation"] = {
            "path": _relative(data.validation_path, output),
            "sha256": data.validation_sha256,
            "count": data.validation_count,
        }
    if data.mix is not None:
        data_block["mix"] = data.mix
    if data.levels:
        data_block["levels"] = data.levels
    history = {
        "path": _relative(output / "history.jsonl", output),
        "sha256": history_sha,
        "epochs": len(records),
    }
    adaptation = {
        "method": str(config.training.get("method", "full")),
        "base_checkpoint": config.base_checkpoint,
        "seed": int(config.data.get("seed", DEFAULT_SEED)),
        "run_id": run_id,
        "config_sha256": config.sha256,
        "data_manifest_sha256": data.sha256,
    }
    hyperparameters = dict(config.training)
    if config.model == "qwen":
        from htrbench.qwen_training import canonical_vision

        configured_vision = config.training.get("vision")
        adaptation["vision"] = canonical_vision(vision if vision is not None else configured_vision)
        hyperparameters["vision"] = adaptation["vision"]
    if weights_url:
        adaptation["weights_url"] = weights_url
    training_block: dict[str, Any] = {
        "epochs": int(epochs),
        "completed_epochs": len(records),
        **final,
    }
    if val_by_level is not None:
        training_block["val_by_level"] = val_by_level
    if selection is not None:
        training_block["selection"] = selection
    if selection_metric is not None:
        training_block["selection_metric"] = selection_metric
    save_steps = config.training.get("save_steps")
    if save_steps is not None:
        training_block["save_steps"] = save_steps
    manifest: dict[str, Any] = {
        "command": "train",
        "experiment": "adapted",
        "model": config.model,
        "run_id": run_id,
        "checkpoint": config.base_checkpoint,
        "weights": weights,
        "adaptation": adaptation,
        "device": hardware_kind,
        "hardware": hardware_block,
        "commit": current_commit(),
        "seed": int(config.data.get("seed", DEFAULT_SEED)),
        "gpu_hours": float(gpu_hours),
        "duration_seconds": sum(float(record["epoch_seconds"]) for record in records),
        "config": {"path": str(config.path), "sha256": config.sha256},
        "config_sha256": config.sha256,
        "hyperparameters": hyperparameters,
        "data": data_block,
        "data_manifest_sha256": data.sha256,
        "training": training_block,
        "final": final,
        "history": history,
        "resumed_from_epoch": resumed_from_epoch,
        "artifacts": {
            "manifest": "manifest.json",
            "history": "history.jsonl",
            "run_log": "run.log",
            "run_exit": "run.exit",
            "weights": weights["path"],
            "data_manifest": data_block["manifest"],
        },
    }
    if resumed_from_step is not None:
        manifest["resumed_from_step"] = resumed_from_step
    if resumed_from_batch is not None:
        manifest["resumed_from_batch"] = resumed_from_batch
    return manifest


def _weights_record(
    weights_path: Path, output: Path, base_checkpoint: str, url: str | None
) -> dict[str, Any]:
    return {
        "path": _relative(weights_path, output),
        "sha256": hash_path(weights_path),
        "base_checkpoint": base_checkpoint,
        "url": url,
    }


def _relative(path: Path | None, base: Path) -> str | None:
    if path is None:
        return None
    try:
        return path.relative_to(base).as_posix()
    except ValueError:
        return str(path)


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _clear_run_artifacts(output: Path, *, keep_data: bool) -> None:
    for name in ("manifest.json", "history.jsonl", "run.log", "run.exit"):
        (output / name).unlink(missing_ok=True)
    for name in ("checkpoint", "export"):
        shutil.rmtree(output / name, ignore_errors=True)
    if not keep_data:
        shutil.rmtree(output / "data", ignore_errors=True)


class _RunLog:
    def __init__(self, path: Path) -> None:
        self._handle = path.open("a", encoding="utf-8", newline="\n")

    def write(self, message: str) -> None:
        self._handle.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {message}\n")
        self._handle.flush()

    def close(self) -> None:
        self._handle.close()


class _SmokeTrainer:
    """Data-only trainer that exercises the harness contract without a model."""

    def __init__(
        self,
        *,
        model: str,
        config_sha256: str,
        data_sha256: str,
        train_entries: Sequence[dict[str, Any]],
        validation_entries: Sequence[dict[str, Any]],
        root: Path,
        output: Path,
        device: str,
        steps: int,
        input_shape: tuple[int, int, int],
        variant: str,
    ) -> None:
        self.model = model
        self.config_sha256 = config_sha256
        self.data_sha256 = data_sha256
        self.train_entries = tuple(train_entries)
        self.validation_entries = tuple(validation_entries or train_entries)
        self.root = root
        self.output = output
        self.device = device
        self.steps = steps
        self.input_shape = input_shape
        self.variant = variant
        self._started = time.perf_counter()

    def train_epoch(self, epoch: int) -> float:
        subset = self.train_entries[: self.steps]
        if not subset:
            raise TrainingError("no training samples to walk in the smoke run")
        losses: list[float] = []
        for entry in subset:
            label = str(entry.get("label", ""))
            if not label.strip():
                raise TrainingError(
                    f"training sample '{entry.get('sample_id')}' has an empty label"
                )
            image = self._load_image(entry)
            prepared = _prepare_for_model(self.model, image, self.input_shape, self.variant)
            if prepared.size == 0:
                raise TrainingError(f"prepared image for '{entry.get('sample_id')}' is empty")
            losses.append(float(prepared.mean()) / 255.0)
        return sum(losses) / len(losses)

    def validate(self, epoch: int) -> tuple[float, list[tuple[str, str]]]:
        subset = self.validation_entries[: self.steps]
        if not subset:
            raise TrainingError("no validation samples to score in the smoke run")
        predictions: list[tuple[str, str]] = []
        losses: list[float] = []
        for entry in subset:
            label = str(entry.get("label", ""))
            if not label.strip():
                raise TrainingError(
                    f"validation sample '{entry.get('sample_id')}' has an empty label"
                )
            prediction = label[:-1] if len(label) > 1 else label
            predictions.append((label, prediction))
            losses.append(score(label, prediction).cer)
        return sum(losses) / len(losses), predictions

    def _load_image(self, entry: dict[str, Any]) -> npt.NDArray[np.uint8]:
        image_path = self.root / str(entry.get("image", ""))
        if not image_path.is_file():
            raise TrainingError(
                f"training image not found: '{image_path}'; the data manifest is broken"
            )
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise TrainingError(f"cannot read training image: '{image_path}'")
        return np.asarray(image, dtype=np.uint8)

    def save_checkpoint(self, epoch: int) -> Path:
        checkpoint = self.output / "checkpoint"
        checkpoint.mkdir(parents=True, exist_ok=True)
        payload = {
            "epoch": epoch,
            "config_sha256": self.config_sha256,
            "data_manifest_sha256": self.data_sha256,
            "model": self.model,
        }
        text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        _write_text_atomic(checkpoint / f"epoch-{epoch:03d}.json", text)
        _write_text_atomic(checkpoint / "last.json", text)
        return checkpoint / "last.json"

    def load_checkpoint(self, epoch: int | None) -> None:
        path = self.output / "checkpoint" / "last.json"
        if not path.is_file():
            raise TrainingError(
                f"cannot resume: checkpoint '{path}' is missing; rerun without resume"
            )

    def export(self) -> Path:
        export = self.output / "export"
        export.mkdir(parents=True, exist_ok=True)
        payload = {
            "model": self.model,
            "format": "paddle_inference" if self.model == "paddleocr" else "save_pretrained",
            "config_sha256": self.config_sha256,
            "data_manifest_sha256": self.data_sha256,
        }
        text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        if self.model == "paddleocr":
            _write_text_atomic(export / "inference.json", text)
        else:
            _write_text_atomic(export / "model.json", text)
            _write_text_atomic(export / "config.json", text)
        return export

    def gpu_hours(self) -> float:
        if self.device == "cpu":
            return 0.0
        return (time.perf_counter() - self._started) / 3600.0

    def should_stop(self) -> bool:
        return False

    def describe(self) -> dict[str, Any]:
        return {"kind": "smoke", "model": self.model, "data_sha256": self.data_sha256}


__all__ = [
    "DEFAULT_SAMPLES",
    "DEFAULT_SEED",
    "DEFAULT_VALIDATION_SAMPLES",
    "EPOCH_FIELDS",
    "TRAIN_LEVEL",
    "TRAIN_LEVELS",
    "TRAIN_SPLIT",
    "DataManifest",
    "Trainer",
    "TrainingConfig",
    "TrainingError",
    "TrainingResult",
    "clean_label",
    "hash_file",
    "hash_path",
    "load_data_manifest",
    "load_training_config",
    "prepare_paddle_image",
    "prepare_training_data",
    "prepare_trocr_image",
    "run_training",
]
