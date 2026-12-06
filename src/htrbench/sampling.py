"""Reproducible evaluation sampling from the indexed test split."""

from __future__ import annotations

import json
import random
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from htrbench.dataset import _write_text_atomic

SAMPLE_SPLIT = "test"
SET_LEVELS = ("words", "lines", "paragraphs")
MAIN_TARGETS = {"words": 1000, "lines": 1000, "paragraphs": 400}
ABLATION_TARGETS = {"words": 333, "lines": 333, "paragraphs": 134}


class SamplingError(Exception):
    """Raised when evaluation sampling cannot be performed."""


@dataclass(frozen=True)
class SampleResult:
    """Outcome of a successful ``data sample``."""

    main: int
    ablation: int
    pages: int


def sample(index_path: str | Path, seed: int, output_dir: str | Path) -> SampleResult:
    """Draw the main, ablation, and pages sets from an index and write them out."""
    entries = _read_index(Path(index_path))
    output = Path(output_dir)

    test_entries = [entry for entry in entries if entry.get("split") == SAMPLE_SPLIT]
    grouped: dict[str, list[dict[str, Any]]] = {level: [] for level in SET_LEVELS}
    page_entries: list[dict[str, Any]] = []
    for entry in test_entries:
        level = entry.get("level")
        if level in grouped:
            grouped[str(level)].append(entry)
        elif level == "pages":
            page_entries.append(entry)

    rng = random.Random(seed)
    main: dict[str, list[dict[str, Any]]] = {}
    for level in SET_LEVELS:
        target = MAIN_TARGETS[level]
        available = len(grouped[level])
        if available < target:
            raise SamplingError(
                f"not enough '{SAMPLE_SPLIT}' samples for level '{level}': "
                f"need {target}, found {available}"
            )
        main[level] = _select_by_page(grouped[level], target, rng)

    ablation = {
        level: _select_by_page(main[level], ABLATION_TARGETS[level], rng) for level in SET_LEVELS
    }

    pages = sorted(page_entries, key=lambda entry: str(entry["page"]))

    main_entries = [entry for level in SET_LEVELS for entry in main[level]]
    ablation_entries = [entry for level in SET_LEVELS for entry in ablation[level]]

    _write_jsonl(output / "main.jsonl", main_entries)
    _write_jsonl(output / "ablation.jsonl", ablation_entries)
    _write_jsonl(output / "pages.jsonl", pages)
    _write_manifest(
        output / "manifest.json",
        {
            "seed": seed,
            "split": SAMPLE_SPLIT,
            "main": _set_summary(main_entries),
            "ablation": _set_summary(ablation_entries),
            "pages": {
                "count": len(pages),
                "distinct_pages": len({entry["page"] for entry in pages}),
            },
        },
    )
    return SampleResult(main=len(main_entries), ablation=len(ablation_entries), pages=len(pages))


def _read_index(index: Path) -> list[dict[str, Any]]:
    try:
        is_file = index.is_file()
    except OSError as exc:
        raise SamplingError(f"cannot read index: {exc.strerror or exc}") from exc
    if not is_file:
        raise SamplingError(f"index not found: '{index}'")
    entries: list[dict[str, Any]] = []
    with index.open("r", encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SamplingError(f"invalid JSON on line {line_number} of '{index}'") from exc
            if not isinstance(entry, dict):
                raise SamplingError(f"line {line_number} of '{index}' is not an object")
            entries.append(entry)
    return entries


def _select_by_page(
    entries: list[dict[str, Any]], target: int, rng: random.Random
) -> list[dict[str, Any]]:
    by_page: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for entry in entries:
        by_page[str(entry["page"])].append(entry)

    pages = sorted(by_page)
    rng.shuffle(pages)

    queues: list[deque[dict[str, Any]]] = []
    for page in pages:
        page_entries = sorted(by_page[page], key=lambda entry: str(entry["sample_id"]))
        rng.shuffle(page_entries)
        queues.append(deque(page_entries))

    selected: list[dict[str, Any]] = []
    while len(selected) < target:
        progressed = False
        for queue in queues:
            if len(selected) >= target:
                break
            if not queue:
                continue
            selected.append(queue.popleft())
            progressed = True
        if not progressed:
            break
    return selected


def _set_summary(entries: list[dict[str, Any]]) -> dict[str, Any]:
    counts = {level: 0 for level in SET_LEVELS}
    pages: dict[str, set[Any]] = {level: set() for level in SET_LEVELS}
    for entry in entries:
        level = str(entry["level"])
        counts[level] += 1
        pages[level].add(entry["page"])
    return {
        "counts": counts,
        "distinct_pages": {level: len(pages[level]) for level in SET_LEVELS},
    }


def _write_jsonl(path: Path, entries: list[dict[str, Any]]) -> None:
    text = "".join(
        json.dumps(entry, ensure_ascii=False, sort_keys=True) + "\n" for entry in entries
    )
    _write_text_atomic(path, text)


def _write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    text = json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    _write_text_atomic(path, text)


__all__ = ["SampleResult", "SamplingError", "sample"]
