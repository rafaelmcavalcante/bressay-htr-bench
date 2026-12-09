#!/usr/bin/env python3
"""Build a deterministic zero-shot evaluation fixture for the verify harness.

The fixture is three ``words`` samples and one run per required model. One
reference is empty (discarded by evaluation); predictions differ per model so
the aggregate and the paired comparison are not trivially uniform.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

CHECKPOINTS = {
    "paddleocr": "PP-OCRv6_medium_rec",
    "trocr": "microsoft/trocr-large-handwritten",
    "qwen-4b": "Qwen/Qwen3-VL-4B-Instruct",
    "qwen-8b": "Qwen/Qwen3-VL-8B-Instruct",
}

MODES = {"paddleocr": "rec", "trocr": "line", "qwen-4b": "vlm", "qwen-8b": "vlm"}

SAMPLES = [
    {
        "sample_id": "words-001",
        "level": "words",
        "page": "page01",
        "split": "test",
        "text": "alpha",
    },
    {"sample_id": "words-002", "level": "words", "page": "page01", "split": "test", "text": "beta"},
    {"sample_id": "words-003", "level": "words", "page": "page02", "split": "test", "text": ""},
    {
        "sample_id": "words-004",
        "level": "words",
        "page": "page02",
        "split": "test",
        "text": "gamma @@?@@",
    },
    {
        "sample_id": "words-005",
        "level": "words",
        "page": "page03",
        "split": "test",
        "text": "delta",
    },
    {
        "sample_id": "words-006",
        "level": "words",
        "page": "page03",
        "split": "test",
        "text": "epsilon",
    },
]

PREDICTIONS = {
    "paddleocr": {
        "words-001": "alpha",
        "words-002": "beto",
        "words-003": "",
        "words-004": "gamma",
        "words-005": "delta",
        "words-006": "epslon",
    },
    "trocr": {
        "words-001": "alpha",
        "words-002": "beto",
        "words-003": "",
        "words-004": "gamma",
        "words-005": "delta",
        "words-006": "epslon",
    },
    "qwen-4b": {
        "words-001": "alfa",
        "words-002": "beta",
        "words-003": "",
        "words-004": "gamma",
        "words-005": "delta",
        "words-006": "epsilon",
    },
    "qwen-8b": {
        "words-001": "alpha",
        "words-002": "beta",
        "words-003": "",
        "words-004": "gamma",
        "words-005": "delta",
        "words-006": "epsilon",
    },
}

SCHEMA = pa.schema(
    [
        ("sample_id", pa.string()),
        ("page", pa.string()),
        ("level", pa.string()),
        ("split", pa.string()),
        ("reference", pa.string()),
        ("prediction", pa.string()),
    ]
)


def write_samples(workdir: Path) -> None:
    text = "".join(json.dumps(sample, ensure_ascii=False) + "\n" for sample in SAMPLES)
    (workdir / "samples.jsonl").write_text(text, encoding="utf-8")


def write_run(workdir: Path, model: str) -> None:
    run_dir = workdir / "runs" / model / "words-cpu"
    run_dir.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "sample_id": sample["sample_id"],
            "page": sample["page"],
            "level": sample["level"],
            "split": sample["split"],
            "reference": sample["text"],
            "prediction": PREDICTIONS[model][sample["sample_id"]],
        }
        for sample in SAMPLES
    ]
    pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), run_dir / "predictions.parquet")
    manifest = {
        "model": model,
        "checkpoint": CHECKPOINTS[model],
        "mode": MODES[model],
        "level": "words",
        "split": "test",
        "seed": 42,
        "commit": "f" * 40,
        "config": {
            "cost_config": "configs/custo.yaml",
            "checkpoint": CHECKPOINTS[model],
            "level": "words",
            "split": "test",
            "seed": 42,
        },
        "hardware": {"kind": "cpu", "name": "verify-fixture", "cpu_count": 4},
        "device": "cpu",
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: build_fixture.py <workdir>", file=sys.stderr)
        return 2
    workdir = Path(argv[1])
    workdir.mkdir(parents=True, exist_ok=True)
    write_samples(workdir)
    for model in CHECKPOINTS:
        write_run(workdir, model)
    print(f"fixture ready at {workdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
