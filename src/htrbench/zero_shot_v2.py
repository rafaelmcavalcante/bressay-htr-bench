"""Batch plan and runner for the zero-shot v2 experiment (issue #50)."""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

SAMPLE_FILE = Path("results/zero-shot/samples.jsonl")
INDEX = Path("data/bressay-index.jsonl")
ROOT = Path("data/bressay")
COST_CONFIG = Path("configs/custo.yaml")
RESULTS = Path("results")

PADDLE_CHECKPOINT = "PP-OCRv6_medium_rec"
TROCR_CHECKPOINT = "microsoft/trocr-large-handwritten"
QWEN_4B_CHECKPOINT = "Qwen/Qwen3-VL-4B-Instruct"
QWEN_8B_CHECKPOINT = "Qwen/Qwen3-VL-8B-Instruct"

LEVELS = ("words", "lines", "paragraphs")
GROUPS = (
    "all",
    "paddle",
    "paddle-cpu",
    "paddle-gpu",
    "trocr",
    "qwen-4b",
    "qwen-8b",
)


@dataclass(frozen=True)
class RunSpec:
    """One benchmark run in the zero-shot v2 matrix."""

    run_id: str
    model: str
    level: str
    device: str
    checkpoint: str
    pipeline: bool = False

    @property
    def cli_model(self) -> str:
        return "qwen" if self.model.startswith("qwen") else self.model


def _spec(
    model: str,
    level: str,
    device: str,
    checkpoint: str,
    *,
    pipeline: bool = False,
) -> RunSpec:
    return RunSpec(
        run_id=f"zs-v2-{model}-{level}-{device}",
        model=model,
        level=level,
        device=device,
        checkpoint=checkpoint,
        pipeline=pipeline,
    )


RUNS: tuple[RunSpec, ...] = (
    *(
        _spec("paddleocr", level, device, PADDLE_CHECKPOINT, pipeline=level == "paragraphs")
        for level in LEVELS
        for device in ("cpu", "gpu")
    ),
    *(
        _spec("trocr", level, "gpu", TROCR_CHECKPOINT, pipeline=level == "paragraphs")
        for level in LEVELS
    ),
    *(_spec("qwen-4b", level, "gpu", QWEN_4B_CHECKPOINT) for level in LEVELS),
    *(_spec("qwen-8b", level, "gpu", QWEN_8B_CHECKPOINT) for level in LEVELS),
)


def plan(group: str = "all") -> tuple[RunSpec, ...]:
    """Return the run matrix for one group."""
    if group not in GROUPS:
        raise ValueError(f"unknown group '{group}'; expected one of: {', '.join(GROUPS)}")
    if group == "all":
        return RUNS
    if group == "paddle":
        return tuple(run for run in RUNS if run.model == "paddleocr")
    if group == "paddle-cpu":
        return tuple(run for run in RUNS if run.model == "paddleocr" and run.device == "cpu")
    if group == "paddle-gpu":
        return tuple(run for run in RUNS if run.model == "paddleocr" and run.device == "gpu")
    if group == "trocr":
        return tuple(run for run in RUNS if run.model == "trocr")
    return tuple(run for run in RUNS if run.model == group)


def python_for(repo: Path, spec: RunSpec) -> Path:
    """The interpreter that owns the dependencies for this run.

    The isolated Paddle environment owns every ``--pipeline`` run: Paddle
    paragraphs use it directly, and the TrOCR paragraph pipeline needs its
    PaddleOCR detector, which the main environment does not install.
    """
    venv = ".venv-paddle" if spec.model == "paddleocr" or spec.pipeline else ".venv"
    return repo / venv / "bin" / "python"


def build_command(repo: Path, spec: RunSpec) -> list[str]:
    """Build the CLI command for one run; paths stay relative to ``repo``."""
    command = [
        str(python_for(repo, spec)),
        "-m",
        "htrbench",
        "benchmark",
        "--model",
        spec.cli_model,
        "--index",
        str(INDEX),
        "--root",
        str(ROOT),
        "--sample-file",
        str(SAMPLE_FILE),
        "--level",
        spec.level,
        "--device",
        spec.device,
        "--output",
        str(RESULTS / spec.run_id),
        "--cost-config",
        str(COST_CONFIG),
        "--checkpoint",
        spec.checkpoint,
    ]
    if spec.model == "paddleocr":
        command.extend(["--engine", "transformers", "--input-shape", "3", "48", "320"])
    if spec.pipeline:
        command.append("--pipeline")
    return command


def run_dir(repo: Path, spec: RunSpec) -> Path:
    return repo / RESULTS / spec.run_id


def is_complete(repo: Path, spec: RunSpec) -> bool:
    """A run is complete only with both artifacts and a zero exit code."""
    target = run_dir(repo, spec)
    if not (target / "manifest.json").is_file():
        return False
    if not (target / "predictions.parquet").is_file():
        return False
    try:
        return (target / "run.exit").read_text(encoding="utf-8").strip() == "0"
    except OSError:
        return False


def _log(message: str) -> None:
    print(message, flush=True)


def run_plan(
    repo: Path,
    specs: Sequence[RunSpec],
    *,
    force: bool = False,
    keep_going: bool = False,
    command_builder: Callable[[Path, RunSpec], list[str]] = build_command,
    log: Callable[[str], None] = _log,
) -> int:
    """Run the matrix sequentially, writing per-run logs and exit markers.

    Completed runs (manifest + parquet + ``run.exit == 0``) are skipped unless
    ``force`` is set. The first failure stops the batch unless ``keep_going``.
    """
    for spec in specs:
        target = run_dir(repo, spec)
        target.mkdir(parents=True, exist_ok=True)
        if not force and is_complete(repo, spec):
            log(f"skip {spec.run_id}: already complete")
            continue

        (target / "run.exit").unlink(missing_ok=True)
        (target / "run.start").write_text(f"{time.time()}\n", encoding="utf-8")
        command = command_builder(repo, spec)
        log(f"run {spec.run_id}: {' '.join(command)}")
        with (target / "run.log").open("ab") as handle:
            process = subprocess.Popen(
                command,
                cwd=repo,
                stdout=handle,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            (target / "run.pid").write_text(f"{process.pid}\n", encoding="utf-8")
            code = process.wait()
        (target / "run.exit").write_text(f"{code}\n", encoding="utf-8")
        log(f"exit {spec.run_id}: {code}")
        if code != 0 and not keep_going:
            return code
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--group", choices=GROUPS, default="all")
    parser.add_argument("--only", action="append", default=[], metavar="RUN_ID")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--keep-going", action="store_true")
    args = parser.parse_args(argv)

    specs = plan(args.group)
    if args.only:
        known = {spec.run_id for spec in RUNS}
        unknown = sorted(set(args.only) - known)
        if unknown:
            parser.error(f"unknown run id(s): {', '.join(unknown)}")
        selected = set(args.only)
        specs = tuple(spec for spec in specs if spec.run_id in selected)
    if not specs:
        print("no runs selected", file=sys.stderr)
        return 1
    return run_plan(
        args.repo.resolve(),
        specs,
        force=args.force,
        keep_going=args.keep_going,
    )


if __name__ == "__main__":
    raise SystemExit(main())
