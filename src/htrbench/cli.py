"""Command-line interface for htrbench."""

import argparse
import json
import sys
from collections.abc import Callable
from importlib.metadata import version
from pathlib import Path
from typing import Any, cast

from htrbench import qwen, trocr
from htrbench.appendix import APPENDIX_MODELS, AppendixError, aggregate_appendix
from htrbench.benchmark_preprocess import VARIANTS as BENCHMARK_PREPROCESS_VARIANTS
from htrbench.collect import DEFAULT_REMOTE_ROOT, CollectError, collect
from htrbench.config import ConfigError, load_config
from htrbench.cost import CostError, run_cost
from htrbench.dataset import DatasetError, compute_stats, fetch
from htrbench.evaluate import EvaluateError
from htrbench.evaluate import evaluate as run_evaluate
from htrbench.figures import FiguresError, build_artifacts
from htrbench.matrix import MatrixError, aggregate_matrix
from htrbench.metrics import MetricsError, run_metrics
from htrbench.paddle import (
    ALLOWED_ENGINES,
    DEFAULT_ENGINE,
    DEFAULT_INPUT_SHAPE,
    BenchmarkError,
    BenchmarkResult,
    run_benchmark,
)
from htrbench.paddle_long_lines import DEFAULT_WIDTHS, LongLineError, run_long_lines
from htrbench.paddle_parity import ParityError, run_parity
from htrbench.preprocess import VARIANTS, PreprocessError, run_preprocess, run_report
from htrbench.sampling import SamplingError, sample
from htrbench.training import (
    DEFAULT_SAMPLES,
    DEFAULT_SEED,
    TrainingError,
    prepare_training_data,
)
from htrbench.training import run_training as run_train
from htrbench.visuals import DEFAULT_OUTPUT as DEFAULT_VISUALS_OUTPUT
from htrbench.visuals import VisualsError, build_visuals

_Handler = Callable[[argparse.Namespace], int]
_PADDLE_CHECKPOINT = "PP-OCRv6_medium_rec"


def main(argv: list[str] | None = None) -> int:
    """Run the CLI and return the process exit code."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    if not hasattr(args, "func"):
        parser.print_help()
        return 0
    handler = cast("_Handler", args.func)
    return handler(args)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="htrbench",
        description="Benchmark harness for handwritten text recognition on BRESSAY.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"htrbench {version('htrbench')}",
    )

    subparsers = parser.add_subparsers(dest="command")

    data_parser = subparsers.add_parser("data", help="Acquire and inspect the BRESSAY dataset.")
    data_subparsers = data_parser.add_subparsers(dest="data_command")
    fetch_parser = data_subparsers.add_parser(
        "fetch", help="Download, validate, extract, and index the dataset."
    )
    fetch_parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/dataset.yaml"),
        help="Dataset config YAML (default: configs/dataset.yaml).",
    )
    fetch_parser.add_argument(
        "--archive",
        type=Path,
        default=None,
        help="Local zip to use instead of downloading.",
    )
    fetch_parser.set_defaults(func=_fetch_data)

    stats_parser = data_subparsers.add_parser(
        "stats", help="Report indexed sample counts per split and level."
    )
    stats_parser.add_argument(
        "--index",
        type=Path,
        default=Path("data/bressay-index.jsonl"),
        help="JSONL index path (default: data/bressay-index.jsonl).",
    )
    stats_parser.add_argument(
        "--json",
        action="store_true",
        help="Print a single JSON object instead of a table.",
    )
    stats_parser.set_defaults(func=_data_stats)

    sample_parser = data_subparsers.add_parser(
        "sample", help="Draw reproducible evaluation samples from the test split."
    )
    sample_parser.add_argument(
        "--index",
        type=Path,
        default=Path("data/bressay-index.jsonl"),
        help="JSONL index path (default: data/bressay-index.jsonl).",
    )
    sample_parser.add_argument(
        "--seed",
        type=int,
        required=True,
        help="Random seed; the same seed always yields the same sets.",
    )
    sample_parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Directory where the sets and manifest are written.",
    )
    sample_parser.add_argument(
        "--json",
        action="store_true",
        help="Print a single JSON object instead of a text line.",
    )
    sample_parser.set_defaults(func=_data_sample)

    train_sample_parser = data_subparsers.add_parser(
        "train-sample",
        help="Draw the deterministic 30k line crops and write the training data manifest.",
    )
    train_sample_parser.add_argument(
        "--index",
        type=Path,
        default=Path("data/bressay-index.jsonl"),
        help="JSONL index path (default: data/bressay-index.jsonl).",
    )
    train_sample_parser.add_argument(
        "--root",
        type=Path,
        default=Path("data/bressay"),
        help="Dataset root used by the training run (default: data/bressay).",
    )
    train_sample_parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Directory where samples.jsonl and manifest.json are written.",
    )
    train_sample_parser.add_argument(
        "--samples",
        type=int,
        default=DEFAULT_SAMPLES,
        help=f"Number of line crops to draw (default: {DEFAULT_SAMPLES}).",
    )
    train_sample_parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Sampling seed (default: {DEFAULT_SEED}).",
    )
    train_sample_parser.add_argument(
        "--level", default="lines", help="Dataset level to sample (default: lines)."
    )
    train_sample_parser.add_argument(
        "--split", default="training", help="Dataset split to sample (default: training)."
    )
    train_sample_parser.add_argument(
        "--eval-samples",
        type=Path,
        default=None,
        help="Optional evaluation sample JSONL whose ids must not overlap training.",
    )
    train_sample_parser.add_argument(
        "--validation-samples",
        type=int,
        default=None,
        help="Optional number of validation crops to write for checkpoint selection.",
    )
    train_sample_parser.add_argument(
        "--json", action="store_true", help="Print a single JSON object instead of a text line."
    )
    train_sample_parser.set_defaults(func=_data_train_sample)

    train_parser = subparsers.add_parser(
        "train",
        help="Run a versioned fine-tuning config through the shared training harness.",
    )
    train_parser.add_argument(
        "--config", type=Path, required=True, help="Versioned training config YAML."
    )
    train_parser.add_argument(
        "--output", type=Path, required=True, help="Run directory under results/."
    )
    train_parser.add_argument(
        "--index",
        type=Path,
        default=None,
        help="JSONL index used to build the training manifest when none is supplied.",
    )
    train_parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Dataset root (default: the data manifest root or data/bressay).",
    )
    train_parser.add_argument(
        "--data-manifest",
        type=Path,
        default=None,
        help="Existing samples.jsonl to reuse instead of drawing a new manifest.",
    )
    train_parser.add_argument(
        "--eval-samples",
        type=Path,
        default=None,
        help="Evaluation sample JSONL whose ids must not overlap training.",
    )
    train_parser.add_argument(
        "--device",
        choices=("auto", "cpu", "gpu"),
        default="auto",
        help="Device reported in the manifest (default: auto).",
    )
    train_parser.add_argument(
        "--run-id", default=None, help="Run id (default: the output directory name)."
    )
    train_parser.add_argument(
        "--weights-url",
        default=None,
        help="HF/Drive URL of the published adjusted weights (optional).",
    )
    train_parser.add_argument(
        "--smoke",
        action="store_true",
        help=(
            "Walk the harness with a data-only trainer: validates the manifest, label "
            "cleanup, inference image preparation, history and export without a model."
        ),
    )
    train_parser.add_argument(
        "--smoke-steps",
        type=int,
        default=8,
        help="Samples walked per epoch in --smoke mode (default: 8).",
    )
    train_parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override the config epoch count (smoke/controlled runs only).",
    )
    train_parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Cap the batches walked per epoch (smoke/controlled runs only).",
    )
    train_parser.add_argument(
        "--vision",
        choices=("freeze_vit", "lora_llm"),
        default=None,
        help=(
            "Qwen vision ablation (qwen only): 'freeze_vit' freezes the ViT and trains "
            "LoRA on the LLM (default); 'lora_llm' also trains the ViT fully."
        ),
    )
    train_parser.add_argument(
        "--resume", action="store_true", help="Continue from the last history epoch."
    )
    train_parser.add_argument(
        "--force", action="store_true", help="Start over in a non-empty output directory."
    )
    train_parser.add_argument(
        "--json", action="store_true", help="Print a single JSON object instead of a text line."
    )
    train_parser.set_defaults(func=_train)

    metrics_parser = subparsers.add_parser(
        "metrics",
        help="Score a prediction CSV or parquet and write metrics with confidence intervals.",
    )
    metrics_parser.add_argument(
        "--predictions",
        type=Path,
        required=True,
        help="Prediction CSV or parquet with reference and prediction columns.",
    )
    metrics_parser.add_argument(
        "--compare",
        type=Path,
        default=None,
        help="Optional second prediction file (CSV or parquet) for a paired EM comparison.",
    )
    metrics_parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Directory where manifest.json is written.",
    )
    metrics_parser.add_argument(
        "--level",
        choices=("words", "lines", "paragraphs", "pages"),
        default=None,
        help="Dataset level; 'paragraphs' and 'pages' apply the BRESSAY dehyphenation rule.",
    )
    metrics_parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Bootstrap random seed (default: 42).",
    )
    metrics_parser.add_argument(
        "--resamples",
        type=int,
        default=2000,
        help="Number of bootstrap resamples (default: 2000).",
    )
    metrics_parser.set_defaults(func=_metrics)

    cost_parser = subparsers.add_parser(
        "cost", help="Measure latency, energy, memory, and cost per 1,000 pages."
    )
    cost_parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Cost config YAML with the reference GPU-hour price.",
    )
    cost_parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Directory where manifest.json is written.",
    )
    cost_parser.add_argument(
        "--images",
        type=int,
        default=100,
        help="Number of synthetic images in the workload (default: 100).",
    )
    cost_parser.add_argument(
        "--per-image-seconds",
        type=float,
        default=0.001,
        help="Synthetic seconds spent per image (default: 0.001).",
    )
    cost_parser.add_argument(
        "--device",
        choices=("auto", "cpu", "gpu"),
        default="auto",
        help="Device to measure; auto prefers a usable NVIDIA GPU (default: auto).",
    )
    cost_parser.add_argument(
        "--crops-per-page",
        type=float,
        default=None,
        help="Override the config's crops per page.",
    )
    cost_parser.set_defaults(func=_cost)

    preprocess_parser = subparsers.add_parser(
        "preprocess", help="Apply or visually report the preprocessing variants."
    )
    preprocess_subparsers = preprocess_parser.add_subparsers(dest="preprocess_command")

    preprocess_apply_parser = preprocess_subparsers.add_parser(
        "apply", help="Preprocess sampled images and write a manifest."
    )
    _add_preprocess_source_args(preprocess_apply_parser)
    preprocess_apply_parser.add_argument(
        "--variant",
        choices=VARIANTS,
        required=True,
        help="Preprocessing variant to apply.",
    )
    preprocess_apply_parser.set_defaults(func=_preprocess_apply)

    preprocess_report_parser = preprocess_subparsers.add_parser(
        "report", help="Render a visual comparison of the preprocessing variants."
    )
    _add_preprocess_source_args(preprocess_report_parser)
    preprocess_report_parser.set_defaults(func=_preprocess_report)

    benchmark_parser = subparsers.add_parser(
        "benchmark", help="Run model predictions and write metrics artifacts."
    )
    benchmark_parser.add_argument(
        "--model",
        choices=("paddleocr", "trocr", "qwen"),
        default="paddleocr",
        help="Model family to benchmark (default: paddleocr).",
    )
    benchmark_parser.add_argument("--index", type=Path, required=True, help="JSONL index path.")
    benchmark_parser.add_argument(
        "--root", type=Path, required=True, help="Dataset root directory."
    )
    benchmark_parser.add_argument(
        "--output", type=Path, required=True, help="Directory where artifacts are written."
    )
    benchmark_parser.add_argument(
        "--split", default="test", help="Dataset split to sample (default: test)."
    )
    benchmark_parser.add_argument(
        "--level", default="lines", help="Dataset level to sample (default: lines)."
    )
    benchmark_parser.add_argument(
        "--samples", type=int, default=20, help="Number of images to run (default: 20)."
    )
    benchmark_parser.add_argument(
        "--seed", type=int, default=42, help="Sampling seed (default: 42)."
    )
    benchmark_parser.add_argument(
        "--device",
        choices=("auto", "cpu", "gpu"),
        default="auto",
        help="Device for PaddleOCR; auto prefers a usable NVIDIA GPU (default: auto).",
    )
    benchmark_parser.add_argument(
        "--engine",
        choices=ALLOWED_ENGINES,
        default=None,
        help=(
            "PaddleOCR inference engine (paddleocr only; default: transformers). "
            "The isolated paddle env is required either way."
        ),
    )
    benchmark_parser.add_argument(
        "--input-shape",
        type=int,
        nargs=3,
        metavar=("C", "H", "W"),
        default=None,
        help=("Recognizer input shape as C H W (paddleocr only; default: 3 48 320)."),
    )
    benchmark_parser.add_argument(
        "--cost-config",
        type=Path,
        default=Path("configs/custo.yaml"),
        help="Cost config YAML (default: configs/custo.yaml).",
    )
    benchmark_parser.add_argument(
        "--sample-file",
        type=Path,
        default=None,
        help="JSONL sample file; its entries override --samples, filtered by split and level.",
    )
    benchmark_parser.add_argument(
        "--preprocess",
        choices=BENCHMARK_PREPROCESS_VARIANTS,
        default="none",
        help=(
            "Apply the ADR 0008 preprocessing variant in memory before inference "
            "and record it in the manifest (default: none)."
        ),
    )
    benchmark_parser.add_argument(
        "--checkpoint",
        default=None,
        help="Checkpoint override (PaddleOCR or TrOCR, depending on --model).",
    )
    benchmark_parser.add_argument(
        "--model-dir",
        type=Path,
        default=None,
        help="Local exported inference model directory (paddleocr only).",
    )
    benchmark_parser.add_argument(
        "--det-checkpoint",
        default=None,
        help=(
            "Detector checkpoint used with --pipeline (default: PaddleOCR default; "
            "PaddleOCR pages or TrOCR paragraphs)."
        ),
    )
    benchmark_parser.add_argument(
        "--pipeline",
        action="store_true",
        help=(
            "Run the detector + recognizer pipeline (PaddleOCR paragraphs/pages, TrOCR paragraphs)."
        ),
    )
    benchmark_parser.add_argument(
        "--det-device",
        choices=("auto", "cpu", "gpu"),
        default=None,
        help=(
            "Device for the TrOCR paragraph detector (default: same as --device); "
            "useful when PaddlePaddle is CPU-only while TrOCR runs on the GPU."
        ),
    )
    benchmark_parser.add_argument(
        "--legacy",
        action="store_true",
        help="Reproduce the previous defective TrOCR config (trocr only).",
    )
    benchmark_parser.add_argument(
        "--baseline",
        type=Path,
        default=None,
        help="Baseline manifest.json to compare TrOCR latency against (trocr only).",
    )
    benchmark_parser.add_argument(
        "--crops-per-page",
        type=float,
        default=None,
        help="Override the config's crops per page.",
    )
    benchmark_parser.add_argument(
        "--paragraphs-per-page",
        type=float,
        default=None,
        help="Explicit paragraphs per page for paragraph-level cost (default: N/A).",
    )
    benchmark_parser.add_argument(
        "--prompt",
        choices=tuple(qwen.PROMPTS),
        default=None,
        help="Qwen prompt variant (qwen only; default: faithful).",
    )
    benchmark_parser.add_argument(
        "--resolution",
        choices=tuple(qwen.RESOLUTION_SCALES),
        default=None,
        help="Qwen input resolution level (qwen only; default: default).",
    )
    benchmark_parser.add_argument(
        "--max-pixels",
        type=int,
        default=None,
        help=("Qwen absolute target area for every image, overriding --resolution (qwen only)."),
    )
    benchmark_parser.add_argument(
        "--allow-cpu",
        action="store_true",
        help="Allow Qwen to run on CPU, which is impractically slow (qwen only).",
    )
    benchmark_parser.set_defaults(func=_benchmark)

    parity_parser = subparsers.add_parser(
        "paddle-parity",
        help="Compare the paddleocr paddle and transformers engines on word/line crops.",
    )
    parity_parser.add_argument("--index", type=Path, required=True, help="JSONL index path.")
    parity_parser.add_argument("--root", type=Path, required=True, help="Dataset root directory.")
    parity_parser.add_argument(
        "--output", type=Path, required=True, help="Directory where parity.json is written."
    )
    parity_parser.add_argument(
        "--levels",
        nargs="+",
        default=["words", "lines"],
        help="Dataset levels to compare (default: words lines).",
    )
    parity_parser.add_argument(
        "--samples", type=int, default=20, help="Samples per level (default: 20)."
    )
    parity_parser.add_argument("--seed", type=int, default=42, help="Sampling seed (default: 42).")
    parity_parser.add_argument(
        "--device",
        choices=("auto", "cpu", "gpu"),
        default="auto",
        help="Device for both engines; auto prefers a usable NVIDIA GPU (default: auto).",
    )
    parity_parser.add_argument(
        "--checkpoint", default=_PADDLE_CHECKPOINT, help="Recognizer checkpoint override."
    )
    parity_parser.set_defaults(func=_paddle_parity)

    long_lines_parser = subparsers.add_parser(
        "paddle-long-lines",
        help="Diagnose the PaddleOCR long-line collapse across recognizer widths.",
    )
    long_lines_parser.add_argument("--index", type=Path, required=True, help="JSONL index path.")
    long_lines_parser.add_argument(
        "--root", type=Path, required=True, help="Dataset root directory."
    )
    long_lines_parser.add_argument(
        "--output", type=Path, required=True, help="Directory where the reports are written."
    )
    long_lines_parser.add_argument(
        "--widths",
        nargs="+",
        default=list(DEFAULT_WIDTHS),
        help="Recognizer widths to compare (default: 320 640 1280 dynamic).",
    )
    long_lines_parser.add_argument(
        "--samples", type=int, default=50, help="Number of long lines to sample (default: 50)."
    )
    long_lines_parser.add_argument(
        "--min-chars",
        type=int,
        default=120,
        help="Minimum reference length of a long line (default: 120).",
    )
    long_lines_parser.add_argument(
        "--seed", type=int, default=42, help="Sampling seed (default: 42)."
    )
    long_lines_parser.add_argument(
        "--device",
        choices=("auto", "cpu", "gpu"),
        default="auto",
        help="Device for the recognizers; auto prefers a usable NVIDIA GPU (default: auto).",
    )
    long_lines_parser.add_argument(
        "--checkpoint", default=_PADDLE_CHECKPOINT, help="Recognizer checkpoint override."
    )
    long_lines_parser.set_defaults(func=_paddle_long_lines)

    evaluate_parser = subparsers.add_parser(
        "evaluate", help="Aggregate the four zero-shot model result sets."
    )
    evaluate_parser.add_argument(
        "--run",
        action="append",
        required=True,
        metavar="MODEL=PATH",
        help="Model id and run directory or parent directory; repeat for each model.",
    )
    evaluate_parser.add_argument(
        "--samples",
        type=Path,
        required=True,
        help="Main samples JSONL used as the evaluation contract.",
    )
    evaluate_parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Directory where manifest.json and summary.csv are written.",
    )
    evaluate_parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Bootstrap random seed (default: 42).",
    )
    evaluate_parser.add_argument(
        "--resamples",
        type=int,
        default=2000,
        help="Number of bootstrap resamples (default: 2000).",
    )
    evaluate_parser.set_defaults(func=_evaluate)

    appendix_parser = subparsers.add_parser(
        "appendix", help="Aggregate the full test-set appendix and whole-page cost."
    )
    appendix_subparsers = appendix_parser.add_subparsers(dest="appendix_command")
    appendix_aggregate_parser = appendix_subparsers.add_parser(
        "aggregate",
        help="Aggregate the six appendix runs, the page run and the subsample comparison.",
    )
    appendix_aggregate_parser.add_argument(
        "--run",
        action="append",
        required=True,
        metavar="MODEL=PATH",
        help="Model id and run directory or parent directory; repeat for each model.",
    )
    appendix_aggregate_parser.add_argument(
        "--test-set",
        type=Path,
        required=True,
        help="Full test-set sample JSONL.",
    )
    appendix_aggregate_parser.add_argument(
        "--main-samples",
        type=Path,
        required=True,
        help="Main 2,400-sample subsample JSONL.",
    )
    appendix_aggregate_parser.add_argument(
        "--page-samples",
        type=Path,
        required=True,
        help="Whole-page sample JSONL.",
    )
    appendix_aggregate_parser.add_argument(
        "--page-run",
        type=Path,
        required=True,
        help="End-to-end whole-page run directory.",
    )
    appendix_aggregate_parser.add_argument(
        "--training-manifest",
        type=Path,
        default=Path("results/ft-paddle-rec/manifest.json"),
        help="Adapted Paddle training manifest (default: results/ft-paddle-rec/manifest.json).",
    )
    appendix_aggregate_parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Directory where manifest.json and summary.csv are written.",
    )
    appendix_aggregate_parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Bootstrap random seed (default: 42).",
    )
    appendix_aggregate_parser.add_argument(
        "--resamples",
        type=int,
        default=2000,
        help="Number of bootstrap resamples (default: 2000).",
    )
    appendix_aggregate_parser.set_defaults(func=_appendix_aggregate)

    matrix_parser = subparsers.add_parser(
        "matrix", help="Aggregate the preprocessing and resolution ablation matrix."
    )
    matrix_subparsers = matrix_parser.add_subparsers(dest="matrix_command")
    matrix_aggregate_parser = matrix_subparsers.add_parser(
        "aggregate",
        help="Aggregate the nine preprocessing cells, six resolution cells and trade-off curve.",
    )
    matrix_aggregate_parser.add_argument(
        "--preprocess-run",
        action="append",
        required=True,
        type=Path,
        metavar="PATH",
        help="Preprocessing run or parent directory; repeat for each path.",
    )
    matrix_aggregate_parser.add_argument(
        "--resolution-run",
        action="append",
        required=True,
        type=Path,
        metavar="PATH",
        help="Resolution run or parent directory; repeat for each path.",
    )
    matrix_aggregate_parser.add_argument(
        "--samples",
        type=Path,
        required=True,
        help="800-sample ablation subsample JSONL contract.",
    )
    matrix_aggregate_parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Directory where the matrix artifacts are written.",
    )
    matrix_aggregate_parser.add_argument(
        "--seed", type=int, default=42, help="Bootstrap random seed (default: 42)."
    )
    matrix_aggregate_parser.add_argument(
        "--resamples",
        type=int,
        default=2000,
        help="Number of bootstrap resamples (default: 2000).",
    )
    matrix_aggregate_parser.set_defaults(func=_matrix_aggregate)

    figures_parser = subparsers.add_parser(
        "figures",
        help="Regenerate the paper tables (LaTeX) and figures (PDF) from versioned results.",
    )
    figures_subparsers = figures_parser.add_subparsers(dest="figures_command")
    _add_figures_build_parser(figures_subparsers)

    paper_parser = subparsers.add_parser(
        "paper", help="Paper artifact commands (alias of `figures build`)."
    )
    paper_subparsers = paper_parser.add_subparsers(dest="paper_command")
    _add_figures_build_parser(paper_subparsers)

    visuals_parser = subparsers.add_parser(
        "visuals",
        help="Generate visual figures from BRESSAY crops and versioned predictions.",
    )
    visuals_subparsers = visuals_parser.add_subparsers(dest="visuals_command")
    _add_visuals_build_parser(visuals_subparsers)

    collect_parser = subparsers.add_parser(
        "collect", help="Bring verified run artifacts from a paired molab notebook."
    )
    collect_parser.add_argument("--url", required=True, help="molab session URL.")
    collect_parser.add_argument("--run-id", required=True, help="Run id under results/.")
    collect_parser.add_argument(
        "--notebook",
        default=None,
        help="Notebook selector from `marimo pair list` (optional).",
    )
    collect_parser.add_argument(
        "--token-file",
        type=Path,
        default=None,
        help="File holding the ephemeral pairing token (never read into the command).",
    )
    collect_parser.add_argument(
        "--output",
        type=Path,
        default=Path("results"),
        help="Local output root (default: results).",
    )
    collect_parser.add_argument(
        "--remote-root",
        default=DEFAULT_REMOTE_ROOT,
        help=f"Remote repository root (default: {DEFAULT_REMOTE_ROOT}).",
    )
    collect_parser.set_defaults(func=_collect)

    config_parser = subparsers.add_parser("config", help="Validate experiment configuration files.")
    config_subparsers = config_parser.add_subparsers(dest="config_command")
    check_parser = config_subparsers.add_parser("check", help="Validate a YAML experiment config.")
    check_parser.add_argument("path", type=Path, help="Path to the config file.")
    check_parser.set_defaults(func=_check_config)

    return parser


def _add_preprocess_source_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--index", type=Path, required=True, help="JSONL index path.")
    parser.add_argument("--root", type=Path, required=True, help="Dataset root directory.")
    parser.add_argument(
        "--output", type=Path, required=True, help="Directory where outputs are written."
    )
    parser.add_argument("--split", default="test", help="Dataset split to sample (default: test).")
    parser.add_argument(
        "--level", default="lines", help="Dataset level to sample (default: lines)."
    )
    parser.add_argument(
        "--samples", type=int, default=12, help="Number of samples to process (default: 12)."
    )
    parser.add_argument("--seed", type=int, default=42, help="Sampling seed (default: 42).")


def _add_figures_build_parser(subparsers: Any) -> None:
    build_parser = subparsers.add_parser(
        "build",
        help="Regenerate every LaTeX table and PDF figure declared in figures.yaml.",
    )
    build_parser.add_argument(
        "--catalog",
        type=Path,
        default=Path("figures.yaml"),
        help="Figure/table catalog YAML (default: figures.yaml).",
    )
    build_parser.add_argument(
        "--results",
        type=Path,
        default=Path("results"),
        help="Directory with versioned results (default: results).",
    )
    build_parser.add_argument(
        "--output",
        type=Path,
        default=Path("paper/generated"),
        help=(
            "Directory where tables, figures and manifest.json are written "
            "(default: paper/generated)."
        ),
    )
    build_parser.set_defaults(func=_figures_build)


def _add_visuals_build_parser(subparsers: Any) -> None:
    build_parser = subparsers.add_parser(
        "build",
        help="Generate level-sample and qualitative-example PDFs with a manifest.",
    )
    build_parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("data/bressay"),
        help="BRESSAY dataset root (default: data/bressay).",
    )
    build_parser.add_argument(
        "--results",
        type=Path,
        default=Path("results"),
        help="Directory with versioned results (default: results).",
    )
    build_parser.add_argument(
        "--samples",
        type=Path,
        default=None,
        help="Sample JSONL (default: <results>/zero-shot/samples.jsonl).",
    )
    build_parser.add_argument(
        "--page-samples",
        type=Path,
        default=None,
        help="Page sample JSONL (default: <results>/page-samples.jsonl).",
    )
    build_parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_VISUALS_OUTPUT,
        help=f"Output directory (default: {DEFAULT_VISUALS_OUTPUT}).",
    )
    build_parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Selection seed (default: 42).",
    )
    build_parser.add_argument(
        "--license-policy",
        choices=("auto", "restrictive"),
        default="auto",
        help="Use auto (BRESSAY terms audit) or restrictive fallback without images.",
    )
    build_parser.set_defaults(func=_visuals_build)


def _fetch_data(args: argparse.Namespace) -> int:
    try:
        result = fetch(args.config, args.archive)
    except DatasetError as exc:
        print(f"htrbench data fetch: {exc}", file=sys.stderr)
        return 1
    if result.skipped:
        print(f"htrbench data fetch: index already present at {result.index}")
    else:
        print(f"htrbench data fetch: indexed {result.samples} samples at {result.index}")
    return 0


def _data_stats(args: argparse.Namespace) -> int:
    try:
        stats = compute_stats(args.index)
    except DatasetError as exc:
        print(f"htrbench data stats: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps({"splits": stats}))
    else:
        for split, counts in stats.items():
            print(
                f"{split}: words={counts['words']} lines={counts['lines']} "
                f"paragraphs={counts['paragraphs']} pages={counts['pages']}"
            )
    return 0


def _data_sample(args: argparse.Namespace) -> int:
    try:
        result = sample(args.index, args.seed, args.output)
    except (DatasetError, SamplingError) as exc:
        print(f"htrbench data sample: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(
            json.dumps(
                {
                    "main": result.main,
                    "ablation": result.ablation,
                    "pages": result.pages,
                    "output": str(args.output),
                }
            )
        )
    else:
        print(
            f"htrbench data sample: {result.main} main, {result.ablation} ablation, "
            f"{result.pages} pages at {args.output}"
        )
    return 0


def _data_train_sample(args: argparse.Namespace) -> int:
    try:
        manifest = prepare_training_data(
            args.index,
            args.output,
            samples=args.samples,
            seed=args.seed,
            level=args.level,
            split=args.split,
            eval_samples=args.eval_samples,
            root=args.root,
            validation_samples=args.validation_samples,
        )
    except TrainingError as exc:
        print(f"htrbench data train-sample: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(
            json.dumps(
                {
                    "count": manifest.count,
                    "seed": manifest.seed,
                    "split": manifest.split,
                    "level": manifest.level,
                    "sha256": manifest.sha256,
                    "max_label_length": manifest.max_label_length,
                    "output": str(args.output),
                }
            )
        )
    else:
        print(
            f"htrbench data train-sample: {manifest.count} samples, "
            f"manifest at {manifest.manifest_path}"
        )
    return 0


def _train(args: argparse.Namespace) -> int:
    try:
        result = run_train(
            args.config,
            args.output,
            index_path=args.index,
            data_manifest=args.data_manifest,
            eval_samples=args.eval_samples,
            root=args.root,
            smoke=args.smoke,
            resume=args.resume,
            force=args.force,
            device=args.device,
            run_id=args.run_id,
            weights_url=args.weights_url,
            smoke_steps=args.smoke_steps,
            epochs_override=args.epochs,
            max_steps=args.max_steps,
            vision=args.vision,
        )
    except TrainingError as exc:
        print(f"htrbench train: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(
            json.dumps(
                {
                    "run_id": result.run_id,
                    "output": str(result.output),
                    "epochs": len(result.epochs),
                    "manifest": str(result.manifest),
                    "history": str(result.history),
                    "weights": str(result.weights),
                }
            )
        )
    else:
        print(
            f"htrbench train: {len(result.epochs)} epochs, manifest at {result.manifest}, "
            f"weights at {result.weights}"
        )
    return 0


def _metrics(args: argparse.Namespace) -> int:
    try:
        result = run_metrics(
            args.predictions,
            args.output,
            compare_path=args.compare,
            seed=args.seed,
            resamples=args.resamples,
            level=args.level,
        )
    except MetricsError as exc:
        print(f"htrbench metrics: {exc}", file=sys.stderr)
        return 1
    print(
        f"htrbench metrics: {result.evaluated} evaluated, {result.discarded} discarded, "
        f"manifest at {result.output / 'manifest.json'}"
    )
    return 0


def _cost(args: argparse.Namespace) -> int:
    try:
        result = run_cost(
            args.config,
            args.output,
            images=args.images,
            per_image_seconds=args.per_image_seconds,
            device=args.device,
            crops_per_page=args.crops_per_page,
        )
    except CostError as exc:
        print(f"htrbench cost: {exc}", file=sys.stderr)
        return 1
    print(
        f"htrbench cost: {result.images} images, p50 {result.p50_seconds:.6f}s, "
        f"p95 {result.p95_seconds:.6f}s, USD {result.usd_per_1000_pages:.6f} per "
        f"1000 pages, manifest at {result.output / 'manifest.json'}"
    )
    return 0


def _collect(args: argparse.Namespace) -> int:
    try:
        result = collect(
            args.run_id,
            args.output,
            url=args.url,
            notebook=args.notebook,
            token_file=args.token_file,
            remote_root=args.remote_root,
        )
    except CollectError as exc:
        print(f"htrbench collect: {exc}", file=sys.stderr)
        return 1
    print(f"htrbench collect: {result.run_id}, {len(result.files)} files at {result.output}")
    return 0


def _preprocess_apply(args: argparse.Namespace) -> int:
    try:
        result = run_preprocess(
            args.index,
            args.root,
            args.output,
            variant=args.variant,
            seed=args.seed,
            samples=args.samples,
            split=args.split,
            level=args.level,
        )
    except PreprocessError as exc:
        print(f"htrbench preprocess apply: {exc}", file=sys.stderr)
        return 1
    print(
        f"htrbench preprocess apply: {result.images} images, "
        f"manifest at {result.output / 'manifest.json'}"
    )
    return 0


def _preprocess_report(args: argparse.Namespace) -> int:
    try:
        result = run_report(
            args.index,
            args.root,
            args.output,
            seed=args.seed,
            samples=args.samples,
            split=args.split,
            level=args.level,
        )
    except PreprocessError as exc:
        print(f"htrbench preprocess report: {exc}", file=sys.stderr)
        return 1
    print(f"htrbench preprocess report: {result.images} images, report at {result.report}")
    return 0


def _benchmark(args: argparse.Namespace) -> int:
    if args.engine is not None and args.model != "paddleocr":
        print(
            "htrbench benchmark: --engine is only valid with --model paddleocr",
            file=sys.stderr,
        )
        return 1
    if args.input_shape is not None and args.model != "paddleocr":
        print(
            "htrbench benchmark: --input-shape is only valid with --model paddleocr",
            file=sys.stderr,
        )
        return 1
    if args.model_dir is not None and args.model != "paddleocr":
        print(
            "htrbench benchmark: --model-dir is only valid with --model paddleocr",
            file=sys.stderr,
        )
        return 1
    if args.model == "qwen":
        if (
            args.pipeline
            or args.det_checkpoint is not None
            or args.legacy
            or args.baseline is not None
            or args.paragraphs_per_page is not None
            or args.det_device is not None
        ):
            print(
                "htrbench benchmark: --pipeline, --det-checkpoint, --det-device, "
                "--legacy, --baseline and --paragraphs-per-page are not valid with "
                "--model qwen",
                file=sys.stderr,
            )
            return 1
        try:
            result: BenchmarkResult | trocr.BenchmarkResult | qwen.BenchmarkResult = (
                qwen.run_benchmark(
                    args.index,
                    args.root,
                    args.output,
                    level=args.level,
                    samples=args.samples,
                    seed=args.seed,
                    device=args.device,
                    cost_config=args.cost_config,
                    prompt=args.prompt if args.prompt is not None else "faithful",
                    resolution=(args.resolution if args.resolution is not None else "default"),
                    max_pixels=args.max_pixels,
                    allow_cpu=args.allow_cpu,
                    checkpoint=args.checkpoint or qwen.QWEN_CHECKPOINT,
                    split=args.split,
                    crops_per_page=args.crops_per_page,
                    samples_file=args.sample_file,
                    preprocess_variant=args.preprocess,
                )
            )
        except qwen.BenchmarkError as exc:
            print(f"htrbench benchmark: {exc}", file=sys.stderr)
            return 1
        print(
            f"htrbench benchmark: {result.images} images "
            f"({result.ok} ok, {result.errors} errors), "
            f"predictions.parquet and manifest.json at {result.output}"
        )
        return 0

    qwen_flags = [
        flag
        for flag, used in (
            ("--prompt", args.prompt is not None),
            ("--resolution", args.resolution is not None),
            ("--max-pixels", args.max_pixels is not None),
            ("--allow-cpu", args.allow_cpu),
        )
        if used
    ]
    if qwen_flags:
        print(
            f"htrbench benchmark: {', '.join(qwen_flags)} only valid with --model qwen",
            file=sys.stderr,
        )
        return 1

    if args.model == "paddleocr":
        if args.legacy:
            print(
                "htrbench benchmark: --legacy is only valid with --model trocr",
                file=sys.stderr,
            )
            return 1
        if args.baseline is not None:
            print(
                "htrbench benchmark: --baseline is only valid with --model trocr",
                file=sys.stderr,
            )
            return 1
        if args.det_device is not None:
            print(
                "htrbench benchmark: --det-device is only valid with --model trocr",
                file=sys.stderr,
            )
            return 1
        try:
            result = run_benchmark(
                args.index,
                args.root,
                args.output,
                level=args.level,
                samples=args.samples,
                seed=args.seed,
                device=args.device,
                cost_config=args.cost_config,
                pipeline=args.pipeline,
                det_checkpoint=args.det_checkpoint,
                checkpoint=args.checkpoint or _PADDLE_CHECKPOINT,
                split=args.split,
                crops_per_page=args.crops_per_page,
                paragraphs_per_page=args.paragraphs_per_page,
                samples_file=args.sample_file,
                engine=args.engine or DEFAULT_ENGINE,
                input_shape=(
                    tuple(args.input_shape) if args.input_shape is not None else DEFAULT_INPUT_SHAPE
                ),
                model_dir=args.model_dir,
                preprocess_variant=args.preprocess,
            )
        except BenchmarkError as exc:
            print(f"htrbench benchmark: {exc}", file=sys.stderr)
            return 1
    else:
        try:
            result = trocr.run_benchmark(
                args.index,
                args.root,
                args.output,
                level=args.level,
                samples=args.samples,
                seed=args.seed,
                device=args.device,
                cost_config=args.cost_config,
                legacy=args.legacy,
                baseline=args.baseline,
                pipeline=args.pipeline,
                det_checkpoint=args.det_checkpoint,
                det_device=args.det_device,
                checkpoint=args.checkpoint or trocr.TROCR_CHECKPOINT,
                split=args.split,
                crops_per_page=args.crops_per_page,
                paragraphs_per_page=args.paragraphs_per_page,
                samples_file=args.sample_file,
                preprocess_variant=args.preprocess,
            )
        except trocr.BenchmarkError as exc:
            print(f"htrbench benchmark: {exc}", file=sys.stderr)
            return 1
    print(
        f"htrbench benchmark: {result.images} images ({result.ok} ok, {result.errors} errors), "
        f"predictions.parquet and manifest.json at {result.output}"
    )
    return 0


def _paddle_parity(args: argparse.Namespace) -> int:
    try:
        result = run_parity(
            args.index,
            args.root,
            args.output,
            levels=tuple(args.levels),
            samples=args.samples,
            seed=args.seed,
            device=args.device,
            checkpoint=args.checkpoint,
        )
    except ParityError as exc:
        print(f"htrbench paddle-parity: {exc}", file=sys.stderr)
        return 1
    print(
        f"htrbench paddle-parity: {result.matched}/{result.total} matched, "
        f"report at {result.output / 'parity.json'}"
    )
    return 0 if result.matched == result.total else 1


def _paddle_long_lines(args: argparse.Namespace) -> int:
    try:
        result = run_long_lines(
            args.index,
            args.root,
            args.output,
            widths=tuple(args.widths),
            samples=args.samples,
            min_chars=args.min_chars,
            seed=args.seed,
            device=args.device,
            checkpoint=args.checkpoint,
        )
    except LongLineError as exc:
        print(f"htrbench paddle-long-lines: {exc}", file=sys.stderr)
        return 1
    print(
        f"htrbench paddle-long-lines: {result.samples} long lines across "
        f"{len(result.widths)} widths, report at {result.report}"
    )
    return 0


def _evaluate(args: argparse.Namespace) -> int:
    runs: dict[str, list[Path]] = {}
    for spec in args.run:
        model, separator, raw_path = spec.partition("=")
        if not separator or not model or not raw_path:
            print(
                f"htrbench evaluate: --run expects MODEL=PATH, got '{spec}'",
                file=sys.stderr,
            )
            return 1
        runs.setdefault(model, []).append(Path(raw_path))
    try:
        result = run_evaluate(
            runs,
            args.samples,
            args.output,
            seed=args.seed,
            resamples=args.resamples,
        )
    except EvaluateError as exc:
        print(f"htrbench evaluate: {exc}", file=sys.stderr)
        return 1
    print(
        f"htrbench evaluate: {result.models} models, {result.samples} samples, "
        f"manifest at {result.output / 'manifest.json'}, summary at {result.summary}"
    )
    return 0


def _appendix_aggregate(args: argparse.Namespace) -> int:
    runs: dict[str, list[Path]] = {}
    for spec in args.run:
        model, separator, raw_path = spec.partition("=")
        if not separator or not model or not raw_path:
            print(
                f"htrbench appendix aggregate: --run expects MODEL=PATH, got '{spec}'",
                file=sys.stderr,
            )
            return 1
        if model not in APPENDIX_MODELS:
            allowed = ", ".join(APPENDIX_MODELS)
            print(
                f"htrbench appendix aggregate: unknown model id '{model}'; "
                f"expected one of: {allowed}",
                file=sys.stderr,
            )
            return 1
        runs.setdefault(model, []).append(Path(raw_path))
    try:
        result = aggregate_appendix(
            runs,
            args.test_set,
            args.main_samples,
            args.page_samples,
            args.page_run,
            args.output,
            training_manifest=args.training_manifest,
            seed=args.seed,
            resamples=args.resamples,
        )
    except AppendixError as exc:
        print(f"htrbench appendix aggregate: {exc}", file=sys.stderr)
        return 1
    print(
        f"htrbench appendix aggregate: {result.models} models, {result.samples} samples, "
        f"manifest at {result.manifest}, summary at {result.summary}"
    )
    return 0


def _figures_build(args: argparse.Namespace) -> int:
    try:
        result = build_artifacts(args.catalog, args.results, args.output)
    except FiguresError as exc:
        print(f"htrbench figures build: {exc}", file=sys.stderr)
        return 1
    print(
        f"htrbench figures build: {result.figures} figures, {result.tables} tables, "
        f"manifest at {result.manifest}"
    )
    return 0


def _visuals_build(args: argparse.Namespace) -> int:
    try:
        result = build_visuals(
            args.dataset_root,
            args.results,
            args.output,
            samples_path=args.samples,
            page_samples_path=args.page_samples,
            seed=args.seed,
            license_policy=args.license_policy,
        )
    except VisualsError as exc:
        print(f"htrbench visuals build: {exc}", file=sys.stderr)
        return 1
    fallback_note = " (fallback sem imagens)" if result.fallback else ""
    print(
        f"htrbench visuals build: {result.figures} figures{fallback_note}, "
        f"manifest at {result.manifest}"
    )
    return 0


def _matrix_aggregate(args: argparse.Namespace) -> int:
    try:
        result = aggregate_matrix(
            args.preprocess_run,
            args.resolution_run,
            args.samples,
            args.output,
            seed=args.seed,
            resamples=args.resamples,
        )
    except MatrixError as exc:
        print(f"htrbench matrix aggregate: {exc}", file=sys.stderr)
        return 1
    print(
        f"htrbench matrix aggregate: {result.preprocessing_cells} preprocessing cells, "
        f"{result.resolution_cells} resolution cells, {result.samples} samples, "
        f"manifest at {result.manifest}"
    )
    return 0


def _check_config(args: argparse.Namespace) -> int:
    try:
        load_config(args.path)
    except ConfigError as exc:
        print(f"htrbench config check: {exc}", file=sys.stderr)
        return 1
    print(f"htrbench config check: OK ({args.path})")
    return 0
