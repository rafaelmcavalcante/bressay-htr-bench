"""Tests for the zero-shot v2 run matrix and batch driver (issue #50)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from htrbench.zero_shot_v2 import (
    PADDLE_CHECKPOINT,
    QWEN_4B_CHECKPOINT,
    QWEN_8B_CHECKPOINT,
    RUNS,
    TROCR_CHECKPOINT,
    RunSpec,
    build_command,
    is_complete,
    plan,
    run_dir,
    run_plan,
)


def spec(run_id: str) -> RunSpec:
    matches = [run for run in RUNS if run.run_id == run_id]
    assert len(matches) == 1, f"expected exactly one run {run_id!r}, got {matches!r}"
    return matches[0]


def test_plan_has_the_fifteen_expected_runs() -> None:
    assert len(RUNS) == 15
    assert len({run.run_id for run in RUNS}) == 15
    counts = {(run.model, run.level, run.device) for run in RUNS}
    assert len(counts) == 15

    assert {run.model for run in RUNS} == {"paddleocr", "trocr", "qwen-4b", "qwen-8b"}
    assert {(run.level, run.device) for run in RUNS if run.model == "paddleocr"} == {
        ("words", "cpu"),
        ("words", "gpu"),
        ("lines", "cpu"),
        ("lines", "gpu"),
        ("paragraphs", "cpu"),
        ("paragraphs", "gpu"),
    }
    assert {run.device for run in RUNS if run.model != "paddleocr"} == {"gpu"}


def test_pipeline_is_only_used_for_paddle_and_trocr_paragraphs() -> None:
    for run in RUNS:
        expected = run.level == "paragraphs" and run.model in ("paddleocr", "trocr")
        assert run.pipeline is expected, run.run_id


def test_checkpoints_are_pinned_per_model() -> None:
    assert {run.checkpoint for run in RUNS if run.model == "paddleocr"} == {PADDLE_CHECKPOINT}
    assert {run.checkpoint for run in RUNS if run.model == "trocr"} == {TROCR_CHECKPOINT}
    assert {run.checkpoint for run in RUNS if run.model == "qwen-4b"} == {QWEN_4B_CHECKPOINT}
    assert {run.checkpoint for run in RUNS if run.model == "qwen-8b"} == {QWEN_8B_CHECKPOINT}


def test_groups() -> None:
    assert len(plan("all")) == 15
    assert len(plan("paddle")) == 6
    assert len(plan("paddle-cpu")) == 3
    assert len(plan("paddle-gpu")) == 3
    assert len(plan("trocr")) == 3
    assert len(plan("qwen-4b")) == 3
    assert len(plan("qwen-8b")) == 3
    with pytest.raises(ValueError):
        plan("qwen")


def test_paddle_words_command_uses_the_isolated_env_and_the_decided_input_shape(
    tmp_path: Path,
) -> None:
    run = spec("zs-v2-paddleocr-words-cpu")
    command = build_command(tmp_path, run)

    assert command[0] == str(tmp_path / ".venv-paddle/bin/python")
    assert "--model" in command and command[command.index("--model") + 1] == "paddleocr"
    assert command[command.index("--engine") + 1] == "transformers"
    assert command[command.index("--input-shape") + 1 : command.index("--input-shape") + 4] == [
        "3",
        "48",
        "320",
    ]
    assert command[command.index("--checkpoint") + 1] == PADDLE_CHECKPOINT
    assert command[command.index("--sample-file") + 1] == "results/zero-shot/samples.jsonl"
    assert command[command.index("--output") + 1] == "results/zs-v2-paddleocr-words-cpu"
    assert "--pipeline" not in command


def test_paddle_paragraph_command_adds_pipeline() -> None:
    command = build_command(Path("/repo"), spec("zs-v2-paddleocr-paragraphs-gpu"))
    assert "--pipeline" in command


def test_trocr_paragraph_command_uses_the_paddle_env_for_the_detector() -> None:
    run = spec("zs-v2-trocr-paragraphs-gpu")
    command = build_command(Path("/repo"), run)
    assert command[0] == "/repo/.venv-paddle/bin/python", (
        "the TrOCR paragraph pipeline needs the isolated PaddleOCR detector"
    )
    assert command[command.index("--model") + 1] == "trocr"
    assert command[command.index("--checkpoint") + 1] == TROCR_CHECKPOINT
    assert "--pipeline" in command


def test_trocr_words_and_lines_keep_the_main_env() -> None:
    for run_id in ("zs-v2-trocr-words-gpu", "zs-v2-trocr-lines-gpu"):
        command = build_command(Path("/repo"), spec(run_id))
        assert command[0] == "/repo/.venv/bin/python"
        assert "--pipeline" not in command


def test_qwen_paragraph_command_does_not_use_pipeline() -> None:
    run = spec("zs-v2-qwen-4b-paragraphs-gpu")
    command = build_command(Path("/repo"), run)
    assert command[0] == "/repo/.venv/bin/python"
    assert command[command.index("--model") + 1] == "qwen"
    assert command[command.index("--checkpoint") + 1] == QWEN_4B_CHECKPOINT
    assert "--pipeline" not in command


def test_is_complete_requires_both_artifacts_and_a_zero_exit(tmp_path: Path) -> None:
    run = spec("zs-v2-trocr-lines-gpu")
    target = run_dir(tmp_path, run)
    target.mkdir(parents=True)
    assert not is_complete(tmp_path, run)

    (target / "manifest.json").write_text("{}", encoding="utf-8")
    (target / "predictions.parquet").write_text("x", encoding="utf-8")
    assert not is_complete(tmp_path, run)  # no run.exit yet

    (target / "run.exit").write_text("1\n", encoding="utf-8")
    assert not is_complete(tmp_path, run)

    (target / "run.exit").write_text("0\n", encoding="utf-8")
    assert is_complete(tmp_path, run)


def test_run_plan_skips_complete_runs_and_records_a_new_one(tmp_path: Path) -> None:
    done = spec("zs-v2-qwen-8b-words-gpu")
    done_target = run_dir(tmp_path, done)
    done_target.mkdir(parents=True)
    (done_target / "manifest.json").write_text("{}", encoding="utf-8")
    (done_target / "predictions.parquet").write_text("x", encoding="utf-8")
    (done_target / "run.exit").write_text("0\n", encoding="utf-8")

    new = spec("zs-v2-qwen-8b-lines-gpu")

    def fake_builder(repo: Path, run: RunSpec) -> list[str]:
        target = run_dir(repo, run)
        code = (
            "from pathlib import Path; "
            f"d = Path({str(target)!r}); d.mkdir(parents=True, exist_ok=True); "
            "(d / 'manifest.json').write_text('{}'); "
            "(d / 'predictions.parquet').write_text('x'); "
            "print('ok')"
        )
        return [sys.executable, "-c", code]

    messages: list[str] = []
    assert run_plan(tmp_path, (done, new), command_builder=fake_builder, log=messages.append) == 0

    assert any(message.startswith(f"skip {done.run_id}") for message in messages)
    assert is_complete(tmp_path, new)
    assert "ok" in (run_dir(tmp_path, new) / "run.log").read_text(encoding="utf-8")
    assert (run_dir(tmp_path, new) / "run.exit").read_text(encoding="utf-8").strip() == "0"
