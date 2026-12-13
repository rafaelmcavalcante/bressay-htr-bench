"""Checks for the thin per-tool training notebooks and the ADR amendment (#39)."""

from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS = {
    "paddle": REPO_ROOT / "notebooks" / "fine_tune_paddle.py",
    "trocr": REPO_ROOT / "notebooks" / "fine_tune_trocr.py",
    "qwen": REPO_ROOT / "notebooks" / "fine_tune_qwen.py",
}
CONFIGS = {
    "paddle": "configs/treino/paddle_rec.yaml",
    "trocr": "configs/treino/trocr.yaml",
    "qwen": "configs/treino/qwen_4b_lora.yaml",
}


@pytest.mark.parametrize("tool", sorted(NOTEBOOKS))
class TestTrainingNotebooks:
    def test_each_notebook_exists_and_is_a_marimo_app(self, tool: str) -> None:
        path = NOTEBOOKS[tool]
        text = path.read_text(encoding="utf-8")

        assert "import marimo" in text
        assert "app = marimo.App" in text
        assert "@app.cell" in text

    def test_each_notebook_calls_the_training_cli(self, tool: str) -> None:
        text = NOTEBOOKS[tool].read_text(encoding="utf-8")

        assert "-m" in text and "htrbench" in text and "train" in text
        assert CONFIGS[tool] in text
        assert "subprocess.Popen" in text
        assert "--resume" in text or "resume" in text
        assert "--force" in text or "force" in text

    def test_notebooks_do_not_train_or_score_inline(self, tool: str) -> None:
        text = NOTEBOOKS[tool].read_text(encoding="utf-8")

        assert "from htrbench.metrics" not in text
        assert "import htrbench.metrics" not in text
        assert "def train_epoch" not in text
        assert "optimizer.step" not in text
        assert "backward()" not in text


class TestPaddleFineTuneNotebook:
    def test_plots_the_run_history_without_scoring_it(self) -> None:
        text = NOTEBOOKS["paddle"].read_text(encoding="utf-8")

        assert "history.jsonl" in text
        assert "import altair as alt" in text
        assert "val_cer" in text
        assert "gpu_hours_cumulative" in text
        assert "nvidia-smi" in text

    def test_documents_the_artifacts_and_the_smoke_run(self) -> None:
        text = NOTEBOOKS["paddle"].read_text(encoding="utf-8")

        assert "manifest.json" in text
        assert "checkpoint" in text
        assert "export" in text
        assert "--max-steps" in text
        assert "--eval-samples" in text


class TestQwenFineTuneNotebook:
    def test_notebook_is_parameterized_by_model_track_and_vision(self) -> None:
        text = NOTEBOOKS["qwen"].read_text(encoding="utf-8")

        assert "model" in text and "track" in text and "vision" in text
        assert "qwen-4b" in text
        assert "controlada" in text
        assert "freeze_vit" in text and "lora_llm" in text
        assert "--vision" in text


class TestQwen8BFineTuneNotebook:
    def test_dropdown_offers_qwen_8b_with_config_download_and_weights(self) -> None:
        text = NOTEBOOKS["qwen"].read_text(encoding="utf-8")

        assert "qwen-8b" in text, "the model dropdown must offer qwen-8b"
        assert "configs/treino/qwen_4b_lora.yaml" in text
        assert "configs/treino/qwen_8b_lora.yaml" in text, (
            "the config path must be derived from the selected model"
        )
        assert "Qwen/Qwen3-VL-8B-Instruct" in text, "setup must download the 8B checkpoint"
        assert "qwen3-vl-8b-bressay-" in text, "the 8B weights URL uses track and vision"


def test_adr_0015_records_the_per_tool_training_notebooks() -> None:
    text = (REPO_ROOT / "docs" / "adr" / "0015-molab-pair.md").read_text(encoding="utf-8")

    assert "fine_tune_paddle.py" in text
    assert "fine_tune_trocr.py" in text
    assert "fine_tune_qwen.py" in text
    assert "history.jsonl" in text
    assert "run.exit" in text
