"""Checks for the thin per-tool training notebooks and the ADR amendment (#39)."""

import re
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


# ---------------------------------------------------------------------------
# Issue #17: the melhor-esforço track in the qwen notebook and the docs
# ---------------------------------------------------------------------------


def vstack_block(text: str) -> str:
    """Return the first balanced ``mo.vstack(...)`` block in the notebook."""
    marker = "mo.vstack("
    start = text.index(marker) + len(marker) - 1
    depth = 0
    for position in range(start, len(text)):
        if text[position] == "(":
            depth += 1
        elif text[position] == ")":
            depth -= 1
            if depth == 0:
                return text[start : position + 1]
    raise AssertionError("mo.vstack block not found")


class TestQwenMelhorEsforcoNotebook:
    def test_branch_is_inside_the_parameter_vstack(self) -> None:
        text = NOTEBOOKS["qwen"].read_text(encoding="utf-8")

        assert "branch" in vstack_block(text), (
            "the branch control must be rendered in the mo.vstack of the parameters cell"
        )

    def test_track_offers_melhor_esforco_and_maps_the_new_config(self) -> None:
        text = NOTEBOOKS["qwen"].read_text(encoding="utf-8")

        track = re.search(r"track\s*=\s*mo\.ui\.dropdown\((.*?)\)", text, re.DOTALL)
        assert track is not None, "the track dropdown must exist"
        assert "controlada" in track.group(1)
        assert "melhor-esforco" in track.group(1)

        assert "configs/treino/qwen_8b_melhor_esforco.yaml" in text, (
            "the (model, track) mapping must point qwen-8b/melhor-esforco at the new config"
        )
        # The existing 4b/8b config paths are already asserted by
        # TestTrainingNotebooks and TestQwen8BFineTuneNotebook.

    def test_hf_token_setup_publicar_export_and_no_inline_execution(self) -> None:
        text = NOTEBOOKS["qwen"].read_text(encoding="utf-8")

        assert "/marimo/.env" in text, "HF_TOKEN must be loaded from /marimo/.env or Secrets"
        assert "HF_TOKEN" in text
        assert "3. Publicar export" in text
        assert "hf upload" in text, "publishing must run hf upload on results/<run_id>/export"
        assert "--repo-type model" in text
        # Inline training/metrics remain forbidden: already covered for all
        # notebooks by TestTrainingNotebooks.test_notebooks_do_not_train_or_score_inline.


class TestMelhorEsforcoDocs:
    def test_adr_0017_records_the_mix_selection_costs_and_protocol(self) -> None:
        path = REPO_ROOT / "docs" / "adr" / "0017-mistura-melhor-esforco.md"
        text = path.read_text(encoding="utf-8")
        lowered = text.lower()

        for figure in ("60.000", "35.439", "19.561", "5.000", "2.735"):
            assert figure in text, f"the ADR must record {figure}"
        assert "cer_macro" in lowered or "macro" in lowered, "macro-CER selection"
        for cost in ("412.2", "29.7", "4.19"):
            assert cost in text, f"the per-level cost convention must record {cost}"
        assert "446" in text, "the legacy 446 crops-per-page figure must appear"
        assert "12 h" in lowered or "12h" in lowered, "the molab session budget"
        assert "resume" in lowered or "retom" in lowered, "the resume protocol"

    def test_docs_record_the_mix_macro_costs_and_protocol(self) -> None:
        treino = (REPO_ROOT / "docs" / "treino-qwen.md").read_text(encoding="utf-8")
        lowered_treino = treino.lower()

        assert "qwen_8b_melhor_esforco.yaml" in treino
        assert "35.439" in treino and "2.735" in treino, "the mix and the unique paragraphs"
        assert "cer_macro" in lowered_treino or "macro" in lowered_treino
        for cost in ("412.2", "29.7", "4.19", "446"):
            assert cost in treino, f"treino-qwen.md must record the cost figure {cost}"

        molab = (REPO_ROOT / "docs" / "molab.md").read_text(encoding="utf-8")
        lowered_molab = molab.lower()
        assert "melhor-esforco" in molab
        assert "12 h" in lowered_molab or "12h" in lowered_molab
        assert "resume" in lowered_molab or "retom" in lowered_molab

        plano = (REPO_ROOT / "docs" / "plano.md").read_text(encoding="utf-8")
        assert "melhor-esforco" in plano or "qwen_8b_melhor_esforco" in plano

        context_md = (REPO_ROOT / "CONTEXT.md").read_text(encoding="utf-8")
        assert "melhor-esforco" in context_md or "35.439" in context_md
