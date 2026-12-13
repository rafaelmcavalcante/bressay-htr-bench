"""Black-box tests for the Qwen 8B melhor-esforço mixed track (#17).

The ``QwenLoraTrainer`` orchestration is exercised with a fake runtime that
mirrors the mixed ``QwenRuntime`` protocol from the spec: ``validate`` returns
the overall mean loss plus the flat predictions and records ``last_validation``
with ``loss_by_level`` / ``predictions_by_level``; ``set_validation_details``
receives the trainer's per-level details before ``mark_best``. The real
``QwenRuntime`` is exercised with fakes for processor/model/torch exactly like
``tests/test_qwen_training.py`` (no torch, no transformers, no GPU).

Acceptance criteria mapped:

- macro-CER selection ignores a single-level win; ties break by macro accuracy;
- ``last_val_by_level`` / ``last_selection`` / ``last_selection_metric`` and the
  ``set_validation_details`` -> ``mark_best(epoch, accuracy_macro, cer_macro)``
  ordering;
- paragraph validation scores with ``paragraph=True``; words/lines do not;
- ``QwenRuntime.validate`` groups by level and generates with the per-level
  ``MAX_NEW_TOKENS`` caps (16/72/504);
- ``mark_best`` writes ``val_by_level``/``selection``/``selection_metric`` to
  ``checkpoint/best/best.json``;
- ``run_training`` exposes the per-level records in ``history.jsonl`` and the
  manifest ``training`` block and repeats the mix in ``data.mix``;
- ``model_card(mix=..., levels=...)`` declares the 60k mix and keeps the
  faithful prompt.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_qwen_training import checkpoint_runtime, make_recipe
from test_training import read_jsonl
from test_training_mix import build_level_index, write_mixed_config

LEVELS = ("words", "lines", "paragraphs")


# ---------------------------------------------------------------------------
# Fakes: per-level runtime, loss and validation model
# ---------------------------------------------------------------------------


class _LevelRuntime:
    """Fake runtime exposing the mixed ``last_validation`` protocol."""

    def __init__(self, epochs: dict[int, dict[str, dict]]) -> None:
        self.epochs = epochs
        self.events: list[str] = []
        self.best_marks: list[tuple[int, float, float]] = []
        self.details: list[dict] = []
        self.last_validation: dict | None = None

    def prepare(self) -> None:
        pass

    def train_epoch(self, epoch: int) -> float:
        return 0.5

    def validate(self, epoch: int) -> tuple[float, list[tuple[str, str]]]:
        per_level = self.epochs[epoch]
        loss_by_level = {level: float(info["loss"]) for level, info in per_level.items()}
        predictions_by_level = {level: list(info["pairs"]) for level, info in per_level.items()}
        self.last_validation = {
            "loss_by_level": loss_by_level,
            "predictions_by_level": predictions_by_level,
        }
        flat = [pair for level in LEVELS for pair in predictions_by_level.get(level, [])]
        mean_loss = sum(loss_by_level.values()) / len(loss_by_level)
        return mean_loss, flat

    def set_validation_details(self, val_by_level: dict, selection: dict) -> None:
        self.details.append({"val_by_level": val_by_level, "selection": selection})
        self.events.append("details")

    def mark_best(self, epoch: int, accuracy: float, cer: float) -> None:
        self.best_marks.append((epoch, accuracy, cer))
        self.events.append("mark_best")

    def best_metrics(self) -> tuple[float, float]:
        if not self.best_marks:
            return (-1.0, float("inf"))
        _, accuracy, cer = self.best_marks[-1]
        return accuracy, cer

    def best_epoch(self) -> int | None:
        return self.best_marks[-1][0] if self.best_marks else None

    def save_checkpoint(self, epoch: int) -> Path:
        return Path("checkpoint.json")

    def load_checkpoint(self, epoch: int | None) -> None:
        return None

    def export(self) -> Path:
        return Path("export")

    def gpu_hours(self) -> float:
        return 0.1

    def current_lr(self) -> float | None:
        return 0.0001

    def should_stop(self) -> bool:
        return False

    def describe(self) -> dict:
        return {"kind": "fake-levels"}


class _FakeLoss:
    def __init__(self, value: float) -> None:
        self.value = value

    def detach(self):
        return self

    def __float__(self) -> float:
        return self.value


def _level_metrics(epoch_info: dict) -> dict[str, dict[str, float]]:
    """Expected per-level CER/accuracy computed with htrbench.metrics.score."""
    from htrbench.metrics import score

    out: dict[str, dict[str, float]] = {}
    for level in LEVELS:
        pairs = epoch_info[level]["pairs"]
        paragraph = level == "paragraphs"
        scored = [
            score(reference, prediction, paragraph=paragraph) for reference, prediction in pairs
        ]
        out[level] = {
            "cer": sum(item.cer for item in scored) / len(scored),
            "accuracy": sum(item.em for item in scored) / len(scored),
        }
    return out


def _macro(level_metrics: dict, key: str) -> float:
    return sum(metrics[key] for metrics in level_metrics.values()) / len(level_metrics)


# ---------------------------------------------------------------------------
# 9. Macro-CER selection
# ---------------------------------------------------------------------------


class TestMacroSelection:
    def test_macro_cer_selection_ignores_a_single_level_win(self, tmp_path: Path) -> None:
        from htrbench.qwen_training import QwenLoraTrainer

        epochs = {
            1: {
                "words": {"loss": 0.2, "pairs": [("abcde", "abcdf")]},
                "lines": {"loss": 0.2, "pairs": [("abcd", "abxd")]},
                "paragraphs": {"loss": 0.2, "pairs": [("abcd", "abxx")]},
            },
            2: {
                "words": {"loss": 0.1, "pairs": [("abcde", "abcde")]},  # words improve...
                "lines": {"loss": 0.3, "pairs": [("abcd", "axxd")]},  # ...lines worsen
                "paragraphs": {"loss": 0.3, "pairs": [("abcd", "xxxx")]},  # ...paragraphs sink
            },
        }
        runtime = _LevelRuntime(epochs)
        trainer = QwenLoraTrainer(
            runtime=runtime,
            recipe=make_recipe(),
            model=None,
            base_checkpoint="Qwen/Qwen3-VL-8B-Instruct",
            output=tmp_path / "run",
            epochs=2,
            patience=2,
        )

        trainer.validate(1)
        trainer.validate(2)

        macro_1 = _macro(_level_metrics(epochs[1]), "cer")
        macro_2 = _macro(_level_metrics(epochs[2]), "cer")
        assert macro_2 > macro_1, "the epoch-2 macro CER must be worse than epoch 1"
        assert [mark[0] for mark in runtime.best_marks] == [1], (
            "the best epoch stays 1: a single-level win must not drive selection"
        )
        assert trainer.last_selection["cer_macro"] == pytest.approx(macro_2)
        assert len(runtime.details) == 1, "details are only pushed when the epoch wins"

    def test_macro_cer_tie_is_broken_by_macro_accuracy(self, tmp_path: Path) -> None:
        from htrbench.qwen_training import QwenLoraTrainer

        # Per-level CER means are identical across the two epochs (macro CER
        # tie), but epoch 2 makes lines/paragraphs exact while the words keep
        # the same mean CER with fewer exact pairs. The flat accuracy ties at
        # 0.6 and the flat CER gets WORSE, so today's flat accuracy/CER
        # selection keeps epoch 1; only the macro tie-break may crown epoch 2.
        words_1 = [("abcdefgh", "abcdefgh")] * 6 + [("abcdefgh", "xxxxefgh")] * 2
        words_2 = [("abcdefgh", "abcdefgh")] * 4 + [("abcdefgh", "xxxxxxgh")] * 4
        epochs = {
            1: {
                "words": {"loss": 0.2, "pairs": words_1},
                "lines": {"loss": 0.2, "pairs": [("abcdefgh", "xbcdefgh")]},
                "paragraphs": {"loss": 0.2, "pairs": [("abcdefgh", "xbcdefgh")]},
            },
            2: {
                "words": {"loss": 0.2, "pairs": words_2},
                "lines": {"loss": 0.2, "pairs": [("abcdefgh", "abcdefgh")]},
                "paragraphs": {"loss": 0.2, "pairs": [("abcdefgh", "abcdefgh")]},
            },
        }
        runtime = _LevelRuntime(epochs)
        trainer = QwenLoraTrainer(
            runtime=runtime,
            recipe=make_recipe(),
            model=None,
            base_checkpoint="Qwen/Qwen3-VL-8B-Instruct",
            output=tmp_path / "run",
            epochs=2,
            patience=2,
        )

        trainer.validate(1)
        trainer.validate(2)

        expected = {epoch: _level_metrics(info) for epoch, info in epochs.items()}
        macro_cer_1 = _macro(expected[1], "cer")
        macro_cer_2 = _macro(expected[2], "cer")
        assert macro_cer_1 == pytest.approx(macro_cer_2), "the macro CERs must tie"
        assert _macro(expected[2], "accuracy") > _macro(expected[1], "accuracy"), (
            "epoch 2 must have the higher macro accuracy to win the tie"
        )
        assert [mark[0] for mark in runtime.best_marks] == [1, 2], (
            "a tie on macro CER is broken by the higher macro accuracy"
        )
        accuracy_2 = _macro(expected[2], "accuracy")
        assert runtime.best_marks[-1][1] == pytest.approx(accuracy_2)


# ---------------------------------------------------------------------------
# 10. Per-level details exposed by the trainer
# ---------------------------------------------------------------------------


class TestTrainerLevelDetails:
    def test_last_val_by_level_selection_and_mark_best_ordering(self, tmp_path: Path) -> None:
        from htrbench.qwen_training import QwenLoraTrainer

        epoch_info = {
            "words": {"loss": 0.2, "pairs": [("abcde", "abcdf"), ("casa", "caxa")]},
            "lines": {"loss": 0.3, "pairs": [("abcd", "abxd")]},
            "paragraphs": {"loss": 0.4, "pairs": [("abcd", "abxx"), ("corpo", "corpo")]},
        }
        runtime = _LevelRuntime({1: epoch_info})
        trainer = QwenLoraTrainer(
            runtime=runtime,
            recipe=make_recipe(),
            model=None,
            base_checkpoint="Qwen/Qwen3-VL-8B-Instruct",
            output=tmp_path / "run",
            epochs=1,
            patience=1,
        )

        val_loss, predictions = trainer.validate(1)

        assert val_loss == pytest.approx(0.3)
        assert len(predictions) == 5, "the flat predictions are returned unchanged"

        expected = _level_metrics(epoch_info)
        assert set(trainer.last_val_by_level) == set(LEVELS)
        for level in LEVELS:
            block = trainer.last_val_by_level[level]
            assert block["loss"] == pytest.approx(epoch_info[level]["loss"])
            assert block["cer"] == pytest.approx(expected[level]["cer"])
            assert block["accuracy"] == pytest.approx(expected[level]["accuracy"])
            assert block["count"] == len(epoch_info[level]["pairs"])

        assert trainer.last_selection_metric == "cer_macro"
        assert trainer.last_selection == {
            "metric": "cer_macro",
            "cer_macro": pytest.approx(_macro(expected, "cer")),
            "accuracy_macro": pytest.approx(_macro(expected, "accuracy")),
        }

        assert runtime.events == ["details", "mark_best"], (
            "the runtime receives the details before mark_best is called"
        )
        assert runtime.details[0]["val_by_level"] == trainer.last_val_by_level
        assert runtime.details[0]["selection"] == trainer.last_selection
        accuracy_macro = _macro(expected, "accuracy")
        cer_macro = _macro(expected, "cer")
        assert runtime.best_marks == [(1, pytest.approx(accuracy_macro), pytest.approx(cer_macro))]


# ---------------------------------------------------------------------------
# 11. Paragraph validation scores with the paragraph rule
# ---------------------------------------------------------------------------


class TestParagraphValidationScoring:
    def test_paragraph_level_dehyphenates_and_word_line_levels_do_not(self, tmp_path: Path) -> None:
        from htrbench.qwen_training import QwenLoraTrainer

        pair = ("am-\nplamente", "amplamente")
        epoch_info = {level: {"loss": 0.2, "pairs": [pair]} for level in LEVELS}
        runtime = _LevelRuntime({1: epoch_info})
        trainer = QwenLoraTrainer(
            runtime=runtime,
            recipe=make_recipe(),
            model=None,
            base_checkpoint="Qwen/Qwen3-VL-8B-Instruct",
            output=tmp_path / "run",
            epochs=1,
            patience=1,
        )

        trainer.validate(1)

        assert trainer.last_val_by_level["paragraphs"]["accuracy"] == pytest.approx(1.0)
        assert trainer.last_val_by_level["paragraphs"]["cer"] == pytest.approx(0.0)
        for level in ("words", "lines"):
            assert trainer.last_val_by_level[level]["accuracy"] == pytest.approx(0.0), (
                f"{level} must not use the paragraph dehyphenation rule"
            )
            assert trainer.last_val_by_level[level]["cer"] > 0.0


# ---------------------------------------------------------------------------
# 12. QwenRuntime.validate: per-level grouping and generation caps
# ---------------------------------------------------------------------------


class _FakeIds:
    def __init__(self, ids) -> None:
        self.ids = list(ids)
        self.shape = [len(self.ids)]


class _Generated:
    def __getitem__(self, item):  # noqa: ARG002
        return object()


class _ValidationModel:
    def __init__(self, losses_by_label: dict[str, float]) -> None:
        self.losses_by_label = losses_by_label
        self.generate_calls: list[int] = []

    def eval(self) -> None:
        pass

    def train(self) -> None:
        pass

    def __call__(self, **kwargs):  # noqa: ANN003
        return SimpleNamespace(loss=_FakeLoss(self.losses_by_label[kwargs["ids"]]))

    def generate(self, **kwargs):  # noqa: ANN003
        self.generate_calls.append(kwargs["max_new_tokens"])
        return _Generated()


class _ValidationProcessor:
    def apply_chat_template(self, conversation, **kwargs):  # noqa: ANN001, ANN003
        return {"input_ids": [11, 22, 33], "mm_token_type_ids": [1, 1, 1]}

    def batch_decode(self, trimmed, skip_special_tokens=True):  # noqa: ANN001, ANN003
        return ["predição"]


class _ValidationTorch:
    class _NullCtx:
        def __enter__(self):
            return self

        def __exit__(self, *args):  # noqa: ANN002
            return False

    def no_grad(self):
        return self._NullCtx()

    def inference_mode(self):
        return self._NullCtx()


def validation_runtime(tmp_path: Path, losses_by_label: dict[str, float]):
    """A real QwenRuntime wired for validate() without torch/transformers."""
    from htrbench.qwen_training import QwenRuntime
    from htrbench.training import DataManifest, TrainingConfig

    entries = tuple(
        {"sample_id": f"s{index}", "label": label, "image": f"{index}.png", "level": level}
        for index, (level, label) in enumerate(
            (("words", "gato"), ("lines", "linha um"), ("paragraphs", "parágrafo"))
        )
    )
    data = DataManifest(
        samples_path=tmp_path / "samples.jsonl",
        manifest_path=None,
        entries=entries,
        sha256="data-sha",
        seed=42,
        split="training",
        level="lines",
        count=len(entries),
        max_label_length=12,
        root=None,
        label_cleanup={},
        validation_entries=entries,
        validation_count=len(entries),
    )
    config = TrainingConfig(
        path=tmp_path / "config.yaml",
        sha256="config-sha",
        model="qwen",
        base_checkpoint="Qwen/Qwen3-VL-8B-Instruct",
        data={"seed": 42},
        training={"method": "lora", "epochs": 2, "learning_rate": 0.0001},
        export={},
        raw={},
    )
    runtime = QwenRuntime(
        config=config,
        data=data,
        root=tmp_path,
        output=tmp_path / "run",
        device="cpu",
        recipe=make_recipe(),
        epochs=2,
    )
    runtime._prepared = True
    runtime.model = _ValidationModel(losses_by_label)
    runtime._processor = _ValidationProcessor()
    runtime._torch = _ValidationTorch()
    runtime._prepare_image = lambda entry: None

    def fake_to_tensors(batch, labels=None):
        tensors = dict(batch)
        if "input_ids" in tensors:
            tensors["input_ids"] = _FakeIds(tensors["input_ids"])
        return tensors

    runtime._to_tensors = fake_to_tensors
    return runtime


class TestQwenRuntimeMixedValidation:
    def test_validate_groups_by_level_and_uses_the_per_level_generation_caps(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        from htrbench import qwen_training

        losses = {"gato": 0.1, "linha um": 0.2, "parágrafo": 0.3}
        runtime = validation_runtime(tmp_path, losses)
        monkeypatch.setattr(
            qwen_training,
            "build_batch_lists",
            lambda processor, image, prompt, label, **kwargs: ({"ids": label}, [1]),
        )

        mean_loss, predictions = runtime.validate(1)

        assert mean_loss == pytest.approx(0.2)
        assert [pair[0] for pair in predictions] == ["gato", "linha um", "parágrafo"]

        assert runtime.model.generate_calls == [16, 72, 504], (
            "generation must use MAX_NEW_TOKENS per level: words 16, lines 72, paragraphs 504"
        )
        assert runtime.last_validation["loss_by_level"] == {
            "words": pytest.approx(0.1),
            "lines": pytest.approx(0.2),
            "paragraphs": pytest.approx(0.3),
        }
        assert {
            level: [pair[0] for pair in pairs]
            for level, pairs in runtime.last_validation["predictions_by_level"].items()
        } == {"words": ["gato"], "lines": ["linha um"], "paragraphs": ["parágrafo"]}


# ---------------------------------------------------------------------------
# 13. mark_best writes the per-level details to best.json
# ---------------------------------------------------------------------------


class TestMarkBest:
    def test_best_json_records_val_by_level_selection_and_metric(self, tmp_path: Path) -> None:
        runtime = checkpoint_runtime(tmp_path)
        val_by_level = {
            "words": {"loss": 0.1, "cer": 0.2, "accuracy": 0.9, "count": 4},
            "lines": {"loss": 0.2, "cer": 0.3, "accuracy": 0.8, "count": 2},
            "paragraphs": {"loss": 0.3, "cer": 0.4, "accuracy": 0.7, "count": 1},
        }
        selection = {"metric": "cer_macro", "cer_macro": 0.3, "accuracy_macro": 0.8}

        runtime.set_validation_details(val_by_level, selection)
        runtime.mark_best(2, 0.8, 0.3)

        payload = json.loads(
            (runtime.output / "checkpoint" / "best" / "best.json").read_text(encoding="utf-8")
        )
        assert payload["epoch"] == 2
        assert payload["accuracy"] == pytest.approx(0.8)
        assert payload["val_cer"] == pytest.approx(0.3)
        assert payload["val_by_level"] == val_by_level
        assert payload["selection"] == selection
        assert payload["selection_metric"] == "cer_macro"


# ---------------------------------------------------------------------------
# 14. run_training history and manifest expose the per-level records
# ---------------------------------------------------------------------------


class _MixedRecordingTrainer:
    """Fake trainer exposing the per-level attributes run_training reads."""

    def __init__(self, output: Path) -> None:
        self.output = output
        self.last_train_loss_by_level = {"words": 0.5, "lines": 0.4, "paragraphs": 0.3}
        self.last_val_by_level = {
            "words": {"loss": 0.2, "cer": 0.1, "accuracy": 0.9, "count": 1},
            "lines": {"loss": 0.3, "cer": 0.2, "accuracy": 0.8, "count": 1},
            "paragraphs": {"loss": 0.4, "cer": 0.3, "accuracy": 0.7, "count": 1},
        }
        self.last_selection = {"metric": "cer_macro", "cer_macro": 0.2, "accuracy_macro": 0.8}
        self.last_selection_metric = "cer_macro"

    def train_epoch(self, epoch: int) -> float:
        return 0.4

    def validate(self, epoch: int) -> tuple[float, list[tuple[str, str]]]:
        return 0.3, [("abc", "abd")]

    def save_checkpoint(self, epoch: int) -> Path:
        path = self.output / "checkpoint"
        path.mkdir(parents=True, exist_ok=True)
        (path / "last.json").write_text("{}", encoding="utf-8")
        return path / "last.json"

    def load_checkpoint(self, epoch: int | None) -> None:
        return None

    def export(self) -> Path:
        target = self.output / "export"
        target.mkdir(parents=True, exist_ok=True)
        (target / "model.json").write_text("{}", encoding="utf-8")
        return target

    def gpu_hours(self) -> float:
        return 0.0

    def current_lr(self) -> float | None:
        return 0.0001

    def should_stop(self) -> bool:
        return False

    def describe(self) -> dict:
        return {"kind": "fake-mixed"}


class TestRunTrainingMixedHistory:
    def test_history_and_manifest_record_the_per_level_details_and_mix(
        self, tmp_path: Path
    ) -> None:
        from htrbench.training import run_training

        mix = {"words": 2, "lines": 2, "paragraphs": 1}
        index = build_level_index(
            tmp_path,
            counts=mix,
            validation_counts={"words": 1, "lines": 1, "paragraphs": 1},
        )
        config = write_mixed_config(tmp_path, data={"samples": 5, "mix": mix})
        output = tmp_path / "run"

        run_training(
            config,
            output,
            index_path=index,
            root=tmp_path / "bressay",
            smoke=True,
            smoke_steps=1,
            device="cpu",
            trainer_factory=lambda *args: _MixedRecordingTrainer(output),
        )

        trainer = _MixedRecordingTrainer(output)
        rows = read_jsonl(output / "history.jsonl")
        assert [row["epoch"] for row in rows] == [1]
        for record in rows:
            assert record["train_loss_by_level"] == trainer.last_train_loss_by_level
            assert record["val_by_level"] == trainer.last_val_by_level
            assert record["selection"] == trainer.last_selection
            assert record["selection_metric"] == "cer_macro"

        manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["training"]["val_by_level"] == trainer.last_val_by_level
        assert manifest["training"]["selection"] == trainer.last_selection
        assert manifest["training"]["selection_metric"] == "cer_macro"
        assert manifest["data"]["mix"] == mix
        assert set(manifest["data"]["levels"]) == set(LEVELS)


# ---------------------------------------------------------------------------
# 15. model_card for the mixed run
# ---------------------------------------------------------------------------


class TestModelCardMixed:
    def test_declares_the_60k_mix_paragraph_repetition_and_per_level_validation(self) -> None:
        from htrbench.qwen_training import model_card

        text = model_card(
            recipe=make_recipe(),
            base_checkpoint="Qwen/Qwen3-VL-8B-Instruct",
            samples=60000,
            validation_samples=640,
            data_sha256="abc123def",
            best_epoch=2,
            best_accuracy=0.42,
            best_cer=0.17,
            mix={"words": 35439, "lines": 19561, "paragraphs": 5000},
            levels={
                "words": {"unique": 35439, "repeat": 1.0},
                "lines": {"unique": 19561, "repeat": 1.0},
                "paragraphs": {"unique": 2735, "repeat": 5000 / 2735},
            },
        )

        def has_any(*variants: str) -> bool:
            return any(variant in text for variant in variants)

        assert has_any("60.000", "60000"), "the total must be declared"
        assert has_any("35.439", "35439"), "words"
        assert has_any("19.561", "19561"), "lines"
        assert has_any("5.000", "5000"), "paragraphs"
        assert has_any("2.735", "2735"), "unique paragraphs"
        assert has_any("1,83", "1.83"), "paragraph repetition factor"
        assert "256" in text and "128" in text, "the per-level validation counts"
        assert "freeze_vit" in text
        assert "Transcreva fielmente" in text, "the faithful eval prompt must be preserved"
