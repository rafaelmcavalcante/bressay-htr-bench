"""Black-box tests for the real Qwen3-VL LoRA backend and the vision ablation (#15).

The module ``htrbench.qwen_training`` is exercised through its public seam:
``load_lora_recipe`` on the versioned config, the pure prompt-mask helpers
(``compute_labels``, ``build_batch_lists``, ``prompt_for_sample``), the
``QwenLoraTrainer`` orchestration and its ``describe`` contract with fake
runtimes/models, and the ``run_training`` wiring that selects the qwen backend
and forwards ``vision``. The CLI, notebook and docs contracts are checked the
same way as ``tests/test_training.py`` and ``tests/test_training_notebooks.py``
(subprocess + text assertions).

No model download, no GPU and no ``transformers``/``torch``/``peft`` import:
the processor is a fake object, the model is a fake PEFT model exposing
``named_parameters``, and the runtime mirrors the Paddle runtime protocol
(``tests/test_paddle_training.py``). Every test fails at HEAD because the
module/config/docs do not exist yet or because the new behavior is absent.

The ``QwenLoraTrainer`` constructor mirrors ``PaddleRecognizerTrainer`` plus
the qwen-specific pieces it needs to build the frozen ``describe()`` contract:
``recipe`` (lora/vision/resolution), ``model`` (trainable parameters) and
``base_checkpoint``; the runtime provides the best-checkpoint tracking and
training facts exactly like the Paddle runtime protocol.
"""

import dataclasses
import json
import types
from pathlib import Path

import numpy as np
import pytest
from test_cli import run_module
from test_paddle_training import _RecordingTrainer
from test_training import build_index, write_training_config

REPO_ROOT = Path(__file__).resolve().parent.parent
QWEN_LORA_CONFIG = REPO_ROOT / "configs" / "treino" / "qwen_4b_lora.yaml"
DOCS_RECIPE = REPO_ROOT / "docs" / "treino-qwen.md"
NOTEBOOK = REPO_ROOT / "notebooks" / "fine_tune_qwen.py"

QWEN_BASE_CHECKPOINT = "Qwen/Qwen3-VL-4B-Instruct"
TARGET_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

RECIPE_FIELDS = {
    "r",
    "alpha",
    "dropout",
    "target_modules",
    "learning_rate",
    "scheduler",
    "warmup_ratio",
    "epochs",
    "batch_size",
    "gradient_accumulation_steps",
    "precision",
    "weight_decay",
    "max_gradient_norm",
    "vision",
    "freeze_vit",
    "vit_learning_rate",
    "min_pixels",
    "max_pixels",
    "resolution",
    "prompts",
    "eval_prompt",
    "max_target_length",
    "early_stopping_patience",
    "gradient_checkpointing",
    "max_new_tokens",
}

# One docs row per hyperparameter, in the `valor | fonte | motivo` format.
DOCS_HYPERPARAMETERS = (
    "r",
    "alpha",
    "módulos-alvo",
    "lr",
    "scheduler",
    "warmup",
    "épocas",
    "freeze_vit",
    "resolução",
    "batch",
)


def make_recipe(**overrides: object):
    """Build the agreed default LoRA recipe (freeze_vit track) for tests."""
    from htrbench.qwen_training import LoraRecipe

    values: dict = {
        "r": 16,
        "alpha": 32,
        "dropout": 0.05,
        "target_modules": TARGET_MODULES,
        "learning_rate": 0.0001,
        "scheduler": "cosine",
        "warmup_ratio": 0.05,
        "epochs": 2,
        "batch_size": 1,
        "gradient_accumulation_steps": 8,
        "precision": "bf16",
        "weight_decay": 0.0,
        "max_gradient_norm": 1.0,
        "vision": "freeze_vit",
        "freeze_vit": True,
        "vit_learning_rate": 0.000001,
        "min_pixels": 1024,
        "max_pixels": 16777216,
        "resolution": "default",
        "prompts": ("faithful", "simple", "strict"),
        "eval_prompt": "faithful",
        "max_target_length": 512,
        "early_stopping_patience": 1,
        "gradient_checkpointing": True,
        "max_new_tokens": 72,
    }
    values.update(overrides)
    return LoraRecipe(**values)


def load_versioned_qwen_config():
    from htrbench.training import load_training_config

    assert QWEN_LORA_CONFIG.is_file(), f"missing versioned LoRA config: {QWEN_LORA_CONFIG}"
    return load_training_config(QWEN_LORA_CONFIG)


# ---------------------------------------------------------------------------
# Fakes: processor, PEFT model and qwen runtime
# ---------------------------------------------------------------------------


class FakeProcessor:
    """Fake Qwen processor: two ``apply_chat_template`` calls, prompt first.

    The generation-prompt call returns flat ids; the training call returns
    nested ids so that flattening is observable.
    """

    def __init__(self, *, full_ids: list[int] | None = None) -> None:
        self.calls: list[tuple[object, dict]] = []
        self.full_ids = full_ids if full_ids is not None else [11, 22, 33, 44, 55]

    def apply_chat_template(self, conversation, **kwargs):
        self.calls.append((conversation, dict(kwargs)))
        if kwargs.get("add_generation_prompt"):
            ids = [11, 22, 33]
        else:
            ids = self.full_ids
        return {
            "input_ids": ids if kwargs.get("add_generation_prompt") else [list(ids)],
            "token_type_ids": [0] * len(ids),
            "mm_token_type_ids": [1] * len(ids),
        }


class FakeParam:
    def __init__(self, numel: int, trainable: bool) -> None:
        self.numel = numel
        self.requires_grad = trainable


class FakePeftModel:
    """Fake PEFT model: one frozen ViT parameter and two trainable LLM ones."""

    def __init__(self) -> None:
        self._params = [
            ("visual.blocks.0.attn.qkv.weight", FakeParam(1000, False)),
            ("model.layers.0.self_attn.q_proj.weight", FakeParam(500, True)),
            ("model.layers.0.self_attn.k_proj.weight", FakeParam(300, True)),
        ]
        self.trainable_names = [name for name, param in self._params if param.requires_grad]
        self.trainable_parameters = 800
        self.total_parameters = 1800

    def named_parameters(self):
        yield from self._params


class FakeQwenRuntime:
    """Fake runtime mirroring the Paddle runtime protocol (no ``describe``)."""

    def __init__(self, predictions_per_epoch: dict[int, list[tuple[str, str]]]) -> None:
        self.predictions_per_epoch = predictions_per_epoch
        self.best_marks: list[tuple[int, float, float]] = []
        self.saved: list[int] = []
        self.loaded: list[int | None] = []
        self.prepared = 0

    def prepare(self) -> None:
        self.prepared += 1

    def train_epoch(self, epoch: int) -> float:
        self.prepare()
        return 1.0 / epoch

    def validate(self, epoch: int):  # noqa: ANN201
        return 0.5, list(self.predictions_per_epoch[epoch])

    def mark_best(self, epoch: int, accuracy: float, cer: float) -> None:
        self.best_marks.append((epoch, accuracy, cer))

    def best_metrics(self) -> tuple[float, float]:
        if not self.best_marks:
            return (-1.0, float("inf"))
        _, accuracy, cer = self.best_marks[-1]
        return accuracy, cer

    def best_epoch(self) -> int | None:
        return getattr(self, "best_epoch_value", None)

    def save_checkpoint(self, epoch: int) -> Path:
        self.saved.append(epoch)
        return Path(f"checkpoint-{epoch}.json")

    def load_checkpoint(self, epoch: int | None) -> None:
        self.loaded.append(epoch)

    def export(self) -> Path:
        return Path("export")

    def gpu_hours(self) -> float:
        return 0.1

    def current_lr(self) -> float | None:
        return 0.0001


# ---------------------------------------------------------------------------
# Public surface
# ---------------------------------------------------------------------------


class TestPublicSurface:
    def test_exposes_the_frozen_constants(self) -> None:
        from htrbench.qwen_training import DEFAULT_PROMPTS, DEFAULT_VISION, VISION_MODES

        assert VISION_MODES == ("freeze_vit", "lora_llm")
        assert DEFAULT_VISION == "freeze_vit"
        assert DEFAULT_PROMPTS == ("faithful", "simple", "strict")

    def test_qwen_training_error_extends_the_harness_error(self) -> None:
        from htrbench.qwen_training import QwenTrainingError
        from htrbench.training import TrainingError

        assert issubclass(QwenTrainingError, TrainingError)

    def test_lora_recipe_is_frozen_with_the_agreed_fields(self) -> None:
        from htrbench.qwen_training import LoraRecipe

        assert dataclasses.is_dataclass(LoraRecipe)
        assert {field.name for field in dataclasses.fields(LoraRecipe)} == RECIPE_FIELDS
        recipe = make_recipe()
        with pytest.raises(dataclasses.FrozenInstanceError):
            recipe.r = 32  # type: ignore[misc]


# ---------------------------------------------------------------------------
# 1 + 2. Versioned config and the resolved LoRA recipe
# ---------------------------------------------------------------------------


class TestLoraRecipe:
    def test_versioned_config_declares_the_qwen_ablation(self) -> None:
        config = load_versioned_qwen_config()

        assert config.model == "qwen"
        assert config.base_checkpoint == QWEN_BASE_CHECKPOINT
        assert config.raw["task"] == "recognition"
        assert config.raw["track"] == "controlada"
        assert config.data["split"] == "training"
        assert config.data["level"] == "lines"
        assert config.data["seed"] == 42
        assert config.data["validation_split"] == "validation"
        assert config.export["format"] == "save_pretrained"

    def test_recipe_resolves_the_default_and_ablation_vision(self) -> None:
        from htrbench.qwen_training import canonical_vision, load_lora_recipe

        config = load_versioned_qwen_config()

        recipe = load_lora_recipe(config)
        assert recipe.vision == "freeze_vit"
        assert recipe.freeze_vit is True

        ablation = load_lora_recipe(config, "lora_llm")
        assert ablation.vision == "lora_llm"
        assert ablation.freeze_vit is False

        assert canonical_vision(None) == "freeze_vit"
        assert canonical_vision("lora_llm") == "lora_llm"

    def test_unknown_vision_is_rejected_naming_both_modes(self) -> None:
        from htrbench.qwen_training import QwenTrainingError, load_lora_recipe

        config = load_versioned_qwen_config()

        with pytest.raises(QwenTrainingError) as excinfo:
            load_lora_recipe(config, "bogus")

        message = str(excinfo.value)
        assert "freeze_vit" in message
        assert "lora_llm" in message

    def test_recipe_values_match_the_versioned_yaml(self) -> None:
        from htrbench.qwen_training import load_lora_recipe

        config = load_versioned_qwen_config()
        recipe = load_lora_recipe(config)

        assert recipe.r == 16 == config.training["lora_r"]
        assert recipe.alpha == 32 == config.training["lora_alpha"]
        assert recipe.dropout == 0.05
        # target_modules is always the LLM list, never the ViT.
        assert recipe.target_modules == TARGET_MODULES
        assert "visual" not in " ".join(recipe.target_modules)
        assert recipe.learning_rate == config.training["learning_rate"] == 0.0001
        assert recipe.scheduler == "cosine"
        assert recipe.warmup_ratio == 0.05
        assert recipe.epochs == 2
        assert recipe.batch_size == 1
        assert recipe.gradient_accumulation_steps == 8
        assert recipe.precision == "bf16"
        assert recipe.weight_decay == 0.0
        assert recipe.max_gradient_norm == 1.0
        assert recipe.vision == config.training["vision"] == "freeze_vit"
        assert recipe.freeze_vit is True
        assert recipe.vit_learning_rate == 0.000001
        assert (recipe.min_pixels, recipe.max_pixels) == (1024, 16777216)
        assert recipe.resolution == "default"
        assert recipe.prompts == ("faithful", "simple", "strict")
        assert recipe.eval_prompt == "faithful"
        assert recipe.max_target_length == 512
        assert recipe.early_stopping_patience == 1
        assert recipe.gradient_checkpointing is True
        assert recipe.max_new_tokens == 72


# ---------------------------------------------------------------------------
# 3. Prompt mask: the loss must ignore the prompt tokens
# ---------------------------------------------------------------------------


class TestPromptMask:
    def test_compute_labels_masks_the_prompt_and_supervises_the_answer(self) -> None:
        from htrbench.qwen_training import compute_labels

        assert compute_labels([11, 22, 33], [11, 22, 33, 44, 55]) == [-100, -100, -100, 44, 55]
        assert compute_labels([7], [7, 9]) == [-100, 9]

    def test_compute_labels_rejects_inputs_that_break_the_mask(self) -> None:
        from htrbench.qwen_training import QwenTrainingError, compute_labels

        with pytest.raises(QwenTrainingError) as excinfo:
            compute_labels([], [1, 2])
        assert "prompt" in str(excinfo.value).lower()

        with pytest.raises(QwenTrainingError):
            compute_labels([1, 2], [1, 2])  # no assistant tokens to supervise

        with pytest.raises(QwenTrainingError):
            compute_labels([1, 2], [2, 1, 3])  # prompt is not a prefix


# ---------------------------------------------------------------------------
# 4. build_batch_lists with a fake processor
# ---------------------------------------------------------------------------


class TestBuildBatchLists:
    def test_builds_masked_labels_and_drops_token_type_ids(self) -> None:
        from htrbench.qwen_training import build_batch_lists

        image = np.zeros((8, 8, 3), dtype=np.uint8)
        processor = FakeProcessor()

        batch, labels = build_batch_lists(
            processor,
            image,
            "transcreva",
            "olá",
            min_pixels=1024,
            max_pixels=16777216,
        )

        assert labels == [-100, -100, -100, 44, 55]
        assert "token_type_ids" not in batch, "token_type_ids must be dropped from the batch"
        assert "mm_token_type_ids" in batch

        assert len(processor.calls) == 2
        prompt_conv, prompt_kwargs = processor.calls[0]
        full_conv, full_kwargs = processor.calls[1]
        assert prompt_kwargs["add_generation_prompt"] is True
        assert full_kwargs["add_generation_prompt"] is False
        for kwargs in (prompt_kwargs, full_kwargs):
            assert kwargs["tokenize"] is True
            assert kwargs["return_dict"] is True
            assert kwargs["return_tensors"] is None

        assert [message["role"] for message in full_conv] == ["user", "assistant"]
        user_parts = full_conv[0]["content"]
        image_parts = [part for part in user_parts if part.get("type") == "image"]
        assert image_parts and image_parts[0]["image"] is image
        text_parts = [part for part in user_parts if part.get("type") == "text"]
        assert any(part["text"] == "transcreva" for part in text_parts)
        assistant = json.dumps(full_conv[-1], ensure_ascii=False, default=str)
        assert "olá" in assistant

    def test_rejects_a_full_sequence_that_does_not_start_with_the_prompt(self) -> None:
        from htrbench.qwen_training import QwenTrainingError, build_batch_lists

        image = np.zeros((8, 8, 3), dtype=np.uint8)
        processor = FakeProcessor(full_ids=[99, 88, 77])

        with pytest.raises(QwenTrainingError):
            build_batch_lists(
                processor,
                image,
                "transcreva",
                "olá",
                min_pixels=1024,
                max_pixels=16777216,
            )


# ---------------------------------------------------------------------------
# 5. Deterministic prompt rotation
# ---------------------------------------------------------------------------


class TestPromptSelection:
    def test_prompt_for_sample_is_deterministic_and_configured(self) -> None:
        from htrbench.qwen_training import DEFAULT_PROMPTS, prompt_for_sample

        prompts = ("faithful", "simple", "strict")

        selected = prompt_for_sample("train-001-L01", prompts)
        assert selected in prompts
        assert prompt_for_sample("train-001-L01", prompts) == selected

        rotated = {prompt_for_sample(f"sample-{i}", prompts) for i in range(12)}
        assert len(rotated) >= 2, "the rotation must use more than one configured prompt"

        assert prompt_for_sample("train-001-L01") in DEFAULT_PROMPTS


# ---------------------------------------------------------------------------
# 6. Trainer orchestration: best epoch by CER and patience
# ---------------------------------------------------------------------------


class TestQwenLoraTrainerOrchestration:
    def test_picks_the_best_epoch_by_cer_and_honors_patience(self, tmp_path: Path) -> None:
        from htrbench.qwen_training import QwenLoraTrainer

        runtime = FakeQwenRuntime(
            {
                1: [("abc", "xyz")],  # cer 1.0
                2: [("abc", "abd")],  # cer 1/3 -> best
                3: [("abc", "abd")],
                4: [("abc", "abd")],
            }
        )
        trainer = QwenLoraTrainer(
            runtime=runtime,
            recipe=make_recipe(),
            model=FakePeftModel(),
            base_checkpoint=QWEN_BASE_CHECKPOINT,
            output=tmp_path / "run",
            epochs=10,
            patience=2,
        )

        trainer.validate(1)
        trainer.validate(2)
        trainer.validate(3)
        assert trainer.should_stop() is False

        trainer.validate(4)
        assert trainer.should_stop() is True

        assert [mark[0] for mark in runtime.best_marks] == [1, 2]
        assert runtime.best_marks[-1][1] == 0.0  # accuracy ties; CER breaks the tie
        assert runtime.best_marks[-1][2] == pytest.approx(1 / 3)


# ---------------------------------------------------------------------------
# 7. describe(): the frozen manifest contract
# ---------------------------------------------------------------------------


class TestDescribeContract:
    def test_describe_records_lora_vision_trainable_and_best(self, tmp_path: Path) -> None:
        from htrbench.qwen_training import QwenLoraTrainer

        runtime = FakeQwenRuntime({2: [("abc", "abd")]})
        model = FakePeftModel()
        trainer = QwenLoraTrainer(
            runtime=runtime,
            recipe=make_recipe(),
            model=model,
            base_checkpoint=QWEN_BASE_CHECKPOINT,
            output=tmp_path / "run",
            epochs=2,
            patience=1,
        )
        trainer.validate(2)

        described = trainer.describe()

        assert described["kind"] == "qwen3-vl-lora"
        assert described["base_checkpoint"] == QWEN_BASE_CHECKPOINT

        lora = described["lora"]
        assert lora["r"] == 16
        assert lora["alpha"] == 32
        assert lora["dropout"] == 0.05
        assert lora["target_modules"] == list(TARGET_MODULES)
        assert lora["learning_rate"] == 0.0001
        assert lora["scheduler"] == "cosine"
        assert lora["warmup_ratio"] == 0.05
        assert lora["epochs"] == 2

        assert described["vision"] == {
            "mode": "freeze_vit",
            "freeze_vit": True,
            "vit_learning_rate": 0.000001,
        }

        trainable = described["trainable"]
        assert trainable["modules"] == model.trainable_names
        assert trainable["parameters"] == model.trainable_parameters
        assert trainable["total_parameters"] == model.total_parameters
        assert trainable["fraction"] == pytest.approx(
            model.trainable_parameters / model.total_parameters
        )

        assert described["best"] == {
            "epoch": 2,
            "val_cer": pytest.approx(1 / 3),
            "val_accuracy": 0.0,
        }

        assert described["resolution"] == {
            "level": "default",
            "min_pixels": 1024,
            "max_pixels": 16777216,
        }
        assert described["precision"] == "bf16"
        assert described["batch_size"] == 1
        assert described["gradient_accumulation_steps"] == 8


# ---------------------------------------------------------------------------
# 8. run_training wiring: validation split requirement and vision forwarding
# ---------------------------------------------------------------------------


class TestRunTrainingQwenWiring:
    def test_requires_the_validation_split_for_qwen(self, tmp_path: Path) -> None:
        from htrbench.training import TrainingError, run_training

        index_path, root, _ = build_index(tmp_path)
        config = write_training_config(
            tmp_path,
            model="qwen",
            base_checkpoint=QWEN_BASE_CHECKPOINT,
            training={"method": "lora", "epochs": 1, "learning_rate": 0.0001},
            data={"validation_samples": 0},
        )

        with pytest.raises(TrainingError) as excinfo:
            run_training(
                config,
                tmp_path / "run",
                index_path=index_path,
                root=root,
                smoke=False,
                device="cpu",
            )

        assert "validation" in str(excinfo.value).lower()

    def test_selects_the_qwen_backend_and_forwards_vision(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        from htrbench import qwen_training
        from htrbench.training import run_training

        index_path, root, _ = build_index(tmp_path)
        config = write_training_config(
            tmp_path,
            model="qwen",
            base_checkpoint=QWEN_BASE_CHECKPOINT,
            training={"method": "lora", "epochs": 1, "learning_rate": 0.0001},
        )
        seen: dict = {}

        def factory(
            config_obj, data, root_obj, out, device, *, vision=None, epochs=None, max_steps=None
        ):
            seen["vision"] = vision
            seen["epochs"] = epochs
            seen["max_steps"] = max_steps
            return _RecordingTrainer(out)

        monkeypatch.setattr(qwen_training, "build_qwen_trainer", factory)

        output = tmp_path / "run"
        result = run_training(
            config,
            output,
            index_path=index_path,
            root=root,
            smoke=False,
            device="cpu",
            vision="lora_llm",
        )

        assert seen == {"vision": "lora_llm", "epochs": None, "max_steps": None}
        manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["adaptation"]["vision"] == "lora_llm"
        assert manifest["hyperparameters"]["vision"] == "lora_llm"
        assert result.weights == output / "export"


# ---------------------------------------------------------------------------
# 9. CLI: the vision flag
# ---------------------------------------------------------------------------


class TestResumeStepCount:
    def test_counts_the_completed_optimizer_steps_and_caps_on_max_steps(self) -> None:
        from htrbench.qwen_training import resume_step_count

        assert resume_step_count(0, 19561, 8) == 0
        assert resume_step_count(1, 19561, 8) == 2446
        assert resume_step_count(2, 19561, 8) == 4892
        assert resume_step_count(1, 19561, 8, max_steps=600) == 600
        assert resume_step_count(2, 19561, 8, max_steps=600) == 1200

    def test_rejects_a_non_positive_gradient_accumulation_steps(self) -> None:
        from htrbench.qwen_training import QwenTrainingError, resume_step_count

        with pytest.raises(QwenTrainingError):
            resume_step_count(1, 19561, 0)
        with pytest.raises(QwenTrainingError):
            resume_step_count(1, 19561, -8)


class _FakePeft:
    def __init__(self) -> None:
        self.loaded: list[object] = []

    def set_peft_model_state_dict(self, model, weights):
        self.loaded.append(weights)


class _FakeOptimizer:
    def __init__(self) -> None:
        self.param_groups = [{"lr": 1.0}, {"lr": 2.0}]
        self.loaded: list[object] = []

    def load_state_dict(self, state):
        self.loaded.append(state)


class _FakeScheduler:
    def __init__(self) -> None:
        self.last_epoch = 0
        self.loaded: list[object] = []
        self.stepped: list[tuple[object, ...]] = []
        self._get_lr_called_within_step = False
        self.lr_calls_with_flag: list[bool] = []

    def get_lr(self):
        self.lr_calls_with_flag.append(self._get_lr_called_within_step)
        return [0.125, 0.25]

    def get_last_lr(self):
        return [0.125, 0.25]

    def step(self, *args):
        self.stepped.append(args)

    def load_state_dict(self, state):
        self.loaded.append(state)


class _FakeTorch:
    def __init__(self, payloads: dict[str, object]) -> None:
        self.payloads = payloads
        self.loaded: list[str] = []

    def load(self, path, map_location=None):
        name = Path(path).name
        self.loaded.append(name)
        return self.payloads[name]


class TestLoadCheckpointResume:
    def _runtime(
        self,
        tmp_path: Path,
        *,
        config_sha256: str = "config-sha",
        data_sha256: str = "data-sha",
    ):
        from htrbench.qwen_training import QwenRuntime
        from htrbench.training import DataManifest, TrainingConfig

        entries = tuple(
            {"sample_id": f"s{index}", "label": f"line {index}", "image": f"{index}.png"}
            for index in range(80)
        )
        data = DataManifest(
            samples_path=tmp_path / "samples.jsonl",
            manifest_path=None,
            entries=entries,
            sha256=data_sha256,
            seed=42,
            split="training",
            level="lines",
            count=len(entries),
            max_label_length=10,
            root=None,
            label_cleanup={},
            validation_entries=(entries[0],),
            validation_count=1,
        )
        config = TrainingConfig(
            path=tmp_path / "config.yaml",
            sha256=config_sha256,
            model="qwen",
            base_checkpoint=QWEN_BASE_CHECKPOINT,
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
            recipe=make_recipe(epochs=2),
            epochs=2,
        )
        runtime._prepared = True
        runtime.model = object()
        runtime._resolved_device = "cpu"
        runtime._peft = _FakePeft()
        runtime._optimizer = _FakeOptimizer()
        runtime._scheduler = _FakeScheduler()
        runtime._torch = _FakeTorch(
            {
                "adapter_model.bin": {"adapter": 1},
                "optimizer.pt": {"optimizer": 1},
                "scheduler.pt": {"scheduler": 1},
            }
        )
        latest = runtime.output / "checkpoint" / "latest"
        latest.mkdir(parents=True)
        (latest / "adapter_model.bin").write_bytes(b"adapter")
        (latest / "optimizer.pt").write_bytes(b"optimizer")
        (latest / "scheduler.pt").write_bytes(b"scheduler")
        (latest / "latest.json").write_text(
            json.dumps(
                {
                    "epoch": 1,
                    "config_sha256": config_sha256,
                    "data_manifest_sha256": data_sha256,
                }
            ),
            encoding="utf-8",
        )
        return runtime

    def test_advances_the_rebuilt_scheduler_and_ignores_scheduler_pt(self, tmp_path: Path) -> None:
        runtime = self._runtime(tmp_path)

        runtime.load_checkpoint(1)

        assert runtime._peft.loaded == [{"adapter": 1}]
        assert runtime._optimizer.loaded == [{"optimizer": 1}]
        assert runtime._scheduler.loaded == []
        assert runtime._scheduler.stepped == []
        assert runtime._scheduler.last_epoch == 10
        assert runtime._optimizer.param_groups[0]["lr"] == pytest.approx(0.125)
        assert runtime._optimizer.param_groups[1]["lr"] == pytest.approx(0.25)
        assert runtime.current_lr() == pytest.approx(0.125)
        assert runtime._scheduler.lr_calls_with_flag == [True]
        assert runtime._scheduler._get_lr_called_within_step is False
        assert runtime._torch.loaded == ["adapter_model.bin", "optimizer.pt"]

    @pytest.mark.parametrize(
        ("key", "value", "match"),
        [
            ("config_sha256", "other-config", "config"),
            ("data_manifest_sha256", "other-data", "data manifest"),
        ],
    )
    def test_rejects_a_checkpoint_from_another_config_or_data(
        self, tmp_path: Path, key: str, value: str, match: str
    ) -> None:
        from htrbench.qwen_training import QwenTrainingError

        runtime = self._runtime(tmp_path)
        latest = runtime.output / "checkpoint" / "latest" / "latest.json"
        payload = json.loads(latest.read_text(encoding="utf-8"))
        payload[key] = value
        latest.write_text(json.dumps(payload), encoding="utf-8")

        with pytest.raises(QwenTrainingError, match=match):
            runtime.load_checkpoint(1)

        assert runtime._peft.loaded == []

    def test_rejects_a_metadata_epoch_that_disagrees_with_history(self, tmp_path: Path) -> None:
        from htrbench.qwen_training import QwenTrainingError

        runtime = self._runtime(tmp_path)

        with pytest.raises(QwenTrainingError, match="epoch"):
            runtime.load_checkpoint(2)

        assert runtime._peft.loaded == []

    def test_rejects_metadata_without_epoch(self, tmp_path: Path) -> None:
        from htrbench.qwen_training import QwenTrainingError

        runtime = self._runtime(tmp_path)
        latest = runtime.output / "checkpoint" / "latest" / "latest.json"
        payload = json.loads(latest.read_text(encoding="utf-8"))
        payload.pop("epoch")
        latest.write_text(json.dumps(payload), encoding="utf-8")

        with pytest.raises(QwenTrainingError, match="epoch"):
            runtime.load_checkpoint(None)

        assert runtime._peft.loaded == []
        assert runtime._torch.loaded == []

    def test_best_epoch_reads_the_best_manifest(self, tmp_path: Path) -> None:
        runtime = self._runtime(tmp_path)
        best = runtime.output / "checkpoint" / "best"
        best.mkdir(parents=True)
        (best / "best.json").write_text(json.dumps({"epoch": 3}), encoding="utf-8")

        assert runtime.best_epoch() == 3

        (best / "best.json").write_text("not json", encoding="utf-8")
        assert runtime.best_epoch() is None


class _SeedVisual:
    def __init__(self) -> None:
        self.flags: list[bool] = []

    def requires_grad_(self, flag: bool):
        self.flags.append(flag)


class _SeedParam:
    requires_grad = True


class _SeedModel:
    def __init__(self) -> None:
        self.config = types.SimpleNamespace(use_cache=True)
        self.moved_to: str | None = None

    def named_parameters(self):
        yield "model.layers.0.q_proj.lora_A", _SeedParam()

    def activation_checkpointing_enable(self) -> None:
        pass

    def enable_input_require_grads(self) -> None:
        pass

    def to(self, device: str) -> None:
        self.moved_to = device


class _SeedTorch:
    def __init__(self) -> None:
        self.bfloat16 = "bfloat16"
        self.float32 = "float32"
        self.seeds: list[int] = []
        self.cuda_seeds: list[int] = []
        self.cuda = types.SimpleNamespace(manual_seed_all=self.cuda_seeds.append)
        self.optim = types.SimpleNamespace(AdamW=self._adamw)

    def manual_seed(self, seed: int) -> None:
        self.seeds.append(seed)

    @staticmethod
    def _adamw(groups):
        return _FakeOptimizer()


class _SeedTransformers:
    class AutoProcessor:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            return object()

    class Qwen3VLForConditionalGeneration:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            return _SeedModel()

    @staticmethod
    def get_cosine_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps):
        return _FakeScheduler()


class _SeedPeft:
    @staticmethod
    def LoraConfig(**kwargs):
        return object()

    @staticmethod
    def get_peft_model(model, lora_config):
        return model


class TestPrepareSeeding:
    def test_seeds_torch_and_cuda_with_the_configured_seed(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        from htrbench import qwen_training
        from htrbench.qwen_training import QwenRuntime
        from htrbench.training import DataManifest, TrainingConfig

        entries = tuple(
            {"sample_id": f"s{index}", "label": f"line {index}", "image": f"{index}.png"}
            for index in range(8)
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
            max_label_length=10,
            root=None,
            label_cleanup={},
            validation_entries=(entries[0],),
            validation_count=1,
        )
        config = TrainingConfig(
            path=tmp_path / "config.yaml",
            sha256="config-sha",
            model="qwen",
            base_checkpoint=QWEN_BASE_CHECKPOINT,
            data={"seed": 7},
            training={"method": "lora", "epochs": 2, "learning_rate": 0.0001},
            export={},
            raw={},
        )
        runtime = QwenRuntime(
            config=config,
            data=data,
            root=tmp_path,
            output=tmp_path / "run",
            device="cuda",
            recipe=make_recipe(epochs=2),
            epochs=2,
        )
        torch = _SeedTorch()
        visual = _SeedVisual()
        modules = {
            "torch": torch,
            "transformers": _SeedTransformers,
            "peft": _SeedPeft,
        }
        monkeypatch.setattr(qwen_training, "_require", lambda name: modules[name])
        monkeypatch.setattr(qwen_training, "_resolve_device", lambda torch_module, device: "cuda")
        monkeypatch.setattr(qwen_training, "_visual_tower", lambda model: visual)

        runtime.prepare()

        assert torch.seeds == [7]
        assert torch.cuda_seeds == [7]
        assert visual.flags == [False]
        assert runtime._prepared is True


class TestBestEpochFallback:
    def test_describe_uses_the_runtime_best_epoch_when_resumed_without_improvement(self) -> None:
        from htrbench.qwen_training import QwenLoraTrainer

        runtime = FakeQwenRuntime({})
        runtime.best_epoch_value = 1
        trainer = QwenLoraTrainer(
            runtime=runtime,
            recipe=make_recipe(epochs=2),
            model=FakePeftModel(),
            base_checkpoint=QWEN_BASE_CHECKPOINT,
            output=Path("run"),
            epochs=2,
            patience=1,
        )

        described = trainer.describe()

        assert described["best"]["epoch"] == 1


class TestTrainCliVision:
    def test_train_help_exposes_the_vision_flag(self) -> None:
        result = run_module("train", "--help")

        assert result.returncode == 0, result.stderr
        assert "--vision" in result.stdout
        assert "freeze_vit" in result.stdout
        assert "lora_llm" in result.stdout


# ---------------------------------------------------------------------------
# 10. Notebook parameterization and run ids
# ---------------------------------------------------------------------------


class TestQwenFineTuneNotebook:
    def test_run_id_and_weights_url_follow_the_vision(self) -> None:
        text = NOTEBOOK.read_text(encoding="utf-8")

        assert "ft-qwen-4b-controlada-" in text
        assert "https://huggingface.co/ramorca/qwen3-vl-4b-bressay-" in text
        assert "freeze_vit" in text and "lora_llm" in text


# ---------------------------------------------------------------------------
# 11. Docs: the sourced LoRA recipe
# ---------------------------------------------------------------------------


def read_docs_recipe() -> str:
    assert DOCS_RECIPE.is_file(), f"missing recipe doc: {DOCS_RECIPE}"
    return DOCS_RECIPE.read_text(encoding="utf-8")


def docs_table_rows(text: str) -> list[list[str]]:
    rows = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("|") and stripped.count("|") >= 4:
            rows.append([cell.strip() for cell in stripped.strip("|").split("|")])
    return rows


class TestDocsRecipe:
    def test_every_hyperparameter_has_a_sourced_row(self) -> None:
        rows = docs_table_rows(read_docs_recipe())

        header = next(
            (row for row in rows if "valor" in [cell.lower() for cell in row]),
            None,
        )
        assert header is not None, "the recipe table must have a valor/fonte/motivo header"
        lowered_header = [cell.lower() for cell in header]
        assert "fonte" in lowered_header
        assert "motivo" in lowered_header

        names = [row[0].lower() for row in rows[1:] if row]
        for hyperparameter in DOCS_HYPERPARAMETERS:
            matching = [row for row in rows[1:] if row and hyperparameter in row[0].lower()]
            assert matching, f"missing recipe row for {hyperparameter!r}"
            values = [cell for cell in matching[0][1:] if cell]
            assert len(values) >= 3, (
                f"the {hyperparameter!r} row must carry valor/fonte/motivo, got {matching[0]}"
            )
        assert names, "the recipe table must have at least one data row"

    def test_docs_cite_sources_state_config_wins_and_record_the_decision(self) -> None:
        text = read_docs_recipe()
        lowered = text.lower()

        assert "ms-swift" in text
        assert "qwen3-vl" in lowered
        assert "peft" in lowered
        assert "config" in lowered
        assert (
            "vence" in lowered
            or "prevalece" in lowered
            or "wins" in lowered
            or "fonte da verdade" in lowered
        ), "the doc must state that the versioned config wins over the prose"
        assert "decisão" in lowered
        assert "8B" in text
        assert "12 h" in lowered or "12h" in lowered
