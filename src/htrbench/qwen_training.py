"""Real Qwen3-VL 4B LoRA training backend for the shared training harness (#15).

The harness (#39) owns the data manifest, label cleanup, history, checkpoint
contract and export ordering. This module is the ``qwen`` backend consumed by
``htrbench train`` when the versioned config selects the Qwen3-VL 4B model and
``--smoke`` is off:

- PEFT LoRA on the LLM attention/MLP projections, with the ViT frozen
  (``freeze_vit``) or fully trained (``lora_llm``, the vision ablation);
- prompt-mask labels built from a two-pass chat template (the prompt tokens are
  ``-100`` so the loss only supervises the assistant's transcription);
- teacher-forced validation loss plus greedy generation for ``val_cer``;
- ``checkpoint/latest`` for resume and ``checkpoint/best`` for the best CER;
- export with ``merge_and_unload`` to a local ``save_pretrained`` directory,
  which the benchmark loads with ``AutoProcessor``/``Qwen3VLForConditionalGeneration``.

Torch, Transformers and PEFT are imported lazily inside the runtime so the main
test environment (without the ``ml`` group) can import this module and exercise
the recipe, prompt mask and trainer orchestration with fakes.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import random
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import cv2
import numpy as np
import numpy.typing as npt

from htrbench import qwen
from htrbench.metrics import score
from htrbench.training import DataManifest, TrainingConfig, TrainingError

VISION_MODES = ("freeze_vit", "lora_llm")
DEFAULT_VISION = "freeze_vit"
DEFAULT_PROMPTS = ("faithful", "simple", "strict")

_MASK_LABEL = -100


class QwenTrainingError(TrainingError):
    """Raised when the Qwen backend cannot prepare or run the training."""


@dataclass(frozen=True)
class LoraRecipe:
    """The resolved Qwen3-VL LoRA recipe (validated versioned config)."""

    r: int
    alpha: int
    dropout: float
    target_modules: tuple[str, ...]
    learning_rate: float
    scheduler: str
    warmup_ratio: float
    epochs: int
    batch_size: int
    gradient_accumulation_steps: int
    precision: str
    weight_decay: float
    max_gradient_norm: float
    vision: str
    freeze_vit: bool
    vit_learning_rate: float
    min_pixels: int
    max_pixels: int
    resolution: str
    prompts: tuple[str, ...]
    eval_prompt: str
    max_target_length: int
    early_stopping_patience: int | None
    gradient_checkpointing: bool
    max_new_tokens: int
    save_steps: int | None = None
    checkpoint_repo: str | None = None


# ---------------------------------------------------------------------------
# Lazy optional dependencies
# ---------------------------------------------------------------------------


def _require(module: str) -> Any:
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        raise QwenTrainingError(
            f"cannot import '{module}' for Qwen training: {exc}; run "
            "'uv sync --group ml' to install the ML dependencies (torch, "
            "transformers and peft)"
        ) from exc


# ---------------------------------------------------------------------------
# Recipe
# ---------------------------------------------------------------------------


def canonical_vision(value: str | None) -> str:
    """Normalise the vision ablation mode, defaulting to ``freeze_vit``."""
    canonical = (value or DEFAULT_VISION).strip()
    if canonical not in VISION_MODES:
        choices = ", ".join(VISION_MODES)
        raise QwenTrainingError(f"unknown vision mode '{value}'; expected one of: {choices}")
    return canonical


def _mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise QwenTrainingError(f"training config '{name}' must be a mapping")
    return cast("dict[str, Any]", value)


def _integer(block: dict[str, Any], key: str, *, minimum: int = 0) -> int:
    value = block.get(key)
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise QwenTrainingError(f"training config '{key}' must be an integer >= {minimum}")
    return value


def _number(block: dict[str, Any], key: str, *, positive: bool = False) -> float:
    value = block.get(key)
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise QwenTrainingError(f"training config '{key}' must be a number")
    number = float(value)
    if positive and number <= 0.0:
        raise QwenTrainingError(f"training config '{key}' must be positive")
    return number


def _boolean(block: dict[str, Any], key: str) -> bool:
    value = block.get(key)
    if not isinstance(value, bool):
        raise QwenTrainingError(f"training config '{key}' must be a boolean")
    return value


def _string(block: dict[str, Any], key: str) -> str:
    value = block.get(key)
    if not isinstance(value, str) or not value.strip():
        raise QwenTrainingError(f"training config '{key}' must be a non-empty string")
    return value


def load_lora_recipe(config: TrainingConfig, vision: str | None = None) -> LoraRecipe:
    """Resolve and validate the LoRA recipe from a versioned training config."""
    training = _mapping(config.training, "training")
    data = _mapping(config.data, "data")
    method = training.get("method", "lora")
    if method != "lora":
        raise QwenTrainingError(f"the qwen backend only trains with method 'lora', got '{method}'")

    mode = canonical_vision(vision if vision is not None else training.get("vision"))
    scheduler = _string(training, "scheduler")
    if scheduler != "cosine":
        raise QwenTrainingError(f"unsupported scheduler '{scheduler}'; the qwen recipe uses cosine")

    targets_raw = training.get("lora_target_modules")
    if not isinstance(targets_raw, (list, tuple)) or not targets_raw:
        raise QwenTrainingError("training config 'lora_target_modules' must be a non-empty list")
    targets = tuple(str(item) for item in targets_raw)
    if any("visual" in target.lower() for target in targets):
        raise QwenTrainingError("lora_target_modules must target the LLM, never the visual tower")

    prompts_raw = training.get("prompts", DEFAULT_PROMPTS)
    if not isinstance(prompts_raw, (list, tuple)) or not prompts_raw:
        raise QwenTrainingError("training config 'prompts' must be a non-empty list")
    prompts = tuple(str(item) for item in prompts_raw)
    unknown = [prompt for prompt in prompts if prompt not in qwen.PROMPTS]
    if unknown:
        raise QwenTrainingError(
            f"unknown prompts {unknown!r}; expected one of: {', '.join(qwen.PROMPTS)}"
        )

    eval_prompt = _string(training, "eval_prompt")
    if eval_prompt not in qwen.PROMPTS:
        raise QwenTrainingError(f"unknown eval_prompt '{eval_prompt}'")

    resolution = _string(training, "resolution")
    if resolution not in qwen.RESOLUTION_SCALES:
        raise QwenTrainingError(
            f"unknown resolution '{resolution}'; expected one of: "
            f"{', '.join(qwen.RESOLUTION_SCALES)}"
        )

    min_pixels = _integer(training, "min_pixels", minimum=1)
    max_pixels = _integer(training, "max_pixels", minimum=1)
    if max_pixels < min_pixels:
        raise QwenTrainingError("training config 'max_pixels' must be >= 'min_pixels'")

    patience_raw = training.get("early_stopping_patience")
    if patience_raw is not None:
        if not isinstance(patience_raw, int) or isinstance(patience_raw, bool) or patience_raw < 1:
            raise QwenTrainingError(
                "training config 'early_stopping_patience' must be a positive integer or null"
            )
        patience: int | None = patience_raw
    else:
        patience = None

    max_target_length = data.get("max_text_length", training.get("max_target_length"))
    if not isinstance(max_target_length, int) or isinstance(max_target_length, bool):
        raise QwenTrainingError("training config 'data.max_text_length' must be an integer")
    if max_target_length < 1:
        raise QwenTrainingError("training config 'data.max_text_length' must be positive")

    dropout = _number(training, "lora_dropout")
    if not 0.0 <= dropout < 1.0:
        raise QwenTrainingError("training config 'lora_dropout' must be in [0, 1)")
    warmup_ratio = _number(training, "warmup_ratio")
    if not 0.0 <= warmup_ratio < 1.0:
        raise QwenTrainingError("training config 'warmup_ratio' must be in [0, 1)")
    weight_decay = _number(training, "weight_decay")
    if weight_decay < 0.0:
        raise QwenTrainingError("training config 'weight_decay' must not be negative")

    batch_size = _integer(training, "batch_size", minimum=1)
    if batch_size != 1:
        raise QwenTrainingError(
            "the qwen backend trains one sample per micro-batch; use 'batch_size: 1' "
            "and raise 'gradient_accumulation_steps' instead"
        )
    precision = _string(training, "precision")
    if precision != "bf16":
        raise QwenTrainingError(f"unsupported precision '{precision}'; the qwen runtime uses bf16")

    save_steps_raw = training.get("save_steps")
    if save_steps_raw is None:
        save_steps: int | None = None
    else:
        if (
            not isinstance(save_steps_raw, int)
            or isinstance(save_steps_raw, bool)
            or save_steps_raw < 1
        ):
            raise QwenTrainingError("training config 'save_steps' must be an integer >= 1")
        save_steps = save_steps_raw

    checkpoint_repo_raw = training.get("checkpoint_repo")
    if checkpoint_repo_raw is None:
        checkpoint_repo: str | None = None
    else:
        if not isinstance(checkpoint_repo_raw, str) or not checkpoint_repo_raw.strip():
            raise QwenTrainingError("training config 'checkpoint_repo' must be a non-empty string")
        checkpoint_repo = checkpoint_repo_raw

    return LoraRecipe(
        r=_integer(training, "lora_r", minimum=1),
        alpha=_integer(training, "lora_alpha", minimum=1),
        dropout=dropout,
        target_modules=targets,
        learning_rate=_number(training, "learning_rate", positive=True),
        scheduler=scheduler,
        warmup_ratio=warmup_ratio,
        epochs=_integer(training, "epochs", minimum=1),
        batch_size=batch_size,
        gradient_accumulation_steps=_integer(training, "gradient_accumulation_steps", minimum=1),
        precision=precision,
        weight_decay=weight_decay,
        max_gradient_norm=_number(training, "max_gradient_norm", positive=True),
        vision=mode,
        freeze_vit=mode == "freeze_vit",
        vit_learning_rate=_number(training, "vit_learning_rate", positive=True),
        min_pixels=min_pixels,
        max_pixels=max_pixels,
        resolution=resolution,
        prompts=prompts,
        eval_prompt=eval_prompt,
        max_target_length=max_target_length,
        early_stopping_patience=patience,
        gradient_checkpointing=_boolean(training, "gradient_checkpointing"),
        max_new_tokens=_integer(training, "max_new_tokens", minimum=1),
        save_steps=save_steps,
        checkpoint_repo=checkpoint_repo,
    )


# ---------------------------------------------------------------------------
# Prompt mask and batch assembly
# ---------------------------------------------------------------------------


def prompt_for_sample(sample_id: str, prompts: Sequence[str] | None = None) -> str:
    """Pick a configured prompt deterministically for one training sample."""
    configured = tuple(prompts) if prompts is not None else DEFAULT_PROMPTS
    if not configured:
        raise QwenTrainingError("prompt rotation needs at least one configured prompt")
    digest = hashlib.sha256(sample_id.encode("utf-8")).hexdigest()
    index = int(digest, 16) % len(configured)
    return configured[index]


def resume_step_count(
    completed_epochs: int,
    samples: int,
    gradient_accumulation_steps: int,
    max_steps: int | None = None,
) -> int:
    """Optimizer steps completed after ``completed_epochs`` full epochs."""
    if completed_epochs <= 0:
        return 0
    if gradient_accumulation_steps < 1:
        raise QwenTrainingError("gradient_accumulation_steps must be at least 1")
    steps_per_epoch = max(1, math.ceil(samples / gradient_accumulation_steps))
    if max_steps is not None:
        steps_per_epoch = min(steps_per_epoch, max_steps)
    return completed_epochs * steps_per_epoch


def epoch_indices(count: int, seed: int, epoch: int, *, start_batch: int = 0) -> list[int]:
    """Deterministic sample order of one epoch, skipping the consumed prefix.

    The result is exactly ``shuffled[start_batch:]`` where ``shuffled`` is
    ``range(count)`` shuffled with ``random.Random(seed + epoch)``. This is the
    seam that proves a mid-epoch resume does not replay the start of the epoch.
    """
    if count < 0:
        raise QwenTrainingError("epoch sample count must not be negative")
    if start_batch < 0:
        raise QwenTrainingError("start_batch must not be negative")
    shuffled = list(range(count))
    random.Random(seed + epoch).shuffle(shuffled)
    return shuffled[start_batch:]


def _resume_integer(metadata: Mapping[str, Any], key: str) -> int:
    if key not in metadata:
        raise QwenTrainingError(f"checkpoint metadata is missing '{key}'")
    value = metadata[key]
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise QwenTrainingError(f"checkpoint metadata '{key}' must be an integer >= 0")
    return value


def resume_position(
    metadata: Mapping[str, Any],
    *,
    samples: int,
    gradient_accumulation_steps: int,
    max_steps: int | None = None,
) -> tuple[int, int, int]:
    """Validate ``latest.json`` and return ``(epoch, batch_in_epoch, global_step)``.

    Legacy metadata that only carries ``epoch`` is accepted: it means a
    completed epoch, so ``batch_in_epoch`` is ``samples`` and ``global_step``
    falls back to :func:`resume_step_count`.
    """
    if gradient_accumulation_steps < 1:
        raise QwenTrainingError("gradient_accumulation_steps must be at least 1")
    epoch = _resume_integer(metadata, "epoch")
    has_batch = "batch_in_epoch" in metadata
    has_step = "global_step" in metadata
    if not has_batch and not has_step:
        return (
            epoch,
            samples,
            resume_step_count(epoch, samples, gradient_accumulation_steps, max_steps),
        )
    if not has_step:
        raise QwenTrainingError("checkpoint metadata is missing 'global_step'")
    if not has_batch:
        raise QwenTrainingError("checkpoint metadata is missing 'batch_in_epoch'")
    batch_in_epoch = _resume_integer(metadata, "batch_in_epoch")
    global_step = _resume_integer(metadata, "global_step")
    if batch_in_epoch > samples:
        raise QwenTrainingError(
            f"checkpoint metadata 'batch_in_epoch' ({batch_in_epoch}) exceeds "
            f"the {samples} samples in the epoch"
        )
    if batch_in_epoch != samples and batch_in_epoch % gradient_accumulation_steps != 0:
        raise QwenTrainingError(
            f"checkpoint metadata 'batch_in_epoch' ({batch_in_epoch}) is not a "
            f"multiple of the gradient accumulation steps ({gradient_accumulation_steps})"
        )
    minimum_steps = batch_in_epoch // gradient_accumulation_steps
    if global_step < minimum_steps:
        raise QwenTrainingError(
            f"checkpoint metadata 'global_step' ({global_step}) is incoherent with "
            f"'batch_in_epoch' ({batch_in_epoch}): at least {minimum_steps} steps"
        )
    return (epoch, batch_in_epoch, global_step)


def upload_checkpoint(
    checkpoint_dir: Path,
    repo_id: str,
    *,
    api: Any | None = None,
    attempts: int = 3,
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    """Upload a checkpoint directory to a private HF model repo, retrying failures.

    ``api`` and ``sleep`` exist so the retry and private-repo contract can be
    tested without a network. ``huggingface_hub`` is imported lazily.
    """
    if attempts < 1:
        raise QwenTrainingError("upload attempts must be at least 1")
    if api is None:
        hub = _require("huggingface_hub")
        api = hub.HfApi()
    directory = Path(checkpoint_dir)
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            api.create_repo(repo_id, private=True, exist_ok=True)
        except Exception:
            # Creation may fail because the repo already exists or the network
            # blipped; the upload below is the operation that must succeed.
            pass
        try:
            api.upload_folder(
                repo_id=repo_id,
                folder_path=str(directory),
                repo_type="model",
            )
            return
        except Exception as exc:
            last_error = exc
            if attempt < attempts:
                sleep(min(30 * 2 ** (attempt - 1), 300))
    raise QwenTrainingError(
        f"cannot upload checkpoint '{directory}' to '{repo_id}' after {attempts} "
        f"attempts: {last_error}"
    ) from last_error


def model_card(
    *,
    recipe: LoraRecipe,
    base_checkpoint: str,
    samples: int,
    validation_samples: int,
    data_sha256: str,
    best_epoch: int | None,
    best_accuracy: float | None,
    best_cer: float | None,
    mix: dict[str, Any] | None = None,
    levels: dict[str, Any] | None = None,
) -> str:
    """Render the export ``README.md``: data, recipe, prompts and best metrics."""
    eval_prompt = qwen.PROMPTS.get(recipe.eval_prompt, "")
    if mix is not None:
        data_lines = [
            "- Dataset: BRESSAY (palavras, linhas e parágrafos do split `training`)",
            f"- Amostras de treino: {_pt_int(samples)} ({samples}) (sha256 `{data_sha256}`)",
            "- Validação: 256 palavras + 256 linhas + 128 parágrafos do split "
            f"`validation` ({validation_samples} recortes)",
            f"- Checkpoint base: `{base_checkpoint}`",
        ]
    else:
        data_lines = [
            "- Dataset: BRESSAY (recortes de linha do split `training`)",
            f"- Amostras de treino: {samples} (sha256 `{data_sha256}`)",
            f"- Validação: {validation_samples} linhas do split `validation`",
            f"- Checkpoint base: `{base_checkpoint}`",
        ]
    lines = [
        f"# Qwen3-VL LoRA — BRESSAY ({recipe.vision})",
        "",
        "## Dados",
        "",
        *data_lines,
    ]
    if mix is not None:
        lines += [
            "",
            "| nível | amostras | únicos | repetição |",
            "|---|---:|---:|---:|",
        ]
        labels = {"words": "palavras", "lines": "linhas", "paragraphs": "parágrafos"}
        for level in ("words", "lines", "paragraphs"):
            if level not in mix:
                continue
            block = (levels or {}).get(level, {})
            unique = block.get("unique", mix[level])
            repeat = block.get("repeat", 1.0)
            lines.append(
                f"| {labels[level]} | {_pt_int(int(mix[level]))} | "
                f"{_pt_int(int(unique))} | {_pt_ratio(float(repeat))}× |"
            )
        paragraph_block = (levels or {}).get("paragraphs", {})
        if paragraph_block.get("unique"):
            lines += [
                "",
                f"As {_pt_int(int(mix.get('paragraphs', 0)))} linhas de parágrafo "
                f"saem de **{_pt_int(int(paragraph_block['unique']))}** parágrafos "
                f"únicos ({_pt_ratio(float(paragraph_block.get('repeat', 1.0)))}× "
                "efetivo); as cópias são explícitas no manifesto, uma por linha, "
                "sem reamostragem por época.",
            ]
    lines += [
        "",
        "## Receita LoRA",
        "",
        f"- LoRA: r={recipe.r}, alpha={recipe.alpha}, dropout={recipe.dropout}",
        f"- target_modules: {', '.join(recipe.target_modules)}",
        f"- learning rate: {recipe.learning_rate}",
        f"- scheduler: {recipe.scheduler} (warmup {recipe.warmup_ratio})",
        f"- épocas: {recipe.epochs}",
        f"- visão: {recipe.vision} (freeze_vit={recipe.freeze_vit})",
        f"- resolução: {recipe.resolution} (min {recipe.min_pixels} / max {recipe.max_pixels} px)",
        "",
        "## Prompts",
        "",
        f"- treino: {', '.join(recipe.prompts)}",
        f"- avaliação: {recipe.eval_prompt} — {eval_prompt}",
    ]
    if best_epoch is not None or best_accuracy is not None or best_cer is not None:
        lines += ["", "## Métricas", ""]
        if best_epoch is not None:
            lines.append(f"- melhor época: {best_epoch}")
        if best_accuracy is not None:
            lines.append(f"- val accuracy: {best_accuracy}")
        if best_cer is not None:
            lines.append(f"- val CER: {best_cer}")
    return "\n".join(lines) + "\n"


def _pt_int(value: int) -> str:
    return f"{value:,}".replace(",", ".")


def _pt_ratio(value: float) -> str:
    return f"{value:.2f}".replace(".", ",")


def compute_labels(prompt_ids: Sequence[int], full_ids: Sequence[int]) -> list[int]:
    """Mask the prompt tokens with ``-100`` and supervise only the assistant.

    ``full_ids`` must extend ``prompt_ids`` exactly; anything else means the
    prompt mask is broken and the loss would train on the instruction.
    """
    prompt = list(prompt_ids)
    full = list(full_ids)
    if not prompt:
        raise QwenTrainingError("the prompt mask is empty: prompt ids must not be empty")
    if len(full) <= len(prompt):
        raise QwenTrainingError(
            "the full sequence has no assistant tokens to supervise; the prompt mask is broken"
        )
    if full[: len(prompt)] != prompt:
        raise QwenTrainingError(
            "the prompt ids are not a prefix of the full sequence; the prompt mask is broken"
        )
    return [_MASK_LABEL] * len(prompt) + full[len(prompt) :]


def _flat_ids(value: Any) -> list[int]:
    if not isinstance(value, (list, tuple)):
        tolist = getattr(value, "tolist", None)
        if callable(tolist):
            value = tolist()
    if not isinstance(value, (list, tuple)):
        raise QwenTrainingError(f"cannot flatten token ids of type {type(value).__name__}")
    if not value:
        return []
    first = value[0]
    if isinstance(first, (list, tuple)):
        return _flat_ids(first)
    return [int(item) for item in value]


def _user_message(image: Any, prompt: str) -> dict[str, Any]:
    return {
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": prompt},
        ],
    }


def build_batch_lists(
    processor: Any,
    image: Any,
    prompt: str,
    label: str,
    *,
    min_pixels: int,
    max_pixels: int,
) -> tuple[dict[str, Any], list[int]]:
    """Build one training example and its prompt-masked labels.

    Two chat-template passes are mandatory: the generation prompt gives the
    exact prompt prefix, and the user+assistant conversation gives the full
    sequence. The real Qwen3-VL chat template does not emit a generation mask,
    so the prefix is the mask.
    """
    if min_pixels < 1 or max_pixels < min_pixels:
        raise QwenTrainingError("invalid min_pixels/max_pixels for the image processor")
    user = _user_message(image, prompt)
    prompt_conversation = [user]
    full_conversation = [
        user,
        {"role": "assistant", "content": [{"type": "text", "text": label}]},
    ]
    try:
        prompt_raw = processor.apply_chat_template(
            prompt_conversation,
            tokenize=True,
            return_dict=True,
            return_tensors=None,
            add_generation_prompt=True,
        )
        full_raw = processor.apply_chat_template(
            full_conversation,
            tokenize=True,
            return_dict=True,
            return_tensors=None,
            add_generation_prompt=False,
        )
    except Exception as exc:
        raise QwenTrainingError(f"cannot apply the chat template: {exc}") from exc

    prompt_ids = _flat_ids(prompt_raw["input_ids"])
    full_ids = _flat_ids(full_raw["input_ids"])
    labels = compute_labels(prompt_ids, full_ids)

    batch = dict(full_raw)
    batch["input_ids"] = full_ids
    batch.pop("token_type_ids", None)
    if "mm_token_type_ids" in batch:
        batch["mm_token_type_ids"] = _flat_ids(batch["mm_token_type_ids"])
    return batch, labels


# ---------------------------------------------------------------------------
# Trainer orchestration
# ---------------------------------------------------------------------------


def _accuracy(predictions: Sequence[tuple[str, str]]) -> float:
    if not predictions:
        return 0.0
    return sum(score(reference, prediction).em for reference, prediction in predictions) / len(
        predictions
    )


def _cer(predictions: Sequence[tuple[str, str]]) -> float:
    if not predictions:
        return float("inf")
    return sum(score(reference, prediction).cer for reference, prediction in predictions) / len(
        predictions
    )


def _numel(param: Any) -> int:
    numel = getattr(param, "numel", None)
    if callable(numel):
        return int(numel())
    if isinstance(numel, int):
        return numel
    return 0


class QwenLoraTrainer:
    """Harness-facing trainer around a Qwen runtime.

    ``runtime`` mirrors the Paddle runtime protocol. The real implementation is
    :class:`QwenRuntime`; tests inject a fake to exercise best-CER selection,
    patience, checkpoint and export ordering without importing torch.
    """

    def __init__(
        self,
        *,
        runtime: Any,
        recipe: LoraRecipe,
        model: Any | None,
        base_checkpoint: str,
        output: Path,
        epochs: int,
        patience: int | None,
    ) -> None:
        self.runtime = runtime
        self.recipe = recipe
        self.model = model
        self.base_checkpoint = base_checkpoint
        self.output = Path(output)
        self.epochs = epochs
        self.patience = patience
        best = getattr(runtime, "best_metrics", None)
        if callable(best):
            accuracy, cer = best()
            self._best_accuracy = float(accuracy)
            self._best_cer = float(cer)
        else:
            self._best_accuracy = -1.0
            self._best_cer = float("inf")
        self._best_cer_macro = self._best_cer if math.isfinite(self._best_cer) else float("inf")
        self._best_accuracy_macro = self._best_accuracy if self._best_accuracy >= 0.0 else -1.0
        self._best_epoch: int | None = None
        self._stale_epochs = 0
        self._stop = False
        self._prepared = False
        self.last_train_loss_by_level: dict[str, float] = {}
        self.last_val_by_level: dict[str, dict[str, Any]] = {}
        self.last_selection: dict[str, Any] | None = None
        self.last_selection_metric: str | None = None

    def prepare(self) -> None:
        if not self._prepared:
            self.runtime.prepare()
            self._prepared = True

    def train_epoch(self, epoch: int) -> float:
        self.prepare()
        loss = float(self.runtime.train_epoch(epoch))
        by_level = getattr(self.runtime, "last_train_loss_by_level", None)
        if isinstance(by_level, dict):
            self.last_train_loss_by_level = {
                str(level): float(value) for level, value in by_level.items()
            }
        return loss

    def validate(self, epoch: int) -> tuple[float, list[tuple[str, str]]]:
        val_loss, predictions = self.runtime.validate(epoch)
        last_validation = getattr(self.runtime, "last_validation", None)
        if isinstance(last_validation, dict) and "predictions_by_level" in last_validation:
            return self._validate_mixed(epoch, float(val_loss), predictions, last_validation)
        return self._validate_single(epoch, float(val_loss), predictions)

    def _validate_single(
        self, epoch: int, val_loss: float, predictions: Sequence[tuple[str, str]]
    ) -> tuple[float, list[tuple[str, str]]]:
        accuracy = _accuracy(predictions)
        cer = _cer(predictions)
        # Accuracy is the nominal metric, but exact match is ~0 on long
        # handwritten lines early in fine-tuning. A tie on accuracy is broken
        # by CER so patience does not stop while the model still learns.
        improved = accuracy > self._best_accuracy + 1e-9 or (
            abs(accuracy - self._best_accuracy) <= 1e-9 and cer < self._best_cer - 1e-9
        )
        if improved:
            self._best_accuracy = accuracy
            self._best_cer = cer
            self._best_epoch = epoch
            self._stale_epochs = 0
            self.runtime.mark_best(epoch, accuracy, cer)
        else:
            self._stale_epochs += 1
            if self.patience is not None and self._stale_epochs >= self.patience:
                self._stop = True
        return val_loss, list(predictions)

    def _validate_mixed(
        self,
        epoch: int,
        val_loss: float,
        predictions: Sequence[tuple[str, str]],
        last_validation: dict[str, Any],
    ) -> tuple[float, list[tuple[str, str]]]:
        loss_by_level = last_validation.get("loss_by_level") or {}
        predictions_by_level = last_validation.get("predictions_by_level") or {}
        val_by_level: dict[str, dict[str, Any]] = {}
        for level in predictions_by_level:
            pairs = predictions_by_level.get(level) or []
            paragraph = level == "paragraphs"
            scored = [
                score(reference, prediction, paragraph=paragraph) for reference, prediction in pairs
            ]
            count = len(scored)
            val_by_level[str(level)] = {
                "loss": float(loss_by_level.get(level, 0.0)),
                "cer": (sum(item.cer for item in scored) / count) if count else 0.0,
                "accuracy": (sum(item.em for item in scored) / count) if count else 0.0,
                "count": count,
            }

        if val_by_level:
            cer_macro = sum(block["cer"] for block in val_by_level.values()) / len(val_by_level)
            accuracy_macro = sum(block["accuracy"] for block in val_by_level.values()) / len(
                val_by_level
            )
        else:
            cer_macro = float("inf")
            accuracy_macro = -1.0

        self.last_val_by_level = val_by_level
        self.last_selection = {
            "metric": "cer_macro",
            "cer_macro": cer_macro,
            "accuracy_macro": accuracy_macro,
        }
        self.last_selection_metric = "cer_macro"

        improved = cer_macro < self._best_cer_macro - 1e-9 or (
            abs(cer_macro - self._best_cer_macro) <= 1e-9
            and accuracy_macro > self._best_accuracy_macro + 1e-9
        )
        if improved:
            self._best_cer_macro = cer_macro
            self._best_accuracy_macro = accuracy_macro
            self._best_epoch = epoch
            self._stale_epochs = 0
            setter = getattr(self.runtime, "set_validation_details", None)
            if callable(setter):
                setter(val_by_level, self.last_selection)
            self.runtime.mark_best(epoch, accuracy_macro, cer_macro)
        else:
            self._stale_epochs += 1
            if self.patience is not None and self._stale_epochs >= self.patience:
                self._stop = True
        return val_loss, list(predictions)

    def should_stop(self) -> bool:
        return self._stop

    def save_checkpoint(self, epoch: int) -> Path:
        self.prepare()
        return cast("Path", self.runtime.save_checkpoint(epoch))

    def load_checkpoint(self, epoch: int | None) -> None:
        self.prepare()
        self.runtime.load_checkpoint(epoch)

    def resume_state(self) -> dict[str, Any] | None:
        getter = getattr(self.runtime, "resume_state", None)
        return cast("dict[str, Any] | None", getter()) if callable(getter) else None

    def export(self) -> Path:
        self.prepare()
        return cast("Path", self.runtime.export())

    def gpu_hours(self) -> float:
        return float(self.runtime.gpu_hours())

    def current_lr(self) -> float | None:
        current = getattr(self.runtime, "current_lr", None)
        return float(current()) if callable(current) else None

    def describe(self) -> dict[str, Any]:
        model = self.model if self.model is not None else getattr(self.runtime, "model", None)
        if model is None:
            raise QwenTrainingError("cannot describe the qwen trainer before the model is loaded")

        modules: list[str] = []
        trainable_parameters = 0
        total_parameters = 0
        for name, param in model.named_parameters():
            count = _numel(param)
            total_parameters += count
            if getattr(param, "requires_grad", False):
                modules.append(str(name))
                trainable_parameters += count
        fraction = trainable_parameters / total_parameters if total_parameters else 0.0

        best = getattr(self.runtime, "best_metrics", None)
        if callable(best):
            accuracy, cer = best()
            accuracy = float(accuracy)
            cer = float(cer)
        else:
            accuracy, cer = -1.0, float("inf")

        best_epoch = self._best_epoch
        if best_epoch is None:
            epoch_getter = getattr(self.runtime, "best_epoch", None)
            if callable(epoch_getter):
                best_epoch = epoch_getter()

        return {
            "kind": "qwen3-vl-lora",
            "base_checkpoint": self.base_checkpoint,
            "lora": {
                "r": self.recipe.r,
                "alpha": self.recipe.alpha,
                "dropout": self.recipe.dropout,
                "target_modules": list(self.recipe.target_modules),
                "learning_rate": self.recipe.learning_rate,
                "scheduler": self.recipe.scheduler,
                "warmup_ratio": self.recipe.warmup_ratio,
                "epochs": self.recipe.epochs,
            },
            "vision": {
                "mode": self.recipe.vision,
                "freeze_vit": self.recipe.freeze_vit,
                "vit_learning_rate": self.recipe.vit_learning_rate,
            },
            "trainable": {
                "modules": modules,
                "parameters": trainable_parameters,
                "total_parameters": total_parameters,
                "fraction": fraction,
            },
            "best": {
                "epoch": best_epoch,
                "val_cer": cer if math.isfinite(cer) else None,
                "val_accuracy": accuracy if math.isfinite(accuracy) and accuracy >= 0 else None,
            },
            "resolution": {
                "level": self.recipe.resolution,
                "min_pixels": self.recipe.min_pixels,
                "max_pixels": self.recipe.max_pixels,
            },
            "precision": self.recipe.precision,
            "batch_size": self.recipe.batch_size,
            "gradient_accumulation_steps": self.recipe.gradient_accumulation_steps,
            "checkpoint": {
                "save_steps": self.recipe.save_steps,
                "repo": self.recipe.checkpoint_repo,
            },
        }


# ---------------------------------------------------------------------------
# Real runtime (lazy imports)
# ---------------------------------------------------------------------------


def _resolve_device(torch: Any, device: str) -> str:
    if device == "cpu":
        return "cpu"
    cuda = getattr(torch, "cuda", None)
    is_available = getattr(cuda, "is_available", None)
    available = bool(callable(is_available) and is_available())
    if device == "gpu":
        if not available:
            raise QwenTrainingError(
                "device 'gpu' requested but CUDA is not available; use '--device cpu' "
                "or run on a GPU host"
            )
        return "cuda"
    if device == "auto":
        return "cuda" if available else "cpu"
    raise QwenTrainingError(f"unknown device '{device}'; expected one of: auto, cpu, gpu")


def _visual_tower(model: Any) -> Any:
    candidates: list[Any] = [model]
    base = getattr(model, "base_model", None)
    if base is not None:
        candidates.append(base)
        inner = getattr(base, "model", None)
        if inner is not None:
            candidates.append(inner)
    for candidate in candidates:
        container = getattr(candidate, "model", None)
        visual = getattr(container, "visual", None) if container is not None else None
        if visual is not None:
            return visual
    raise QwenTrainingError(
        "cannot locate the ViT tower (model.model.visual) to apply the vision mode"
    )


def _prompt_text(prompt_id: str) -> str:
    try:
        return qwen.PROMPTS[prompt_id]
    except KeyError:
        raise QwenTrainingError(f"unknown prompt '{prompt_id}'") from None


class QwenRuntime:
    """Real Qwen3-VL + PEFT training runtime (lazy imports, GPU aware)."""

    def __init__(
        self,
        *,
        config: TrainingConfig,
        data: DataManifest,
        root: Path,
        output: Path,
        device: str,
        recipe: LoraRecipe,
        epochs: int,
        max_steps: int | None = None,
        checkpoint_uploader: Callable[[Path, str], None] | None = None,
    ) -> None:
        if config.model != "qwen":
            raise QwenTrainingError(f"QwenRuntime cannot train model '{config.model}'")
        if not data.validation_entries:
            raise QwenTrainingError(
                "real fine-tuning needs the validation split for checkpoint selection"
            )
        self.config = config
        self.data = data
        self.root = Path(root)
        self.output = Path(output)
        self.device = device
        self.recipe = recipe
        self.epochs = epochs
        self.max_steps = max_steps
        self.base_checkpoint = config.base_checkpoint
        self.seed = int(config.data.get("seed", 42))
        self.model: Any = None
        self._processor: Any = None
        self._torch: Any = None
        self._transformers: Any = None
        self._peft: Any = None
        self._optimizer: Any = None
        self._scheduler: Any = None
        self._last_lr: float | None = None
        self._resolved_device: str = "cpu"
        self._started = time.perf_counter()
        self._prepared = False
        self._checkpoint_uploader = checkpoint_uploader or upload_checkpoint
        self._global_step = 0
        self._batch_in_epoch: int | None = None
        self._epoch_complete = True
        self._gpu_offset = 0.0
        self._resume_state: dict[str, Any] | None = None
        self.last_train_loss_by_level: dict[str, float] = {}
        self.last_validation: dict[str, Any] | None = None
        self._val_by_level: dict[str, Any] | None = None
        self._selection: dict[str, Any] | None = None

    # -- setup -------------------------------------------------------------

    def prepare(self) -> None:
        if self._prepared:
            return
        torch = _require("torch")
        transformers = _require("transformers")
        peft = _require("peft")
        self._torch = torch
        self._transformers = transformers
        self._peft = peft
        self._resolved_device = _resolve_device(torch, self.device)
        torch.manual_seed(self.seed)
        if self._resolved_device == "cuda":
            torch.cuda.manual_seed_all(self.seed)
        dtype = torch.bfloat16 if self._resolved_device != "cpu" else torch.float32

        try:
            processor = transformers.AutoProcessor.from_pretrained(
                self.base_checkpoint,
                min_pixels=self.recipe.min_pixels,
                max_pixels=self.recipe.max_pixels,
            )
            model = transformers.Qwen3VLForConditionalGeneration.from_pretrained(
                self.base_checkpoint,
                dtype=dtype,
                attn_implementation="sdpa",
            )
        except Exception as exc:
            raise QwenTrainingError(
                f"cannot load the Qwen3-VL checkpoint '{self.base_checkpoint}': {exc}"
            ) from exc

        lora_config = peft.LoraConfig(
            r=self.recipe.r,
            lora_alpha=self.recipe.alpha,
            lora_dropout=self.recipe.dropout,
            target_modules=list(self.recipe.target_modules),
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = peft.get_peft_model(model, lora_config)

        visual = _visual_tower(model)
        visual.requires_grad_(self.recipe.vision == "lora_llm")

        if self.recipe.gradient_checkpointing:
            enable = getattr(model, "activation_checkpointing_enable", None) or getattr(
                model, "gradient_checkpointing_enable", None
            )
            if callable(enable):
                enable()
        config = getattr(model, "config", None)
        if config is not None:
            config.use_cache = False
        enable_inputs = getattr(model, "enable_input_require_grads", None)
        if callable(enable_inputs):
            enable_inputs()

        model.to(self._resolved_device)
        self._processor = processor
        self.model = model
        self._optimizer = self._build_optimizer(torch, model)
        self._scheduler = self._build_scheduler(transformers)
        self._prepared = True

    def _build_optimizer(self, torch: Any, model: Any) -> Any:
        lora_params: list[Any] = []
        vit_params: list[Any] = []
        for name, param in model.named_parameters():
            if not getattr(param, "requires_grad", False):
                continue
            if "visual" in str(name):
                vit_params.append(param)
            else:
                lora_params.append(param)
        if not lora_params:
            raise QwenTrainingError(
                "LoRA produced no trainable parameters; check training.lora_target_modules"
            )
        groups: list[dict[str, Any]] = [
            {
                "params": lora_params,
                "lr": self.recipe.learning_rate,
                "weight_decay": self.recipe.weight_decay,
            }
        ]
        if vit_params:
            groups.append(
                {
                    "params": vit_params,
                    "lr": self.recipe.vit_learning_rate,
                    "weight_decay": self.recipe.weight_decay,
                }
            )
        return torch.optim.AdamW(groups)

    def _build_scheduler(self, transformers: Any) -> Any:
        steps_per_epoch = max(
            1,
            math.ceil(len(self.data.entries) / self.recipe.gradient_accumulation_steps),
        )
        if self.max_steps is not None:
            steps_per_epoch = min(steps_per_epoch, self.max_steps)
        total_steps = max(1, steps_per_epoch * self.epochs)
        warmup_steps = int(round(total_steps * self.recipe.warmup_ratio))
        return transformers.get_cosine_schedule_with_warmup(
            self._optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps,
        )

    # -- image and batch preparation --------------------------------------

    def _load_image(self, entry: dict[str, Any]) -> npt.NDArray[np.uint8]:
        image_path = self.root / str(entry.get("image", ""))
        if not image_path.is_file():
            raise QwenTrainingError(
                f"training image not found: '{image_path}'; the data manifest is broken"
            )
        decoded = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if decoded is None:
            raise QwenTrainingError(f"cannot read training image: '{image_path}'")
        rgb = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
        return np.asarray(rgb, dtype=np.uint8)

    def _prepare_image(self, entry: dict[str, Any]) -> npt.NDArray[np.uint8]:
        return qwen.preprocess_image(self._load_image(entry), resolution=self.recipe.resolution)

    def _to_tensors(self, batch: dict[str, Any], labels: Sequence[int] | None) -> dict[str, Any]:
        torch = self._torch
        tensors: dict[str, Any] = {}
        for key, value in batch.items():
            tensor = torch.as_tensor(value)
            if key in {"input_ids", "mm_token_type_ids", "attention_mask"}:
                if tensor.ndim == 1:
                    tensor = tensor.unsqueeze(0)
            tensors[key] = tensor.to(self._resolved_device)
        if labels is not None:
            tensors["labels"] = torch.as_tensor(
                [list(labels)], dtype=torch.long, device=self._resolved_device
            )
        return tensors

    def _build_prompt_batch(self, image: npt.NDArray[np.uint8], prompt: str) -> dict[str, Any]:
        raw = self._processor.apply_chat_template(
            [_user_message(image, prompt)],
            tokenize=True,
            return_dict=True,
            return_tensors=None,
            add_generation_prompt=True,
        )
        batch = dict(raw)
        batch.pop("token_type_ids", None)
        batch["input_ids"] = _flat_ids(batch["input_ids"])
        if "mm_token_type_ids" in batch:
            batch["mm_token_type_ids"] = _flat_ids(batch["mm_token_type_ids"])
        return batch

    def _step(self) -> None:
        self._torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.recipe.max_gradient_norm)
        self._last_lr = float(self._optimizer.param_groups[0]["lr"])
        self._optimizer.step()
        self._scheduler.step()
        self._optimizer.zero_grad(set_to_none=True)

    # -- training ----------------------------------------------------------

    def train_epoch(self, epoch: int) -> float:
        if not self._prepared:
            self.prepare()
        entries = list(self.data.entries)
        start_batch = 0
        if (
            self._resume_state is not None
            and self._resume_state.get("epoch") == epoch
            and not self._resume_state.get("epoch_complete", True)
        ):
            start_batch = int(self._resume_state.get("batch_in_epoch", 0))
        order = epoch_indices(len(entries), self.seed, epoch, start_batch=start_batch)
        self.model.train()
        losses: list[float] = []
        losses_by_level: dict[str, list[float]] = {}
        pending = 0
        steps = 0
        consumed = start_batch
        self._optimizer.zero_grad(set_to_none=True)
        for index in order:
            if self.max_steps is not None and steps >= self.max_steps:
                break
            entry = entries[index]
            level = str(entry.get("level", self.data.level))
            prompt_id = prompt_for_sample(str(entry.get("sample_id", "")), self.recipe.prompts)
            image = self._prepare_image(entry)
            label = str(entry.get("label", ""))
            if not label.strip():
                raise QwenTrainingError(
                    f"training sample '{entry.get('sample_id')}' has an empty label"
                )
            batch, labels = build_batch_lists(
                self._processor,
                image,
                _prompt_text(prompt_id),
                label,
                min_pixels=self.recipe.min_pixels,
                max_pixels=self.recipe.max_pixels,
            )
            outputs = self.model(**self._to_tensors(batch, labels), use_cache=False)
            loss = outputs.loss
            losses.append(float(loss.detach()))
            losses_by_level.setdefault(level, []).append(float(loss.detach()))
            (loss / self.recipe.gradient_accumulation_steps).backward()
            pending += 1
            consumed += 1
            if pending >= self.recipe.gradient_accumulation_steps:
                self._step()
                pending = 0
                steps += 1
                self._global_step += 1
                self._write_periodic_checkpoint(epoch, consumed, len(entries))
        if pending:
            if self.max_steps is None or steps < self.max_steps:
                self._step()
                steps += 1
                self._global_step += 1
                self._write_periodic_checkpoint(epoch, consumed, len(entries))
        if not losses:
            raise QwenTrainingError("the training split produced no batches")
        self.last_train_loss_by_level = {
            level: sum(values) / len(values) for level, values in losses_by_level.items() if values
        }
        epoch_complete = consumed >= len(entries)
        self.write_checkpoint(
            epoch,
            global_step=self._global_step,
            batch_in_epoch=consumed,
            epoch_complete=epoch_complete,
            upload=False,
        )
        return sum(losses) / len(losses)

    def _write_periodic_checkpoint(self, epoch: int, consumed: int, samples: int) -> None:
        """Save mid-epoch checkpoints only: the epoch-end write owns the final state."""
        save_steps = self.recipe.save_steps
        if not save_steps or self._global_step % save_steps != 0:
            return
        if consumed >= samples:
            return
        self.write_checkpoint(
            epoch,
            global_step=self._global_step,
            batch_in_epoch=consumed,
            epoch_complete=False,
        )

    def validate(self, epoch: int) -> tuple[float, list[tuple[str, str]]]:
        if not self._prepared:
            self.prepare()
        torch = self._torch
        self.model.eval()
        prompt = _prompt_text(self.recipe.eval_prompt)
        grouped: dict[str, list[dict[str, Any]]] = {}
        for entry in self.data.validation_entries:
            level = str(entry.get("level", self.data.level))
            grouped.setdefault(level, []).append(entry)
        loss_by_level: dict[str, float] = {}
        predictions_by_level: dict[str, list[tuple[str, str]]] = {}
        predictions: list[tuple[str, str]] = []
        # Greedy generation with a KV cache is much faster over the validation
        # split. Gradient checkpointing forces ``use_cache=False``, so disable
        # it for the read-only validation pass and restore it afterwards.
        checkpointing_disabled = False
        if self.recipe.gradient_checkpointing:
            disable = getattr(self.model, "activation_checkpointing_disable", None) or getattr(
                self.model, "gradient_checkpointing_disable", None
            )
            if callable(disable):
                disable()
                checkpointing_disabled = True
        config = getattr(self.model, "config", None)
        if config is not None:
            config.use_cache = True
        try:
            with torch.no_grad():
                for level, level_entries in grouped.items():
                    max_new_tokens = qwen.MAX_NEW_TOKENS.get(level, self.recipe.max_new_tokens)
                    level_losses: list[float] = []
                    level_predictions: list[tuple[str, str]] = []
                    for entry in level_entries:
                        label = str(entry.get("label", ""))
                        if not label.strip():
                            raise QwenTrainingError(
                                f"validation sample '{entry.get('sample_id')}' has an empty label"
                            )
                        image = self._prepare_image(entry)
                        batch, labels = build_batch_lists(
                            self._processor,
                            image,
                            prompt,
                            label,
                            min_pixels=self.recipe.min_pixels,
                            max_pixels=self.recipe.max_pixels,
                        )
                        outputs = self.model(**self._to_tensors(batch, labels), use_cache=False)
                        level_losses.append(float(outputs.loss.detach()))

                        prompt_batch = self._build_prompt_batch(image, prompt)
                        prompt_tensors = self._to_tensors(prompt_batch, None)
                        with torch.inference_mode():
                            generated = self.model.generate(
                                **prompt_tensors,
                                max_new_tokens=max_new_tokens,
                                do_sample=False,
                                use_cache=True,
                            )
                        prompt_length = int(prompt_tensors["input_ids"].shape[-1])
                        trimmed = generated[:, prompt_length:]
                        decoded = self._processor.batch_decode(trimmed, skip_special_tokens=True)
                        level_predictions.append(
                            (label, str(decoded[0]).strip() if decoded else "")
                        )
                    if not level_losses:
                        raise QwenTrainingError(f"the validation split has no '{level}' samples")
                    loss_by_level[level] = sum(level_losses) / len(level_losses)
                    predictions_by_level[level] = level_predictions
                    predictions.extend(level_predictions)
        finally:
            if checkpointing_disabled:
                enable = getattr(self.model, "activation_checkpointing_enable", None) or getattr(
                    self.model, "gradient_checkpointing_enable", None
                )
                if callable(enable):
                    enable()
            if config is not None:
                config.use_cache = False
            self.model.train()
        if not loss_by_level:
            raise QwenTrainingError("the validation split is empty")
        self.last_validation = {
            "loss_by_level": loss_by_level,
            "predictions_by_level": predictions_by_level,
        }
        return sum(loss_by_level.values()) / len(loss_by_level), predictions

    # -- checkpoints -------------------------------------------------------

    def best_metrics(self) -> tuple[float, float]:
        manifest = self.output / "checkpoint" / "best" / "best.json"
        if not manifest.is_file():
            return -1.0, float("inf")
        try:
            payload = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return -1.0, float("inf")
        accuracy = payload.get("accuracy")
        cer = payload.get("val_cer")
        return (
            float(accuracy) if isinstance(accuracy, (int, float)) else -1.0,
            float(cer) if isinstance(cer, (int, float)) else float("inf"),
        )

    def best_epoch(self) -> int | None:
        manifest = self.output / "checkpoint" / "best" / "best.json"
        if not manifest.is_file():
            return None
        try:
            payload = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        epoch = payload.get("epoch")
        return int(epoch) if isinstance(epoch, int) else None

    def mark_best(self, epoch: int, accuracy: float, cer: float) -> None:
        if not self._prepared:
            self.prepare()
        best = self.output / "checkpoint" / "best"
        best.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(str(best))
        payload: dict[str, Any] = {
            "epoch": epoch,
            "accuracy": float(accuracy),
            "val_cer": float(cer) if math.isfinite(cer) else None,
            "config_sha256": self.config.sha256,
        }
        if self._val_by_level is not None:
            payload["val_by_level"] = self._val_by_level
        if self._selection is not None:
            payload["selection"] = self._selection
            payload["selection_metric"] = self._selection.get("metric")
        (best / "best.json").write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    def set_validation_details(
        self, val_by_level: dict[str, Any], selection: dict[str, Any]
    ) -> None:
        """Store the per-level validation details written by the next ``mark_best``."""
        self._val_by_level = val_by_level
        self._selection = selection

    def write_checkpoint(
        self,
        epoch: int,
        *,
        global_step: int,
        batch_in_epoch: int,
        epoch_complete: bool,
        upload: bool = True,
    ) -> Path:
        """Write ``checkpoint/latest`` and upload it after the metadata lands."""
        if not self._prepared:
            self.prepare()
        latest = self.output / "checkpoint" / "latest"
        latest.mkdir(parents=True, exist_ok=True)
        self._global_step = int(global_step)
        self._batch_in_epoch = int(batch_in_epoch)
        self._epoch_complete = bool(epoch_complete)
        self.model.save_pretrained(str(latest))
        self._torch.save(self._optimizer.state_dict(), latest / "optimizer.pt")
        payload = {
            "epoch": int(epoch),
            "global_step": self._global_step,
            "batch_in_epoch": self._batch_in_epoch,
            "epoch_complete": self._epoch_complete,
            "config_sha256": self.config.sha256,
            "data_manifest_sha256": self.data.sha256,
            "gpu_hours_cumulative": self._gpu_offset + self.gpu_hours(),
        }
        (latest / "latest.json").write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        if upload and self.recipe.checkpoint_repo:
            self._checkpoint_uploader(latest, self.recipe.checkpoint_repo)
        return latest

    def save_checkpoint(self, epoch: int) -> Path:
        batch_in_epoch = (
            self._batch_in_epoch if self._batch_in_epoch is not None else len(self.data.entries)
        )
        return self.write_checkpoint(
            epoch,
            global_step=self._global_step,
            batch_in_epoch=batch_in_epoch,
            epoch_complete=self._epoch_complete,
        )

    def set_gpu_offset(self, hours: float) -> None:
        """Seed the cumulative GPU-hours base after a resume."""
        self._gpu_offset = float(hours)

    def resume_state(self) -> dict[str, Any] | None:
        """Read and validate ``latest.json`` without loading the adapter weights."""
        metadata_path = self.output / "checkpoint" / "latest" / "latest.json"
        if not metadata_path.is_file():
            return None
        try:
            payload = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise QwenTrainingError(
                f"cannot resume: invalid checkpoint metadata '{metadata_path}': {exc}"
            ) from exc
        if not isinstance(payload, dict):
            raise QwenTrainingError(
                f"cannot resume: checkpoint metadata '{metadata_path}' is not an object"
            )
        samples = len(self.data.entries)
        epoch, batch_in_epoch, global_step = resume_position(
            payload,
            samples=samples,
            gradient_accumulation_steps=self.recipe.gradient_accumulation_steps,
            max_steps=self.max_steps,
        )
        gpu_hours = payload.get("gpu_hours_cumulative")
        return {
            "epoch": epoch,
            "global_step": global_step,
            "batch_in_epoch": batch_in_epoch,
            "epoch_complete": bool(payload.get("epoch_complete", batch_in_epoch >= samples)),
            "gpu_hours_cumulative": (
                float(gpu_hours)
                if isinstance(gpu_hours, (int, float)) and not isinstance(gpu_hours, bool)
                else None
            ),
        }

    def load_checkpoint(self, epoch: int | None) -> None:
        if not self._prepared:
            self.prepare()
        latest = self.output / "checkpoint" / "latest"
        if not latest.is_dir():
            raise QwenTrainingError(
                f"cannot resume: checkpoint '{latest}' is missing; rerun without resume"
            )
        metadata_path = latest / "latest.json"
        if not metadata_path.is_file():
            raise QwenTrainingError(
                f"cannot resume: checkpoint metadata '{metadata_path}' is missing"
            )
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise QwenTrainingError(
                f"cannot resume: invalid checkpoint metadata '{metadata_path}': {exc}"
            ) from exc
        if not isinstance(metadata, dict):
            raise QwenTrainingError(
                f"cannot resume: checkpoint metadata '{metadata_path}' is not an object"
            )
        for key, expected, label in (
            ("config_sha256", self.config.sha256, "config"),
            ("data_manifest_sha256", self.data.sha256, "data manifest"),
        ):
            recorded = metadata.get(key)
            if recorded != expected:
                raise QwenTrainingError(
                    f"cannot resume: checkpoint {label} hash {recorded!r} does not match "
                    f"the current hash {expected!r}; rerun without --resume or use --force"
                )
        if "epoch" not in metadata:
            raise QwenTrainingError(
                f"cannot resume: checkpoint metadata '{metadata_path}' is missing 'epoch'"
            )
        try:
            checkpoint_epoch, batch_in_epoch, global_step = resume_position(
                metadata,
                samples=len(self.data.entries),
                gradient_accumulation_steps=self.recipe.gradient_accumulation_steps,
                max_steps=self.max_steps,
            )
        except QwenTrainingError as exc:
            raise QwenTrainingError(f"cannot resume: {exc}") from exc
        if epoch is not None and checkpoint_epoch != int(epoch):
            raise QwenTrainingError(
                f"cannot resume: checkpoint epoch {checkpoint_epoch} does not match "
                f"history epoch {int(epoch)}"
            )
        weights_path = latest / "adapter_model.safetensors"
        if weights_path.is_file():
            safetensors = _require("safetensors.torch")
            weights = safetensors.load_file(str(weights_path))
        else:
            binary = latest / "adapter_model.bin"
            if not binary.is_file():
                raise QwenTrainingError(f"cannot resume: no adapter weights under '{latest}'")
            weights = self._torch.load(str(binary), map_location=self._resolved_device)
        self._peft.set_peft_model_state_dict(self.model, weights)
        optimizer = latest / "optimizer.pt"
        if optimizer.is_file():
            self._optimizer.load_state_dict(
                self._torch.load(str(optimizer), map_location=self._resolved_device)
            )
        self._global_step = global_step
        self._batch_in_epoch = batch_in_epoch
        self._epoch_complete = bool(
            metadata.get("epoch_complete", batch_in_epoch >= len(self.data.entries))
        )
        gpu_hours = metadata.get("gpu_hours_cumulative")
        self._gpu_offset = (
            float(gpu_hours)
            if isinstance(gpu_hours, (int, float)) and not isinstance(gpu_hours, bool)
            else 0.0
        )
        self._resume_state = {
            "epoch": checkpoint_epoch,
            "global_step": global_step,
            "batch_in_epoch": batch_in_epoch,
            "epoch_complete": self._epoch_complete,
            "gpu_hours_cumulative": (
                self._gpu_offset if isinstance(gpu_hours, (int, float)) else None
            ),
        }
        # The LR schedule depends on the total epoch budget. A run split
        # across sessions can resume with a larger budget (e.g. 1 -> 2
        # epochs); restoring the old scheduler state would keep the LR at the
        # end of the previous cosine and train the next epoch at ~0. Rebuild
        # it for the current budget and advance it to the checkpoint step.
        completed_steps = global_step
        if completed_steps:
            if hasattr(self._scheduler, "last_epoch") and hasattr(self._scheduler, "get_lr"):
                scheduler = self._scheduler
                scheduler.last_epoch = completed_steps
                previous = getattr(scheduler, "_get_lr_called_within_step", None)
                if previous is not None:
                    scheduler._get_lr_called_within_step = True
                try:
                    learning_rates = scheduler.get_lr()
                finally:
                    if previous is not None:
                        scheduler._get_lr_called_within_step = previous
                for group, lr in zip(self._optimizer.param_groups, learning_rates, strict=True):
                    group["lr"] = float(lr)
                if self._optimizer.param_groups:
                    self._last_lr = float(self._optimizer.param_groups[0]["lr"])
            else:
                self._scheduler.step(completed_steps)

    def export(self) -> Path:
        if not self._prepared:
            self.prepare()
        best = self.output / "checkpoint" / "best"
        if not best.is_dir():
            accuracy, cer = self.best_metrics()
            self.mark_best(self.epochs, max(accuracy, 0.0), cer)
        transformers = self._transformers
        torch = self._torch
        dtype = torch.bfloat16 if self._resolved_device != "cpu" else torch.float32
        try:
            base = transformers.Qwen3VLForConditionalGeneration.from_pretrained(
                self.base_checkpoint,
                dtype=dtype,
                attn_implementation="sdpa",
            )
            peft_model = self._peft.PeftModel.from_pretrained(base, str(best))
            merged = peft_model.merge_and_unload()
        except Exception as exc:
            raise QwenTrainingError(f"cannot merge and export the best adapter: {exc}") from exc
        target = self.output / "export"
        target.mkdir(parents=True, exist_ok=True)
        merged.save_pretrained(str(target))
        self._processor.save_pretrained(str(target))
        accuracy, cer = self.best_metrics()
        (target / "README.md").write_text(
            model_card(
                recipe=self.recipe,
                base_checkpoint=self.base_checkpoint,
                samples=len(self.data.entries),
                validation_samples=len(self.data.validation_entries),
                data_sha256=self.data.sha256,
                best_epoch=self.best_epoch(),
                best_accuracy=accuracy if accuracy >= 0.0 else None,
                best_cer=cer if math.isfinite(cer) else None,
                mix=self.data.mix,
                levels=self.data.levels,
            ),
            encoding="utf-8",
        )
        return target

    # -- facts -------------------------------------------------------------

    def gpu_hours(self) -> float:
        if self._resolved_device == "cpu":
            return 0.0
        return (time.perf_counter() - self._started) / 3600.0

    def current_lr(self) -> float | None:
        if self._last_lr is not None:
            return self._last_lr
        if self._scheduler is None:
            return None
        try:
            return float(self._scheduler.get_last_lr()[0])
        except Exception:
            return None


# ---------------------------------------------------------------------------
# Builder
# ---------------------------------------------------------------------------


def build_qwen_trainer(
    config: TrainingConfig,
    data: DataManifest,
    root: Path,
    output: Path,
    device: str,
    *,
    vision: str | None = None,
    epochs: int | None = None,
    max_steps: int | None = None,
) -> QwenLoraTrainer:
    """Build the real ``qwen`` trainer for ``run_training``."""
    recipe = load_lora_recipe(config, vision)
    resolved_epochs = int(epochs if epochs is not None else recipe.epochs)
    runtime = QwenRuntime(
        config=config,
        data=data,
        root=root,
        output=output,
        device=device,
        recipe=recipe,
        epochs=resolved_epochs,
        max_steps=max_steps,
    )
    return QwenLoraTrainer(
        runtime=runtime,
        recipe=recipe,
        model=None,
        base_checkpoint=config.base_checkpoint,
        output=output,
        epochs=resolved_epochs,
        patience=recipe.early_stopping_patience,
    )


__all__ = [
    "DEFAULT_PROMPTS",
    "DEFAULT_VISION",
    "VISION_MODES",
    "LoraRecipe",
    "QwenLoraTrainer",
    "QwenRuntime",
    "QwenTrainingError",
    "build_batch_lists",
    "build_qwen_trainer",
    "canonical_vision",
    "compute_labels",
    "epoch_indices",
    "load_lora_recipe",
    "model_card",
    "prompt_for_sample",
    "resume_position",
    "resume_step_count",
    "upload_checkpoint",
]
