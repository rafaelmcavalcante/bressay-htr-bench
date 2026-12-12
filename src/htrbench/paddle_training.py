"""PaddleOCR recognizer fine-tuning backend for the shared training harness.

Issue #39 delivered the model-agnostic harness (data manifest, label cleanup,
history, checkpoint contract and export ordering). This module is the real
``paddleocr`` backend consumed by ``htrbench train``:

- it trains ``PP-OCRv6_medium_rec`` from the official pretrained checkpoint;
- it writes one ``history.jsonl`` record per epoch, with ``val_cer`` computed by
  ``htrbench.metrics`` over the validation split;
- it keeps the best checkpoint by validation accuracy (tie-broken by CER) and
  stops early;
- it exports the best weights to the Paddle inference format consumed by
  ``paddle.build_engine(model_dir=...)``;
- it never truncates a label: the training data writer refuses a label above
  the configured ``max_text_length`` and refuses a character outside the
  faithful ``ppocrv6`` dictionary.

The heavy PaddleOCR modules are imported lazily inside :class:`PaddleRuntime`,
so the main test environment (without ``paddle``/``paddleocr``) can import this
module and exercise the data/selection seams with fakes.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from htrbench.metrics import score
from htrbench.training import DataManifest, TrainingConfig, TrainingError

DEFAULT_REPO_URL = "https://github.com/PaddlePaddle/PaddleOCR.git"
# Commit of PaddleOCR main used when the ticket was implemented (#13). The
# manifest records the resolved commit so a future drift is visible.
DEFAULT_REPO_REV = "5cf92330404ea5860077b488557bdce2268e980e"
DEFAULT_PRETRAINED_URL = (
    "https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/"
    "PP-OCRv6_medium_rec_pretrained.pdparams"
)
DEFAULT_REPO_PATH = Path.home() / ".cache" / "htrbench" / "PaddleOCR"
DEFAULT_DICT_NAME = "ppocrv6_dict.txt"
OFFICIAL_CONFIG = "configs/rec/PP-OCRv6/PP-OCRv6_medium_rec.yml"


class PaddleTrainingError(TrainingError):
    """Raised when the PaddleOCR backend cannot prepare or run the training."""


@dataclass(frozen=True)
class PaddleDataset:
    """PaddleOCR label files written for one training run."""

    root: Path
    train_list: Path
    val_list: Path
    dict_path: Path
    max_text_length: int
    train_count: int
    val_count: int


def resolve_max_text_length(
    configured: int | None,
    margin: int,
    max_label_length: int,
) -> int:
    """Return the effective ``max_text_length`` without ever shrinking labels."""
    if configured is not None:
        if isinstance(configured, bool) or not isinstance(configured, int):
            raise PaddleTrainingError("max_text_length must be an integer")
        if configured < max_label_length:
            raise PaddleTrainingError(
                f"max_text_length {configured} is below the observed label length "
                f"{max_label_length}; labels are never truncated"
            )
        return configured
    if isinstance(margin, bool) or not isinstance(margin, int) or margin < 0:
        raise PaddleTrainingError("max_text_length_margin must be a non-negative integer")
    return max_label_length + margin


def _load_character_dict(path: str | Path) -> list[str]:
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        raise PaddleTrainingError(f"cannot read character dictionary '{path}': {exc}") from exc
    characters = [line.rstrip("\r\n") for line in text.splitlines()]
    return [character for character in characters if character]


def write_paddle_dataset(
    train_entries: Sequence[dict[str, Any]],
    validation_entries: Sequence[dict[str, Any]],
    output_dir: str | Path,
    *,
    root: str | Path,
    character_dict_path: str | Path,
    max_text_length: int,
    use_space_char: bool = True,
) -> PaddleDataset:
    """Write ``train.txt``/``val.txt`` for PaddleOCR and validate every label.

    The label files use absolute image paths and ``\\t`` as the delimiter. Any
    label above ``max_text_length`` or with a character outside the pretrained
    dictionary raises instead of being silently dropped by
    ``BaseRecLabelEncode``.
    """
    root_path = Path(root).resolve()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    characters = _load_character_dict(character_dict_path)
    if use_space_char:
        characters.append(" ")
    allowed = set(characters)

    train_list = output / "train.txt"
    val_list = output / "val.txt"
    dict_path = output / DEFAULT_DICT_NAME
    shutil.copyfile(character_dict_path, dict_path)

    def serialise(entries: Sequence[dict[str, Any]], destination: Path) -> int:
        lines: list[str] = []
        seen: set[str] = set()
        for entry in entries:
            sample_id = str(entry.get("sample_id", ""))
            label = str(entry.get("label", ""))
            image = str(entry.get("image", ""))
            if not label.strip():
                raise PaddleTrainingError(f"sample '{sample_id}' has an empty label")
            if "\t" in label or "\n" in label or "\r" in label:
                raise PaddleTrainingError(f"sample '{sample_id}' label contains a delimiter")
            if len(label) > max_text_length:
                raise PaddleTrainingError(
                    f"sample '{sample_id}' label has {len(label)} characters, above "
                    f"max_text_length {max_text_length}; labels are never truncated"
                )
            missing = sorted(set(label) - allowed)
            if missing:
                raise PaddleTrainingError(
                    f"sample '{sample_id}' uses characters outside the pretrained "
                    f"dictionary: {''.join(missing)!r}"
                )
            image_path = Path(image)
            if not image_path.is_absolute():
                image_path = root_path / image_path
            if sample_id in seen:
                continue
            seen.add(sample_id)
            lines.append(f"{image_path.as_posix()}\t{label}")
        destination.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        return len(lines)

    train_count = serialise(train_entries, train_list)
    val_count = serialise(validation_entries, val_list)
    if train_count == 0:
        raise PaddleTrainingError("training split is empty")
    if val_count == 0:
        raise PaddleTrainingError("validation split is empty")
    return PaddleDataset(
        root=output,
        train_list=train_list,
        val_list=val_list,
        dict_path=dict_path,
        max_text_length=max_text_length,
        train_count=train_count,
        val_count=val_count,
    )


def ensure_paddleocr_repo(
    path: str | Path = DEFAULT_REPO_PATH,
    *,
    url: str = DEFAULT_REPO_URL,
    revision: str = DEFAULT_REPO_REV,
    runner: Any | None = None,
) -> Path:
    """Clone PaddleOCR at ``revision`` when the local checkout is absent."""
    repo = Path(path)
    run = runner or subprocess.run
    if (repo / ".git").is_dir():
        return repo
    repo.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "git",
        "clone",
        "--filter=blob:none",
        "--sparse",
        url,
        str(repo),
    ]
    result = run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise PaddleTrainingError(f"cannot clone PaddleOCR into '{repo}': {result.stderr.strip()}")
    result = run(
        ["git", "-C", str(repo), "sparse-checkout", "set", "ppocr", "tools", "configs/rec"],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise PaddleTrainingError(f"cannot prepare PaddleOCR checkout: {result.stderr.strip()}")
    result = run(
        ["git", "-C", str(repo), "fetch", "--depth", "1", "origin", revision],
        capture_output=True,
        text=True,
    )
    if result.returncode == 0:
        result = run(
            ["git", "-C", str(repo), "checkout", revision],
            capture_output=True,
            text=True,
        )
    if result.returncode != 0:
        raise PaddleTrainingError(
            f"cannot check out PaddleOCR revision {revision}: {result.stderr.strip()}"
        )
    return repo


def repo_commit(repo: str | Path) -> str:
    """Return the checked-out PaddleOCR commit, or ``unknown``."""
    try:
        result = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return "unknown"
    return result.stdout.strip() if result.returncode == 0 else "unknown"


class PaddleRecognizerTrainer:
    """Harness-facing trainer around a PaddleOCR runtime.

    ``runtime`` is any object implementing the subset used here. The real
    implementation is :class:`PaddleRuntime`; tests inject a fake to exercise
    best-checkpoint selection, early stopping and export ordering without
    importing Paddle.
    """

    def __init__(
        self,
        *,
        runtime: Any,
        epochs: int,
        patience: int | None,
        output: Path,
        history: list[dict[str, Any]] | None = None,
    ) -> None:
        self.runtime = runtime
        self.epochs = epochs
        self.patience = patience
        self.output = output
        best = getattr(runtime, "best_metrics", None)
        if callable(best):
            accuracy, cer = best()
            self._best_accuracy = float(accuracy)
            self._best_cer = float(cer)
        else:
            self._best_accuracy = -1.0
            self._best_cer = float("inf")
        self._stale_epochs = 0
        self._stop = False
        self._prepared = False

    def prepare(self) -> None:
        if not self._prepared:
            self.runtime.prepare()
            self._prepared = True

    def train_epoch(self, epoch: int) -> float:
        self.prepare()
        return float(self.runtime.train_epoch(epoch))

    def validate(self, epoch: int) -> tuple[float, list[tuple[str, str]]]:
        val_loss, predictions = self.runtime.validate(epoch)
        accuracy = _accuracy(predictions)
        cer = _cer(predictions)
        # Accuracy is the nominal selection metric, but exact match is ~0 on
        # long handwritten lines early in fine-tuning. A tie on accuracy is
        # broken by CER so patience does not stop while the model still learns.
        improved = accuracy > self._best_accuracy + 1e-9 or (
            abs(accuracy - self._best_accuracy) <= 1e-9 and cer < self._best_cer - 1e-9
        )
        if improved:
            self._best_accuracy = accuracy
            self._best_cer = cer
            self._stale_epochs = 0
            self.runtime.mark_best(epoch, accuracy, cer)
        else:
            self._stale_epochs += 1
            if self.patience is not None and self._stale_epochs >= self.patience:
                self._stop = True
        return float(val_loss), predictions

    def should_stop(self) -> bool:
        return self._stop

    def save_checkpoint(self, epoch: int) -> Path:
        self.prepare()
        return cast("Path", self.runtime.save_checkpoint(epoch))

    def load_checkpoint(self, epoch: int | None) -> None:
        self.prepare()
        self.runtime.load_checkpoint(epoch)

    def export(self) -> Path:
        return cast("Path", self.runtime.export())

    def gpu_hours(self) -> float:
        return float(self.runtime.gpu_hours())

    def current_lr(self) -> float | None:
        current = getattr(self.runtime, "current_lr", None)
        return float(current()) if callable(current) else None

    def describe(self) -> dict[str, Any]:
        describe = getattr(self.runtime, "describe", None)
        if callable(describe):
            return cast("dict[str, Any]", describe())
        return {"kind": "paddleocr"}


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


class PaddleRuntime:
    """Real PaddleOCR training runtime (lazy imports, GPU aware)."""

    def __init__(
        self,
        *,
        config: TrainingConfig,
        data: DataManifest,
        root: Path,
        output: Path,
        device: str,
        epochs: int,
        max_steps: int | None = None,
        repo_path: str | Path | None = None,
        pretrained_url: str | None = None,
        revision: str | None = None,
    ) -> None:
        if config.model != "paddleocr":
            raise PaddleTrainingError(f"PaddleRuntime cannot train model '{config.model}'")
        self.config = config
        self.data = data
        self.root = root
        self.output = output
        self.device = device
        self.epochs = epochs
        self.max_steps = max_steps
        source = cast("dict[str, Any]", config.raw.get("source") or {})
        self.repo_path = Path(repo_path or source.get("repo_path") or DEFAULT_REPO_PATH)
        self.pretrained_url = str(
            pretrained_url or source.get("pretrained_weights") or DEFAULT_PRETRAINED_URL
        )
        self.revision = str(revision or source.get("revision") or DEFAULT_REPO_REV)
        self.dataset: PaddleDataset | None = None
        self.max_text_length = resolve_max_text_length(
            config.data.get("max_text_length"),
            int(config.data.get("max_text_length_margin", 0)),
            data.max_label_length,
        )
        self._started = time.perf_counter()
        self._prepared = False
        self._paddle: Any = None
        self._model: Any = None
        self._loss: Any = None
        self._optimizer: Any = None
        self._lr_scheduler: Any = None
        self._post_process: Any = None
        self._train_loader: Any = None
        self._val_loader: Any = None
        self._config_dict: dict[str, Any] = {}
        existing_best = output / "checkpoint" / "best" / "model.pdparams"
        self._best_path: Path | None = existing_best if existing_best.is_file() else None
        self._latest_path: Path | None = None

    # -- setup -------------------------------------------------------------

    def prepare(self) -> None:
        if self._prepared:
            return
        repo = ensure_paddleocr_repo(
            self.repo_path,
            revision=self.revision,
        )
        if str(repo) not in sys.path:
            sys.path.insert(0, str(repo))
        try:
            import paddle as paddle_module  # type: ignore[import-not-found]
            from ppocr.data import build_dataloader  # type: ignore[import-not-found]
            from ppocr.losses import build_loss  # type: ignore[import-not-found]
            from ppocr.modeling.architectures import (  # type: ignore[import-not-found]
                build_model,
            )
            from ppocr.optimizer import build_optimizer  # type: ignore[import-not-found]
            from ppocr.postprocess import (  # type: ignore[import-not-found]
                build_post_process,
            )
            from ppocr.utils.logging import get_logger  # type: ignore[import-not-found]
            from ppocr.utils.save_load import load_model  # type: ignore[import-not-found]
        except ImportError as exc:  # pragma: no cover - depends on the GPU env
            raise PaddleTrainingError(
                "the PaddleOCR training environment is not available: "
                f"{exc}; run 'make paddle-env' (or the molab setup) first"
            ) from exc

        self._paddle = paddle_module
        if self.device == "gpu" and not paddle_module.is_compiled_with_cuda():
            raise PaddleTrainingError("GPU training requested but Paddle has no CUDA support")
        paddle_module.set_device("gpu:0" if self.device == "gpu" else "cpu")

        logger = get_logger()
        yaml_config = self._build_config(repo)
        post_process = build_post_process(yaml_config["PostProcess"], yaml_config["Global"])
        char_count = len(post_process.character)
        head = yaml_config["Architecture"]["Head"]
        if head["name"] == "MultiHead":
            head["out_channels_list"] = {
                "CTCLabelDecode": char_count,
                "NRTRLabelDecode": char_count + 3,
            }
        else:
            head["out_channels"] = char_count

        paddle_device = "gpu:0" if self.device == "gpu" else "cpu"
        train_loader = build_dataloader(yaml_config, "Train", paddle_device, logger)
        val_loader = build_dataloader(yaml_config, "Eval", paddle_device, logger)

        model = build_model(yaml_config["Architecture"])
        loss = build_loss(yaml_config["Loss"])
        optimizer, lr_scheduler, _wd = build_optimizer(
            yaml_config["Optimizer"],
            epochs=self.epochs,
            step_each_epoch=len(train_loader),
            model=model,
        )
        try:
            load_model(yaml_config, model, optimizer, "rec")
        except Exception as exc:  # pragma: no cover - network/model path
            raise PaddleTrainingError(
                f"cannot load the PP-OCRv6 pretrained checkpoint: {exc}"
            ) from exc

        self._config_dict = yaml_config
        self._model = model
        self._loss = loss
        self._optimizer = optimizer
        self._lr_scheduler = lr_scheduler
        self._post_process = post_process
        self._train_loader = train_loader
        self._val_loader = val_loader
        self._prepared = True

    def _build_config(self, repo: Path) -> dict[str, Any]:
        import yaml

        official = repo / OFFICIAL_CONFIG
        if not official.is_file():
            raise PaddleTrainingError(f"PaddleOCR config not found: '{official}'")
        raw = yaml.safe_load(official.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise PaddleTrainingError(f"invalid PaddleOCR config: '{official}'")
        cfg = cast("dict[str, Any]", raw)

        limit = self.max_text_length
        global_config = cfg["Global"]
        global_config.update(
            {
                "model_name": "PP-OCRv6_medium_rec",
                "use_gpu": self.device == "gpu",
                "distributed": False,
                "epoch_num": self.epochs,
                "save_model_dir": str(self.output / "paddle"),
                "save_epoch_step": 1,
                "eval_batch_step": [0, 1],
                "eval_batch_epoch": 1,
                "print_batch_step": 10,
                "max_text_length": limit,
                "pretrained_model": self.pretrained_url,
                "checkpoints": None,
                "save_inference_dir": None,
                "use_visualdl": False,
                "cal_metric_during_train": False,
                "character_dict_path": None,
            }
        )
        optimizer = cfg["Optimizer"]
        optimizer.update(
            {
                "name": "Adam",
                "beta1": 0.9,
                "beta2": 0.999,
                "lr": {
                    "name": "Cosine",
                    "learning_rate": float(self.config.training["learning_rate"]),
                    "warmup_epoch": int(self.config.training.get("warmup_epochs", 0)),
                },
                "regularizer": {
                    "name": "L2",
                    "factor": float(self.config.training.get("l2_decay", 3e-5)),
                },
            }
        )
        cfg["Architecture"]["Head"]["head_list"][1]["NRTRHead"]["max_text_length"] = limit
        cfg["Metric"] = {"name": "RecMetric", "main_indicator": "acc"}

        dataset = write_paddle_dataset(
            self.data.entries,
            self.data.validation_entries,
            self.output / "paddle_data",
            root=self.root,
            character_dict_path=repo / "ppocr" / "utils" / "dict" / DEFAULT_DICT_NAME,
            max_text_length=limit,
            use_space_char=bool(global_config.get("use_space_char", True)),
        )
        self.dataset = dataset
        global_config["character_dict_path"] = str(dataset.dict_path)
        cfg["PostProcess"]["character_dict_path"] = str(dataset.dict_path)
        cfg["Train"]["dataset"]["data_dir"] = str(dataset.root)
        cfg["Train"]["dataset"]["label_file_list"] = [str(dataset.train_list)]
        for transform in cfg["Train"]["dataset"]["transforms"]:
            if isinstance(transform, dict) and "RecConAug" in transform:
                transform["RecConAug"]["max_text_length"] = limit
        cfg["Eval"]["dataset"]["data_dir"] = str(dataset.root)
        cfg["Eval"]["dataset"]["label_file_list"] = [str(dataset.val_list)]
        cfg["Train"]["loader"]["num_workers"] = max(
            0, int(cfg["Train"]["loader"].get("num_workers", 0))
        )
        cfg["Eval"]["loader"]["num_workers"] = max(
            0, int(cfg["Eval"]["loader"].get("num_workers", 0))
        )
        cfg["Train"]["loader"]["batch_size_per_card"] = int(
            self.config.training.get("batch_size", cfg["Train"]["loader"]["batch_size_per_card"])
        )
        cfg["Eval"]["loader"]["batch_size_per_card"] = int(
            cfg["Eval"]["loader"].get("batch_size_per_card", 128)
        )
        return cfg

    # -- training ----------------------------------------------------------

    def train_epoch(self, epoch: int) -> float:
        if not self._prepared:
            self.prepare()
        dataset = self._train_loader.dataset
        if getattr(dataset, "need_reset", False):
            dataset.reset_data_lines(seed=epoch, epoch=epoch)
            if hasattr(self._train_loader.batch_sampler, "set_epoch"):
                self._train_loader.batch_sampler.set_epoch(0)
        self._model.train()
        losses: list[float] = []
        for index, batch in enumerate(self._train_loader):
            if self.max_steps is not None and index >= self.max_steps:
                break
            images = batch[0]
            predictions = self._model(images, data=batch[1:])
            loss = self._loss(predictions, batch)
            value = loss["loss"]
            value.backward()
            self._optimizer.step()
            self._optimizer.clear_grad()
            if not isinstance(self._lr_scheduler, float):
                self._lr_scheduler.step()
            losses.append(float(value))
        if not losses:
            raise PaddleTrainingError("the training loader produced no batches")
        return sum(losses) / len(losses)

    def validate(self, epoch: int) -> tuple[float, list[tuple[str, str]]]:
        if not self._prepared:
            self.prepare()
        paddle_lib = self._paddle
        self._model.eval()
        # The multi-head needs the targets on the gtc branch to produce both
        # heads for the validation loss. Keep the backbone in eval mode (BN and
        # dropout frozen) and only let the head emit the gtc branch.
        head = getattr(self._model, "head", None)
        if head is not None:
            # ``MultiHead`` only emits the gtc branch when the head itself is
            # training; the backbone stays in eval mode.
            head.train()
        losses: list[float] = []
        predictions: list[tuple[str, str]] = []
        with paddle_lib.no_grad():
            for batch in self._val_loader:
                images = batch[0]
                preds = self._model(images, data=batch[1:])
                loss = self._loss(preds, batch)
                losses.append(float(loss["loss"]))
                batch_numpy = [item.numpy() if hasattr(item, "numpy") else item for item in batch]
                ctc = preds["ctc"] if isinstance(preds, dict) else preds
                decoded = self._post_process(ctc, batch_numpy[1])
                text_predictions, text_labels = decoded
                for (prediction, _), (reference, _) in zip(
                    text_predictions, text_labels, strict=False
                ):
                    predictions.append((reference, prediction))
        self._model.train()
        if not losses:
            raise PaddleTrainingError("the validation loader produced no batches")
        return sum(losses) / len(losses), predictions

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

    def mark_best(self, epoch: int, accuracy: float, cer: float) -> None:
        best = self.output / "checkpoint" / "best"
        best.mkdir(parents=True, exist_ok=True)
        self._paddle.save(self._model.state_dict(), str(best / "model.pdparams"))
        payload = {
            "epoch": epoch,
            "accuracy": float(accuracy),
            "val_cer": float(cer) if math.isfinite(cer) else None,
            "config_sha256": self.config.sha256,
        }
        (best / "best.json").write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        self._best_path = best / "model.pdparams"

    def current_lr(self) -> float | None:
        if self._optimizer is None:
            return None
        try:
            return float(self._optimizer.get_lr())
        except Exception:  # pragma: no cover - defensive across Paddle versions
            return None

    def save_checkpoint(self, epoch: int) -> Path:
        checkpoint = self.output / "checkpoint"
        checkpoint.mkdir(parents=True, exist_ok=True)
        latest = checkpoint / "latest"
        self._paddle.save(self._model.state_dict(), str(latest.with_suffix(".pdparams")))
        self._paddle.save(self._optimizer.state_dict(), str(latest.with_suffix(".pdopt")))
        if not isinstance(self._lr_scheduler, float):
            self._paddle.save(self._lr_scheduler.state_dict(), str(latest.with_suffix(".pdls")))
        (checkpoint / "latest.json").write_text(
            json.dumps(
                {
                    "epoch": epoch,
                    "config_sha256": self.config.sha256,
                    "data_manifest_sha256": self.data.sha256,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        self._latest_path = latest.with_suffix(".pdparams")
        return checkpoint / "latest.json"

    def load_checkpoint(self, epoch: int | None) -> None:
        checkpoint = self.output / "checkpoint"
        params = checkpoint / "latest.pdparams"
        optim = checkpoint / "latest.pdopt"
        if not params.is_file():
            raise PaddleTrainingError(
                f"cannot resume: checkpoint '{params}' is missing; rerun without resume"
            )
        self._model.set_state_dict(self._paddle.load(str(params)))
        if optim.is_file():
            self._optimizer.set_state_dict(self._paddle.load(str(optim)))
        scheduler = checkpoint / "latest.pdls"
        if scheduler.is_file() and not isinstance(self._lr_scheduler, float):
            self._lr_scheduler.set_state_dict(self._paddle.load(str(scheduler)))

    def export(self) -> Path:
        if not self._prepared:
            self.prepare()
        from ppocr.utils.export_model import export  # type: ignore[import-not-found]

        if self._best_path is None or not self._best_path.is_file():
            accuracy, cer = self.best_metrics()
            self.mark_best(self.epochs, max(accuracy, 0.0), cer)
        best_path = self._best_path
        if best_path is None:  # pragma: no cover - mark_best always sets it
            raise PaddleTrainingError("cannot export without a best checkpoint")
        target = self.output / "export"
        shutil.rmtree(target, ignore_errors=True)
        cfg = dict(self._config_dict)
        cfg["Global"] = dict(cfg["Global"])
        cfg["Global"]["checkpoints"] = str(best_path.with_suffix(""))
        cfg["Global"]["save_inference_dir"] = str(target)
        cfg["Global"]["distributed"] = False
        try:
            export(cfg)
        except Exception as exc:  # pragma: no cover - depends on Paddle
            raise PaddleTrainingError(f"cannot export the Paddle recognizer: {exc}") from exc
        if not (target / "inference.json").is_file():
            raise PaddleTrainingError(f"export finished without '{target / 'inference.json'}'")
        return target

    def gpu_hours(self) -> float:
        if self.device == "cpu":
            return 0.0
        return (time.perf_counter() - self._started) / 3600.0

    def describe(self) -> dict[str, Any]:
        accuracy, cer = self.best_metrics()
        best_epoch = None
        best_file = self.output / "checkpoint" / "best" / "best.json"
        if best_file.is_file():
            try:
                best_epoch = json.loads(best_file.read_text(encoding="utf-8")).get("epoch")
            except (OSError, json.JSONDecodeError):
                best_epoch = None
        return {
            "kind": "paddleocr",
            "repo": str(self.repo_path),
            "repo_commit": repo_commit(self.repo_path),
            "pretrained_weights": self.pretrained_url,
            "max_text_length": self.max_text_length,
            "max_label_length": self.data.max_label_length,
            "input_shape": [3, 48, 320],
            "early_stopping_patience": self.config.training.get("early_stopping_patience"),
            "best": {
                "epoch": best_epoch,
                "val_cer": cer if math.isfinite(cer) else None,
                "val_accuracy": accuracy if math.isfinite(accuracy) and accuracy >= 0 else None,
            },
        }


def build_paddle_trainer(
    config: TrainingConfig,
    data: DataManifest,
    root: Path,
    output: Path,
    device: str,
    *,
    epochs: int | None = None,
    max_steps: int | None = None,
) -> PaddleRecognizerTrainer:
    """Build the real ``paddleocr`` trainer for ``run_training``."""
    resolved_epochs = int(epochs if epochs is not None else config.training["epochs"])
    patience_raw = config.training.get("early_stopping_patience")
    patience = int(patience_raw) if patience_raw is not None else None
    runtime = PaddleRuntime(
        config=config,
        data=data,
        root=root,
        output=output,
        device=device,
        epochs=resolved_epochs,
        max_steps=max_steps,
    )
    return PaddleRecognizerTrainer(
        runtime=runtime,
        epochs=resolved_epochs,
        patience=patience,
        output=output,
    )


__all__ = [
    "DEFAULT_DICT_NAME",
    "DEFAULT_PRETRAINED_URL",
    "DEFAULT_REPO_PATH",
    "DEFAULT_REPO_REV",
    "DEFAULT_REPO_URL",
    "OFFICIAL_CONFIG",
    "PaddleDataset",
    "PaddleRecognizerTrainer",
    "PaddleRuntime",
    "PaddleTrainingError",
    "build_paddle_trainer",
    "ensure_paddleocr_repo",
    "repo_commit",
    "resolve_max_text_length",
    "write_paddle_dataset",
]
