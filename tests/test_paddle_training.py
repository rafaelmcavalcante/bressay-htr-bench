"""Tests for the real PaddleOCR recognizer backend (issue #13).

The Paddle stack is not installed in the main test environment, so these tests
exercise the seams that do not need a model:

- the label writer that must never truncate a label or drop a character;
- ``max_text_length`` resolution from the observed 30k maximum;
- the trainer orchestration (best checkpoint, early stopping, export) through a
  fake runtime;
- the ``run_training`` wiring that selects the real backend and exports it.

The GPU run itself is verified through the molab harness (see the PR evidence).
"""

import json
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
import yaml
from test_cli import run_module
from test_training import build_index, write_training_config

if TYPE_CHECKING:
    from htrbench.paddle_training import PaddleRuntime

# ---------------------------------------------------------------------------
# Label limit and dataset writer
# ---------------------------------------------------------------------------


class TestMaxTextLength:
    def test_uses_the_observed_maximum_plus_margin(self) -> None:
        from htrbench.paddle_training import resolve_max_text_length

        assert resolve_max_text_length(None, 8, 178) == 186

    def test_rejects_a_configured_limit_below_a_training_label(self) -> None:
        from htrbench.paddle_training import PaddleTrainingError, resolve_max_text_length

        with pytest.raises(PaddleTrainingError):
            resolve_max_text_length(25, 8, 178)

    def test_keeps_an_explicit_limit_that_covers_the_labels(self) -> None:
        from htrbench.paddle_training import resolve_max_text_length

        assert resolve_max_text_length(200, 8, 178) == 200


class TestPaddleDataset:
    def _dict(self, tmp_path: Path, characters: str = "abcdefghijklmnopqrstuvwxyzçáéíã ") -> Path:
        path = tmp_path / "dict.txt"
        path.write_text("\n".join(characters) + "\n", encoding="utf-8")
        return path

    def _entries(self) -> list[dict]:
        return [
            {
                "sample_id": "s1",
                "image": "lines/p1/s1.png",
                "label": "açaí",
            },
            {
                "sample_id": "s2",
                "image": "lines/p2/s2.png",
                "label": "café com pão",
            },
        ]

    def test_writes_label_files_with_absolute_paths_and_copies_the_dict(
        self, tmp_path: Path
    ) -> None:
        from htrbench.paddle_training import write_paddle_dataset

        root = tmp_path / "bressay"
        dataset = write_paddle_dataset(
            self._entries(),
            self._entries()[:1],
            tmp_path / "out",
            root=root,
            character_dict_path=self._dict(tmp_path),
            max_text_length=40,
        )

        train_lines = dataset.train_list.read_text(encoding="utf-8").splitlines()
        assert len(train_lines) == dataset.train_count == 2
        image, label = train_lines[0].split("\t")
        assert Path(image).is_absolute()
        assert image == (root / "lines/p1/s1.png").as_posix()
        assert label == "açaí"
        assert dataset.val_list.read_text(encoding="utf-8").count("\n") == 1
        assert dataset.dict_path.is_file()
        assert dataset.max_text_length == 40

    def test_resolves_a_relative_root_to_absolute_image_paths(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        from htrbench.paddle_training import write_paddle_dataset

        monkeypatch.chdir(tmp_path)
        dataset = write_paddle_dataset(
            self._entries(),
            self._entries()[:1],
            Path("out"),
            root=Path("bressay"),
            character_dict_path=self._dict(tmp_path),
            max_text_length=40,
        )

        image = dataset.train_list.read_text(encoding="utf-8").split("\t")[0]
        assert Path(image).is_absolute()
        assert image == (tmp_path / "bressay/lines/p1/s1.png").as_posix()

    def test_preserves_a_label_at_the_limit_instead_of_truncating(self, tmp_path: Path) -> None:
        from htrbench.paddle_training import write_paddle_dataset

        long_label = "a" * 40
        entries = [{"sample_id": "s1", "image": "l.png", "label": long_label}]
        dataset = write_paddle_dataset(
            entries,
            entries,
            tmp_path / "out",
            root=tmp_path,
            character_dict_path=self._dict(tmp_path),
            max_text_length=40,
        )

        assert dataset.train_count == 1
        assert dataset.train_list.read_text(encoding="utf-8").split("\t")[1].strip() == long_label

    def test_rejects_a_label_above_the_limit_instead_of_truncating(self, tmp_path: Path) -> None:
        from htrbench.paddle_training import PaddleTrainingError, write_paddle_dataset

        entries = [{"sample_id": "s1", "image": "l.png", "label": "a" * 41}]
        with pytest.raises(PaddleTrainingError) as excinfo:
            write_paddle_dataset(
                entries,
                entries,
                tmp_path / "out",
                root=tmp_path,
                character_dict_path=self._dict(tmp_path),
                max_text_length=40,
            )
        assert "trunc" in str(excinfo.value).lower() or "max_text_length" in str(excinfo.value)

    def test_rejects_a_character_outside_the_pretrained_dictionary(self, tmp_path: Path) -> None:
        from htrbench.paddle_training import PaddleTrainingError, write_paddle_dataset

        entries = [{"sample_id": "s1", "image": "l.png", "label": "zebra"}]
        with pytest.raises(PaddleTrainingError) as excinfo:
            write_paddle_dataset(
                entries,
                entries,
                tmp_path / "out",
                root=tmp_path,
                character_dict_path=self._dict(tmp_path, "abc"),
                max_text_length=40,
            )
        assert "dictionary" in str(excinfo.value).lower()

    def test_rejects_an_empty_label(self, tmp_path: Path) -> None:
        from htrbench.paddle_training import PaddleTrainingError, write_paddle_dataset

        entries = [{"sample_id": "s1", "image": "l.png", "label": "  "}]
        with pytest.raises(PaddleTrainingError):
            write_paddle_dataset(
                entries,
                entries,
                tmp_path / "out",
                root=tmp_path,
                character_dict_path=self._dict(tmp_path),
                max_text_length=40,
            )


# ---------------------------------------------------------------------------
# Trainer orchestration with a fake runtime
# ---------------------------------------------------------------------------


class FakeRuntime:
    def __init__(self) -> None:
        self.prepared = 0
        self.train_epochs: list[int] = []
        self.best_epochs: list[int] = []
        self.saved: list[int] = []
        self.exported = 0
        self.loaded: list[int | None] = []
        self.val_accuracy = 0.0

    def prepare(self) -> None:
        self.prepared += 1

    def train_epoch(self, epoch: int) -> float:
        self.train_epochs.append(epoch)
        return 1.0 / epoch

    def validate(self, epoch: int):  # noqa: ANN201
        return 0.5, [("abc", "abd")] * 4

    def mark_best(self, epoch: int, accuracy: float, cer: float) -> None:
        self.best_epochs.append(epoch)

    def save_checkpoint(self, epoch: int) -> Path:
        self.saved.append(epoch)
        path = Path("/tmp") / f"checkpoint-{epoch}.json"
        path.write_text(str(epoch), encoding="utf-8")
        return path

    def load_checkpoint(self, epoch: int | None) -> None:
        self.loaded.append(epoch)

    def export(self) -> Path:
        self.exported += 1
        return Path("/tmp/export")

    def gpu_hours(self) -> float:
        return 0.25

    def describe(self) -> dict:
        return {"kind": "fake"}


class TestTrainerOrchestration:
    def _trainer(self, patience: int | None) -> tuple:
        from htrbench.paddle_training import PaddleRecognizerTrainer

        runtime = FakeRuntime()
        trainer = PaddleRecognizerTrainer(
            runtime=runtime,
            epochs=10,
            patience=patience,
            output=Path("/tmp/run"),
        )
        return trainer, runtime

    def test_marks_the_best_epoch_and_stops_after_patience(self) -> None:
        trainer, runtime = self._trainer(patience=2)

        for epoch in (1, 2, 3, 4):
            trainer.train_epoch(epoch)
            trainer.validate(epoch)

        # Epoch 1 is the only improvement; epochs 2 and 3 fill the patience.
        assert runtime.best_epochs == [1]
        assert trainer.should_stop() is True

    def test_does_not_stop_before_an_improvement_or_the_patience(self) -> None:
        trainer, runtime = self._trainer(patience=5)
        trainer.prepare()

        trainer.validate(1)
        trainer.validate(2)

        assert runtime.prepared == 1
        assert trainer.should_stop() is False

    def test_keeps_training_while_accuracy_ties_and_cer_improves(self, monkeypatch) -> None:
        from htrbench import paddle_training

        trainer, runtime = self._trainer(patience=2)
        accuracies = [0.0, 0.0, 0.0, 0.0]
        cers = [0.9, 0.8, 0.7, 0.6]
        monkeypatch.setattr(paddle_training, "_accuracy", lambda _predictions: accuracies.pop(0))
        monkeypatch.setattr(paddle_training, "_cer", lambda _predictions: cers.pop(0))

        for epoch in range(1, 5):
            trainer.train_epoch(epoch)
            trainer.validate(epoch)

        assert trainer.should_stop() is False
        assert runtime.best_epochs == [1, 2, 3, 4]

    def test_stops_when_accuracy_and_cer_stagnate(self, monkeypatch) -> None:
        from htrbench import paddle_training

        trainer, _ = self._trainer(patience=2)
        accuracies = [0.0, 0.0, 0.0, 0.0]
        cers = [0.9, 0.8, 0.8, 0.8]
        monkeypatch.setattr(paddle_training, "_accuracy", lambda _predictions: accuracies.pop(0))
        monkeypatch.setattr(paddle_training, "_cer", lambda _predictions: cers.pop(0))

        for epoch in range(1, 5):
            trainer.train_epoch(epoch)
            trainer.validate(epoch)

        assert trainer.should_stop() is True

    def test_delegates_checkpoint_and_export_to_the_runtime(self) -> None:
        trainer, runtime = self._trainer(patience=None)

        trainer.save_checkpoint(1)
        trainer.load_checkpoint(1)
        trainer.export()

        assert runtime.saved == [1]
        assert runtime.loaded == [1]
        assert runtime.exported == 1


# ---------------------------------------------------------------------------
# run_training wiring
# ---------------------------------------------------------------------------


class _RecordingTrainer:
    def __init__(
        self,
        output: Path,
        *,
        stop_after: int | None = None,
        gpu_hours_value: float = 0.0,
        lr_value: float | None = None,
    ) -> None:
        self.output = output
        self.stop_after = stop_after
        self.gpu_hours_value = gpu_hours_value
        self.lr_value = lr_value
        self.epoch = 0

    def train_epoch(self, epoch: int) -> float:
        self.epoch = epoch
        return 0.5

    def validate(self, epoch: int):  # noqa: ANN201
        return 0.4, [("abc", "abc")]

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
        (target / "inference.json").write_text("{}", encoding="utf-8")
        return target

    def gpu_hours(self) -> float:
        return self.gpu_hours_value

    def current_lr(self) -> float | None:
        return self.lr_value

    def should_stop(self) -> bool:
        return self.stop_after is not None and self.epoch >= self.stop_after

    def describe(self) -> dict:
        return {"kind": "paddleocr-fake"}


class TestPaddleRuntimeBest:
    def _runtime(self, tmp_path: Path, monkeypatch) -> "PaddleRuntime":
        from htrbench.paddle_training import PaddleRuntime
        from htrbench.training import DataManifest, TrainingConfig

        monkeypatch.setattr("htrbench.paddle_training.repo_commit", lambda _path: "deadbeef")
        config = TrainingConfig(
            path=tmp_path / "config.yaml",
            sha256="a" * 64,
            model="paddleocr",
            base_checkpoint="PP-OCRv6_medium_rec",
            data={"max_text_length": 175, "max_text_length_margin": 8},
            training={"early_stopping_patience": 5},
            export={},
            raw={"source": {}},
        )
        data = DataManifest(
            samples_path=tmp_path / "samples.jsonl",
            manifest_path=None,
            entries=(),
            sha256="b" * 64,
            seed=42,
            split="training",
            level="lines",
            count=0,
            max_label_length=167,
            root=None,
            label_cleanup={},
        )
        runtime = PaddleRuntime(
            config=config,
            data=data,
            root=tmp_path,
            output=tmp_path / "out",
            device="cpu",
            epochs=2,
            repo_path=tmp_path,
        )
        runtime._paddle = _FakePaddleSaver()
        runtime._model = _FakeState()
        return runtime

    def test_persists_and_describes_the_best_checkpoint(self, tmp_path: Path, monkeypatch) -> None:
        runtime = self._runtime(tmp_path, monkeypatch)

        runtime.mark_best(11, 0.0078125, 0.7956326509277276)

        assert runtime.best_metrics() == (0.0078125, 0.7956326509277276)
        described = runtime.describe()
        assert described["best"] == {
            "epoch": 11,
            "val_cer": 0.7956326509277276,
            "val_accuracy": 0.0078125,
        }

    def test_current_lr_is_none_before_prepare(self, tmp_path: Path, monkeypatch) -> None:
        runtime = self._runtime(tmp_path, monkeypatch)

        assert runtime.current_lr() is None


class _FakePaddleSaver:
    def save(self, _state: object, _path: str) -> None:
        return None


class _FakeState:
    def state_dict(self) -> dict:
        return {}


class TestRunTrainingWiring:
    def test_selects_the_real_paddle_backend_and_exports(self, tmp_path: Path, monkeypatch) -> None:
        from htrbench import paddle_training
        from htrbench.training import run_training

        index_path, root, _ = build_index(tmp_path)
        config = write_training_config(
            tmp_path,
            model="paddleocr",
            base_checkpoint="PP-OCRv6_medium_rec",
            export={"format": "paddle_inference"},
            training={"epochs": 2, "batch_size": 2},
        )
        output = tmp_path / "run"
        seen: dict = {}

        def factory(config_obj, data, root_obj, out, device, *, epochs=None, max_steps=None):
            seen["epochs"] = epochs
            seen["max_steps"] = max_steps
            return _RecordingTrainer(out)

        monkeypatch.setattr(paddle_training, "build_paddle_trainer", factory)

        result = run_training(
            config,
            output,
            index_path=index_path,
            root=root,
            smoke=False,
            device="cpu",
            epochs_override=2,
            max_steps=1,
        )

        assert seen == {"epochs": 2, "max_steps": 1}
        assert (output / "export" / "inference.json").is_file()
        assert result.weights == output / "export"
        manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["backend"] == {"kind": "paddleocr-fake"}
        assert manifest["model"] == "paddleocr"
        assert manifest["training"]["epochs"] == 2
        assert manifest["training"]["completed_epochs"] == 2
        assert manifest["epochs_override"] == 2
        assert manifest["max_steps"] == 1
        assert manifest["early_stopped"] is False
        history = [
            json.loads(line)
            for line in (output / "history.jsonl").read_text(encoding="utf-8").splitlines()
            if line
        ]
        assert [row["lr"] for row in history] == [0.00005, 0.00005], (
            "a trainer that reports no current LR must fall back to the config LR"
        )

    def test_records_the_lr_reported_by_the_trainer(self, tmp_path: Path, monkeypatch) -> None:
        from htrbench import paddle_training
        from htrbench.training import run_training

        index_path, root, _ = build_index(tmp_path)
        config = write_training_config(
            tmp_path,
            model="paddleocr",
            base_checkpoint="PP-OCRv6_medium_rec",
            training={"epochs": 1, "learning_rate": 0.00005},
        )

        def factory(config_obj, data, root_obj, out, device, **kwargs):
            return _RecordingTrainer(out, lr_value=0.0001)

        monkeypatch.setattr(paddle_training, "build_paddle_trainer", factory)
        output = tmp_path / "run"
        run_training(config, output, index_path=index_path, root=root, smoke=False, device="cpu")

        row = json.loads((output / "history.jsonl").read_text(encoding="utf-8").splitlines()[0])
        assert row["lr"] == 0.0001

    def test_resume_accumulates_gpu_hours_from_the_previous_history(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        from htrbench import paddle_training
        from htrbench.training import run_training

        index_path, root, _ = build_index(tmp_path)
        config = write_training_config(
            tmp_path,
            model="paddleocr",
            base_checkpoint="PP-OCRv6_medium_rec",
            training={"epochs": 2, "learning_rate": 0.0001},
        )

        def factory(config_obj, data, root_obj, out, device, **kwargs):
            return _RecordingTrainer(out, gpu_hours_value=1.0)

        monkeypatch.setattr(paddle_training, "build_paddle_trainer", factory)
        output = tmp_path / "run"
        run_training(
            config,
            output,
            index_path=index_path,
            root=root,
            smoke=False,
            device="cpu",
            epochs_override=1,
        )

        def factory_second(config_obj, data, root_obj, out, device, **kwargs):
            return _RecordingTrainer(out, gpu_hours_value=2.0)

        monkeypatch.setattr(paddle_training, "build_paddle_trainer", factory_second)
        run_training(
            config,
            output,
            data_manifest=output / "data" / "samples.jsonl",
            root=root,
            smoke=False,
            device="cpu",
            epochs_override=2,
            resume=True,
        )

        rows = [
            json.loads(line)
            for line in (output / "history.jsonl").read_text(encoding="utf-8").splitlines()
            if line
        ]
        assert [row["gpu_hours_cumulative"] for row in rows] == [1.0, 3.0]
        manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["gpu_hours"] == 3.0
        assert manifest["resumed_from_epoch"] == 1

    def test_records_early_stopping_in_the_manifest(self, tmp_path: Path, monkeypatch) -> None:
        from htrbench import paddle_training
        from htrbench.training import run_training

        index_path, root, _ = build_index(tmp_path)
        config = write_training_config(
            tmp_path,
            model="paddleocr",
            base_checkpoint="PP-OCRv6_medium_rec",
            training={"epochs": 5},
        )

        monkeypatch.setattr(
            paddle_training,
            "build_paddle_trainer",
            lambda config_obj, data, root_obj, out, device, **_: _RecordingTrainer(
                out, stop_after=2
            ),
        )

        output = tmp_path / "run"
        run_training(
            config,
            output,
            index_path=index_path,
            root=root,
            smoke=False,
            device="cpu",
        )

        manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["early_stopped"] is True
        assert manifest["training"]["completed_epochs"] == 2
        assert "early stop" in (output / "run.log").read_text(encoding="utf-8")

    def test_real_backend_requires_the_validation_split(self, tmp_path: Path) -> None:
        from htrbench.training import TrainingError, run_training

        index_path, root, _ = build_index(tmp_path)
        config = write_training_config(
            tmp_path,
            model="paddleocr",
            base_checkpoint="PP-OCRv6_medium_rec",
            data={"validation_samples": 0},
        )

        with pytest.raises(TrainingError):
            run_training(
                config,
                tmp_path / "run",
                index_path=index_path,
                root=root,
                smoke=False,
                device="cpu",
            )


# ---------------------------------------------------------------------------
# Versioned config and CLI
# ---------------------------------------------------------------------------


class TestPaddleConfig:
    def test_versioned_config_declares_the_training_source(self) -> None:
        path = Path(__file__).resolve().parent.parent / "configs" / "treino" / "paddle_rec.yaml"
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))

        assert raw["model"] == "paddleocr"
        assert raw["source"]["revision"]
        assert raw["source"]["pretrained_weights"].endswith(".pdparams")
        assert raw["data"]["max_text_length_margin"] >= 0
        assert raw["training"]["early_stopping_patience"] == 5

    def test_train_help_exposes_the_smoke_overrides(self) -> None:
        result = run_module("train", "--help")

        assert result.returncode == 0, result.stderr
        assert "--max-steps" in result.stdout
        assert "--epochs" in result.stdout
