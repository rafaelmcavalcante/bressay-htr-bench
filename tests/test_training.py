"""Black-box tests for the shared training harness (issue #39).

The harness is exercised through its public seam (``htrbench.training``) and
through the ``htrbench`` CLI, both with synthetic indexes and images built in
``tmp_path``. No real model, GPU, network or dataset is required: the
``--smoke`` backend only walks the data manifest, applies the inference image
preparation and writes checkpoint/history artifacts.

Acceptance criteria mapped:

- training manifest of 30k line crops without overlap with validation/test or
  the evaluation sample set;
- label cleanup with real BRESSAY artifacts and no silent truncation;
- training/inference image preparation parity;
- checkpoint contract (``checkpoint`` base id + ``weights`` + ``adaptation``);
- ``history.jsonl`` per epoch with ``val_cer`` from ``htrbench.metrics``;
- local model loading for Paddle (``model_dir``) and TrOCR (local path);
- training manifest with GPU-hours, hyperparameters, hashes and final loss;
- export executed by the harness;
- smoke run that fails when the data manifest or label cleanup breaks.
"""

import json
import types
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml
from test_cli import run_module

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIGS = REPO_ROOT / "configs" / "treino"

TRAIN_TEXT = "##Educadores##, Ciência e $$tecnologia$$"

EPOCH_FIELDS = {
    "epoch",
    "train_loss",
    "val_loss",
    "val_cer",
    "val_accuracy",
    "lr",
    "epoch_seconds",
    "gpu_hours_cumulative",
}


# ---------------------------------------------------------------------------
# Synthetic index, images and configs
# ---------------------------------------------------------------------------


def build_crop(seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    image = np.full((80, 240, 3), 240, dtype=np.uint8)
    cv2.rectangle(image, (10, 20), (230, 60), (30, 30, 30), thickness=3)
    image[:, :, 0] = np.clip(image[:, :, 0].astype(int) + rng.integers(0, 5), 0, 255)
    return image


def write_entry(
    root: Path,
    entries: list[dict],
    *,
    split: str,
    level: str,
    page: str,
    sample_id: str,
    text: str,
) -> None:
    rel = f"data/{level}/{page}/{sample_id}.png"
    image = root / rel
    image.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(image), build_crop(seed=len(entries) + 1))
    entries.append(
        {
            "level": level,
            "split": split,
            "page": page,
            "sample_id": sample_id,
            "image": rel,
            "text": text,
        }
    )


def build_index(
    tmp_path: Path,
    *,
    train: int = 12,
    validation: int = 4,
    test: int = 4,
    train_texts: list[str] | None = None,
) -> tuple[Path, Path, list[dict]]:
    """Write a synthetic BRESSAY tree plus JSONL index; return (index, root, entries).

    Training lines carry BRESSAY artifacts and one deliberately long label;
    validation and test lines are plain.
    """
    root = tmp_path / "bressay"
    entries: list[dict] = []
    texts = list(train_texts or [])
    for i in range(train):
        text = texts[i] if i < len(texts) else TRAIN_TEXT
        write_entry(
            root,
            entries,
            split="training",
            level="lines",
            page=f"train-{i:03d}",
            sample_id=f"train-{i:03d}-L01",
            text=text,
        )
    for i in range(validation):
        write_entry(
            root,
            entries,
            split="validation",
            level="lines",
            page=f"val-{i:03d}",
            sample_id=f"val-{i:03d}-L01",
            text=f"validação {i}",
        )
    for i in range(test):
        write_entry(
            root,
            entries,
            split="test",
            level="lines",
            page=f"test-{i:03d}",
            sample_id=f"test-{i:03d}-L01",
            text=f"teste {i}",
        )
    write_entry(
        root,
        entries,
        split="training",
        level="words",
        page="train-word",
        sample_id="train-word-W01",
        text="palavra",
    )
    index_path = tmp_path / "index.jsonl"
    index_path.write_text(
        "\n".join(json.dumps(entry, ensure_ascii=False) for entry in entries) + "\n",
        encoding="utf-8",
    )
    return index_path, root, entries


def write_samples_jsonl(tmp_path: Path, entries: list[dict]) -> Path:
    path = tmp_path / "main-samples.jsonl"
    path.write_text(
        "\n".join(json.dumps(entry, ensure_ascii=False) for entry in entries) + "\n",
        encoding="utf-8",
    )
    return path


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def write_training_config(tmp_path: Path, **overrides: object) -> Path:
    data: dict = {
        "model": "trocr",
        "task": "recognition",
        "base_checkpoint": "microsoft/trocr-large-handwritten",
        "data": {
            "split": "training",
            "level": "lines",
            "samples": 8,
            "seed": 42,
            "validation_split": "validation",
            "validation_samples": 4,
            "label_cleanup": "bressay_artifacts",
            "max_target_length_rule": "max_label_length",
            "max_target_length_margin": 8,
        },
        "training": {
            "optimizer": "AdamW",
            "learning_rate": 0.00005,
            "epochs": 3,
            "batch_size": 2,
            "method": "full",
        },
        "export": {"format": "save_pretrained"},
    }
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(data.get(key), dict):
            data[key] = {**data[key], **value}
        else:
            data[key] = value
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


def prepare(tmp_path: Path, *, samples: int = 8, index: tuple | None = None):
    from htrbench.training import prepare_training_data

    index_path, root, entries = index or build_index(tmp_path)
    manifest = prepare_training_data(
        index_path,
        tmp_path / "data-out",
        samples=samples,
        seed=42,
        root=root,
        validation_samples=4,
    )
    return manifest, root, entries


# ---------------------------------------------------------------------------
# Label cleanup
# ---------------------------------------------------------------------------


class TestLabelCleanup:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("##educadores##", "educadores"),
            ("$$texto$$", "texto"),
            ("@@???@@", ""),
            ("--(corpo docente)--", ""),
            ("antes @@???@@ depois", "antes depois"),
        ],
    )
    def test_removes_the_bressay_annotation_artifacts(self, raw: str, expected: str) -> None:
        from htrbench.training import clean_label

        assert clean_label(raw) == expected

    def test_preserves_case_and_punctuation(self) -> None:
        from htrbench.training import clean_label

        cleaned = clean_label("##Educadores##, Ciência! --(nota)-- $$e mais$$")

        assert "Educadores" in cleaned
        assert "Ciência!" in cleaned
        assert cleaned == "Educadores, Ciência! e mais"

    def test_uses_the_same_artifact_rule_as_normalize_text(self) -> None:
        from htrbench.metrics import normalize_text
        from htrbench.training import clean_label

        for raw in ("##educadores##", "$$texto$$", "--(corpo)-- nota", "@@?@@ fim"):
            assert clean_label(raw).lower() == normalize_text(raw)

    def test_long_labels_are_not_truncated(self) -> None:
        from htrbench.training import clean_label

        raw = "##" + "a" * 500 + "##"
        cleaned = clean_label(raw)

        assert cleaned == "a" * 500
        assert len(cleaned) == 500


# ---------------------------------------------------------------------------
# Training data manifest
# ---------------------------------------------------------------------------


class TestTrainingData:
    def test_writes_sample_manifest_with_required_fields(self, tmp_path: Path) -> None:
        manifest, _, _ = prepare(tmp_path, samples=8)

        rows = read_jsonl(manifest.samples_path)
        assert len(rows) == 8
        for row in rows:
            assert row["sample_id"]
            assert row["page"]
            assert row["split"] == "training"
            assert row["seed"] == 42
            assert row["level"] == "lines"
            assert row["image"]
            assert row["label"]

    def test_no_sample_overlaps_validation_test_or_evaluation_set(self, tmp_path: Path) -> None:
        index_path, root, entries = build_index(tmp_path)
        evaluation = [entry for entry in entries if entry["split"] == "test"][:2]
        eval_path = write_samples_jsonl(tmp_path, evaluation)

        from htrbench.training import prepare_training_data

        manifest = prepare_training_data(
            index_path,
            tmp_path / "data-out",
            samples=8,
            seed=42,
            root=root,
            eval_samples=eval_path,
        )
        selected_ids = {row["sample_id"] for row in read_jsonl(manifest.samples_path)}
        excluded_ids = {
            entry["sample_id"] for entry in entries if entry["split"] in ("validation", "test")
        }
        assert selected_ids.isdisjoint(excluded_ids)

    def test_excludes_training_entries_whose_id_collides_with_evaluation(
        self, tmp_path: Path
    ) -> None:
        index_path, root, entries = build_index(tmp_path)
        colliding = [entry for entry in entries if entry["split"] == "training"][0]
        eval_path = write_samples_jsonl(tmp_path, [colliding])

        from htrbench.training import prepare_training_data

        manifest = prepare_training_data(
            index_path,
            tmp_path / "data-out",
            samples=5,
            seed=42,
            root=root,
            eval_samples=eval_path,
        )
        selected_ids = {row["sample_id"] for row in read_jsonl(manifest.samples_path)}
        assert colliding["sample_id"] not in selected_ids
        assert manifest.label_cleanup["excluded"] >= 1

    def test_same_seed_is_reproducible_and_another_seed_changes_the_set(
        self, tmp_path: Path
    ) -> None:
        from htrbench.training import prepare_training_data

        index_path, root, _ = build_index(tmp_path, train=30)
        first = prepare_training_data(index_path, tmp_path / "a", samples=10, seed=42, root=root)
        second = prepare_training_data(index_path, tmp_path / "b", samples=10, seed=42, root=root)
        other = prepare_training_data(index_path, tmp_path / "c", samples=10, seed=7, root=root)
        ids = lambda path: [row["sample_id"] for row in read_jsonl(path)]  # noqa: E731
        assert ids(first.samples_path) == ids(second.samples_path)
        assert ids(first.samples_path) != ids(other.samples_path)

    def test_cleans_labels_and_records_the_transformation(self, tmp_path: Path) -> None:
        manifest, _, _ = prepare(tmp_path, samples=8)

        labels = [row["label"] for row in read_jsonl(manifest.samples_path)]
        joined = " ".join(labels)
        assert "##" not in joined
        assert "$$" not in joined
        assert "--" not in joined
        assert "@@" not in joined
        assert any(row["label_changed"] for row in read_jsonl(manifest.samples_path))
        assert manifest.label_cleanup["rule"] == "bressay_artifacts"
        assert manifest.label_cleanup["changed"] >= 1

    def test_skips_labels_that_become_empty_and_fails_when_too_few_remain(
        self, tmp_path: Path
    ) -> None:
        from htrbench.training import prepare_training_data

        index_path, root, _ = build_index(
            tmp_path,
            train=3,
            validation=0,
            test=0,
            train_texts=["@@???@@", "texto um", "texto dois"],
        )
        manifest = prepare_training_data(
            index_path, tmp_path / "data-out", samples=2, seed=42, root=root
        )
        assert manifest.count == 2
        assert manifest.label_cleanup["removed_empty"] == 1

        from htrbench.training import TrainingError

        with pytest.raises(TrainingError):
            prepare_training_data(index_path, tmp_path / "other", samples=3, seed=42, root=root)

    def test_rejects_a_long_label_when_the_limit_is_too_small(self, tmp_path: Path) -> None:
        index_path, root, _ = build_index(
            tmp_path,
            train=4,
            validation=0,
            test=0,
            train_texts=["curto", "a" * 100, "outro", "mais"],
        )
        from htrbench.training import TrainingError, run_training

        config = write_training_config(
            tmp_path,
            data={"samples": 4, "max_target_length": 10, "max_target_length_margin": 0},
        )

        with pytest.raises(TrainingError) as excinfo:
            run_training(
                config,
                tmp_path / "run",
                index_path=index_path,
                root=root,
                smoke=True,
                smoke_steps=1,
                device="cpu",
            )

        assert "trunc" in str(excinfo.value).lower() or "limit" in str(excinfo.value).lower()

    def test_load_data_manifest_rejects_a_checksum_mismatch(self, tmp_path: Path) -> None:
        from htrbench.training import TrainingError, load_data_manifest

        manifest, _, _ = prepare(tmp_path, samples=8)
        meta_path = manifest.manifest_path
        assert meta_path is not None
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["sha256"] = "0" * 64
        meta_path.write_text(json.dumps(meta), encoding="utf-8")

        with pytest.raises(TrainingError) as excinfo:
            load_data_manifest(manifest.samples_path)

        assert "checksum" in str(excinfo.value).lower()

    def test_manifest_hashes_the_sample_file_and_records_max_length(self, tmp_path: Path) -> None:
        import hashlib

        manifest, _, _ = prepare(tmp_path, samples=8)

        content = manifest.samples_path.read_bytes()
        assert manifest.sha256 == hashlib.sha256(content).hexdigest()
        meta = json.loads(manifest.manifest_path.read_text(encoding="utf-8"))
        assert meta["sha256"] == manifest.sha256
        assert meta["count"] == 8
        assert meta["max_label_length"] == manifest.max_label_length
        assert meta["seed"] == 42
        assert meta["split"] == "training"


# ---------------------------------------------------------------------------
# Training/inference image preparation parity
# ---------------------------------------------------------------------------


class TestImageParity:
    def test_paddle_training_preparation_matches_inference(self, tmp_path: Path) -> None:
        from htrbench import paddle
        from htrbench.training import prepare_paddle_image

        image = build_crop(seed=3)
        shape = (3, 48, 320)
        image_path = tmp_path / "crop.png"
        assert cv2.imwrite(str(image_path), image)

        expected = paddle._resize_to_input_shape(image_path, shape)
        actual = prepare_paddle_image(image, shape)

        assert np.array_equal(actual, expected)
        assert actual.shape == (48, 320, 3)

    def test_trocr_training_preparation_matches_inference_letterbox(self) -> None:
        from htrbench import trocr
        from htrbench.training import prepare_trocr_image

        image = build_crop(seed=4)

        expected = trocr._prepare_image(image, trocr._generation_config(False))
        actual = prepare_trocr_image(image)

        assert np.array_equal(actual, expected)
        assert actual.shape == (trocr.IMAGE_SIZE, trocr.IMAGE_SIZE, 3)
        assert not np.any(actual[:5, :5] != 255), "letterbox padding must stay white"

    def test_training_applies_the_configured_preprocessing_variant(self) -> None:
        from htrbench import preprocess
        from htrbench.training import prepare_paddle_image

        image = build_crop(seed=5)
        variant = "basic"
        expected = paddle_after_variant(image, variant)

        actual = prepare_paddle_image(image, (3, 48, 320), variant=variant)

        assert np.array_equal(actual, expected)
        assert preprocess.preprocess_image(image, "none") is image


def paddle_after_variant(image: np.ndarray, variant: str) -> np.ndarray:
    from htrbench import paddle, preprocess

    return paddle.prepare_line_image(preprocess.preprocess_image(image, variant), (3, 48, 320))


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------


class TestTrainingConfig:
    @pytest.mark.parametrize("name", ("paddle_rec.yaml", "trocr.yaml", "qwen_4b_lora.yaml"))
    def test_loads_the_versioned_training_configs(self, name: str) -> None:
        import hashlib

        from htrbench.training import load_training_config

        path = CONFIGS / name
        config = load_training_config(path)

        assert config.path == path
        assert config.sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
        assert config.model in ("paddleocr", "trocr", "qwen")
        assert config.base_checkpoint
        assert config.training["epochs"] >= 1
        assert config.export["format"]

    def test_rejects_a_config_without_a_model(self, tmp_path: Path) -> None:
        from htrbench.training import TrainingError, load_training_config

        path = tmp_path / "bad.yaml"
        path.write_text(yaml.safe_dump({"base_checkpoint": "x"}), encoding="utf-8")

        with pytest.raises(TrainingError):
            load_training_config(path)


# ---------------------------------------------------------------------------
# Smoke training run, history, checkpoint and export
# ---------------------------------------------------------------------------


class TestSmokeTraining:
    def run(self, tmp_path: Path, **kwargs: object):
        from htrbench.training import run_training

        index_path, root, _ = build_index(tmp_path)
        config = write_training_config(tmp_path, **kwargs)
        output = tmp_path / "run"
        result = run_training(
            config,
            output,
            index_path=index_path,
            root=root,
            smoke=True,
            smoke_steps=2,
            device="cpu",
        )
        return result, output, root

    def test_writes_manifest_history_run_log_exit_checkpoint_and_export(
        self, tmp_path: Path
    ) -> None:
        result, output, _ = self.run(tmp_path)

        assert (output / "manifest.json").is_file()
        assert (output / "history.jsonl").is_file()
        assert (output / "run.log").is_file()
        assert (output / "run.exit").read_text(encoding="utf-8").strip() == "0"
        assert (output / "checkpoint" / "last.json").is_file()
        assert result.weights.is_dir()
        assert (result.weights / "model.json").is_file()

    def test_history_has_one_record_per_epoch_with_the_full_contract(self, tmp_path: Path) -> None:
        _, output, _ = self.run(tmp_path)

        rows = read_jsonl(output / "history.jsonl")
        assert [row["epoch"] for row in rows] == [1, 2, 3]
        for row in rows:
            assert EPOCH_FIELDS <= set(row)
            assert row["train_loss"] >= 0.0
            assert row["val_loss"] >= 0.0
            assert row["lr"] > 0.0
            assert row["epoch_seconds"] >= 0.0
            assert row["gpu_hours_cumulative"] >= 0.0
        cumulative = [row["gpu_hours_cumulative"] for row in rows]
        assert cumulative == sorted(cumulative)

    def test_val_cer_is_computed_with_the_evaluation_metrics_code(self, tmp_path: Path) -> None:
        from htrbench.metrics import score

        _, output, _ = self.run(tmp_path)
        rows = read_jsonl(output / "history.jsonl")
        validation = read_jsonl(output / "data" / "validation.jsonl")

        expected = [score(entry["label"], entry["label"][:-1]).cer for entry in validation[:2]]
        assert rows[0]["val_cer"] == pytest.approx(sum(expected) / len(expected))

    def test_manifest_carries_checkpoint_contract_hashes_and_final_losses(
        self, tmp_path: Path
    ) -> None:
        import hashlib

        result, output, _ = self.run(tmp_path)
        manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
        config_path = tmp_path / "config.yaml"
        data_meta = json.loads((output / "data" / "manifest.json").read_text(encoding="utf-8"))

        assert manifest["command"] == "train"
        assert manifest["model"] == "trocr"
        assert manifest["checkpoint"] == "microsoft/trocr-large-handwritten"
        assert manifest["weights"]["base_checkpoint"] == manifest["checkpoint"]
        assert manifest["weights"]["sha256"]
        assert manifest["adaptation"]["base_checkpoint"] == manifest["checkpoint"]
        assert manifest["adaptation"]["seed"] == 42
        assert manifest["gpu_hours"] >= 0.0
        assert manifest["hyperparameters"]["epochs"] == 3
        assert manifest["seed"] == 42
        assert manifest["final"]["train_loss"] >= 0.0
        assert manifest["final"]["val_loss"] >= 0.0
        assert manifest["config_sha256"] == hashlib.sha256(config_path.read_bytes()).hexdigest()
        assert manifest["data_manifest_sha256"] == data_meta["sha256"]
        history = output / "history.jsonl"
        assert manifest["history"]["path"] == "history.jsonl"
        assert manifest["history"]["sha256"] == hashlib.sha256(history.read_bytes()).hexdigest()
        assert manifest["artifacts"]["weights"]

    def test_resume_continues_from_the_last_epoch(self, tmp_path: Path) -> None:
        from htrbench.training import run_training

        index_path, root, _ = build_index(tmp_path)
        config = write_training_config(tmp_path, training={"epochs": 2})
        output = tmp_path / "run"
        run_training(
            config,
            output,
            index_path=index_path,
            root=root,
            smoke=True,
            smoke_steps=1,
            device="cpu",
        )
        first_history = (output / "history.jsonl").read_bytes()

        config = write_training_config(tmp_path, training={"epochs": 3})
        run_training(
            config,
            output,
            data_manifest=output / "data" / "samples.jsonl",
            root=root,
            smoke=True,
            smoke_steps=1,
            device="cpu",
            resume=True,
        )

        history = output / "history.jsonl"
        assert history.read_bytes().startswith(first_history), (
            "resume must append to the existing history, not restart it"
        )
        rows = read_jsonl(history)
        assert [row["epoch"] for row in rows] == [1, 2, 3]
        manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["resumed_from_epoch"] == 2

    def test_existing_run_requires_force_or_resume(self, tmp_path: Path) -> None:
        from htrbench.training import TrainingError, run_training

        result, output, root = self.run(tmp_path)
        assert result.run_id == output.name

        with pytest.raises(TrainingError) as excinfo:
            run_training(
                write_training_config(tmp_path),
                output,
                data_manifest=output / "data" / "samples.jsonl",
                root=root,
                smoke=True,
                device="cpu",
            )
        assert "force" in str(excinfo.value).lower() or "resume" in str(excinfo.value).lower()

    def test_force_restarts_the_history(self, tmp_path: Path) -> None:
        from htrbench.training import run_training

        _, output, root = self.run(tmp_path)
        run_training(
            write_training_config(tmp_path),
            output,
            data_manifest=output / "data" / "samples.jsonl",
            root=root,
            smoke=True,
            smoke_steps=1,
            device="cpu",
            force=True,
        )
        assert [row["epoch"] for row in read_jsonl(output / "history.jsonl")] == [1, 2, 3]

    def test_smoke_fails_when_the_data_manifest_label_is_broken(self, tmp_path: Path) -> None:
        from htrbench.training import TrainingError, run_training

        _, output, root = self.run(tmp_path)
        samples = output / "data" / "samples.jsonl"
        rows = read_jsonl(samples)
        rows[0]["label"] = ""
        samples.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")

        with pytest.raises(TrainingError):
            run_training(
                write_training_config(tmp_path),
                output,
                data_manifest=samples,
                root=root,
                smoke=True,
                smoke_steps=1,
                device="cpu",
                force=True,
            )
        assert (output / "run.exit").read_text(encoding="utf-8").strip() == "1"

    def test_smoke_fails_when_a_training_image_is_missing(self, tmp_path: Path) -> None:
        from htrbench.training import TrainingError, run_training

        _, output, root = self.run(tmp_path)
        rows = read_jsonl(output / "data" / "samples.jsonl")
        (root / rows[0]["image"]).unlink()

        with pytest.raises(TrainingError):
            run_training(
                write_training_config(tmp_path),
                output,
                data_manifest=output / "data" / "samples.jsonl",
                root=root,
                smoke=True,
                smoke_steps=1,
                device="cpu",
                force=True,
            )

    def test_real_backends_are_not_implemented_in_this_harness(self, tmp_path: Path) -> None:
        from htrbench.training import TrainingError, run_training

        index_path, root, _ = build_index(tmp_path)
        with pytest.raises(TrainingError) as excinfo:
            run_training(
                write_training_config(tmp_path),
                tmp_path / "run",
                index_path=index_path,
                root=root,
                smoke=False,
                device="cpu",
            )
        assert "smoke" in str(excinfo.value).lower()


# ---------------------------------------------------------------------------
# Local model loading
# ---------------------------------------------------------------------------


class TestLocalLoading:
    def test_paddle_uses_model_dir_for_the_exported_recognizer(
        self, monkeypatch, tmp_path: Path
    ) -> None:
        from htrbench import paddle

        calls: dict = {}

        class FakeRecognizer:
            def __init__(self, *args: object, **kwargs: object) -> None:
                calls["args"] = args
                calls["kwargs"] = kwargs

            def predict(self, input=None, **kwargs: object):  # noqa: A002
                return [{"rec_text": "ok"}]

        fake = types.SimpleNamespace(TextRecognition=FakeRecognizer)
        monkeypatch.setattr(paddle, "_import_paddleocr", lambda: fake)
        model_dir = tmp_path / "export"

        paddle.build_engine(
            "lines",
            checkpoint="PP-OCRv6_medium_rec",
            pipeline=False,
            device="cpu",
            model_dir=model_dir,
        )

        assert calls["kwargs"]["model_dir"] == str(model_dir)
        assert "model_name" not in calls["kwargs"]

    def test_trocr_loads_a_local_checkpoint_path(self, monkeypatch, tmp_path: Path) -> None:
        from htrbench import trocr

        events: list[str] = []

        class FakeProcessor:
            @classmethod
            def from_pretrained(cls, path: object, *args: object, **kwargs: object):
                events.append(str(path))
                return cls()

        class FakeModel:
            @classmethod
            def from_pretrained(cls, path: object, *args: object, **kwargs: object):
                events.append(str(path))
                return cls()

            def to(self, device: str):
                return self

        fake_transformers = types.SimpleNamespace(
            TrOCRProcessor=FakeProcessor, VisionEncoderDecoderModel=FakeModel
        )
        fake_torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False))
        monkeypatch.setattr(trocr, "_import_transformers", lambda: fake_transformers)
        monkeypatch.setattr(trocr, "_import_torch", lambda: fake_torch)
        local = tmp_path / "weights"
        local.mkdir()

        trocr.build_engine(device="cpu", checkpoint=str(local))

        assert events == [str(local), str(local)]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


class TestTrainingCli:
    def test_data_train_sample_subcommand_writes_the_manifest(self, tmp_path: Path) -> None:
        index_path, root, _ = build_index(tmp_path)
        output = tmp_path / "data-out"

        result = run_module(
            "data",
            "train-sample",
            "--index",
            str(index_path),
            "--root",
            str(root),
            "--output",
            str(output),
            "--samples",
            "8",
            "--json",
        )

        assert result.returncode == 0, result.stderr
        payload = json.loads(result.stdout.strip().splitlines()[-1])
        assert payload["count"] == 8
        assert (output / "samples.jsonl").is_file()
        assert (output / "manifest.json").is_file()

    def test_train_help_exits_zero(self) -> None:
        result = run_module("train", "--help")

        assert result.returncode == 0, result.stderr
        assert "--config" in result.stdout
        assert "--smoke" in result.stdout
        assert "--resume" in result.stdout

    def test_train_smoke_writes_the_run_artifacts(self, tmp_path: Path) -> None:
        index_path, root, _ = build_index(tmp_path)
        config = write_training_config(tmp_path)
        output = tmp_path / "run"

        result = run_module(
            "train",
            "--config",
            str(config),
            "--index",
            str(index_path),
            "--root",
            str(root),
            "--output",
            str(output),
            "--smoke",
            "--smoke-steps",
            "2",
            "--device",
            "cpu",
            "--json",
        )

        assert result.returncode == 0, result.stderr
        payload = json.loads(result.stdout.strip().splitlines()[-1])
        assert payload["run_id"] == "run"
        assert (output / "manifest.json").is_file()
        assert (output / "history.jsonl").is_file()
        assert (output / "run.exit").read_text(encoding="utf-8").strip() == "0"


# ---------------------------------------------------------------------------
# Resume from the trainer checkpoint state (#16)
# ---------------------------------------------------------------------------


class _ResumeStateTrainer:
    """Fake trainer exposing ``resume_state`` like the real qwen runtime."""

    def __init__(self, output: Path, *, state: dict | None, gpu_hours: float = 0.1) -> None:
        self.output = Path(output)
        self.state = state
        self.gpu_hours_value = gpu_hours
        self.loaded_epochs: list[int | None] = []
        self.trained_epochs: list[int] = []
        self.saved_epochs: list[int] = []

    def resume_state(self):
        return dict(self.state) if self.state is not None else None

    def load_checkpoint(self, epoch: int | None) -> None:
        self.loaded_epochs.append(epoch)

    def train_epoch(self, epoch: int) -> float:
        self.trained_epochs.append(epoch)
        return 0.5

    def validate(self, epoch: int) -> tuple[float, list[tuple[str, str]]]:
        return 0.4, [("texto", "text")]

    def save_checkpoint(self, epoch: int) -> Path:
        self.saved_epochs.append(epoch)
        return self.output / "checkpoint" / "last.json"

    def export(self) -> Path:
        export = self.output / "export"
        export.mkdir(parents=True, exist_ok=True)
        (export / "model.json").write_text("{}", encoding="utf-8")
        return export

    def gpu_hours(self) -> float:
        return self.gpu_hours_value

    def should_stop(self) -> bool:
        return False

    def current_lr(self) -> float | None:
        return 0.0001

    def describe(self) -> dict:
        return {"kind": "fake-resume-state"}


class TestResumeFromCheckpointState:
    def run(self, tmp_path: Path, *, state: dict | None, epochs: int = 2):
        from htrbench.training import run_training

        index_path, root, _ = build_index(tmp_path)
        config = write_training_config(tmp_path, training={"epochs": epochs})
        output = tmp_path / "run"
        holder: dict = {}

        def factory(config_obj, data, validation, root_obj, device, smoke_steps, epochs_arg):
            trainer = _ResumeStateTrainer(output, state=state)
            holder["trainer"] = trainer
            return trainer

        result = run_training(
            config,
            output,
            index_path=index_path,
            root=root,
            smoke=True,
            device="cpu",
            resume=True,
            trainer_factory=factory,
        )
        return result, output, holder["trainer"]

    def test_partial_resume_redoes_only_the_rest_of_the_checkpoint_epoch(
        self, tmp_path: Path
    ) -> None:
        state = {
            "epoch": 1,
            "global_step": 205,
            "batch_in_epoch": 16,
            "epoch_complete": False,
            "gpu_hours_cumulative": 0.5,
        }

        _, output, trainer = self.run(tmp_path, state=state, epochs=2)

        assert trainer.loaded_epochs == [1], "resume must load the checkpoint epoch"
        assert trainer.trained_epochs == [1, 2], (
            "a mid-epoch checkpoint resumes inside the same epoch, not the next one"
        )
        rows = read_jsonl(output / "history.jsonl")
        assert [row["epoch"] for row in rows] == [1, 2], (
            "history only gains the epoch line once it completes"
        )
        manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["resumed_from_epoch"] == 0
        assert manifest["resumed_from_step"] == 205
        assert manifest["resumed_from_batch"] == 16
        assert rows[0]["gpu_hours_cumulative"] == pytest.approx(0.1 + 0.5), (
            "the gpu offset must come from the checkpoint's gpu_hours_cumulative"
        )

    def test_complete_resume_starts_at_the_next_epoch(self, tmp_path: Path) -> None:
        state = {
            "epoch": 2,
            "global_step": 20,
            "batch_in_epoch": 12,
            "epoch_complete": True,
            "gpu_hours_cumulative": 1.0,
        }

        _, output, trainer = self.run(tmp_path, state=state, epochs=3)

        assert trainer.loaded_epochs == [2]
        assert trainer.trained_epochs == [3]
        rows = read_jsonl(output / "history.jsonl")
        assert [row["epoch"] for row in rows] == [3]
        manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["resumed_from_epoch"] == 2
        assert "resumed_from_step" not in manifest, "a completed epoch has no partial step"
        assert "resumed_from_batch" not in manifest
        assert rows[0]["gpu_hours_cumulative"] == pytest.approx(0.1 + 1.0)


# ---------------------------------------------------------------------------
# Manifest: save_steps when configured (#16)
# ---------------------------------------------------------------------------


class TestManifestSaveSteps:
    def run_smoke(self, tmp_path: Path, **kwargs: object):
        from htrbench.training import run_training

        index_path, root, _ = build_index(tmp_path)
        config = write_training_config(tmp_path, **kwargs)
        output = tmp_path / "run"
        run_training(
            config,
            output,
            index_path=index_path,
            root=root,
            smoke=True,
            smoke_steps=2,
            device="cpu",
        )
        return output

    def test_manifest_records_save_steps_when_configured(self, tmp_path: Path) -> None:
        output = self.run_smoke(tmp_path, training={"save_steps": 200})

        manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["training"]["save_steps"] == 200
        assert manifest["hyperparameters"]["save_steps"] == 200

    def test_manifest_has_no_save_steps_when_not_configured(self, tmp_path: Path) -> None:
        output = self.run_smoke(tmp_path)

        manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
        assert "save_steps" not in manifest["training"]
