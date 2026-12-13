"""Black-box tests for the mixed-level (words/lines/paragraphs) training harness (#17).

The harness is exercised through its public seam (``htrbench.training``) with
index-only synthetic JSONL fixtures built in ``tmp_path``:
``prepare_training_data`` never reads images, so no crops are written. The
fixtures use one sample per page so the page-based exclusion is observable.

Acceptance criteria mapped:

- ``clean_label`` dehyphenates paragraphs only (paragraph=True);
- mixed manifest: per-level counts, ``levels`` block, ``mix`` echo, per-level
  validation rows;
- the versioned ``qwen_8b_melhor_esforco.yaml`` config (60k mix, validation
  mix, max_repeat, max_text_length, LoRA recipe, save_steps, private repo);
- the sampler reproduces the real config mix over the real BRESSAY counts
  (35.439 words / 19.561 lines / 2.735 unique paragraphs), with explicit
  ``copy`` rows, hashes and reproducibility;
- ``max_repeat`` refusal (never rebalances silently);
- page exclusion: training samples whose page appears in another split or in
  ``--eval-samples`` are never selected;
- ``max_text_length`` refusal with no silent truncation;
- argument validation (level vs mix, samples == sum(mix), validation_mix keys,
  max_repeat >= 1).
"""

import json
from collections import Counter
from pathlib import Path

import pytest
import yaml
from test_training import read_jsonl, write_samples_jsonl

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIGS = REPO_ROOT / "configs" / "treino"
QWEN_MIX_CONFIG = CONFIGS / "qwen_8b_melhor_esforco.yaml"

LEVELS = ("words", "lines", "paragraphs")

LEVELS_BLOCK_FIELDS = {
    "requested",
    "count",
    "unique",
    "repeat",
    "share",
    "max_label_length",
    "label_cleanup",
}

# Real BRESSAY training-split counts after label cleanup (#17).
REAL_MIX = {"words": 35439, "lines": 19561, "paragraphs": 5000}
REAL_UNIQUE_PARAGRAPHS = 2735
REAL_VALIDATION_MIX = {"words": 256, "lines": 256, "paragraphs": 128}


# ---------------------------------------------------------------------------
# Index-only fixtures (no images: prepare_training_data does not read them)
# ---------------------------------------------------------------------------


def make_entry(split: str, level: str, page: str, sample_id: str, text: str) -> dict:
    return {
        "level": level,
        "split": split,
        "page": page,
        "sample_id": sample_id,
        "image": f"data/{level}/{page}/{sample_id}.png",
        "text": text,
    }


def write_index(tmp_path: Path, entries: list[dict], name: str = "index.jsonl") -> Path:
    path = tmp_path / name
    path.write_text(
        "\n".join(json.dumps(entry, ensure_ascii=False) for entry in entries) + "\n",
        encoding="utf-8",
    )
    return path


def build_level_index(
    tmp_path: Path,
    *,
    counts: dict[str, int],
    validation_counts: dict[str, int] | None = None,
    test_pages: int = 0,
    name: str = "index.jsonl",
) -> Path:
    """One training sample per page per level; plain labels survive cleanup."""
    entries: list[dict] = []
    for level in LEVELS:
        for i in range(counts.get(level, 0)):
            entries.append(
                make_entry(
                    "training",
                    level,
                    f"train-{level}-{i:05d}",
                    f"{level}-{i:05d}-01",
                    f"texto {level} {i}",
                )
            )
    for level in LEVELS:
        for i in range((validation_counts or {}).get(level, 0)):
            entries.append(
                make_entry(
                    "validation",
                    level,
                    f"val-{level}-{i:05d}",
                    f"val-{level}-{i:05d}-01",
                    f"validação {level} {i}",
                )
            )
    for i in range(test_pages):
        entries.append(
            make_entry("test", "lines", f"test-{i:05d}", f"test-{i:05d}-01", f"teste {i}")
        )
    return write_index(tmp_path, entries, name=name)


def write_mixed_config(tmp_path: Path, **overrides: object) -> Path:
    """Training config without a fixed ``level``: the mixed path is the default."""
    data: dict = {
        "model": "trocr",
        "task": "recognition",
        "base_checkpoint": "microsoft/trocr-large-handwritten",
        "data": {
            "split": "training",
            "samples": 5,
            "seed": 42,
            "mix": {"words": 2, "lines": 2, "paragraphs": 1},
            "validation_split": "validation",
            "validation": {"words": 1, "lines": 1, "paragraphs": 1},
            "label_cleanup": "bressay_artifacts",
            "max_text_length": 2048,
        },
        "training": {
            "optimizer": "AdamW",
            "learning_rate": 0.00005,
            "epochs": 1,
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


# ---------------------------------------------------------------------------
# 1. clean_label: dehyphenation is paragraph-only
# ---------------------------------------------------------------------------


class TestCleanLabelParagraph:
    def test_dehyphenates_paragraph_labels_only(self) -> None:
        from htrbench.training import clean_label

        assert clean_label("am-\nplamente", paragraph=True) == "amplamente"
        assert clean_label("Am-\nplamente", paragraph=True) == "Amplamente"
        assert clean_label("muito-\nboa ##coisa##", paragraph=True) == "muitoboa coisa"
        assert clean_label("co-\nautor", paragraph=True) == "coautor"

    def test_word_and_line_labels_keep_the_hyphen_space(self) -> None:
        from htrbench.training import clean_label

        assert clean_label("am-\nplamente") == "am- plamente"
        assert clean_label("am-\nplamente", paragraph=False) == "am- plamente"
        assert clean_label("##Educadores##, Ci-\nência", paragraph=False) == (
            "Educadores, Ci- ência"
        )

    def test_paragraph_rule_matches_normalize_paragraph_text(self) -> None:
        from htrbench.metrics import normalize_paragraph_text
        from htrbench.training import clean_label

        for raw in ("am-\nplamente", "casa-\ncarne ##grande##", "fim."):
            assert clean_label(raw, paragraph=True).lower() == normalize_paragraph_text(raw)


# ---------------------------------------------------------------------------
# 2. Mixed sampling: small synthetic index
# ---------------------------------------------------------------------------


class TestMixedManifest:
    def test_mixed_manifest_records_levels_mix_and_per_level_validation(
        self, tmp_path: Path
    ) -> None:
        from htrbench.training import prepare_training_data

        mix = {"words": 3, "lines": 4, "paragraphs": 3}
        index = build_level_index(
            tmp_path,
            counts=mix,
            validation_counts={"words": 2, "lines": 2, "paragraphs": 2},
        )

        manifest = prepare_training_data(
            index,
            tmp_path / "data-out",
            samples=10,
            seed=42,
            mix=mix,
            validation_mix={"words": 1, "lines": 1, "paragraphs": 1},
        )

        rows = read_jsonl(manifest.samples_path)
        assert len(rows) == 10
        assert Counter(row["level"] for row in rows) == Counter(
            {"words": 3, "lines": 4, "paragraphs": 3}
        )

        assert manifest.mix == mix
        assert set(manifest.levels) == set(LEVELS)
        for level in LEVELS:
            block = manifest.levels[level]
            assert LEVELS_BLOCK_FIELDS <= set(block), level
            assert block["requested"] == mix[level]
            assert block["count"] == mix[level]
            assert block["unique"] == mix[level]
            assert block["repeat"] == pytest.approx(1.0)
            assert block["share"] == pytest.approx(mix[level] / 10)
            assert isinstance(block["max_label_length"], int)
            assert isinstance(block["label_cleanup"], dict)

        meta = json.loads(manifest.manifest_path.read_text(encoding="utf-8"))
        assert meta["level"] == "mix"

        validation = read_jsonl(manifest.validation_path)
        assert Counter(row["level"] for row in validation) == Counter(
            {"words": 1, "lines": 1, "paragraphs": 1}
        )


# ---------------------------------------------------------------------------
# 3. The versioned melhor-esforço config
# ---------------------------------------------------------------------------


class TestMelhorEsforcoConfig:
    def test_declares_the_60k_mix_and_the_shared_lora_recipe(self) -> None:
        from htrbench.training import load_training_config

        assert QWEN_MIX_CONFIG.is_file(), f"missing versioned mix config: {QWEN_MIX_CONFIG}"
        config = load_training_config(QWEN_MIX_CONFIG)

        assert config.model == "qwen"
        assert config.base_checkpoint == "Qwen/Qwen3-VL-8B-Instruct"
        assert config.raw["track"] == "melhor-esforco"

        data = config.data
        assert data["split"] == "training"
        assert data["samples"] == 60000
        assert data["mix"] == REAL_MIX
        assert data["validation"] == REAL_VALIDATION_MIX
        assert data["max_repeat"] == 2
        assert data["max_text_length"] == 2048
        assert data["seed"] == 42
        assert data["validation_split"] == "validation"
        assert data["label_cleanup"] == "bressay_artifacts"

        training = config.training
        config_8b = load_training_config(CONFIGS / "qwen_8b_lora.yaml")
        checkpoint_keys = {"save_steps", "checkpoint_repo"}
        recipe_8b = {
            key: value for key, value in config_8b.training.items() if key not in checkpoint_keys
        }
        recipe = {key: value for key, value in training.items() if key not in checkpoint_keys}
        assert recipe == recipe_8b, "the LoRA recipe must be the same as qwen_8b_lora.yaml"
        assert training["save_steps"] == 200
        assert training["checkpoint_repo"] == (
            "ramorca/qwen3-vl-8b-bressay-melhor-esforco-checkpoints"
        )


# ---------------------------------------------------------------------------
# 4. The sampler reproduces the real config mix over the real counts
# ---------------------------------------------------------------------------


class TestRealMixSampling:
    def test_sampler_uses_the_configured_mix_on_the_real_counts(self, tmp_path: Path) -> None:
        import hashlib

        from htrbench.training import load_training_config, prepare_training_data

        assert QWEN_MIX_CONFIG.is_file(), f"missing versioned mix config: {QWEN_MIX_CONFIG}"
        config = load_training_config(QWEN_MIX_CONFIG)
        mix = {level: int(config.data["mix"][level]) for level in LEVELS}
        validation_mix = {level: int(config.data["validation"][level]) for level in LEVELS}
        max_repeat = int(config.data["max_repeat"])
        samples = int(config.data["samples"])

        index = build_level_index(
            tmp_path,
            counts={"words": 35439, "lines": 19561, "paragraphs": REAL_UNIQUE_PARAGRAPHS},
            validation_counts=REAL_VALIDATION_MIX,
            test_pages=4,
        )

        manifest = prepare_training_data(
            index,
            tmp_path / "data-out",
            samples=samples,
            seed=int(config.data["seed"]),
            mix=mix,
            validation_mix=validation_mix,
            max_repeat=max_repeat,
        )

        rows = read_jsonl(manifest.samples_path)
        assert len(rows) == samples == 60000
        per_level = Counter(row["level"] for row in rows)
        assert per_level == Counter(REAL_MIX), "the sampler must honor the configured mix"

        paragraphs = manifest.levels["paragraphs"]
        assert paragraphs["requested"] == 5000
        assert paragraphs["count"] == 5000
        assert paragraphs["unique"] == REAL_UNIQUE_PARAGRAPHS
        assert paragraphs["repeat"] == pytest.approx(5000 / REAL_UNIQUE_PARAGRAPHS)
        assert paragraphs["share"] == pytest.approx(5000 / 60000)

        paragraph_rows = [row for row in rows if row["level"] == "paragraphs"]
        paragraph_ids = {row["sample_id"] for row in paragraph_rows}
        assert len(paragraph_ids) == REAL_UNIQUE_PARAGRAPHS, (
            "every unique paragraph sample must appear before any copy is repeated"
        )
        copies = Counter(int(row["copy"]) for row in paragraph_rows)
        assert max(copies) == max_repeat == 2
        assert set(copies) == {1, 2}
        assert copies[1] == REAL_UNIQUE_PARAGRAPHS
        assert copies[2] == 5000 - REAL_UNIQUE_PARAGRAPHS
        for level in ("words", "lines"):
            assert max(int(row["copy"]) for row in rows if row["level"] == level) == 1

        for level in LEVELS:
            block = manifest.levels[level]
            assert block["requested"] == REAL_MIX[level]
            assert block["count"] == REAL_MIX[level]
            assert LEVELS_BLOCK_FIELDS <= set(block)

        validation = read_jsonl(manifest.validation_path)
        assert Counter(row["level"] for row in validation) == Counter(REAL_VALIDATION_MIX)
        assert manifest.validation_count == sum(REAL_VALIDATION_MIX.values())

        meta = json.loads(manifest.manifest_path.read_text(encoding="utf-8"))
        assert meta["level"] == "mix"
        assert meta["sha256"] == hashlib.sha256(manifest.samples_path.read_bytes()).hexdigest()

        rerun = prepare_training_data(
            index,
            tmp_path / "data-out-rerun",
            samples=samples,
            seed=int(config.data["seed"]),
            mix=mix,
            validation_mix=validation_mix,
            max_repeat=max_repeat,
        )
        rerun_meta = json.loads(rerun.manifest_path.read_text(encoding="utf-8"))
        assert rerun_meta["sha256"] == meta["sha256"], "same seed must reproduce the same draw"
        assert rerun_meta["validation"]["sha256"] == meta["validation"]["sha256"]


# ---------------------------------------------------------------------------
# 5. max_repeat refusal: never rebalance silently
# ---------------------------------------------------------------------------


class TestMaxRepeatRefusal:
    def test_raises_when_requested_exceeds_unique_times_max_repeat(self, tmp_path: Path) -> None:
        from htrbench.training import TrainingError, prepare_training_data

        index = build_level_index(tmp_path, counts={"paragraphs": 2})

        with pytest.raises(TrainingError) as excinfo:
            prepare_training_data(
                index,
                tmp_path / "data-out",
                samples=5,
                seed=42,
                mix={"paragraphs": 5},
                max_repeat=2,
            )

        message = str(excinfo.value)
        assert "paragraphs" in message
        assert "5" in message, "the message must name the requested count"
        assert "2" in message, "the message must name the unique count"


# ---------------------------------------------------------------------------
# 6. Page exclusion across splits and against --eval-samples
# ---------------------------------------------------------------------------


class TestPageExclusion:
    def test_training_samples_never_reuse_a_page_from_another_split_or_eval(
        self, tmp_path: Path
    ) -> None:
        from htrbench.training import prepare_training_data

        entries: list[dict] = []
        good_pages = [f"good-{i:03d}" for i in range(12)]
        for page in good_pages:
            entries.append(make_entry("training", "lines", page, f"{page}-L01", f"texto {page}"))
        contested = {
            "shared-val": make_entry(
                "training", "lines", "shared-val", "bad-val-01", "texto shared-val"
            ),
            "shared-test": make_entry(
                "training", "lines", "shared-test", "bad-test-01", "texto shared-test"
            ),
            "eval-page": make_entry(
                "training", "lines", "eval-page", "bad-eval-01", "texto eval-page"
            ),
        }
        entries += contested.values()
        entries.append(make_entry("validation", "lines", "shared-val", "val-shared-01", "válido"))
        entries.append(make_entry("test", "lines", "shared-test", "test-shared-01", "teste"))
        eval_entry = make_entry("test", "lines", "eval-page", "eval-file-01", "teste avaliado")
        entries.append(eval_entry)
        index = write_index(tmp_path, entries)
        eval_path = write_samples_jsonl(tmp_path, [eval_entry])

        manifest = prepare_training_data(
            index,
            tmp_path / "data-out",
            samples=12,
            seed=42,
            level="lines",
            eval_samples=eval_path,
            validation_samples=0,
        )

        rows = read_jsonl(manifest.samples_path)
        assert len(rows) == 12
        selected_ids = {row["sample_id"] for row in rows}
        assert selected_ids.isdisjoint({entry["sample_id"] for entry in contested.values()})
        selected_pages = {row["page"] for row in rows}
        assert selected_pages.isdisjoint(set(contested)), (
            "the sampler must exclude pages, not only sample ids"
        )


# ---------------------------------------------------------------------------
# 7. max_text_length: labels are never truncated
# ---------------------------------------------------------------------------


class _NoImageTrainer:
    """Trainer stub so run_training never touches images in this test."""

    def __init__(self, output: Path) -> None:
        self.output = output

    def train_epoch(self, epoch: int) -> float:
        return 0.5

    def validate(self, epoch: int) -> tuple[float, list[tuple[str, str]]]:
        return 0.4, [("texto", "texto")]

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

    def should_stop(self) -> bool:
        return False

    def current_lr(self) -> float | None:
        return 0.0001

    def describe(self) -> dict:
        return {"kind": "fake-no-image"}


class TestMaxTextLength:
    def test_run_training_fails_when_a_mixed_label_exceeds_max_text_length(
        self, tmp_path: Path
    ) -> None:
        from htrbench.training import TrainingError, run_training

        entries: list[dict] = [
            make_entry("training", "words", "train-w-000", "words-000-01", "palavra"),
            make_entry("training", "words", "train-w-001", "words-001-01", "outra"),
            make_entry("training", "lines", "train-l-000", "lines-000-01", "linha única"),
            make_entry("training", "lines", "train-l-001", "lines-001-01", "outra linha"),
            make_entry(
                "training",
                "paragraphs",
                "train-p-000",
                "paragraphs-000-01",
                "p" * 2049,
            ),
        ]
        for level in LEVELS:
            entries.append(
                make_entry("validation", level, f"val-{level}-000", f"val-{level}-000-01", "ok")
            )
        index = write_index(tmp_path, entries)
        config = write_mixed_config(tmp_path, data={"max_text_length": 2048})
        output = tmp_path / "run"

        with pytest.raises(TrainingError) as excinfo:
            run_training(
                config,
                output,
                index_path=index,
                root=tmp_path / "bressay",
                smoke=True,
                smoke_steps=1,
                device="cpu",
                trainer_factory=lambda *args: _NoImageTrainer(output),
            )

        message = str(excinfo.value)
        assert "2048" in message, message
        assert "trunc" in message.lower() or "limit" in message.lower(), (
            "the run must refuse to train instead of truncating the label"
        )


# ---------------------------------------------------------------------------
# 8. Argument validation for the mixed path
# ---------------------------------------------------------------------------


class TestMixedArgumentValidation:
    def test_rejects_inconsistent_level_mix_samples_validation_and_max_repeat(
        self, tmp_path: Path
    ) -> None:
        from htrbench.training import TrainingError, prepare_training_data

        mix = {"words": 3, "lines": 4, "paragraphs": 3}
        index = build_level_index(
            tmp_path,
            counts=mix,
            validation_counts={"words": 1, "lines": 1, "paragraphs": 1},
        )

        with pytest.raises(TrainingError):
            prepare_training_data(
                index,
                tmp_path / "out-both",
                samples=10,
                seed=42,
                level="lines",
                mix=mix,
            )

        with pytest.raises(TrainingError):
            prepare_training_data(
                index,
                tmp_path / "out-samples",
                samples=9,
                seed=42,
                mix=mix,
            )

        with pytest.raises(TrainingError):
            prepare_training_data(
                index,
                tmp_path / "out-validation",
                samples=10,
                seed=42,
                mix=mix,
                validation_mix={"words": 1, "lines": 1},
            )

        with pytest.raises(TrainingError):
            prepare_training_data(
                index,
                tmp_path / "out-repeat",
                samples=10,
                seed=42,
                mix=mix,
                max_repeat=0,
            )
