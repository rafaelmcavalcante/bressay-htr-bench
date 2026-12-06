"""Tests for htrbench.config.load_config: YAML loading and validation."""

from pathlib import Path

import pytest
import yaml

from htrbench.config import ConfigError, load_config


def write_config(tmp_path: Path, data: object) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def valid_data() -> dict:
    return {
        "name": "exp-001",
        "seed": 42,
        "models": ["tesseract", "kraken"],
        "metrics": ["cer", "wer"],
        "description": "baseline run",
    }


class TestValidConfigs:
    def test_full_config_loads_and_returns_expected_values(self, tmp_path: Path) -> None:
        path = write_config(tmp_path, valid_data())

        config = load_config(path)

        assert config == valid_data()

    def test_minimal_config_without_optional_keys_loads(self, tmp_path: Path) -> None:
        data = {"name": "exp-001", "seed": 42, "models": ["tesseract"]}
        path = write_config(tmp_path, data)

        config = load_config(path)

        assert config == data

    def test_returns_a_dict(self, tmp_path: Path) -> None:
        path = write_config(tmp_path, valid_data())

        config = load_config(path)

        assert isinstance(config, dict)

    def test_accepts_str_path(self, tmp_path: Path) -> None:
        path = write_config(tmp_path, valid_data())

        config = load_config(str(path))

        assert config == valid_data()


class TestRequiredKeys:
    @pytest.mark.parametrize("missing_key", ["name", "seed", "models"])
    def test_missing_required_key_raises_config_error_naming_the_key(
        self, tmp_path: Path, missing_key: str
    ) -> None:
        data = valid_data()
        del data[missing_key]
        path = write_config(tmp_path, data)

        with pytest.raises(ConfigError) as exc_info:
            load_config(path)

        assert missing_key in str(exc_info.value)


class TestFieldTypeValidation:
    def test_seed_as_string_is_rejected(self, tmp_path: Path) -> None:
        data = valid_data() | {"seed": "42"}
        path = write_config(tmp_path, data)

        with pytest.raises(ConfigError) as exc_info:
            load_config(path)

        assert "seed" in str(exc_info.value)

    def test_seed_as_bool_is_rejected(self, tmp_path: Path) -> None:
        data = valid_data() | {"seed": True}
        path = write_config(tmp_path, data)

        with pytest.raises(ConfigError) as exc_info:
            load_config(path)

        assert "seed" in str(exc_info.value)

    def test_empty_name_is_rejected(self, tmp_path: Path) -> None:
        data = valid_data() | {"name": ""}
        path = write_config(tmp_path, data)

        with pytest.raises(ConfigError) as exc_info:
            load_config(path)

        assert "name" in str(exc_info.value)

    def test_empty_models_list_is_rejected(self, tmp_path: Path) -> None:
        data = valid_data() | {"models": []}
        path = write_config(tmp_path, data)

        with pytest.raises(ConfigError) as exc_info:
            load_config(path)

        assert "models" in str(exc_info.value)

    def test_non_string_item_in_models_is_rejected(self, tmp_path: Path) -> None:
        data = valid_data() | {"models": ["tesseract", 3]}
        path = write_config(tmp_path, data)

        with pytest.raises(ConfigError) as exc_info:
            load_config(path)

        assert "models" in str(exc_info.value)

    def test_empty_metrics_list_is_rejected(self, tmp_path: Path) -> None:
        data = valid_data() | {"metrics": []}
        path = write_config(tmp_path, data)

        with pytest.raises(ConfigError) as exc_info:
            load_config(path)

        assert "metrics" in str(exc_info.value)

    def test_empty_description_is_rejected(self, tmp_path: Path) -> None:
        data = valid_data() | {"description": ""}
        path = write_config(tmp_path, data)

        with pytest.raises(ConfigError) as exc_info:
            load_config(path)

        assert "description" in str(exc_info.value)


class TestUnknownKeys:
    def test_unknown_top_level_key_is_rejected_and_named(self, tmp_path: Path) -> None:
        data = valid_data() | {"sede": 1}
        path = write_config(tmp_path, data)

        with pytest.raises(ConfigError) as exc_info:
            load_config(path)

        assert "sede" in str(exc_info.value)


class TestStructuralErrors:
    def test_non_mapping_root_is_rejected(self, tmp_path: Path) -> None:
        path = tmp_path / "config.yaml"
        path.write_text(yaml.safe_dump(["tesseract", "kraken"]), encoding="utf-8")

        with pytest.raises(ConfigError):
            load_config(path)

    def test_malformed_yaml_raises_config_error_not_yaml_exception(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "config.yaml"
        path.write_text("name: [unclosed\n  seed: not: valid", encoding="utf-8")

        with pytest.raises(ConfigError):
            load_config(path)

    def test_missing_file_raises_config_error(self, tmp_path: Path) -> None:
        path = tmp_path / "does-not-exist.yaml"

        with pytest.raises(ConfigError):
            load_config(path)


class TestValidationGuard:
    """Guard: if validation is removed and the raw mapping is returned, this fails."""

    def test_invalid_seed_type_is_not_silently_accepted(self, tmp_path: Path) -> None:
        data = valid_data() | {"seed": "not-a-number"}
        path = write_config(tmp_path, data)

        with pytest.raises(ConfigError):
            load_config(path)

        # If validation were removed, load_config would return the raw mapping.
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert raw == data

    def test_unknown_key_is_not_silently_accepted(self, tmp_path: Path) -> None:
        data = valid_data() | {"sede": 1}
        path = write_config(tmp_path, data)

        with pytest.raises(ConfigError):
            load_config(path)
