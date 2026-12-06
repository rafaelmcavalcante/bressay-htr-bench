"""Black-box tests for the htrbench CLI.

The CLI is exercised as a subprocess: via ``python -m htrbench`` and via the
installed ``htrbench`` console script. No mocking.
"""

import os
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
CONSOLE_SCRIPT = Path(sys.executable).parent / "htrbench"


def run_module(*args: str) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    return subprocess.run(
        [sys.executable, "-m", "htrbench", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        cwd=REPO_ROOT,
    )


def run_script(*args: str) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    return subprocess.run(
        [str(CONSOLE_SCRIPT), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        cwd=REPO_ROOT,
    )


def write_config(tmp_path: Path, data: dict) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def valid_config_data() -> dict:
    return {
        "name": "exp-001",
        "seed": 42,
        "models": ["tesseract", "kraken"],
        "metrics": ["cer", "wer"],
    }


class TestVersion:
    def test_version_exits_zero_and_prints_installed_version(self) -> None:
        result = run_module("--version")

        assert result.returncode == 0, result.stderr
        assert version("htrbench") in result.stdout

    def test_version_works_through_console_script(self) -> None:
        result = run_script("--version")

        assert result.returncode == 0, result.stderr
        assert version("htrbench") in result.stdout

    def test_version_does_not_require_a_subcommand(self) -> None:
        result = run_module("--version")

        assert result.returncode == 0, result.stderr
        assert "Traceback" not in result.stdout + result.stderr


class TestHelp:
    def test_help_exits_zero_and_lists_subcommands(self) -> None:
        result = run_module("--help")

        assert result.returncode == 0, result.stderr
        for command in ("data", "metrics", "benchmark"):
            assert command in result.stdout

    def test_no_arguments_prints_help(self) -> None:
        result = run_module()

        assert "usage" in (result.stdout + result.stderr).lower()
        for command in ("data", "metrics", "benchmark"):
            assert command in result.stdout + result.stderr

    def test_unknown_command_exits_non_zero_and_shows_help(self) -> None:
        result = run_module("frobnicate")

        assert result.returncode != 0
        assert "usage" in (result.stdout + result.stderr).lower()


class TestSkeletonSubcommands:
    # "data" (issue #4) and "metrics" (issue #6) are fully implemented and no
    # longer skeletons; metrics behavior is covered in tests/test_metrics.py.
    @pytest.mark.parametrize("command", ["benchmark"])
    def test_skeleton_command_exits_non_zero_and_reports_not_implemented(
        self, command: str
    ) -> None:
        result = run_module(command)

        assert result.returncode != 0
        combined = (result.stdout + result.stderr).lower()
        assert "not implemented" in combined
        assert command in (result.stdout + result.stderr)


class TestConfigCheck:
    def test_valid_config_exits_zero(self, tmp_path: Path) -> None:
        path = write_config(tmp_path, valid_config_data())

        result = run_module("config", "check", str(path))

        assert result.returncode == 0, result.stderr
        assert "Traceback" not in result.stdout + result.stderr

    def test_invalid_config_exits_non_zero_names_key_and_no_traceback(self, tmp_path: Path) -> None:
        data = valid_config_data() | {"seed": "not-a-number"}
        path = write_config(tmp_path, data)

        result = run_module("config", "check", str(path))

        assert result.returncode != 0
        combined = result.stdout + result.stderr
        assert "seed" in combined
        assert "Traceback" not in combined

    def test_invalid_config_unknown_key_is_reported(self, tmp_path: Path) -> None:
        data = valid_config_data() | {"sede": 1}
        path = write_config(tmp_path, data)

        result = run_module("config", "check", str(path))

        assert result.returncode != 0
        combined = result.stdout + result.stderr
        assert "sede" in combined
        assert "Traceback" not in combined
