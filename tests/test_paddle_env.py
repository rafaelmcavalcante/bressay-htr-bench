"""Black-box tests for the isolated paddle environment (issue #47).

The isolated environment is defined by:

- ``envs/paddle/requirements.txt`` with exact pins (the main env keeps
  ``numpy>=2.4.6`` and ``opencv-python-headless``, so the pins conflict by
  design and force the isolation);
- ``scripts/setup_paddle_env.sh``, executed here against a fake ``uv``
  executable placed first on ``PATH`` (no network, no real venv);
- ``notebooks/molab.py`` preparing the isolated env in the setup cell and
  running paddleocr benchmarks with ``.venv-paddle/bin/python``.

Nothing in this file imports paddle or creates a real virtualenv.
"""

import os
import shlex
import stat
import subprocess
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"
REQUIREMENTS_PATH = REPO_ROOT / "envs" / "paddle" / "requirements.txt"
SETUP_SCRIPT_PATH = REPO_ROOT / "scripts" / "setup_paddle_env.sh"
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "molab.py"

EXACT_PINS = {
    "paddleocr": "3.5.0",
    "paddlepaddle": "3.2.1",
    "paddlex": "3.5.0",
    "transformers": "5.4.0",
    "numpy": "2.3.5",
    "opencv-contrib-python": "4.10.0.84",
    "torch": "2.15.0",
}

RUNTIME_DEPS = ("pyyaml", "jiwer", "python-levenshtein", "pyarrow")

FORBIDDEN_IN_MAIN = ("paddleocr", "paddlepaddle", "paddlex")

FAKE_UV_SOURCE = """\
#!/usr/bin/env bash
printf '%s\\n' "$*" >> "$HTRBENCH_FAKE_UV_LOG"
if [ "$1" = "venv" ]; then
  venv_dir="${@: -1}"
  mkdir -p "$venv_dir/bin"
  printf '#!/bin/sh\\n' > "$venv_dir/bin/python"
  chmod +x "$venv_dir/bin/python"
fi
exit 0
"""

# A PATH that does not contain uv (uv lives in ~/.local/bin in this machine).
PATH_WITHOUT_UV = "/usr/local/bin:/usr/bin:/bin"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def dependency_names(entries: list[str]) -> list[str]:
    """Lowercase distribution name of each requirement string."""
    names = []
    for entry in entries:
        name = entry.split(";")[0].split("==")[0].split(">=")[0].split("<")[0].split(">")[0]
        name = name.split("[")[0].strip().lower().replace("_", "-")
        names.append(name)
    return names


def requirement_lines(path: Path) -> list[str]:
    """Non-comment, non-blank requirement lines of a requirements file."""
    lines = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or line.startswith(("-r", "--", "-e")):
            continue
        lines.append(line)
    return lines


def make_fake_uv(tmp_path: Path) -> tuple[Path, Path]:
    """Write a fake ``uv`` executable that logs its arguments and creates the
    venv directory (with a stub ``bin/python``) on ``uv venv``; return
    (directory holding the executable, log path)."""
    fake_dir = tmp_path / "fake-bin"
    fake_dir.mkdir()
    script = fake_dir / "uv"
    script.write_text(FAKE_UV_SOURCE, encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return fake_dir, tmp_path / "uv-calls.log"


def read_uv_log(log_path: Path) -> list[list[str]]:
    """The fake uv appends one shell-quoted command line per invocation."""
    return [shlex.split(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line]


def run_setup_script(
    tmp_path: Path,
    *,
    venv: Path,
    requirements: Path | None,
    repo: Path | None,
    python_version: str | None,
    path: str | None = None,
    log: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "HTRBENCH_PADDLE_VENV": str(venv)}
    if requirements is not None:
        env["HTRBENCH_PADDLE_REQUIREMENTS"] = str(requirements)
    if repo is not None:
        env["HTRBENCH_PADDLE_REPO"] = str(repo)
    if python_version is not None:
        env["HTRBENCH_PADDLE_PYTHON_VERSION"] = python_version
    if path is not None:
        env["PATH"] = path
    if log is not None:
        env["HTRBENCH_FAKE_UV_LOG"] = str(log)
    return subprocess.run(
        ["bash", str(SETUP_SCRIPT_PATH)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        cwd=tmp_path,
    )


# ---------------------------------------------------------------------------
# 1. Main pyproject stays free of paddle and keeps numpy>=2.4.6 / headless cv
# ---------------------------------------------------------------------------


class TestMainPyprojectIsolation:
    def test_main_dependencies_never_include_paddle_packages(self) -> None:
        data = tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))
        names = dependency_names(data["project"]["dependencies"])

        for package in FORBIDDEN_IN_MAIN:
            assert package not in names, (
                f"{package!r} must stay out of [project].dependencies; the main "
                "environment must not drag paddle"
            )

    def test_main_env_keeps_numpy_2_4_and_headless_opencv(self) -> None:
        data = tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))
        dependencies = data["project"]["dependencies"]

        assert "numpy>=2.4.6" in dependencies, "the main env must keep numpy>=2.4.6"
        assert any(
            dep == "opencv-python-headless" or dep.startswith("opencv-python-headless")
            for dep in dependencies
        ), "the main env must keep opencv-python-headless"


# ---------------------------------------------------------------------------
# 2. Isolated requirements carry the exact pins
# ---------------------------------------------------------------------------


class TestPaddleRequirementsPins:
    def test_requirements_file_exists(self) -> None:
        assert REQUIREMENTS_PATH.is_file(), (
            "envs/paddle/requirements.txt must define the isolated paddle environment"
        )

    def test_key_packages_use_exact_pins(self) -> None:
        lines = requirement_lines(REQUIREMENTS_PATH)

        for package, version in EXACT_PINS.items():
            assert f"{package}=={version}" in lines, (
                f"{package} must be pinned exactly to {version}; got lines: {lines}"
            )

    def test_numpy_pin_is_below_2_4(self) -> None:
        lines = requirement_lines(REQUIREMENTS_PATH)
        numpy_line = next(line for line in lines if line.lower().startswith("numpy"))

        assert numpy_line == f"numpy=={EXACT_PINS['numpy']}"
        version = tuple(int(part) for part in EXACT_PINS["numpy"].split("."))
        assert version < (2, 4), "paddlex of the paddleocr 3.5 line requires numpy<2.4"

    def test_light_runtime_deps_are_present_for_the_cli(self) -> None:
        lines = requirement_lines(REQUIREMENTS_PATH)
        names = dependency_names(lines)

        for package in RUNTIME_DEPS:
            assert package in names, (
                f"{package!r} is needed to run the htrbench CLI inside the isolated env"
            )


# ---------------------------------------------------------------------------
# 3. Setup script: executable, ordered uv calls, overrides, idempotence
# ---------------------------------------------------------------------------


class TestSetupScript:
    def test_setup_script_exists_and_is_executable(self) -> None:
        assert SETUP_SCRIPT_PATH.is_file(), "scripts/setup_paddle_env.sh must exist"
        assert SETUP_SCRIPT_PATH.stat().st_mode & stat.S_IXUSR, (
            "scripts/setup_paddle_env.sh must be executable"
        )

    def test_setup_script_creates_the_venv_and_calls_uv_in_order(self, tmp_path: Path) -> None:
        fake_dir, log = make_fake_uv(tmp_path)
        venv = tmp_path / "venv-paddle"
        requirements = tmp_path / "reqs.txt"
        requirements.write_text("numpy==2.3.5\n", encoding="utf-8")
        repo = tmp_path / "repo"
        repo.mkdir()

        result = run_setup_script(
            tmp_path,
            venv=venv,
            requirements=requirements,
            repo=repo,
            python_version="3.9",
            path=f"{fake_dir}{os.pathsep}{PATH_WITHOUT_UV}",
            log=log,
        )

        assert result.returncode == 0, result.stdout + result.stderr
        assert venv.is_dir(), "the script must create the venv directory"
        assert (venv / "bin" / "python").exists()

        calls = read_uv_log(log)
        assert len(calls) == 3, f"expected exactly three uv calls, got: {calls}"

        venv_call, requirements_call, editable_call = calls
        assert venv_call[0] == "venv"
        assert venv_call[-1] == str(venv)
        assert "--python" in venv_call
        assert venv_call[venv_call.index("--python") + 1] == "3.9", (
            "the script must honour HTRBENCH_PADDLE_PYTHON_VERSION"
        )

        assert requirements_call[:2] == ["pip", "install"]
        index = requirements_call.index("--python")
        assert requirements_call[index + 1] == f"{venv}/bin/python"
        assert requirements_call[requirements_call.index("-r") + 1] == str(requirements)

        assert editable_call[:2] == ["pip", "install"]
        assert "--no-deps" in editable_call
        assert editable_call[editable_call.index("-e") + 1] == str(repo)

        assert (
            calls.index(venv_call) < calls.index(requirements_call) < calls.index(editable_call)
        ), "the script must create the venv before installing requirements and the repo"

    def test_setup_script_is_idempotent(self, tmp_path: Path) -> None:
        fake_dir, log = make_fake_uv(tmp_path)
        venv = tmp_path / "venv-paddle"
        requirements = tmp_path / "reqs.txt"
        requirements.write_text("numpy==2.3.5\n", encoding="utf-8")
        repo = tmp_path / "repo"
        repo.mkdir()

        for _ in range(2):
            result = run_setup_script(
                tmp_path,
                venv=venv,
                requirements=requirements,
                repo=repo,
                python_version="3.11",
                path=f"{fake_dir}{os.pathsep}{PATH_WITHOUT_UV}",
                log=log,
            )
            assert result.returncode == 0, result.stdout + result.stderr

        venv_calls = [call for call in read_uv_log(log) if call[0] == "venv"]
        assert len(venv_calls) == 2, "running the setup script twice must still succeed"

    def test_setup_script_fails_loudly_without_uv(self, tmp_path: Path) -> None:
        venv = tmp_path / "venv-paddle"

        result = run_setup_script(
            tmp_path,
            venv=venv,
            requirements=None,
            repo=None,
            python_version=None,
            path=PATH_WITHOUT_UV,
        )

        assert result.returncode != 0, "the setup must fail loudly when uv is missing"
        combined = result.stdout + result.stderr
        assert "uv" in combined.lower(), "the error must name the missing uv"

    def test_setup_script_defaults_to_the_repo_requirements_and_repo(self, tmp_path: Path) -> None:
        fake_dir, log = make_fake_uv(tmp_path)
        venv = tmp_path / "venv-paddle"

        result = run_setup_script(
            tmp_path,
            venv=venv,
            requirements=None,
            repo=None,
            python_version=None,
            path=f"{fake_dir}{os.pathsep}{PATH_WITHOUT_UV}",
            log=log,
        )

        assert result.returncode == 0, result.stdout + result.stderr
        calls = read_uv_log(log)
        requirements_call = next(
            call for call in calls if call[:2] == ["pip", "install"] and "-r" in call
        )
        editable_call = next(call for call in calls if "--no-deps" in call)

        assert requirements_call[requirements_call.index("-r") + 1] == str(REQUIREMENTS_PATH), (
            "the default requirements path must be <repo>/envs/paddle/requirements.txt"
        )
        assert editable_call[editable_call.index("-e") + 1] == str(REPO_ROOT), (
            "the default repo must be the repository root"
        )
        assert "--python" in calls[0]
        assert calls[0][calls[0].index("--python") + 1] == "3.11", (
            "the default python version must be 3.11"
        )


# ---------------------------------------------------------------------------
# 4. Notebook: the setup cell prepares the isolated env, runs select its python
# ---------------------------------------------------------------------------


class TestNotebookPreparesIsolatedEnv:
    def test_setup_cell_runs_the_paddle_setup_script(self) -> None:
        source = NOTEBOOK_PATH.read_text(encoding="utf-8")

        assert "scripts/setup_paddle_env.sh" in source, (
            "the molab setup cell must call scripts/setup_paddle_env.sh so the "
            "isolated env is prepared without a manual step"
        )

    def test_setup_log_records_the_paddle_env_timing(self) -> None:
        source = NOTEBOOK_PATH.read_text(encoding="utf-8")

        assert "paddle_env_seconds" in source, (
            "the setup log must record a paddle_env_seconds timing"
        )

    def test_paddleocr_runs_use_the_isolated_python(self) -> None:
        source = NOTEBOOK_PATH.read_text(encoding="utf-8")

        assert ".venv-paddle/bin/python" in source, (
            "paddleocr benchmarks must run with <repo>/.venv-paddle/bin/python"
        )
        assert "paddleocr" in source, (
            "the notebook must select the isolated python for --model paddleocr runs"
        )
        assert ".venv/bin/python" in source, "non-paddle commands keep using the main venv python"
