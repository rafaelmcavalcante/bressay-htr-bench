"""Black-box tests for the isolated paddle environment (issue #47).

The isolated environment is defined by:

- ``envs/paddle/requirements.txt`` — the COMMON pins shared by CPU and GPU
  (paddleocr, paddlex, transformers, numpy, opencv-contrib-python, torch and
  the light runtime deps). It must NOT contain ``paddlepaddle``: the main env
  keeps ``numpy>=2.4.6`` and ``opencv-python-headless`` (conflicting pins force
  the isolation), and the Paddle wheel itself is chosen by the setup script;
- ``scripts/setup_paddle_env.sh`` — executed here against a fake ``uv`` and a
  fake ``nvidia-smi`` placed first on ``PATH`` (no network, no real venv). It
  makes FOUR ordered uv calls: venv, common requirements, the variant-selected
  Paddle wheel (``paddlepaddle`` for CPU, ``paddlepaddle-gpu`` for GPU, from
  the matching paddle index), and the editable repo install. The GPU variant
  adds a fifth call that reinstalls torch's ``nvidia-nccl-cu13``, because
  ``paddlepaddle-gpu`` shadows the shared ``libnccl.so.2`` with the cu12 copy;
- ``htrbench.molab_env.selects_isolated_python`` — the notebook's interpreter
  selection contract (paddle-parity and paddleocr benchmarks run on the
  isolated ``.venv-paddle`` python, everything else on the main venv);
- ``notebooks/molab.py`` — calls the setup script and the helper.

Nothing in this file imports paddle or creates a real virtualenv.
"""

import os
import shlex
import shutil
import stat
import subprocess
import tomllib
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent

PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"
REQUIREMENTS_PATH = REPO_ROOT / "envs" / "paddle" / "requirements.txt"
SETUP_SCRIPT_PATH = REPO_ROOT / "scripts" / "setup_paddle_env.sh"
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "molab.py"

EXACT_PINS = {
    "paddleocr": "3.8.0",
    "paddlex": "3.8.0",
    "transformers": "5.27.0",
    "numpy": "2.3.5",
    "opencv-contrib-python": "4.10.0.84",
    "torch": "2.15.0",
    "torchvision": "0.29.2",
}

RUNTIME_DEPS = ("pyyaml", "jiwer", "python-levenshtein", "pyarrow")

FORBIDDEN_IN_MAIN = ("paddleocr", "paddlepaddle", "paddlex")

PADDLE_PACKAGE_CPU = "paddlepaddle==3.2.1"
PADDLE_PACKAGE_GPU = "paddlepaddle-gpu==3.2.1"
PADDLE_INDEX_CPU = "https://www.paddlepaddle.org.cn/packages/stable/cpu/"
PADDLE_INDEX_GPU = "https://www.paddlepaddle.org.cn/packages/stable/cu126/"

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

# Resolved once: the "no uv" test runs the script with an empty temp directory
# as PATH, so bash itself must be invoked by absolute path.
BASH = shutil.which("bash") or "/bin/bash"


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


def _make_executable(path: Path, source: str) -> Path:
    path.write_text(source, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def make_fake_uv(tmp_path: Path) -> tuple[Path, Path]:
    """Write a fake ``uv`` executable that logs its arguments and creates the
    venv directory (with a stub ``bin/python``) on ``uv venv``; return
    (directory holding the executable, log path)."""
    fake_dir = tmp_path / "fake-bin"
    fake_dir.mkdir()
    _make_executable(fake_dir / "uv", FAKE_UV_SOURCE)
    return fake_dir, tmp_path / "uv-calls.log"


def make_nvidia_smi(tmp_path: Path, *, succeeds: bool) -> Path:
    """Directory holding an ``nvidia-smi`` stub that shadows any real one and
    exits 0 (GPU usable) or 1 (no usable GPU) regardless of arguments."""
    stub_dir = tmp_path / ("nvidia-ok" if succeeds else "nvidia-fail")
    stub_dir.mkdir(exist_ok=True)
    body = "#!/bin/sh\nexit 0\n" if succeeds else "#!/bin/sh\nexit 1\n"
    _make_executable(stub_dir / "nvidia-smi", body)
    return stub_dir


def controlled_path(fake_dir: Path, nvidia_dir: Path | None = None) -> str:
    """PATH with the fake uv (and optionally the nvidia-smi stub) first; the
    inherited PATH keeps script internals (mkdir, dirname, ...) working while
    uv and nvidia-smi remain fully controlled by the test."""
    parts = [str(fake_dir)]
    if nvidia_dir is not None:
        parts.append(str(nvidia_dir))
    inherited = os.environ.get("PATH")
    if inherited:
        parts.append(inherited)
    return os.pathsep.join(parts)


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
    env_extra: dict[str, str] | None = None,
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
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        [BASH, str(SETUP_SCRIPT_PATH)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        cwd=tmp_path,
    )


def paddle_wheel_call(calls: list[list[str]]) -> list[str]:
    """The uv call that installs the variant-selected Paddle wheel."""
    matching = [call for call in calls if "--index-url" in call]
    assert len(matching) == 1, (
        f"expected exactly one paddle wheel install call with --index-url, got: {calls}"
    )
    return matching[0]


def assert_paddle_call(call: list[str], *, venv: Path, package: str, index: str) -> None:
    """The paddle call must be
    ``pip install --python <venv>/bin/python --index-url <index> <package>``."""
    assert call[:2] == ["pip", "install"]
    python_index = call.index("--python")
    assert call[python_index + 1] == f"{venv}/bin/python"
    index_url_index = call.index("--index-url")
    assert call[index_url_index + 1] == index, (
        f"the paddle wheel must come from the {index} index; got {call}"
    )
    assert call[index_url_index + 2 :] == [package], (
        f"the paddle call must install exactly {package}; got {call}"
    )


def write_basic_fixtures(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Write the requirements file and repo dir used by the harness runs;
    return (venv, requirements, repo)."""
    venv = tmp_path / "venv-paddle"
    requirements = tmp_path / "reqs.txt"
    requirements.write_text("numpy==2.3.5\n", encoding="utf-8")
    repo = tmp_path / "repo"
    repo.mkdir()
    return venv, requirements, repo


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
# 2. Common requirements: exact pins, no paddle wheel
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

    def test_common_requirements_never_contain_the_paddle_wheel(self) -> None:
        """The wheel differs per variant (CPU vs GPU), so the common file must
        not pin paddlepaddle; the setup script installs it separately."""
        lines = requirement_lines(REQUIREMENTS_PATH)
        names = dependency_names(lines)

        assert not any(name.startswith("paddlepaddle") for name in names), (
            "envs/paddle/requirements.txt must not contain paddlepaddle or "
            f"paddlepaddle-gpu; the setup script selects the wheel; got: {lines}"
        )

    def test_numpy_pin_is_below_2_4(self) -> None:
        lines = requirement_lines(REQUIREMENTS_PATH)
        numpy_line = next(line for line in lines if line.lower().startswith("numpy"))

        assert numpy_line == f"numpy=={EXACT_PINS['numpy']}"
        version = tuple(int(part) for part in EXACT_PINS["numpy"].split("."))
        assert version < (2, 4), "paddlex of the paddleocr 3.8 line requires numpy<2.4"

    def test_light_runtime_deps_are_present_for_the_cli(self) -> None:
        lines = requirement_lines(REQUIREMENTS_PATH)
        names = dependency_names(lines)

        for package in RUNTIME_DEPS:
            assert package in names, (
                f"{package!r} is needed to run the htrbench CLI inside the isolated env"
            )


# ---------------------------------------------------------------------------
# 3. Setup script: executable, FOUR ordered uv calls, overrides, idempotence
# ---------------------------------------------------------------------------


class TestSetupScript:
    def test_setup_script_exists_and_is_executable(self) -> None:
        assert SETUP_SCRIPT_PATH.is_file(), "scripts/setup_paddle_env.sh must exist"
        assert SETUP_SCRIPT_PATH.stat().st_mode & stat.S_IXUSR, (
            "scripts/setup_paddle_env.sh must be executable"
        )

    def test_setup_script_creates_the_venv_and_calls_uv_in_order(self, tmp_path: Path) -> None:
        fake_dir, log = make_fake_uv(tmp_path)
        venv, requirements, repo = write_basic_fixtures(tmp_path)
        nvidia_dir = make_nvidia_smi(tmp_path, succeeds=False)

        result = run_setup_script(
            tmp_path,
            venv=venv,
            requirements=requirements,
            repo=repo,
            python_version="3.9",
            path=controlled_path(fake_dir, nvidia_dir),
            log=log,
        )

        assert result.returncode == 0, result.stdout + result.stderr
        assert venv.is_dir(), "the script must create the venv directory"
        assert (venv / "bin" / "python").exists()

        calls = read_uv_log(log)
        assert len(calls) == 4, f"expected exactly four uv calls, got: {calls}"

        venv_call, requirements_call, paddle_call, editable_call = calls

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
        assert not any("paddlepaddle" in token for token in requirements_call), (
            "the common requirements install must not pull the paddle wheel; "
            "the wheel is selected by variant in a separate call"
        )

        assert_paddle_call(
            paddle_call, venv=venv, package=PADDLE_PACKAGE_CPU, index=PADDLE_INDEX_CPU
        )

        assert editable_call[:2] == ["pip", "install"]
        assert "--no-deps" in editable_call
        assert editable_call[editable_call.index("-e") + 1] == str(repo)

    def test_gpu_variant_reinstalls_torch_nccl_after_the_paddle_wheel(self, tmp_path: Path) -> None:
        fake_dir, log = make_fake_uv(tmp_path)
        venv, requirements, repo = write_basic_fixtures(tmp_path)
        nvidia_dir = make_nvidia_smi(tmp_path, succeeds=True)

        result = run_setup_script(
            tmp_path,
            venv=venv,
            requirements=requirements,
            repo=repo,
            python_version="3.11",
            path=controlled_path(fake_dir, nvidia_dir),
            log=log,
        )

        assert result.returncode == 0, result.stdout + result.stderr
        calls = read_uv_log(log)
        assert len(calls) == 5, (
            f"the GPU setup must add a NCCL reassert call after the paddle wheel, got: {calls}"
        )
        reassert_call = calls[3]
        assert reassert_call[:2] == ["pip", "install"]
        assert reassert_call[reassert_call.index("--python") + 1] == f"{venv}/bin/python"
        assert reassert_call[reassert_call.index("-r") + 1] == str(requirements)
        assert reassert_call[reassert_call.index("--reinstall-package") + 1] == (
            "nvidia-nccl-cu13"
        ), "paddlepaddle-gpu shadows torch's NCCL; the torch copy must be reinstalled last"
        assert calls[4][calls[4].index("-e") + 1] == str(repo)

    def test_cpu_variant_does_not_reinstall_nccl(self, tmp_path: Path) -> None:
        fake_dir, log = make_fake_uv(tmp_path)
        venv, requirements, repo = write_basic_fixtures(tmp_path)
        nvidia_dir = make_nvidia_smi(tmp_path, succeeds=False)

        result = run_setup_script(
            tmp_path,
            venv=venv,
            requirements=requirements,
            repo=repo,
            python_version="3.11",
            path=controlled_path(fake_dir, nvidia_dir),
            log=log,
        )

        assert result.returncode == 0, result.stdout + result.stderr
        assert all("--reinstall-package" not in call for call in read_uv_log(log)), (
            "the CPU paddle wheel does not pull the cu12 NCCL, so no reassert is needed"
        )

    def test_setup_script_is_idempotent(self, tmp_path: Path) -> None:
        fake_dir, log = make_fake_uv(tmp_path)
        venv, requirements, repo = write_basic_fixtures(tmp_path)
        nvidia_dir = make_nvidia_smi(tmp_path, succeeds=False)

        for _ in range(2):
            result = run_setup_script(
                tmp_path,
                venv=venv,
                requirements=requirements,
                repo=repo,
                python_version="3.11",
                path=controlled_path(fake_dir, nvidia_dir),
                log=log,
            )
            assert result.returncode == 0, result.stdout + result.stderr

        calls = read_uv_log(log)
        assert len(calls) == 8, f"two full setups must make eight uv calls, got: {calls}"
        venv_calls = [call for call in calls if call[0] == "venv"]
        assert len(venv_calls) == 2, "running the setup script twice must still succeed"

    def test_setup_script_fails_loudly_without_uv(self, tmp_path: Path) -> None:
        empty_dir = tmp_path / "empty-bin"
        empty_dir.mkdir()
        venv = tmp_path / "venv-paddle"

        result = run_setup_script(
            tmp_path,
            venv=venv,
            requirements=None,
            repo=None,
            python_version=None,
            path=str(empty_dir),
        )

        assert result.returncode != 0, "the setup must fail loudly when uv is missing"
        combined = result.stdout + result.stderr
        assert "uv" in combined.lower(), "the error must name the missing uv"

    def test_setup_script_defaults_to_the_repo_requirements_and_repo(self, tmp_path: Path) -> None:
        fake_dir, log = make_fake_uv(tmp_path)
        venv = tmp_path / "venv-paddle"
        nvidia_dir = make_nvidia_smi(tmp_path, succeeds=False)

        result = run_setup_script(
            tmp_path,
            venv=venv,
            requirements=None,
            repo=None,
            python_version=None,
            path=controlled_path(fake_dir, nvidia_dir),
            log=log,
        )

        assert result.returncode == 0, result.stdout + result.stderr
        calls = read_uv_log(log)
        assert len(calls) == 5, f"expected five uv calls, got: {calls}"
        requirements_call, training_call, editable_call = calls[1], calls[2], calls[4]

        assert requirements_call[requirements_call.index("-r") + 1] == str(REQUIREMENTS_PATH), (
            "the default requirements path must be <repo>/envs/paddle/requirements.txt"
        )
        assert training_call[training_call.index("-r") + 1] == str(
            REQUIREMENTS_PATH.parent / "training-requirements.txt"
        ), "the training requirements live beside the common requirements"
        assert "--no-deps" in training_call, (
            "the training requirements must not pull opencv-python-headless "
            "over opencv-contrib-python"
        )
        assert editable_call[editable_call.index("-e") + 1] == str(REPO_ROOT), (
            "the default repo must be the repository root"
        )
        assert "--python" in calls[0]
        assert calls[0][calls[0].index("--python") + 1] == "3.11", (
            "the default python version must be 3.11"
        )

    def test_default_variant_picks_cpu_when_no_gpu_is_usable(self, tmp_path: Path) -> None:
        fake_dir, log = make_fake_uv(tmp_path)
        venv, requirements, repo = write_basic_fixtures(tmp_path)
        nvidia_dir = make_nvidia_smi(tmp_path, succeeds=False)

        result = run_setup_script(
            tmp_path,
            venv=venv,
            requirements=requirements,
            repo=repo,
            python_version="3.11",
            path=controlled_path(fake_dir, nvidia_dir),
            log=log,
        )

        assert result.returncode == 0, result.stdout + result.stderr
        assert_paddle_call(
            paddle_wheel_call(read_uv_log(log)),
            venv=venv,
            package=PADDLE_PACKAGE_CPU,
            index=PADDLE_INDEX_CPU,
        )

    def test_variant_cpu_is_forced_even_when_a_gpu_is_present(self, tmp_path: Path) -> None:
        fake_dir, log = make_fake_uv(tmp_path)
        venv, requirements, repo = write_basic_fixtures(tmp_path)
        nvidia_dir = make_nvidia_smi(tmp_path, succeeds=True)

        result = run_setup_script(
            tmp_path,
            venv=venv,
            requirements=requirements,
            repo=repo,
            python_version="3.11",
            path=controlled_path(fake_dir, nvidia_dir),
            log=log,
            env_extra={"HTRBENCH_PADDLE_VARIANT": "cpu"},
        )

        assert result.returncode == 0, result.stdout + result.stderr
        assert_paddle_call(
            paddle_wheel_call(read_uv_log(log)),
            venv=venv,
            package=PADDLE_PACKAGE_CPU,
            index=PADDLE_INDEX_CPU,
        )

    def test_variant_gpu_is_forced_even_without_a_gpu(self, tmp_path: Path) -> None:
        fake_dir, log = make_fake_uv(tmp_path)
        venv, requirements, repo = write_basic_fixtures(tmp_path)
        nvidia_dir = make_nvidia_smi(tmp_path, succeeds=False)

        result = run_setup_script(
            tmp_path,
            venv=venv,
            requirements=requirements,
            repo=repo,
            python_version="3.11",
            path=controlled_path(fake_dir, nvidia_dir),
            log=log,
            env_extra={"HTRBENCH_PADDLE_VARIANT": "gpu"},
        )

        assert result.returncode == 0, result.stdout + result.stderr
        assert_paddle_call(
            paddle_wheel_call(read_uv_log(log)),
            venv=venv,
            package=PADDLE_PACKAGE_GPU,
            index=PADDLE_INDEX_GPU,
        )

    def test_variant_auto_uses_gpu_when_nvidia_smi_succeeds(self, tmp_path: Path) -> None:
        fake_dir, log = make_fake_uv(tmp_path)
        venv, requirements, repo = write_basic_fixtures(tmp_path)
        nvidia_dir = make_nvidia_smi(tmp_path, succeeds=True)

        result = run_setup_script(
            tmp_path,
            venv=venv,
            requirements=requirements,
            repo=repo,
            python_version="3.11",
            path=controlled_path(fake_dir, nvidia_dir),
            log=log,
            env_extra={"HTRBENCH_PADDLE_VARIANT": "auto"},
        )

        assert result.returncode == 0, result.stdout + result.stderr
        assert_paddle_call(
            paddle_wheel_call(read_uv_log(log)),
            venv=venv,
            package=PADDLE_PACKAGE_GPU,
            index=PADDLE_INDEX_GPU,
        )

    def test_paddle_index_override_is_honoured(self, tmp_path: Path) -> None:
        fake_dir, log = make_fake_uv(tmp_path)
        venv, requirements, repo = write_basic_fixtures(tmp_path)
        nvidia_dir = make_nvidia_smi(tmp_path, succeeds=False)
        override = "https://mirror.example.com/paddle/cpu/"

        result = run_setup_script(
            tmp_path,
            venv=venv,
            requirements=requirements,
            repo=repo,
            python_version="3.11",
            path=controlled_path(fake_dir, nvidia_dir),
            log=log,
            env_extra={"HTRBENCH_PADDLE_VARIANT": "cpu", "HTRBENCH_PADDLE_PADDLE_INDEX": override},
        )

        assert result.returncode == 0, result.stdout + result.stderr
        call = paddle_wheel_call(read_uv_log(log))
        index_url_index = call.index("--index-url")
        assert call[index_url_index + 1] == override, (
            "HTRBENCH_PADDLE_PADDLE_INDEX must override the paddle index URL"
        )
        assert call[index_url_index + 2 :] == [PADDLE_PACKAGE_CPU], (
            "the index override must not change the variant-selected package"
        )

    def test_paddle_package_override_is_honoured(self, tmp_path: Path) -> None:
        fake_dir, log = make_fake_uv(tmp_path)
        venv, requirements, repo = write_basic_fixtures(tmp_path)
        nvidia_dir = make_nvidia_smi(tmp_path, succeeds=False)
        override = "paddlepaddle==9.9.9"

        result = run_setup_script(
            tmp_path,
            venv=venv,
            requirements=requirements,
            repo=repo,
            python_version="3.11",
            path=controlled_path(fake_dir, nvidia_dir),
            log=log,
            env_extra={
                "HTRBENCH_PADDLE_VARIANT": "cpu",
                "HTRBENCH_PADDLE_PADDLE_PACKAGE": override,
            },
        )

        assert result.returncode == 0, result.stdout + result.stderr
        call = paddle_wheel_call(read_uv_log(log))
        index_url_index = call.index("--index-url")
        assert call[index_url_index + 1] == PADDLE_INDEX_CPU, (
            "the package override must not change the variant-selected index"
        )
        assert call[index_url_index + 2 :] == [override], (
            "HTRBENCH_PADDLE_PADDLE_PACKAGE must override the paddle package specifier"
        )


# ---------------------------------------------------------------------------
# 4. molab_env.selects_isolated_python: the interpreter selection contract
# ---------------------------------------------------------------------------


class TestSelectsIsolatedPython:
    @pytest.mark.parametrize(
        ("command", "tokens", "expected"),
        [
            ("paddle-parity", ["--index", "i.json", "--root", "r"], True),
            ("paddle-parity", [], True),
            ("benchmark", ["--model", "paddleocr", "--level", "lines"], True),
            ("benchmark", ["--level", "lines", "--model", "paddleocr"], True),
            ("benchmark", ["--model=paddleocr", "--level", "lines"], True),
            ("benchmark", [], True),
            ("benchmark", ["--index", "i.json", "--root", "r", "--output", "o"], True),
            ("benchmark", ["--model", "trocr", "--level", "lines"], False),
            ("benchmark", ["--model", "qwen"], False),
            ("benchmark", ["--model=trocr"], False),
            ("benchmark", ["--model", "paddle"], False),
            ("metrics", ["--predictions", "p.parquet"], False),
            ("data", ["fetch"], False),
            ("cost", ["--config", "c.yaml"], False),
        ],
    )
    def test_selection_follows_the_command_and_model_token(
        self, command: str, tokens: list[str], expected: bool
    ) -> None:
        from htrbench.molab_env import selects_isolated_python

        assert selects_isolated_python(command, tokens) is expected, (
            f"selects_isolated_python({command!r}, {tokens!r}) must be {expected}"
        )

    def test_accepts_any_token_sequence(self) -> None:
        from htrbench.molab_env import selects_isolated_python

        assert selects_isolated_python("benchmark", ("--model", "paddleocr")) is True
        assert selects_isolated_python("benchmark", ()) is True


# ---------------------------------------------------------------------------
# 5. Notebook: the setup cell prepares the isolated env, runs select its python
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

    def test_notebook_selects_the_interpreter_through_the_helper(self) -> None:
        source = NOTEBOOK_PATH.read_text(encoding="utf-8")

        assert "selects_isolated_python" in source, (
            "the notebook must use htrbench.molab_env.selects_isolated_python to "
            "choose between the isolated and the main interpreter"
        )
        assert "molab_env" in source, "the notebook must import the molab_env helper"
        assert ".venv-paddle" in source, (
            "the isolated python lives in <repo>/.venv-paddle and must be the one "
            "used for paddleocr runs"
        )
        assert ".venv/bin/python" in source, "non-paddle commands keep using the main venv python"
