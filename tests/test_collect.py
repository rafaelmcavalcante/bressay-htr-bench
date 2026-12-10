"""Black-box tests for the molab pair collector (issue #34).

Two layers are exercised:

- Unit tests against the ``htrbench.collect`` public seam (``CollectError``,
  ``RemoteFile``, ``CollectResult``, ``parse_bundle``, ``parse_pair_result``,
  ``verify_bundle``, ``collect``). These fail with ``ModuleNotFoundError``
  while the module does not exist — the expected failure for this phase.
- CLI tests running ``python -m htrbench collect`` as a subprocess (same
  harness as ``test_cli.py``).

``collect`` is exercised with an injected ``runner`` (the seam the
implementation itself accepts), so no real molab session, network or
``marimo`` installation is needed. The runner records the command it was
given so the test can assert on the observable command shape. Token
secrecy is checked against a distinctive secret written to the token file.

Acceptance criterion mapped: "Existe teste que falha se o coletor aceitar
um arquivo com sha256 divergente" —
``TestVerifyBundle.test_any_divergent_sha256_raises_and_writes_nothing`` and
``TestCollect.test_checksum_mismatch_raises_collect_error_and_writes_nothing``.
"""

import base64
import hashlib
import json
import subprocess
from pathlib import Path

import pytest
from test_cli import run_module

SECRET_TOKEN = "super-secret-ephemeral-token-do-not-leak"


# ---------------------------------------------------------------------------
# Helpers: build bundle / pair-result payloads and a recording fake runner
# ---------------------------------------------------------------------------


def bundle_json(files: dict[str, bytes], sha_overrides: dict[str, str] | None = None) -> str:
    """Build the remote bundle JSON: {"files": {name: {sha256, content_b64}}}."""
    sha_overrides = sha_overrides or {}
    payload = {
        "files": {
            name: {
                "sha256": sha_overrides.get(name, hashlib.sha256(content).hexdigest()),
                "content_b64": base64.b64encode(content).decode("ascii"),
            }
            for name, content in files.items()
        }
    }
    return json.dumps(payload)


def pair_result_json(stdout_text: str, success: bool | None = True) -> str:
    """Build the JSON printed by ``marimo pair execute``."""
    result: dict = {"stdout": stdout_text}
    if success is not None:
        result["success"] = success
    return json.dumps(result)


def make_fake_runner(stdout_text: str, returncode: int = 0):
    """Return ``(run, commands)``: a runner that records commands."""
    commands: list[list[str]] = []

    def run(command: list[str]) -> subprocess.CompletedProcess[str]:
        commands.append(list(command))
        return subprocess.CompletedProcess(command, returncode, stdout=stdout_text, stderr="")

    return run, commands


def make_remote_files():
    """Import and build valid ``RemoteFile`` objects for verify_bundle tests."""
    from htrbench.collect import RemoteFile

    manifest = json.dumps({"run_id": "run-42"}).encode("utf-8")
    predictions = b"col_a,col_b\n1,2\n"
    log = b"step 1 ok\nstep 2 ok\n"
    return [
        RemoteFile(
            name="manifest.json",
            sha256=hashlib.sha256(manifest).hexdigest(),
            content=manifest,
        ),
        RemoteFile(
            name="predictions.parquet",
            sha256=hashlib.sha256(predictions).hexdigest(),
            content=predictions,
        ),
        RemoteFile(name="run.log", sha256=hashlib.sha256(log).hexdigest(), content=log),
    ]


def write_token_file(tmp_path: Path) -> Path:
    path = tmp_path / "pair-token.txt"
    path.write_text(SECRET_TOKEN, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# 1. parse_bundle: JSON bundle -> {name: RemoteFile}, strict validation
# ---------------------------------------------------------------------------


class TestParseBundle:
    def test_valid_bundle_returns_files_keyed_by_name_with_decoded_content(self) -> None:
        from htrbench.collect import RemoteFile, parse_bundle

        content = b"manifest-bytes"
        text = bundle_json({"manifest.json": content})

        files = parse_bundle(text)

        assert set(files) == {"manifest.json"}
        remote = files["manifest.json"]
        assert isinstance(remote, RemoteFile)
        assert remote.name == "manifest.json"
        assert remote.sha256 == hashlib.sha256(content).hexdigest()
        assert remote.content == content

    def test_multiple_files_are_all_returned(self) -> None:
        from htrbench.collect import parse_bundle

        files_bytes = {
            "manifest.json": b"{}",
            "predictions.parquet": b"parquet-bytes",
            "run.log": b"log line\n",
        }

        files = parse_bundle(bundle_json(files_bytes))

        assert set(files) == set(files_bytes)
        assert files["run.log"].content == b"log line\n"

    def test_malformed_json_raises_collect_error(self) -> None:
        from htrbench.collect import CollectError, parse_bundle

        with pytest.raises(CollectError):
            parse_bundle("this is not json {")

    def test_missing_files_key_raises_collect_error(self) -> None:
        from htrbench.collect import CollectError, parse_bundle

        with pytest.raises(CollectError):
            parse_bundle(json.dumps({"something": "else"}))

    @pytest.mark.parametrize("sha", [None, ""])
    def test_missing_or_blank_sha256_raises_collect_error(self, sha: str | None) -> None:
        from htrbench.collect import CollectError, parse_bundle

        entry: dict = {"content_b64": base64.b64encode(b"x").decode("ascii")}
        if sha is not None:
            entry["sha256"] = sha

        with pytest.raises(CollectError):
            parse_bundle(json.dumps({"files": {"manifest.json": entry}}))

    def test_invalid_base64_raises_collect_error(self) -> None:
        from htrbench.collect import CollectError, parse_bundle

        text = json.dumps(
            {
                "files": {
                    "manifest.json": {
                        "sha256": hashlib.sha256(b"x").hexdigest(),
                        "content_b64": "abcde",  # invalid under any base64 decoder
                    }
                }
            }
        )

        with pytest.raises(CollectError):
            parse_bundle(text)

    @pytest.mark.parametrize("name", ["../escape.parquet", "sub/../../escape.log"])
    def test_path_traversal_in_file_name_raises_collect_error(self, name: str) -> None:
        from htrbench.collect import CollectError, parse_bundle

        text = bundle_json({name: b"payload"})

        with pytest.raises(CollectError):
            parse_bundle(text)


# ---------------------------------------------------------------------------
# 2. parse_pair_result: marimo pair execute output -> captured stdout
# ---------------------------------------------------------------------------


class TestParsePairResult:
    def test_returns_the_captured_stdout_string(self) -> None:
        from htrbench.collect import parse_pair_result

        result = parse_pair_result(pair_result_json('{"files": {}}'))

        assert result == '{"files": {}}'

    def test_result_without_success_key_is_accepted(self) -> None:
        from htrbench.collect import parse_pair_result

        result = parse_pair_result(pair_result_json("hello", success=None))

        assert result == "hello"

    def test_explicit_success_false_raises_collect_error(self) -> None:
        from htrbench.collect import CollectError, parse_pair_result

        with pytest.raises(CollectError):
            parse_pair_result(pair_result_json("ignored", success=False))

    def test_missing_stdout_raises_collect_error(self) -> None:
        from htrbench.collect import CollectError, parse_pair_result

        with pytest.raises(CollectError):
            parse_pair_result(json.dumps({"success": True}))

    def test_non_string_stdout_raises_collect_error(self) -> None:
        from htrbench.collect import CollectError, parse_pair_result

        with pytest.raises(CollectError):
            parse_pair_result(json.dumps({"success": True, "stdout": 123}))

    def test_malformed_json_raises_collect_error(self) -> None:
        from htrbench.collect import CollectError, parse_pair_result

        with pytest.raises(CollectError):
            parse_pair_result("not json at all")


# ---------------------------------------------------------------------------
# 3. verify_bundle: checksum gate, atomic-ish write, sorted names
# ---------------------------------------------------------------------------


class TestVerifyBundle:
    def test_valid_bundle_creates_destination_and_writes_files(self, tmp_path: Path) -> None:
        from htrbench.collect import verify_bundle

        files = make_remote_files()
        destination = tmp_path / "results" / "run-42"

        written = verify_bundle(files, destination)

        assert written == ("manifest.json", "predictions.parquet", "run.log")
        assert (destination / "manifest.json").read_bytes() == files[0].content
        assert (destination / "predictions.parquet").read_bytes() == files[1].content
        assert (destination / "run.log").read_bytes() == files[2].content

    def test_written_names_are_sorted_and_names_match_files(self, tmp_path: Path) -> None:
        from htrbench.collect import verify_bundle

        files = make_remote_files()

        written = verify_bundle(files, tmp_path / "out")

        assert written == tuple(sorted(f.name for f in files))
        assert all((tmp_path / "out" / name).exists() for name in written)

    def test_empty_file_content_with_empty_sha_is_accepted(self, tmp_path: Path) -> None:
        from htrbench.collect import RemoteFile, verify_bundle

        files = [RemoteFile(name="empty.log", sha256=hashlib.sha256(b"").hexdigest(), content=b"")]

        written = verify_bundle(files, tmp_path / "out")

        assert written == ("empty.log",)
        assert (tmp_path / "out" / "empty.log").read_bytes() == b""

    def test_any_divergent_sha256_raises_and_writes_nothing(self, tmp_path: Path) -> None:
        # REGRESSION GUARD (acceptance criterion): this test fails if the
        # collector accepts a file whose sha256 diverges from its content,
        # or if it leaves a partial/corrupt file behind on failure.
        from htrbench.collect import CollectError, verify_bundle

        files = make_remote_files()
        divergent = make_remote_files()
        tampered = b"tampered parquet bytes"
        divergent[1] = type(divergent[1])(
            name="predictions.parquet",
            sha256=hashlib.sha256(tampered).hexdigest(),
            content=b"different actual bytes",
        )
        destination = tmp_path / "results" / "run-42"

        with pytest.raises(CollectError):
            verify_bundle(divergent, destination)

        for remote in files:
            assert not (destination / remote.name).exists(), (
                f"REGRESSION GUARD: {remote.name} must not be written when "
                "any checksum in the bundle diverges"
            )

    def test_error_message_names_the_diverging_file(self, tmp_path: Path) -> None:
        from htrbench.collect import CollectError, verify_bundle

        files = make_remote_files()
        files[2] = type(files[2])(
            name="run.log",
            sha256="0" * 64,
            content=b"actual log bytes",
        )

        with pytest.raises(CollectError) as excinfo:
            verify_bundle(files, tmp_path / "out")

        assert "run.log" in str(excinfo.value)


# ---------------------------------------------------------------------------
# 4. collect: command shape, parsing pipeline, output location, secrecy
# ---------------------------------------------------------------------------


def run_collect(tmp_path: Path, *, runner, url="https://molab.example/s/abc", run_id="run-42"):
    from htrbench.collect import collect

    return collect(
        run_id,
        tmp_path / "results",
        url=url,
        notebook="bressay_nb.py",
        token_file=write_token_file(tmp_path),
        runner=runner,
    )


class TestCollect:
    def test_builds_marimo_pair_execute_command_with_url_notebook_token_and_run_dir(
        self, tmp_path: Path
    ) -> None:
        run, commands = make_fake_runner(pair_result_json(bundle_json({"run.log": b"log\n"})))
        token = write_token_file(tmp_path)

        run_collect(tmp_path, runner=run)

        assert len(commands) == 1
        command = commands[0]
        assert "marimo" in command
        assert "pair" in command
        assert "execute" in command
        assert "https://molab.example/s/abc" in command
        assert "bressay_nb.py" in command  # notebook selector when given
        assert str(token) in command  # token file path (not its contents)
        assert "/tmp/bressay-htr-bench" in command  # remote root
        assert "run-42" in command  # run id

    def test_notebook_selector_is_omitted_when_notebook_is_none(self, tmp_path: Path) -> None:
        from htrbench.collect import collect

        run, commands = make_fake_runner(pair_result_json(bundle_json({"run.log": b"log\n"})))
        token = write_token_file(tmp_path)

        collect(
            "run-42",
            tmp_path / "results",
            url="https://x.example/s/1",
            token_file=token,
            runner=run,
        )

        assert len(commands) == 1
        assert "bressay_nb.py" not in commands[0]

    def test_collect_writes_files_to_output_root_run_id_and_returns_result(
        self, tmp_path: Path
    ) -> None:
        from htrbench.collect import CollectResult

        run, _ = make_fake_runner(
            pair_result_json(bundle_json({"manifest.json": b"{}", "run.log": b"log\n"}))
        )

        result = run_collect(tmp_path, runner=run)

        assert isinstance(result, CollectResult)
        assert result.run_id == "run-42"
        assert result.output == tmp_path / "results" / "run-42"
        assert result.files == ("manifest.json", "run.log")
        assert (tmp_path / "results" / "run-42" / "manifest.json").read_bytes() == b"{}"
        assert (tmp_path / "results" / "run-42" / "run.log").read_bytes() == b"log\n"

    def test_nonzero_runner_exit_raises_collect_error(self, tmp_path: Path) -> None:
        from htrbench.collect import CollectError

        run, _ = make_fake_runner(
            pair_result_json(bundle_json({"run.log": b"log\n"})), returncode=1
        )

        with pytest.raises(CollectError):
            run_collect(tmp_path, runner=run)

    def test_unparseable_runner_output_raises_collect_error(self, tmp_path: Path) -> None:
        from htrbench.collect import CollectError

        run, _ = make_fake_runner("total garbage, not json")

        with pytest.raises(CollectError):
            run_collect(tmp_path, runner=run)

    def test_checksum_mismatch_raises_collect_error_and_writes_nothing(
        self, tmp_path: Path
    ) -> None:
        # REGRESSION GUARD (acceptance criterion): end-to-end, a corrupted
        # file arriving from the kernel must fail the collection and leave
        # no output behind.
        from htrbench.collect import CollectError

        text = bundle_json({"run.log": b"log\n"}, sha_overrides={"run.log": "0" * 64})
        run, _ = make_fake_runner(pair_result_json(text))

        with pytest.raises(CollectError):
            run_collect(tmp_path, runner=run)

        output = tmp_path / "results" / "run-42"
        assert not output.exists() or not any(output.iterdir()), (
            "REGRESSION GUARD: no file may be written when a checksum diverges"
        )

    def test_remote_bundle_not_wrapped_in_pair_result_raises_collect_error(
        self, tmp_path: Path
    ) -> None:
        # The runner's stdout is the pair-result JSON; a raw bundle without
        # the "stdout" wrapper is not parseable output.
        from htrbench.collect import CollectError

        run, _ = make_fake_runner(bundle_json({"run.log": b"log\n"}))

        with pytest.raises(CollectError):
            run_collect(tmp_path, runner=run)

    def test_token_contents_never_appear_in_command_result_or_error(self, tmp_path: Path) -> None:
        run, commands = make_fake_runner(pair_result_json(bundle_json({"run.log": b"log\n"})))

        result = run_collect(tmp_path, runner=run)

        for command in commands:
            assert SECRET_TOKEN not in command, (
                "REGRESSION GUARD: token contents leaked into the command list"
            )
        assert SECRET_TOKEN not in str(result), (
            "REGRESSION GUARD: token contents leaked into the collect result"
        )

        # Same leak check on the failure path (checksum mismatch).
        text = bundle_json({"run.log": b"log\n"}, sha_overrides={"run.log": "0" * 64})
        failing_run, _ = make_fake_runner(pair_result_json(text))

        with pytest.raises(Exception) as excinfo:  # noqa: PT011 - any failure path must not leak
            run_collect(tmp_path, runner=failing_run)

        assert SECRET_TOKEN not in str(excinfo.value), (
            "REGRESSION GUARD: token contents leaked into the error message"
        )
        assert SECRET_TOKEN not in repr(commands), (
            "REGRESSION GUARD: token contents leaked into recorded commands"
        )


# ---------------------------------------------------------------------------
# 5. CLI: python -m htrbench collect
# ---------------------------------------------------------------------------


class TestCollectCommand:
    def test_help_exits_zero_and_mentions_options(self) -> None:
        result = run_module("collect", "--help")

        assert result.returncode == 0, result.stderr
        combined = result.stdout + result.stderr
        assert "collect" in combined
        assert "--url" in combined
        assert "--run-id" in combined
        assert "Traceback" not in combined

    def test_top_level_help_lists_the_collect_subcommand(self) -> None:
        result = run_module("--help")

        assert result.returncode == 0, result.stderr
        assert "collect" in result.stdout

    def test_without_required_args_exits_non_zero_and_prints_usage_no_traceback(self) -> None:
        result = run_module("collect")

        assert result.returncode != 0
        combined = result.stdout + result.stderr
        assert "usage" in combined.lower()
        assert "--url" in combined, combined
        assert "--run-id" in combined, combined
        assert "Traceback" not in combined
        assert "invalid choice" not in combined, combined


# ---------------------------------------------------------------------------
# 6. Training artifacts: collect without predictions.parquet (issue #39)
# ---------------------------------------------------------------------------


def training_bundle() -> dict[str, bytes]:
    manifest = json.dumps(
        {
            "command": "train",
            "checkpoint": "microsoft/trocr-large-handwritten",
            "history": {"path": "history.jsonl", "sha256": "0" * 64},
        }
    ).encode("utf-8")
    return {
        "manifest.json": manifest,
        "history.jsonl": b'{"epoch": 1, "train_loss": 1.0}\n',
        "run.log": b"epoch 1 ok\n",
        "run.exit": b"0\n",
    }


class TestTrainingArtifacts:
    def test_remote_program_knows_both_artifact_profiles(self) -> None:
        from htrbench.collect import _remote_program

        program = _remote_program("/tmp/bressay-htr-bench", "ft-001")

        assert "manifest.json" in program
        assert "predictions.parquet" in program
        assert "history.jsonl" in program
        assert "run.exit" in program
        assert "setup.log" in program
        assert "command" in program and "train" in program

    def test_collect_accepts_training_bundle_without_predictions(self, tmp_path: Path) -> None:
        from htrbench.collect import CollectResult, collect

        files = training_bundle()
        run, _ = make_fake_runner(pair_result_json(bundle_json(files)))

        result = collect(
            "ft-001",
            tmp_path / "results",
            url="https://molab.example/s/abc",
            runner=run,
        )

        assert isinstance(result, CollectResult)
        assert result.files == (
            "history.jsonl",
            "manifest.json",
            "run.exit",
            "run.log",
        )
        output = tmp_path / "results" / "ft-001"
        assert (output / "history.jsonl").is_file()
        assert not (output / "predictions.parquet").exists()

    def test_training_bundle_checksum_mismatch_writes_nothing(self, tmp_path: Path) -> None:
        from htrbench.collect import CollectError, collect

        files = training_bundle()
        text = bundle_json(files, sha_overrides={"history.jsonl": "0" * 64})
        run, _ = make_fake_runner(pair_result_json(text))

        with pytest.raises(CollectError):
            collect(
                "ft-001",
                tmp_path / "results",
                url="https://molab.example/s/abc",
                runner=run,
            )

        output = tmp_path / "results" / "ft-001"
        assert not output.exists() or not any(output.iterdir())

    def test_collect_rejects_a_benchmark_bundle_without_predictions(self, tmp_path: Path) -> None:
        from htrbench.collect import CollectError, collect

        manifest = json.dumps({"command": "benchmark"}).encode("utf-8")
        files = {"manifest.json": manifest, "run.log": b"log\n"}
        run, _ = make_fake_runner(pair_result_json(bundle_json(files)))

        with pytest.raises(CollectError) as excinfo:
            collect(
                "bench-001",
                tmp_path / "results",
                url="https://molab.example/s/abc",
                runner=run,
            )

        assert "predictions.parquet" in str(excinfo.value)
        output = tmp_path / "results" / "bench-001"
        assert not output.exists() or not any(output.iterdir())

    def test_collect_rejects_a_training_bundle_without_history(self, tmp_path: Path) -> None:
        from htrbench.collect import CollectError, collect

        manifest = json.dumps({"command": "train"}).encode("utf-8")
        files = {"manifest.json": manifest, "run.log": b"log\n", "run.exit": b"0\n"}
        run, _ = make_fake_runner(pair_result_json(bundle_json(files)))

        with pytest.raises(CollectError) as excinfo:
            collect(
                "ft-002",
                tmp_path / "results",
                url="https://molab.example/s/abc",
                runner=run,
            )

        assert "history.jsonl" in str(excinfo.value)
        output = tmp_path / "results" / "ft-002"
        assert not output.exists() or not any(output.iterdir())
