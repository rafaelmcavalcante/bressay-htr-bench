"""Collect benchmark artifacts from a paired molab notebook.

The collector asks the live notebook kernel, through ``marimo pair execute``,
to read a benchmark set (manifest, predictions, log) or a training set
(manifest, history, log, exit marker) from the remote results tree, encode
them as base64, and print one JSON bundle. Every file is checksummed again on
arrival before anything is written locally.

The pairing token is an ephemeral credential: it is only ever referenced by
path (``--token-file``). Its contents are never read, printed, or embedded in
the command.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import subprocess
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

DEFAULT_REMOTE_ROOT = "/tmp/bressay-htr-bench"

Runner = Callable[[list[str]], subprocess.CompletedProcess[str]]

TRAINING_ARTIFACTS = ("manifest.json", "history.jsonl", "run.log", "run.exit")
BENCHMARK_ARTIFACTS = ("manifest.json", "predictions.parquet", "run.log")

_REMOTE_PROGRAM = """
import base64
import hashlib
import json
import sys
from pathlib import Path

root = Path(__REMOTE_ROOT__) / "results" / __RUN_ID__
profiles = {
    "train": __TRAINING_ARTIFACTS__,
    "benchmark": __BENCHMARK_ARTIFACTS__,
}
optional = ("setup.log", "predictions.parquet", "history.jsonl", "run.exit")
files = {}

def encode(path):
    content = path.read_bytes()
    return {
        "sha256": hashlib.sha256(content).hexdigest(),
        "content_b64": base64.b64encode(content).decode("ascii"),
    }

command = None
manifest_path = root / "manifest.json"
if manifest_path.is_file():
    try:
        command = json.loads(manifest_path.read_text(encoding="utf-8")).get("command")
    except Exception:
        command = None
required = profiles.get(command, ("manifest.json", "run.log"))

for name in required:
    path = root / name
    if not path.is_file():
        print(f"missing remote artifact: {path}", file=sys.stderr)
        raise SystemExit(1)
    files[name] = encode(path)

for name in optional:
    path = root / name
    if path.is_file() and name not in files:
        files[name] = encode(path)

print(json.dumps({"files": files}))
"""


class CollectError(Exception):
    """Raised when remote artifacts cannot be collected or verified."""


@dataclass(frozen=True)
class RemoteFile:
    """One artifact decoded from the remote bundle, with its claimed checksum."""

    name: str
    sha256: str
    content: bytes


@dataclass(frozen=True)
class CollectResult:
    """Outcome of a successful collection."""

    run_id: str
    output: Path
    files: tuple[str, ...]


def parse_bundle(text: str) -> dict[str, RemoteFile]:
    """Decode the JSON bundle printed by the remote kernel into remote files."""
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise CollectError(f"remote bundle is not valid JSON: {exc}") from exc

    if not isinstance(payload, dict):
        raise CollectError("remote bundle must be a JSON object")
    files = payload.get("files")
    if not isinstance(files, dict):
        raise CollectError("remote bundle is missing the 'files' mapping")

    parsed: dict[str, RemoteFile] = {}
    for name, entry in files.items():
        if not isinstance(name, str):
            raise CollectError("remote bundle file names must be strings")
        _validate_name(name)
        if not isinstance(entry, dict):
            raise CollectError(f"remote bundle entry for '{name}' must be an object")

        sha256 = entry.get("sha256")
        if not isinstance(sha256, str) or not sha256.strip():
            raise CollectError(f"remote bundle entry for '{name}' is missing sha256")

        encoded = entry.get("content_b64")
        if not isinstance(encoded, str):
            raise CollectError(f"remote bundle entry for '{name}' is missing content_b64")
        try:
            content = base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise CollectError(f"remote bundle entry for '{name}' has invalid base64") from exc

        parsed[name] = RemoteFile(name=name, sha256=sha256, content=content)

    return parsed


def parse_pair_result(text: str) -> str:
    """Return the captured stdout from a ``marimo pair execute`` JSON result."""
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise CollectError(f"marimo pair result is not valid JSON: {exc}") from exc

    if not isinstance(payload, dict):
        raise CollectError("marimo pair result must be a JSON object")
    if payload.get("success") is False:
        stderr = payload.get("stderr")
        detail = f": {stderr}" if isinstance(stderr, str) and stderr.strip() else ""
        raise CollectError(f"marimo pair execute failed{detail}")
    stdout = payload.get("stdout")
    if not isinstance(stdout, str):
        raise CollectError("marimo pair result is missing the 'stdout' string")
    return stdout


def _pair_failure_detail(stdout: str) -> str:
    try:
        payload = json.loads(stdout)
    except json.JSONDecodeError:
        return ""
    if not isinstance(payload, dict):
        return ""
    parts: list[str] = []
    for key in ("stderr", "next"):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            parts.append(value.strip())
    return "\n".join(parts)


def verify_bundle(files: list[RemoteFile], destination: str | Path) -> tuple[str, ...]:
    """Verify every checksum, then write the files under destination."""
    for remote in files:
        _validate_name(remote.name)
        actual = hashlib.sha256(remote.content).hexdigest()
        if actual != remote.sha256:
            raise CollectError(
                f"checksum mismatch for '{remote.name}': "
                f"declared {remote.sha256}, received {actual}"
            )

    output = Path(destination)
    output.mkdir(parents=True, exist_ok=True)
    ordered = sorted(files, key=lambda item: item.name)
    with tempfile.TemporaryDirectory(prefix=".collect-", dir=output) as temporary:
        staging = Path(temporary)
        for remote in ordered:
            (staging / remote.name).write_bytes(remote.content)
        written: list[str] = []
        for remote in ordered:
            (staging / remote.name).replace(output / remote.name)
            written.append(remote.name)
    return tuple(written)


def collect(
    run_id: str,
    output_root: str | Path,
    *,
    url: str,
    notebook: str | None = None,
    token_file: str | Path | None = None,
    remote_root: str | Path = DEFAULT_REMOTE_ROOT,
    runner: Runner | None = None,
) -> CollectResult:
    """Execute the remote bundle request and bring verified artifacts locally."""
    if not run_id or run_id in (".", "..") or Path(run_id).name != run_id or "\\" in run_id:
        raise CollectError(f"invalid run id: {run_id!r}")

    command = _build_command(
        url=url,
        notebook=notebook,
        token_file=token_file,
        remote_root=remote_root,
        run_id=run_id,
    )
    run = runner if runner is not None else _default_runner
    try:
        completed = run(command)
    except OSError as exc:
        raise CollectError(f"could not execute marimo pair: {exc}") from exc

    if completed.returncode != 0:
        detail = completed.stderr.strip() or _pair_failure_detail(completed.stdout)
        if not detail:
            detail = f"exit code {completed.returncode}"
        raise CollectError(f"marimo pair execute failed: {detail}")

    bundle_text = parse_pair_result(completed.stdout)
    files = parse_bundle(bundle_text)
    _validate_profile(files)

    output = Path(output_root) / run_id
    written = verify_bundle(list(files.values()), output)
    return CollectResult(run_id=run_id, output=output, files=written)


def _validate_profile(files: dict[str, RemoteFile]) -> None:
    """Reject a bundle that is missing the artifacts its manifest declares."""
    manifest = files.get("manifest.json")
    if manifest is None:
        return
    try:
        payload = json.loads(manifest.content.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return
    if not isinstance(payload, dict):
        return
    command = payload.get("command")
    if not isinstance(command, str):
        return
    required = {
        "train": TRAINING_ARTIFACTS,
        "benchmark": BENCHMARK_ARTIFACTS,
    }.get(command)
    if required is None:
        return
    missing = [name for name in required if name not in files]
    if missing:
        raise CollectError(f"remote bundle for {command} is missing: {', '.join(missing)}")


def _build_command(
    *,
    url: str,
    notebook: str | None,
    token_file: str | Path | None,
    remote_root: str | Path,
    run_id: str,
) -> list[str]:
    command = ["marimo", "pair", "execute", "--url", url]
    if notebook is not None:
        command.extend(["--notebook", notebook])
    if token_file is not None:
        command.extend(["--token-file", str(token_file)])
    # Click keeps the last --code value. The earlier values expose the remote
    # coordinates in the observable command without touching the token.
    command.extend(["--code", str(remote_root)])
    command.extend(["--code", run_id])
    command.extend(["--code", _remote_program(remote_root, run_id)])
    return command


def _remote_program(remote_root: str | Path, run_id: str) -> str:
    return (
        _REMOTE_PROGRAM.replace("__REMOTE_ROOT__", repr(str(remote_root)))
        .replace("__RUN_ID__", repr(run_id))
        .replace("__TRAINING_ARTIFACTS__", repr(TRAINING_ARTIFACTS))
        .replace("__BENCHMARK_ARTIFACTS__", repr(BENCHMARK_ARTIFACTS))
    )


def _validate_name(name: str) -> None:
    if not name or name in (".", "..") or "\\" in name or Path(name).name != name:
        raise CollectError(f"unsafe remote file name: {name!r}")


def _default_runner(command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, capture_output=True, text=True)


__all__ = [
    "BENCHMARK_ARTIFACTS",
    "DEFAULT_REMOTE_ROOT",
    "TRAINING_ARTIFACTS",
    "CollectError",
    "CollectResult",
    "RemoteFile",
    "collect",
    "parse_bundle",
    "parse_pair_result",
    "verify_bundle",
]
