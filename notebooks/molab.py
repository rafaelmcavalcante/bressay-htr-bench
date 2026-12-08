"""Single molab entry point: prepare the environment and run any CLI command.

The notebook is a thin control surface over the ``htrbench`` CLI. It clones the
branch into ``/tmp/bressay-htr-bench``, installs the ml dependencies, fetches
dataset and weights, starts a CLI subcommand in the background, and exposes its
state. Metrics are computed locally from the collected parquet; this notebook
never computes them.
"""

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def imports():
    import marimo as mo

    return (mo,)


@app.cell
def intro(mo):
    mo.md("""
    # molab: preparar e rodar qualquer comando do CLI

    O molab espelha **apenas este arquivo**, não o repositório. O notebook
    clona a branch para `/tmp/bressay-htr-bench`, instala o grupo `ml`, prepara
    o ambiente isolado do Paddle (`.venv-paddle`), baixa dataset/pesos e inicia
    o comando pedido em segundo plano.

    Os benchmarks `--model paddleocr` e o smoke `paddle-parity` rodam no
    `.venv-paddle`; os demais modelos continuam no `.venv` principal.

    ## Antes de rodar

    1. Anexe a GPU RTX Pro 6000 no botão de *specs*.
    2. Abra **Pair with an agent** e guarde URL e token. O token é efêmero:
       fica em `~/.config/htrbench/molab-token` (modo 600), nunca no git, no
       chat ou no log.
    3. Clique em **1. Preparar ambiente** e espere clone + dependências +
       dataset + pesos.
    4. Clique em **2. Rodar** e acompanhe **Status**.

    Os artefatos ficam em `results/<run_id>/` no sandbox. O agente os traz
    com `uv run htrbench collect` e valida o sha256 antes de versionar.
    """)
    return


@app.cell
def parameters(mo):
    DEFAULT_ARGUMENTS = (
        "--model qwen --level lines --samples 20 --seed 42 --device gpu "
        "--prompt faithful --resolution default --index data/bressay-index.jsonl "
        "--root data/bressay --output results/{run_id} --cost-config configs/custo.yaml"
    )

    branch = mo.ui.text(value="main", label="Branch")
    run_id = mo.ui.text(value="molab-smoke", label="Run id")
    command = mo.ui.text(value="benchmark", label="Subcomando do CLI")
    arguments = mo.ui.text_area(
        value=DEFAULT_ARGUMENTS,
        label="Argumentos (aceita {run_id} e {repo})",
        full_width=True,
    )
    checkpoint = mo.ui.text(value="Qwen/Qwen3-VL-8B-Instruct", label="Checkpoint Hugging Face")
    fetch_data = mo.ui.switch(value=True, label="Baixar dataset se estiver ausente")

    mo.vstack([branch, run_id, command, arguments, checkpoint, fetch_data])
    return arguments, branch, checkpoint, command, fetch_data, run_id


@app.cell
def helpers():
    import json
    import os
    import shlex
    import subprocess
    import sys
    import threading
    import time
    from pathlib import Path

    REPO_URL = "https://github.com/rafaelmcavalcante/bressay-htr-bench.git"
    REPO_DIR = Path("/tmp/bressay-htr-bench")

    def redact(text, token):
        if token and text:
            return text.replace(token, "***")
        return text

    def run(cmd, cwd, token="", check=True):
        proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
        if proc.stdout:
            print(redact(proc.stdout, token))
        if proc.stderr:
            print(redact(proc.stderr, token), file=sys.stderr)
        if check and proc.returncode != 0:
            raise RuntimeError(f"comando falhou: {redact(' '.join(cmd), token)}")
        return proc

    def write_json(path, payload):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    def process_alive(pid):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        return True

    return (
        REPO_DIR,
        REPO_URL,
        Path,
        json,
        os,
        process_alive,
        redact,
        run,
        shlex,
        subprocess,
        sys,
        threading,
        time,
        write_json,
    )


@app.cell
def setup_button(mo):
    setup = mo.ui.run_button(label="1. Preparar ambiente (clone + uv sync + downloads)")
    setup  # noqa: B018
    return (setup,)


@app.cell
def setup_environment(
    REPO_DIR,
    REPO_URL,
    Path,
    branch,
    checkpoint,
    fetch_data,
    json,
    mo,
    os,
    redact,
    run,
    run_id,
    setup,
    time,
    write_json,
):
    mo.stop(not setup.value, mo.md("Clique em **1. Preparar ambiente**."))
    mo.stop(
        not run_id.value or "/" in run_id.value or run_id.value in (".", ".."),
        mo.md("Run id inválido: use um nome simples, sem barras."),
    )

    _token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN") or ""
    _repo_url = REPO_URL
    if _token:
        _repo_url = REPO_URL.replace("https://", f"https://x-access-token:{_token}@")

    _started = time.perf_counter()

    if (REPO_DIR / ".git").is_dir():
        run(["git", "-C", str(REPO_DIR), "fetch", "origin", branch.value], REPO_DIR, _token)
        run(
            ["git", "-C", str(REPO_DIR), "reset", "--hard", "FETCH_HEAD"],
            REPO_DIR,
            _token,
        )
    else:
        mo.stop(
            REPO_DIR.exists(),
            mo.md(f"`{REPO_DIR}` existe e não é um clone git; remova o diretório."),
        )
        run(
            ["git", "clone", "--branch", branch.value, "--depth", "1", _repo_url, str(REPO_DIR)],
            Path("/tmp"),
            _token,
        )
    _clone_seconds = time.perf_counter() - _started

    _deps_started = time.perf_counter()
    run(["uv", "sync", "--group", "ml", "--locked"], REPO_DIR, _token)
    _deps_seconds = time.perf_counter() - _deps_started

    _paddle_env_started = time.perf_counter()
    run(["bash", "scripts/setup_paddle_env.sh"], REPO_DIR, _token)
    _paddle_env_seconds = time.perf_counter() - _paddle_env_started

    _index = Path(os.environ.get("BRESSAY_INDEX", str(REPO_DIR / "data/bressay-index.jsonl")))
    _root = Path(os.environ.get("BRESSAY_ROOT", str(REPO_DIR / "data/bressay")))
    _dataset_seconds = 0.0
    if not (_index.is_file() and (_root / "data").is_dir()):
        mo.stop(
            not fetch_data.value,
            mo.md("Dataset ausente e o download está desligado neste notebook."),
        )
        _dataset_started = time.perf_counter()
        _dataset_cmd = [str(REPO_DIR / ".venv/bin/python"), "-m", "htrbench", "data", "fetch"]
        _archive = os.environ.get("BRESSAY_ARCHIVE")
        if _archive:
            _dataset_cmd.extend(["--archive", _archive])
        run(_dataset_cmd, REPO_DIR, _token)
        _dataset_seconds = time.perf_counter() - _dataset_started

    _weights_seconds = 0.0
    if checkpoint.value.strip():
        _hf = REPO_DIR / ".venv/bin/hf"
        if not _hf.is_file():
            _hf = REPO_DIR / ".venv/bin/huggingface-cli"
        mo.stop(not _hf.is_file(), mo.md("CLI do Hugging Face ausente no venv."))
        _weights_started = time.perf_counter()
        run([str(_hf), "download", checkpoint.value.strip()], REPO_DIR, _token)
        _weights_seconds = time.perf_counter() - _weights_started

    try:
        _gpu = run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            REPO_DIR,
            _token,
            check=False,
        )
        _gpu_attached = _gpu.returncode == 0
    except FileNotFoundError:
        _gpu_attached = False
    _results = REPO_DIR / "results" / run_id.value
    _timings = {
        "run_id": run_id.value,
        "branch": branch.value,
        "checkpoint": checkpoint.value.strip(),
        "clone_seconds": round(_clone_seconds, 2),
        "deps_seconds": round(_deps_seconds, 2),
        "paddle_env_seconds": round(_paddle_env_seconds, 2),
        "dataset_seconds": round(_dataset_seconds, 2),
        "weights_seconds": round(_weights_seconds, 2),
        "total_seconds": round(
            _clone_seconds
            + _deps_seconds
            + _paddle_env_seconds
            + _dataset_seconds
            + _weights_seconds,
            2,
        ),
        "gpu_attached": _gpu_attached,
        "index": str(_index),
        "root": str(_root),
    }
    write_json(_results / "setup.log", _timings)
    print(redact(json.dumps(_timings, ensure_ascii=False, indent=2), _token))

    mo.md(
        f"Ambiente pronto em `{_results}`. Tempo total: "
        f"{_timings['total_seconds']}s. Clique em **2. Rodar**."
    )
    return


@app.cell
def run_button(mo):
    launch = mo.ui.run_button(label="2. Rodar o comando em segundo plano")
    launch  # noqa: B018
    return (launch,)


@app.cell
def run_command(
    REPO_DIR,
    arguments,
    checkpoint,
    command,
    launch,
    mo,
    process_alive,
    run_id,
    shlex,
    subprocess,
    threading,
    time,
):
    mo.stop(not launch.value, mo.md("Clique em **2. Rodar** depois do setup."))
    mo.stop(
        not run_id.value or "/" in run_id.value or run_id.value in (".", ".."),
        mo.md("Run id inválido: use um nome simples, sem barras."),
    )
    _results = REPO_DIR / "results" / run_id.value

    _rendered = arguments.value.replace("{run_id}", run_id.value)
    _rendered = _rendered.replace("{repo}", str(REPO_DIR))
    _tokens = shlex.split(_rendered)

    def _selects_paddleocr(tokens):
        for index, token in enumerate(tokens):
            if token == "--model" and index + 1 < len(tokens):
                return tokens[index + 1] == "paddleocr"
            if token.startswith("--model="):
                return token.split("=", 1)[1] == "paddleocr"
        return True

    _isolated = command.value == "paddle-parity" or (
        command.value == "benchmark" and _selects_paddleocr(_tokens)
    )
    _python = REPO_DIR / (".venv-paddle/bin/python" if _isolated else ".venv/bin/python")
    mo.stop(not _python.is_file(), mo.md("Rode o **1. Preparar ambiente** primeiro."))

    _pid_path = _results / "run.pid"
    _exit_path = _results / "run.exit"
    if _pid_path.is_file():
        try:
            _old_pid = int(_pid_path.read_text(encoding="utf-8").strip())
        except ValueError:
            _old_pid = None
        mo.stop(
            _old_pid is not None and process_alive(_old_pid) and not _exit_path.is_file(),
            mo.md("Já existe uma execução em andamento; espere ela terminar."),
        )

    _cmd = [str(_python), "-m", "htrbench", command.value, *_tokens]
    if command.value == "benchmark" and checkpoint.value.strip() and "--checkpoint" not in _tokens:
        _cmd.extend(["--checkpoint", checkpoint.value.strip()])

    _results.mkdir(parents=True, exist_ok=True)
    _log_path = _results / "run.log"
    _exit_path.unlink(missing_ok=True)
    _log_file = open(_log_path, "ab")
    try:
        _proc = subprocess.Popen(
            _cmd,
            cwd=REPO_DIR,
            stdout=_log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    finally:
        _log_file.close()

    _pid_path.write_text(f"{_proc.pid}\n", encoding="utf-8")
    (_results / "run.start").write_text(f"{time.time()}\n", encoding="utf-8")

    def _watch(proc, exit_path):
        code = proc.wait()
        exit_path.write_text(f"{code}\n", encoding="utf-8")

    threading.Thread(target=_watch, args=(_proc, _exit_path), daemon=True).start()
    print(f"iniciado pid={_proc.pid} log={_log_path}")
    print(" ".join(_cmd))
    mo.md(f"Rodando em segundo plano (pid {_proc.pid}). Veja **Status** abaixo.")
    return


@app.cell
def refresh_button(mo):
    refresh = mo.ui.refresh(default_interval="2s")
    refresh  # noqa: B018
    return (refresh,)


@app.cell
def status(REPO_DIR, mo, os, process_alive, refresh, run_id, time):
    refresh  # noqa: B018
    _results = REPO_DIR / "results" / run_id.value
    _pid_path = _results / "run.pid"
    _exit_path = _results / "run.exit"
    _start_path = _results / "run.start"
    _log_path = _results / "run.log"

    _pid = None
    if _pid_path.is_file():
        try:
            _pid = int(_pid_path.read_text(encoding="utf-8").strip())
        except ValueError:
            _pid = None

    _exit_code = None
    if _exit_path.is_file():
        try:
            _exit_code = int(_exit_path.read_text(encoding="utf-8").strip())
        except ValueError:
            _exit_code = None

    _alive = _pid is not None and process_alive(_pid)
    if _alive and _exit_code is None:
        _state = "running"
    elif _exit_code == 0:
        _state = "finished"
    elif _exit_code is not None:
        _state = "failed"
    elif _pid is not None or _log_path.is_file():
        _state = "failed"
    else:
        _state = "not started"

    _started_at = None
    if _start_path.is_file():
        try:
            _started_at = float(_start_path.read_text(encoding="utf-8").strip())
        except ValueError:
            _started_at = None
    _elapsed = None
    if _started_at is not None:
        if _state == "running" or not _exit_path.is_file():
            _end = time.time()
        else:
            _end = os.path.getmtime(_exit_path)
        _elapsed = max(0.0, _end - _started_at)

    _tail = ""
    if _log_path.is_file():
        _lines = _log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        _tail = "\n".join(_lines[-40:])
    _errors = [
        line
        for line in _tail.splitlines()
        if "Traceback (most recent call last)" in line or line.lstrip().startswith("Error")
    ]

    _elapsed_text = f"{_elapsed:.1f}s" if _elapsed is not None else "n/d"
    _exit_text = "n/d" if _exit_code is None else str(_exit_code)
    mo.vstack(
        [
            mo.md(f"**Estado:** {_state}  \n**Pid:** {_pid or 'n/d'}  \n**Exit:** {_exit_text}"),
            mo.md(f"**Tempo decorrido:** {_elapsed_text}"),
            mo.md("**Fim do log**"),
            mo.md(f"```text\n{_tail or '(sem log)'}\n```"),
            mo.md("**Erros**  \n" + ("\n".join(_errors) if _errors else "nenhum")),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
