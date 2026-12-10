"""Single molab entry point for the zero-shot v2 batch (issue #50).

The notebook is the only file molab syncs. It clones the repository, prepares
the main and isolated Paddle environments, and runs the 15-run plan through the
``htrbench`` CLI in the background. It never computes metrics; the collected
parquet and manifests are the source of the published numbers.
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
    # zero-shot v2: 15 runs no molab

    Este é o **único arquivo** que o molab sincroniza. Ele clona
    `rafaelmcavalcante/bressay-htr-bench`, prepara `.venv` e `.venv-paddle`,
    baixa dataset/pesos e roda o plano dos 15 runs do #50 em sequência.

    - Amostra fixa: `results/zero-shot/samples.jsonl` (2.400; 1.000 palavras,
      1.000 linhas, 400 parágrafos; split `test`).
    - Cada run grava `results/<run_id>/` com manifest, parquet, `run.log`,
      `run.pid`, `run.start` e `run.exit`.
    - O batch pula runs já completos; `force` refaz. `group` permite dividir a
      sessão de 12 h em `paddle-cpu`, `paddle-gpu`, `trocr`, `qwen-4b` e
      `qwen-8b`.
    - O notebook **não** calcula métricas: colete os runs e rode `evaluate` no
      checkout local.

    ## Antes de rodar

    1. Anexe a GPU RTX Pro 6000 no botão de *specs*.
    2. Abra **Pair with an agent** e guarde URL e token em
       `~/.config/htrbench/molab-token` (modo 600).
    3. Clique em **1. Preparar ambiente** e espere clone + dependências +
       paddle env + dataset + pesos.
    4. Escolha o `group`, clique em **2. Rodar** e acompanhe **Status**.
    """)
    return


@app.cell
def parameters(mo):
    branch = mo.ui.text(value="main", label="Branch")
    group = mo.ui.dropdown(
        options=(
            "all",
            "paddle",
            "paddle-cpu",
            "paddle-gpu",
            "trocr",
            "qwen-4b",
            "qwen-8b",
        ),
        value="all",
        label="Grupo de runs",
    )
    force = mo.ui.switch(value=False, label="Refazer runs já completos")
    fetch_data = mo.ui.switch(value=True, label="Baixar dataset se estiver ausente")
    download_weights = mo.ui.switch(
        value=True, label="Baixar pesos TrOCR/Qwen no setup (Paddle baixa no run)"
    )
    mo.vstack([branch, group, force, fetch_data, download_weights])
    return branch, download_weights, fetch_data, force, group


@app.cell
def helpers():
    import json
    import os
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
        subprocess,
        sys,
        threading,
        time,
        write_json,
    )


@app.cell
def setup_button(mo):
    setup = mo.ui.run_button(label="1. Preparar ambiente (clone + uv + paddle + dados)")
    setup  # noqa: B018
    return (setup,)


@app.cell
def setup_environment(
    REPO_DIR,
    REPO_URL,
    Path,
    branch,
    download_weights,
    fetch_data,
    mo,
    os,
    run,
    setup,
    time,
    write_json,
):
    mo.stop(not setup.value, mo.md("Clique em **1. Preparar ambiente**."))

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

    _paddle_started = time.perf_counter()
    run(["bash", "scripts/setup_paddle_env.sh"], REPO_DIR, _token)
    _paddle_seconds = time.perf_counter() - _paddle_started

    _index = REPO_DIR / "data/bressay-index.jsonl"
    _root = REPO_DIR / "data/bressay"
    _dataset_seconds = 0.0
    if not (_index.is_file() and (_root / "data").is_dir()):
        mo.stop(
            not fetch_data.value,
            mo.md("Dataset ausente e o download está desligado neste notebook."),
        )
        _dataset_started = time.perf_counter()
        run(
            [str(REPO_DIR / ".venv/bin/python"), "-m", "htrbench", "data", "fetch"],
            REPO_DIR,
            _token,
        )
        _dataset_seconds = time.perf_counter() - _dataset_started

    _weights_seconds = 0.0
    if download_weights.value:
        _hf = REPO_DIR / ".venv/bin/hf"
        if not _hf.is_file():
            _hf = REPO_DIR / ".venv/bin/huggingface-cli"
        mo.stop(not _hf.is_file(), mo.md("CLI do Hugging Face ausente no venv."))
        _weights_started = time.perf_counter()
        for _checkpoint in (
            "microsoft/trocr-large-handwritten",
            "Qwen/Qwen3-VL-4B-Instruct",
            "Qwen/Qwen3-VL-8B-Instruct",
        ):
            run([str(_hf), "download", _checkpoint], REPO_DIR, _token)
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

    _timings = {
        "branch": branch.value,
        "clone_seconds": round(_clone_seconds, 2),
        "deps_seconds": round(_deps_seconds, 2),
        "paddle_env_seconds": round(_paddle_seconds, 2),
        "dataset_seconds": round(_dataset_seconds, 2),
        "weights_seconds": round(_weights_seconds, 2),
        "gpu_attached": _gpu_attached,
        "total_seconds": round(
            _clone_seconds + _deps_seconds + _paddle_seconds + _dataset_seconds + _weights_seconds,
            2,
        ),
    }
    write_json(REPO_DIR / "results/zero-shot-v2-setup.json", _timings)
    print(_timings)
    mo.md(
        f"Ambiente pronto. GPU anexada: **{_gpu_attached}**. "
        f"Tempo total: **{_timings['total_seconds']}s**. Clique em **2. Rodar**."
    )
    return


@app.cell
def run_button(mo):
    launch = mo.ui.run_button(label="2. Rodar o plano em segundo plano")
    launch  # noqa: B018
    return (launch,)


@app.cell
def run_batch(
    REPO_DIR,
    force,
    group,
    launch,
    mo,
    process_alive,
    subprocess,
    threading,
    time,
):
    mo.stop(not launch.value, mo.md("Clique em **2. Rodar** depois do setup."))
    _python = REPO_DIR / ".venv/bin/python"
    mo.stop(not _python.is_file(), mo.md("Rode o **1. Preparar ambiente** primeiro."))

    _results = REPO_DIR / "results"
    _results.mkdir(parents=True, exist_ok=True)
    _pid_path = _results / "zero-shot-v2-batch.pid"
    _exit_path = _results / "zero-shot-v2-batch.exit"
    _start_path = _results / "zero-shot-v2-batch.start"
    _log_path = _results / "zero-shot-v2-batch.log"

    if _pid_path.is_file():
        try:
            _old_pid = int(_pid_path.read_text(encoding="utf-8").strip())
        except ValueError:
            _old_pid = None
        mo.stop(
            _old_pid is not None and process_alive(_old_pid) and not _exit_path.is_file(),
            mo.md("Já existe um batch em andamento; espere terminar ou reinicie o kernel."),
        )

    _command = [
        str(_python),
        "-m",
        "htrbench.zero_shot_v2",
        "--repo",
        str(REPO_DIR),
        "--group",
        group.value,
    ]
    if force.value:
        _command.append("--force")

    _exit_path.unlink(missing_ok=True)
    _log_file = open(_log_path, "ab")
    try:
        _process = subprocess.Popen(
            _command,
            cwd=REPO_DIR,
            stdout=_log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    finally:
        _log_file.close()

    _pid_path.write_text(f"{_process.pid}\n", encoding="utf-8")
    _start_path.write_text(f"{time.time()}\n", encoding="utf-8")

    def _watch(process, exit_path):
        code = process.wait()
        exit_path.write_text(f"{code}\n", encoding="utf-8")

    threading.Thread(target=_watch, args=(_process, _exit_path), daemon=True).start()
    print(" ".join(_command))
    mo.md(
        f"Batch iniciado (pid {_process.pid}, grupo `{group.value}`). "
        "Acompanhe **Status**; o log fica em `results/zero-shot-v2-batch.log`."
    )
    return


@app.cell
def refresh_button(mo):
    refresh = mo.ui.refresh(default_interval="5s")
    refresh  # noqa: B018
    return (refresh,)


@app.cell
def status(REPO_DIR, group, mo, os, process_alive, refresh, sys, time):
    refresh  # noqa: B018
    _results = REPO_DIR / "results"
    _batch_pid_path = _results / "zero-shot-v2-batch.pid"
    _batch_exit_path = _results / "zero-shot-v2-batch.exit"
    _batch_start_path = _results / "zero-shot-v2-batch.start"
    _batch_log_path = _results / "zero-shot-v2-batch.log"

    _batch_pid = None
    if _batch_pid_path.is_file():
        try:
            _batch_pid = int(_batch_pid_path.read_text(encoding="utf-8").strip())
        except ValueError:
            pass
    _batch_exit = None
    if _batch_exit_path.is_file():
        try:
            _batch_exit = int(_batch_exit_path.read_text(encoding="utf-8").strip())
        except ValueError:
            pass
    _batch_start = None
    if _batch_start_path.is_file():
        try:
            _batch_start = float(_batch_start_path.read_text(encoding="utf-8").strip())
        except ValueError:
            pass

    if _batch_pid is not None and process_alive(_batch_pid) and _batch_exit is None:
        _batch_state = "running"
    elif _batch_exit == 0:
        _batch_state = "finished"
    elif _batch_exit is not None:
        _batch_state = "failed"
    else:
        _batch_state = "not started"

    _batch_elapsed = ""
    if _batch_start is not None:
        _end = os.path.getmtime(_batch_exit_path) if _batch_exit_path.is_file() else time.time()
        _batch_elapsed = f"{max(0.0, _end - _batch_start):.1f}s"

    _batch_tail = ""
    if _batch_log_path.is_file():
        _lines = _batch_log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        _batch_tail = "\n".join(_lines[-30:])

    _plan = []
    _plan_error = ""
    try:
        _src = REPO_DIR / "src"
        if str(_src) not in sys.path:
            sys.path.insert(0, str(_src))
        from htrbench.zero_shot_v2 import plan

        _plan = list(plan(group.value))
    except Exception as exc:  # pragma: no cover - notebook-only guard
        _plan_error = f"{type(exc).__name__}: {exc}"

    _rows = [
        "| run_id | estado | exit | tempo |",
        "|---|---|---|---|",
    ]
    _tails = []
    for _spec in _plan:
        _target = _results / _spec.run_id
        _run_exit = None
        _exit_path = _target / "run.exit"
        if _exit_path.is_file():
            try:
                _run_exit = int(_exit_path.read_text(encoding="utf-8").strip())
            except ValueError:
                pass
        _run_pid = None
        _pid_path = _target / "run.pid"
        if _pid_path.is_file():
            try:
                _run_pid = int(_pid_path.read_text(encoding="utf-8").strip())
            except ValueError:
                pass
        _run_start = None
        _start_path = _target / "run.start"
        if _start_path.is_file():
            try:
                _run_start = float(_start_path.read_text(encoding="utf-8").strip())
            except ValueError:
                pass

        if _run_exit is not None:
            _state = "finished" if _run_exit == 0 else "failed"
        elif _run_pid is not None and process_alive(_run_pid):
            _state = "running"
        elif _target.exists():
            _state = "partial"
        else:
            _state = "pending"

        _elapsed = ""
        if _run_start is not None:
            _end = os.path.getmtime(_exit_path) if _exit_path.is_file() else time.time()
            _elapsed = f"{max(0.0, _end - _run_start):.1f}s"

        _rows.append(
            f"| `{_spec.run_id}` | {_state} | "
            f"{_run_exit if _run_exit is not None else '-'} | {_elapsed or '-'} |"
        )

        if _state in ("failed", "running", "partial"):
            _log_path = _target / "run.log"
            if _log_path.is_file():
                _log_lines = _log_path.read_text(encoding="utf-8", errors="replace").splitlines()
                _tails.append(
                    f"### {_spec.run_id}\n```text\n" + "\n".join(_log_lines[-15:]) + "\n```"
                )

    _body = [
        mo.md(
            f"**Batch:** {_batch_state}  \n**Pid:** {_batch_pid or 'n/d'}  \n"
            f"**Exit:** {_batch_exit if _batch_exit is not None else 'n/d'}  \n"
            f"**Tempo:** {_batch_elapsed or 'n/d'}"
        ),
    ]
    if _plan_error:
        _body.append(
            mo.md(f"Plano indisponível: `{_plan_error}`. Rode o **1. Preparar ambiente**.")
        )
    elif _plan:
        _body.append(mo.md("\n".join(_rows)))
    if _tails:
        _body.append(mo.md("\n\n".join(_tails)))
    _body.append(mo.md("**Fim do log do batch**"))
    _body.append(mo.md(f"```text\n{_batch_tail or '(sem log)'}\n```"))
    mo.vstack(_body)
    return


@app.cell
def collect_help(REPO_DIR, mo, sys):
    _ids = []
    try:
        _src = REPO_DIR / "src"
        if str(_src) not in sys.path:
            sys.path.insert(0, str(_src))
        from htrbench.zero_shot_v2 import RUNS

        _ids = [run.run_id for run in RUNS]
    except Exception:  # pragma: no cover - notebook-only guard
        _ids = []

    if not _ids:
        _message = "Rode o **1. Preparar ambiente** para ver os 15 run ids e o comando de coleta."
    else:
        _joined = " ".join(_ids)
        _message = f"""
        ## Coleta local

        Depois de cada grupo (ou no fim), no checkout local, colete os runs e
        valide o sha256 com o token da sessão pareada:

        ```bash
        for run in {_joined}; do
          uv run htrbench collect --url "$MOLAB_URL" \\
            --token-file ~/.config/htrbench/molab-token --run-id "$run"
        done
        ```

        Depois agregue com `htrbench evaluate` (os 15 `--run`) e gere
        `results/zero-shot-v2/`. O notebook não calcula métricas.
        """
    mo.md(_message)
    return


if __name__ == "__main__":
    app.run()
