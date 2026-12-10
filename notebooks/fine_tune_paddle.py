"""Thin molab entry point for the PaddleOCR recognizer fine-tuning (#13).

Like ``zero_shot_v2.py``, this notebook is the only file molab syncs. It clones
the repository, prepares the main and isolated Paddle environments, downloads
the dataset/weights and starts ``htrbench train`` in the background. It never
trains or computes metrics inline: the collected manifest and ``history.jsonl``
are the source of the numbers.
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
    # fine-tuning do recognizer PaddleOCR (#13)

    Este notebook **não treina**: ele clona o repositório, prepara `.venv` e
    `.venv-paddle`, baixa dataset/pesos e chama o CLI de treino em segundo
    plano. O run grava `manifest.json`, `history.jsonl`, `run.log`, `run.exit`
    e o checkpoint exportado em `results/<run_id>/`.

    ## Antes de rodar

    1. Anexe a GPU RTX Pro 6000 no botão de *specs*.
    2. Abra **Pair with an agent** e guarde a URL/token em
       `~/.config/htrbench/molab-token` (modo 600).
    3. Clique em **1. Preparar ambiente**, depois em **2. Treinar**.
    4. Se a sessão de 12 h acabar, volte com **Retomar** ligado.
    """)
    return


@app.cell
def parameters(mo):
    branch = mo.ui.text(value="main", label="Branch")
    config = mo.ui.text(value="configs/treino/paddle_rec.yaml", label="Config versionada")
    run_id = mo.ui.text(value="ft-paddle-rec", label="Run id")
    resume = mo.ui.switch(value=False, label="Retomar do último checkpoint")
    force = mo.ui.switch(value=False, label="Refazer o run")
    fetch_data = mo.ui.switch(value=True, label="Baixar dataset se estiver ausente")
    download_weights = mo.ui.switch(value=True, label="Baixar pesos base no setup")
    mo.vstack([branch, config, run_id, resume, force, fetch_data, download_weights])
    return branch, config, download_weights, fetch_data, force, resume, run_id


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
    INDEX = Path("data/bressay-index.jsonl")
    ROOT = Path("data/bressay")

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
        INDEX,
        REPO_DIR,
        REPO_URL,
        ROOT,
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
    setup = mo.ui.run_button(label="1. Preparar ambiente")
    setup  # noqa: B018
    return (setup,)


@app.cell
def setup_environment(
    INDEX,
    REPO_DIR,
    REPO_URL,
    ROOT,
    Path,
    branch,
    download_weights,
    fetch_data,
    json,
    mo,
    os,
    run,
    setup,
    time,
    write_json,
):
    mo.stop(not setup.value, mo.md("Clique em **1. Preparar ambiente**."))
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN") or ""
    repo_url = (
        REPO_URL.replace("https://", f"https://x-access-token:{token}@") if token else REPO_URL
    )

    started = time.perf_counter()
    if (REPO_DIR / ".git").is_dir():
        run(["git", "-C", str(REPO_DIR), "fetch", "origin", branch.value], REPO_DIR, token)
        run(["git", "-C", str(REPO_DIR), "reset", "--hard", "FETCH_HEAD"], REPO_DIR, token)
    else:
        run(
            ["git", "clone", "--branch", branch.value, "--depth", "1", repo_url, str(REPO_DIR)],
            Path("/tmp"),
            token,
        )
    clone_seconds = time.perf_counter() - started

    deps_started = time.perf_counter()
    run(["uv", "sync", "--group", "ml", "--locked"], REPO_DIR, token)
    deps_seconds = time.perf_counter() - deps_started

    paddle_started = time.perf_counter()
    run(["bash", "scripts/setup_paddle_env.sh"], REPO_DIR, token)
    paddle_seconds = time.perf_counter() - paddle_started

    dataset_seconds = 0.0
    if not (REPO_DIR / INDEX).is_file() or not (REPO_DIR / ROOT / "data").is_dir():
        mo.stop(not fetch_data.value, mo.md("Dataset ausente e o download está desligado."))
        dataset_started = time.perf_counter()
        run(
            [str(REPO_DIR / ".venv/bin/python"), "-m", "htrbench", "data", "fetch"], REPO_DIR, token
        )
        dataset_seconds = time.perf_counter() - dataset_started

    weights_seconds = 0.0
    if download_weights.value:
        hf = REPO_DIR / ".venv/bin/hf"
        if not hf.is_file():
            hf = REPO_DIR / ".venv/bin/huggingface-cli"
        mo.stop(not hf.is_file(), mo.md("CLI do Hugging Face ausente no venv."))
        weights_started = time.perf_counter()
        run([str(hf), "download", "PaddlePaddle/PP-OCRv6_medium_rec"], REPO_DIR, token)
        weights_seconds = time.perf_counter() - weights_started

    timings = {
        "branch": branch.value,
        "clone_seconds": round(clone_seconds, 2),
        "deps_seconds": round(deps_seconds, 2),
        "paddle_env_seconds": round(paddle_seconds, 2),
        "dataset_seconds": round(dataset_seconds, 2),
        "weights_seconds": round(weights_seconds, 2),
        "total_seconds": round(
            clone_seconds + deps_seconds + paddle_seconds + dataset_seconds + weights_seconds, 2
        ),
    }
    (REPO_DIR / "results").mkdir(parents=True, exist_ok=True)
    (REPO_DIR / "results" / "ft-paddle-setup.log").write_text(
        json.dumps(timings, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    write_json(REPO_DIR / "results" / "ft-paddle-setup.json", timings)
    print(timings)
    mo.md(f"Ambiente pronto em **{timings['total_seconds']}s**. Clique em **2. Treinar**.")
    return


@app.cell
def run_button(mo):
    launch = mo.ui.run_button(label="2. Treinar em segundo plano")
    launch  # noqa: B018
    return (launch,)


@app.cell
def launch_training(
    INDEX,
    REPO_DIR,
    ROOT,
    config,
    force,
    launch,
    mo,
    process_alive,
    resume,
    run_id,
    subprocess,
    threading,
    time,
):
    mo.stop(not launch.value, mo.md("Clique em **2. Treinar** depois do setup."))
    python = REPO_DIR / ".venv-paddle/bin/python"
    mo.stop(not python.is_file(), mo.md("Rode o **1. Preparar ambiente** primeiro."))

    target = REPO_DIR / "results" / run_id.value
    target.mkdir(parents=True, exist_ok=True)
    pid_path = target / "run.pid"
    exit_path = target / "run.exit"
    if pid_path.is_file():
        try:
            old_pid = int(pid_path.read_text(encoding="utf-8").strip())
        except ValueError:
            old_pid = None
        mo.stop(
            old_pid is not None and process_alive(old_pid) and not exit_path.is_file(),
            mo.md("Já existe um treino em andamento; espere terminar ou reinicie o kernel."),
        )

    command = [
        str(python),
        "-m",
        "htrbench",
        "train",
        "--config",
        config.value,
        "--index",
        str(INDEX),
        "--root",
        str(ROOT),
        "--output",
        str(target),
        "--device",
        "gpu",
        "--run-id",
        run_id.value,
    ]
    if resume.value:
        command.append("--resume")
    if force.value:
        command.append("--force")

    exit_path.unlink(missing_ok=True)
    log_file = open(target / "run.log", "ab")
    try:
        process = subprocess.Popen(
            command,
            cwd=REPO_DIR,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    finally:
        log_file.close()
    pid_path.write_text(f"{process.pid}\n", encoding="utf-8")
    (target / "run.start").write_text(f"{time.time()}\n", encoding="utf-8")

    def watch(proc, marker):
        marker.write_text(f"{proc.wait()}\n", encoding="utf-8")

    threading.Thread(target=watch, args=(process, exit_path), daemon=True).start()
    print(" ".join(command))
    mo.md(f"Treino iniciado (pid {process.pid}). Acompanhe **Status**.")
    return


@app.cell
def refresh_button(mo):
    refresh = mo.ui.refresh(default_interval="10s")
    refresh  # noqa: B018
    return (refresh,)


@app.cell
def status(REPO_DIR, json, mo, os, process_alive, refresh, run_id, time):
    refresh  # noqa: B018
    target = REPO_DIR / "results" / run_id.value
    exit_path = target / "run.exit"
    manifest_path = target / "manifest.json"
    history_path = target / "history.jsonl"
    log_path = target / "run.log"

    exit_code = None
    if exit_path.is_file():
        try:
            exit_code = int(exit_path.read_text(encoding="utf-8").strip())
        except ValueError:
            pass
    pid = None
    if (target / "run.pid").is_file():
        try:
            pid = int((target / "run.pid").read_text(encoding="utf-8").strip())
        except ValueError:
            pass

    state = "pending"
    if exit_code == 0:
        state = "finished"
    elif exit_code is not None:
        state = "failed"
    elif pid is not None and process_alive(pid):
        state = "running"
    elif target.exists():
        state = "partial"

    history = []
    if history_path.is_file():
        for line in history_path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                history.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    rows = ["| epoch | train_loss | val_loss | val_cer |", "|---|---|---|---|"]
    for record in history[-5:]:
        rows.append(
            f"| {record.get('epoch')} | {record.get('train_loss')} | "
            f"{record.get('val_loss')} | {record.get('val_cer')} |"
        )
    tail = ""
    if log_path.is_file():
        tail = "\n".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-20:])
    weights = ""
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            weights = str(manifest.get("weights", {}).get("path", ""))
        except json.JSONDecodeError:
            pass
    mo.vstack(
        [
            mo.md(f"**Estado:** {state}  \n**Exit:** {exit_code}  \n**Pesos:** `{weights}`"),
            mo.md("\n".join(rows)),
            mo.md(f"```text\n{tail or '(sem log)'}\n```"),
        ]
    )
    return


@app.cell
def collect_help(REPO_DIR, mo, run_id):
    mo.md(f"""
    ## Coleta

    No checkout local:

    ```bash
    uv run htrbench collect --url "$MOLAB_URL" \\
      --token-file ~/.config/htrbench/molab-token --run-id {run_id.value}
    ```

    O coletor aceita `manifest.json`, `history.jsonl`, `run.log`, `run.exit` e
    `setup.log` opcional, valida o sha256 e não exige `predictions.parquet`.
    """)
    return


if __name__ == "__main__":
    app.run()
