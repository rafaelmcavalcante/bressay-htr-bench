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

    Se um agente estiver conduzindo o run, ele chama o CLI pelo
    `marimo pair execute`; os botões são para uso humano. A célula **Status**
    é somente leitura e funciona nos dois casos.
    """)
    return


@app.cell
def recipe(mo):
    mo.md("""
    ## O que é registrado

    O run grava, em `results/<run_id>/`:

    - `manifest.json` — config + hash, manifesto de dados + hash, seed, GPU-horas,
      hiperparâmetros, perda final de treino/validação, `checkpoint` base,
      `weights` (caminho + hash), `adaptation` e o commit do PaddleOCR;
    - `history.jsonl` — uma linha por época com `train_loss`, `val_loss`,
      `val_accuracy`, `val_cer` (calculado por `htrbench.metrics`, o mesmo código
      da avaliação), `lr`, `epoch_seconds` e `gpu_hours_cumulative`;
    - `run.log` — log do treino, incluindo o early stopping;
    - `run.exit` — `0` quando terminou, outro valor em caso de falha;
    - `checkpoint/` — `latest` (retomável) e `best` (melhor acurácia);
    - `export/` — modelo no formato de inferência (`inference.json` etc.), o
      `model_dir` consumido pelo `htrbench benchmark --model-dir`.

    O notebook **não treina nem calcula métricas**: ele só chama o CLI e lê esses
    arquivos. Os gráficos abaixo são o próprio `history.jsonl` plotado.
    """)
    return


@app.cell
def parameters(mo):
    branch = mo.ui.text(value="feat/13-paddle-recognizer-finetune", label="Branch")
    config = mo.ui.text(value="configs/treino/paddle_rec.yaml", label="Config versionada")
    run_id = mo.ui.text(value="ft-paddle-rec", label="Run id")
    smoke_steps = mo.ui.number(value=20, start=1, step=1, label="Passos do smoke")
    resume = mo.ui.switch(value=False, label="Retomar do último checkpoint")
    force = mo.ui.switch(value=False, label="Refazer o run")
    fetch_data = mo.ui.switch(value=True, label="Baixar dataset se estiver ausente")
    download_weights = mo.ui.switch(value=True, label="Baixar pesos base no setup")
    mo.vstack([branch, config, run_id, smoke_steps, resume, force, fetch_data, download_weights])
    return (
        branch,
        config,
        download_weights,
        fetch_data,
        force,
        resume,
        run_id,
        smoke_steps,
    )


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

    def start_training(python, command, target):
        """Start a run in the background and write pid/exit markers."""
        target.mkdir(parents=True, exist_ok=True)
        pid_path = target / "run.pid"
        exit_path = target / "run.exit"
        if pid_path.is_file():
            try:
                old_pid = int(pid_path.read_text(encoding="utf-8").strip())
            except ValueError:
                old_pid = None
            if old_pid is not None and process_alive(old_pid) and not exit_path.is_file():
                raise RuntimeError("já existe um treino em andamento neste run id")
        exit_path.unlink(missing_ok=True)
        log_file = open(target / "run.log", "ab")
        try:
            process = subprocess.Popen(
                [str(python), *command],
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
        return process.pid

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
        start_training,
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

    _started = time.perf_counter()
    if (REPO_DIR / ".git").is_dir():
        run(["git", "-C", str(REPO_DIR), "fetch", "origin", branch.value], REPO_DIR, token)
        run(["git", "-C", str(REPO_DIR), "reset", "--hard", "FETCH_HEAD"], REPO_DIR, token)
    else:
        run(
            ["git", "clone", "--branch", branch.value, "--depth", "1", REPO_URL, str(REPO_DIR)],
            Path("/tmp"),
            token,
        )
    clone_seconds = time.perf_counter() - _started

    deps_started = time.perf_counter()
    run(["uv", "sync", "--group", "ml", "--locked"], REPO_DIR, token)
    deps_seconds = time.perf_counter() - deps_started

    paddle_started = time.perf_counter()
    run(["bash", "scripts/setup_paddle_env.sh"], REPO_DIR, token)
    paddle_seconds = time.perf_counter() - paddle_started

    repo_started = time.perf_counter()
    run(
        [
            str(REPO_DIR / ".venv-paddle/bin/python"),
            "-c",
            "import sys; from htrbench.paddle_training import "
            "DEFAULT_PRETRAINED_URL, ensure_paddleocr_repo; "
            "repo = ensure_paddleocr_repo(); sys.path.insert(0, str(repo)); "
            "from ppocr.utils.network import maybe_download_params; "
            "print(maybe_download_params(DEFAULT_PRETRAINED_URL))",
        ],
        REPO_DIR,
        token,
    )
    paddle_repo_seconds = time.perf_counter() - repo_started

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
        "paddle_repo_seconds": round(paddle_repo_seconds, 2),
        "dataset_seconds": round(dataset_seconds, 2),
        "weights_seconds": round(weights_seconds, 2),
        "total_seconds": round(
            clone_seconds
            + deps_seconds
            + paddle_seconds
            + paddle_repo_seconds
            + dataset_seconds
            + weights_seconds,
            2,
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
def smoke_button(mo):
    smoke = mo.ui.run_button(label="2. Smoke real (1 época, poucos passos)")
    smoke  # noqa: B018
    return (smoke,)


@app.cell
def launch_smoke(
    INDEX,
    REPO_DIR,
    ROOT,
    config,
    force,
    mo,
    run_id,
    smoke,
    smoke_steps,
    start_training,
):
    mo.stop(not smoke.value, mo.md("Clique em **2. Smoke real** para validar o backend."))
    _python = REPO_DIR / ".venv-paddle/bin/python"
    mo.stop(not _python.is_file(), mo.md("Rode o **1. Preparar ambiente** primeiro."))
    _target = REPO_DIR / "results" / f"{run_id.value}-smoke"
    _command = [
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
        str(_target),
        "--device",
        "gpu",
        "--run-id",
        _target.name,
        "--epochs",
        "1",
        "--max-steps",
        str(int(smoke_steps.value)),
    ]
    _eval_samples = REPO_DIR / "results/zero-shot/samples.jsonl"
    if _eval_samples.is_file():
        _command += ["--eval-samples", str(_eval_samples)]
    if force.value:
        _command.append("--force")
    try:
        _pid = start_training(_python, _command, _target)
    except RuntimeError as exc:
        mo.stop(True, mo.md(str(exc)))
    mo.md(
        f"Smoke iniciado (pid {_pid}) em `{_target.name}`. Ele usa o modelo real, "
        "1 época e poucos passos; acompanhe em **Status** (troque o run id)."
    )
    return


@app.cell
def run_button(mo):
    launch = mo.ui.run_button(label="3. Treinar em segundo plano")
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
    resume,
    run_id,
    start_training,
):
    mo.stop(not launch.value, mo.md("Clique em **3. Treinar** depois do setup."))
    _python = REPO_DIR / ".venv-paddle/bin/python"
    mo.stop(not _python.is_file(), mo.md("Rode o **1. Preparar ambiente** primeiro."))

    _target = REPO_DIR / "results" / run_id.value
    _command = [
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
        str(_target),
        "--device",
        "gpu",
        "--run-id",
        run_id.value,
    ]
    _eval_samples = REPO_DIR / "results/zero-shot/samples.jsonl"
    if _eval_samples.is_file():
        _command += ["--eval-samples", str(_eval_samples)]
    if resume.value:
        _command.append("--resume")
    if force.value:
        _command.append("--force")
    try:
        _pid = start_training(_python, _command, _target)
    except RuntimeError as exc:
        mo.stop(True, mo.md(str(exc)))
    mo.md(f"Treino iniciado (pid {_pid}). Acompanhe **Status** e os gráficos abaixo.")
    return


@app.cell
def refresh_button(mo):
    refresh = mo.ui.refresh(default_interval="10s")
    refresh  # noqa: B018
    return (refresh,)


@app.cell
def status(REPO_DIR, json, mo, process_alive, refresh, run_id, subprocess, time):
    refresh  # noqa: B018
    _target = REPO_DIR / "results" / run_id.value
    _exit_path = _target / "run.exit"
    manifest_path = _target / "manifest.json"
    history_path = _target / "history.jsonl"
    log_path = _target / "run.log"

    exit_code = None
    if _exit_path.is_file():
        try:
            exit_code = int(_exit_path.read_text(encoding="utf-8").strip())
        except ValueError:
            pass
    _pid = None
    if (_target / "run.pid").is_file():
        try:
            _pid = int((_target / "run.pid").read_text(encoding="utf-8").strip())
        except ValueError:
            pass

    state = "pending"
    if exit_code == 0:
        state = "finished"
    elif exit_code is not None:
        state = "failed"
    elif _pid is not None and process_alive(_pid):
        state = "running"
    elif _target.exists():
        state = "partial"

    history = []
    if history_path.is_file():
        for line in history_path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                history.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    elapsed = "?"
    _started = _target / "run.start"
    if _started.is_file():
        try:
            elapsed = f"{time.time() - float(_started.read_text().strip()):.0f}s"
        except ValueError:
            pass

    manifest = {}
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            manifest = {}
    weights = str((manifest.get("weights") or {}).get("path", ""))
    gpu_hours = manifest.get("gpu_hours")
    backend = manifest.get("backend") or {}

    header = (
        f"**Estado:** {state}  \n**Exit:** {exit_code}  \n**Tempo:** {elapsed}  \n"
        f"**Épocas:** {len(history)}  \n**GPU-h:** {gpu_hours}  \n**Pesos:** `{weights}`"
    )
    if backend:
        header += (
            f"  \n**max_text_length:** {backend.get('max_text_length')}  \n"
            f"**PaddleOCR:** `{str(backend.get('repo_commit'))[:12]}`"
        )

    views = [mo.md(header)]
    if history:
        import altair as alt
        import pandas as pd

        frame = pd.DataFrame(history)
        loss_chart = (
            alt.Chart(frame)
            .transform_fold(["train_loss", "val_loss"], as_=["split", "loss"])
            .mark_line(point=True)
            .encode(x=alt.X("epoch:O", title="época"), y="loss:Q", color="split:N")
            .properties(title="Perda por época", height=240)
        )
        cer_chart = (
            alt.Chart(frame)
            .mark_line(point=True, color="#c0392b")
            .encode(x=alt.X("epoch:O", title="época"), y=alt.Y("val_cer:Q", title="CER"))
            .properties(title="CER de validação", height=240)
        )
        lr_chart = (
            alt.Chart(frame)
            .mark_line(point=True, color="#2e86c1")
            .encode(x=alt.X("epoch:O", title="época"), y=alt.Y("lr:Q", title="lr"))
            .properties(title="Learning rate", height=200)
        )
        gpu_chart = (
            alt.Chart(frame)
            .mark_line(point=True, color="#27ae60")
            .encode(
                x=alt.X("epoch:O", title="época"),
                y=alt.Y("gpu_hours_cumulative:Q", title="GPU-h acumulada"),
            )
            .properties(title="GPU-horas", height=200)
        )
        views.append(mo.hstack([loss_chart, cer_chart], widths="equal"))
        views.append(mo.hstack([lr_chart, gpu_chart], widths="equal"))
        views.append(
            mo.ui.table(
                frame[
                    [
                        "epoch",
                        "train_loss",
                        "val_loss",
                        "val_accuracy",
                        "val_cer",
                        "lr",
                        "epoch_seconds",
                        "gpu_hours_cumulative",
                    ]
                ],
                selection=None,
            )
        )

    gpu = ""
    try:
        gpu = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout.strip()
    except Exception:
        gpu = "nvidia-smi indisponível"
    views.append(mo.md(f"**GPU agora:** `{gpu or 'sem leitura'}`"))

    tail = ""
    if log_path.is_file():
        tail = "\n".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-30:])
    views.append(mo.md(f"```text\n{tail or '(sem log)'}\n```"))
    mo.vstack(views)
    return


@app.cell
def collect_help(REPO_DIR, mo, run_id):
    mo.md(f"""
    ## Coleta

    No checkout local:

    ```bash
    uv run htrbench collect --url "$MOLAB_URL" \\
      --notebook "$(cat ~/.config/htrbench/molab-notebook)" \\
      --token-file ~/.config/htrbench/molab-token --run-id {run_id.value}
    ```

    O coletor aceita `manifest.json`, `history.jsonl`, `run.log`, `run.exit` e
    `setup.log` opcional, valida o sha256 e não exige `predictions.parquet`.
    """)
    return


if __name__ == "__main__":
    app.run()
