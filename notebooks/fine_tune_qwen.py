"""Thin molab entry point for the Qwen3-VL LoRA fine-tuning (#15/#16).

The notebook is the only file molab syncs. It clones the repository, prepares
``.venv`` with the ``ml`` group, downloads the dataset/weights and starts
``htrbench train`` in the background. It never trains or computes metrics
inline: the collected ``manifest.json`` and ``history.jsonl`` are the source of
the numbers.

It is parameterized by ``model`` (``qwen-4b``/``qwen-8b``), ``track``
(``controlada``) and ``vision`` (``freeze_vit``/``lora_llm``), so the 4B, the
8B and the two vision-ablation runs come from the same file. The config path
and the weights URL are derived from the selected model. The run id defaults to
``ft-<model>-<track>-<vision>`` and can be overridden with text.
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
    # fine-tuning do Qwen3-VL com LoRA (#15/#16)

    Este notebook **não treina** nem calcula métricas: ele clona o repositório,
    baixa dataset/pesos e chama `htrbench train` em segundo plano. O run grava
    `manifest.json`, `history.jsonl`, `run.log`, `run.exit` e o checkpoint
    exportado (`save_pretrained`, já com `merge_and_unload`) em
    `results/<run_id>/`.

    Selecione **modelo** (`qwen-4b` ou `qwen-8b`), **trilha** e **visão**
    (`freeze_vit` ou `lora_llm`); o mesmo arquivo cobre os dois modelos e as
    duas pernas da ablação. O caminho do config e a URL dos pesos saem do
    modelo (ex.: `ft-qwen-4b-controlada-freeze_vit` e
    `ft-qwen-8b-controlada-freeze_vit`). Anexe a GPU RTX Pro 6000, abra **Pair
    with an agent**, guarde o token em `~/.config/htrbench/molab-token` (modo
    600) e use **Retomar** após uma sessão de 12 h.
    """)
    return


@app.cell
def parameters(mo):
    model = mo.ui.dropdown(options=("qwen-4b", "qwen-8b"), value="qwen-4b", label="Modelo")
    track = mo.ui.dropdown(
        options=("controlada", "melhor-esforco"), value="controlada", label="Trilha"
    )
    vision = mo.ui.dropdown(
        options=("freeze_vit", "lora_llm"), value="freeze_vit", label="Ablação de visão"
    )
    branch = mo.ui.text(value="main", label="Branch")
    run_id_override = mo.ui.text(value="", label="Run id (vazio = automático)")
    resume = mo.ui.switch(value=False, label="Retomar do último checkpoint")
    force = mo.ui.switch(value=False, label="Refazer o run")
    fetch_data = mo.ui.switch(value=True, label="Baixar dataset se estiver ausente")
    download_weights = mo.ui.switch(value=True, label="Baixar pesos Qwen3-VL no setup")
    mo.vstack(
        [
            model,
            track,
            vision,
            branch,
            run_id_override,
            resume,
            force,
            fetch_data,
            download_weights,
        ]
    )
    return (
        branch,
        download_weights,
        fetch_data,
        force,
        model,
        resume,
        run_id_override,
        track,
        vision,
    )


@app.cell
def identifiers(model, run_id_override, track, vision):
    config_path = {
        ("qwen-4b", "controlada"): "configs/treino/qwen_4b_lora.yaml",
        ("qwen-8b", "controlada"): "configs/treino/qwen_8b_lora.yaml",
        ("qwen-8b", "melhor-esforco"): "configs/treino/qwen_8b_melhor_esforco.yaml",
    }.get((model.value, track.value))
    if config_path is None:
        raise ValueError(
            f"combinação sem config versionado: {model.value}/{track.value}; "
            "use qwen-8b/melhor-esforco"
        )
    base_checkpoint = {
        "qwen-4b": "Qwen/Qwen3-VL-4B-Instruct",
        "qwen-8b": "Qwen/Qwen3-VL-8B-Instruct",
    }[model.value]
    run_id = run_id_override.value.strip() or f"ft-{model.value}-{track.value}-{vision.value}"
    if model.value == "qwen-8b":
        weights_url = (
            f"https://huggingface.co/ramorca/qwen3-vl-8b-bressay-{track.value}-{vision.value}"
        )
    else:
        weights_url = f"https://huggingface.co/ramorca/qwen3-vl-4b-bressay-{vision.value}"
    return base_checkpoint, config_path, run_id, weights_url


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
    ENV_FILE = Path("/marimo/.env")

    def read_env_file(path=ENV_FILE):
        values = {}
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError:
            return values
        for line in lines:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip().strip('"').strip("'")
        return values

    def hf_token():
        token = os.environ.get("HF_TOKEN", "").strip()
        if token:
            return token
        return read_env_file().get("HF_TOKEN", "").strip()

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
        ENV_FILE,
        INDEX,
        REPO_DIR,
        REPO_URL,
        ROOT,
        Path,
        hf_token,
        json,
        os,
        process_alive,
        read_env_file,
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
    base_checkpoint,
    branch,
    config_path,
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
    _setup_token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN") or ""

    started = time.perf_counter()
    if (REPO_DIR / ".git").is_dir():
        run(
            ["git", "-C", str(REPO_DIR), "fetch", "origin", branch.value],
            REPO_DIR,
            _setup_token,
        )
        run(
            ["git", "-C", str(REPO_DIR), "reset", "--hard", "FETCH_HEAD"],
            REPO_DIR,
            _setup_token,
        )
    else:
        run(
            ["git", "clone", "--branch", branch.value, "--depth", "1", REPO_URL, str(REPO_DIR)],
            Path("/tmp"),
            _setup_token,
        )
    clone_seconds = time.perf_counter() - started

    deps_started = time.perf_counter()
    run(["uv", "sync", "--group", "ml", "--locked"], REPO_DIR, _setup_token)
    deps_seconds = time.perf_counter() - deps_started

    dataset_seconds = 0.0
    if not (REPO_DIR / INDEX).is_file() or not (REPO_DIR / ROOT / "data").is_dir():
        mo.stop(not fetch_data.value, mo.md("Dataset ausente e o download está desligado."))
        dataset_started = time.perf_counter()
        run(
            [str(REPO_DIR / ".venv/bin/python"), "-m", "htrbench", "data", "fetch"],
            REPO_DIR,
            _setup_token,
        )
        dataset_seconds = time.perf_counter() - dataset_started

    weights_seconds = 0.0
    if download_weights.value:
        hf = REPO_DIR / ".venv/bin/hf"
        if not hf.is_file():
            hf = REPO_DIR / ".venv/bin/huggingface-cli"
        mo.stop(not hf.is_file(), mo.md("CLI do Hugging Face ausente no venv."))
        weights_started = time.perf_counter()
        run([str(hf), "download", base_checkpoint], REPO_DIR, _setup_token)
        weights_seconds = time.perf_counter() - weights_started

    timings = {
        "branch": branch.value,
        "config": config_path,
        "clone_seconds": round(clone_seconds, 2),
        "deps_seconds": round(deps_seconds, 2),
        "dataset_seconds": round(dataset_seconds, 2),
        "weights_seconds": round(weights_seconds, 2),
        "total_seconds": round(clone_seconds + deps_seconds + dataset_seconds + weights_seconds, 2),
    }
    (REPO_DIR / "results").mkdir(parents=True, exist_ok=True)
    (REPO_DIR / "results" / "ft-qwen-setup.log").write_text(
        json.dumps(timings, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    write_json(REPO_DIR / "results" / "ft-qwen-setup.json", timings)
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
    config_path,
    force,
    hf_token,
    launch,
    mo,
    os,
    process_alive,
    redact,
    resume,
    run_id,
    subprocess,
    threading,
    time,
    vision,
    weights_url,
):
    mo.stop(not launch.value, mo.md("Clique em **2. Treinar** depois do setup."))
    _python = REPO_DIR / ".venv/bin/python"
    mo.stop(not _python.is_file(), mo.md("Rode o **1. Preparar ambiente** primeiro."))
    _launch_token = hf_token()

    _target = REPO_DIR / "results" / run_id
    _target.mkdir(parents=True, exist_ok=True)
    pid_path = _target / "run.pid"
    _exit_path = _target / "run.exit"
    if pid_path.is_file():
        try:
            old_pid = int(pid_path.read_text(encoding="utf-8").strip())
        except ValueError:
            old_pid = None
        mo.stop(
            old_pid is not None and process_alive(old_pid) and not _exit_path.is_file(),
            mo.md("Já existe um treino em andamento; espere terminar ou reinicie o kernel."),
        )

    _command = [
        str(_python),
        "-m",
        "htrbench",
        "train",
        "--config",
        config_path,
        "--index",
        str(INDEX),
        "--root",
        str(ROOT),
        "--output",
        str(_target),
        "--device",
        "gpu",
        "--run-id",
        run_id,
        "--vision",
        vision.value,
        "--weights-url",
        weights_url,
    ]
    if resume.value:
        _command.append("--resume")
    if force.value:
        _command.append("--force")

    _exit_path.unlink(missing_ok=True)
    _env = os.environ.copy()
    if _launch_token:
        _env["HF_TOKEN"] = _launch_token
    log_file = open(_target / "run.log", "ab")
    try:
        process = subprocess.Popen(
            _command,
            cwd=REPO_DIR,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env=_env,
        )
    finally:
        log_file.close()
    pid_path.write_text(f"{process.pid}\n", encoding="utf-8")
    (_target / "run.start").write_text(f"{time.time()}\n", encoding="utf-8")

    def watch(proc, marker):
        marker.write_text(f"{proc.wait()}\n", encoding="utf-8")

    threading.Thread(target=watch, args=(process, _exit_path), daemon=True).start()
    print(redact(" ".join(_command), _launch_token))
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
    _target = REPO_DIR / "results" / run_id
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
def publish_button(mo):
    publish = mo.ui.run_button(label="3. Publicar export")
    publish  # noqa: B018
    return (publish,)


@app.cell
def publish_export(REPO_DIR, hf_token, mo, publish, redact, run, run_id, weights_url):
    mo.stop(
        not publish.value,
        mo.md("Clique em **3. Publicar export** depois que o treino terminar."),
    )
    export_dir = REPO_DIR / "results" / run_id / "export"
    mo.stop(not export_dir.is_dir(), mo.md(f"Export ausente em `{export_dir}`."))
    _publish_hf = REPO_DIR / ".venv/bin/hf"
    mo.stop(not _publish_hf.is_file(), mo.md("CLI do Hugging Face ausente no venv."))
    _publish_token = hf_token()
    repo_id = weights_url.removeprefix("https://huggingface.co/").rstrip("/")
    run(
        [str(_publish_hf), "upload", repo_id, str(export_dir), ".", "--repo-type", "model"],
        REPO_DIR,
        _publish_token,
    )
    mo.md(f"""
    Export publicado em <{weights_url}>.

    Equivalente manual:

    ```bash
    hf upload {repo_id} results/{run_id}/export . --repo-type model
    ```

    O `README.md` publicado é o model card do run; confira dados, receita e
    prompt antes de divulgar a URL.
    """)
    return


@app.cell
def collect_help(REPO_DIR, mo, run_id):
    mo.md(f"""
    ## Coleta

    ```bash
    uv run htrbench collect --url "$MOLAB_URL" \\
      --notebook "$(cat ~/.config/htrbench/molab-notebook)" \\
      --token-file ~/.config/htrbench/molab-token --run-id {run_id}
    ```

    O coletor aceita `manifest.json`, `history.jsonl`, `run.log`, `run.exit` e
    `setup.log` opcional, valida o sha256 e não exige `predictions.parquet`.
    """)
    return


if __name__ == "__main__":
    app.run()
