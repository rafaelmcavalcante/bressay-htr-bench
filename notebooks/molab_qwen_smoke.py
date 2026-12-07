"""molab entry point for the issue #11 Qwen GPU smoke.

This notebook is a verification harness, not a source of published numbers: it
clones the benchmark repository, installs the ml dependencies, and runs the
`htrbench benchmark --model qwen` command. The manifest written by the CLI is
the artifact that feeds results and the paper.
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
    # Smoke do Qwen na GPU (issue #11)

    Este notebook é só um **entry point de verificação** no molab. Ele clona
    a branch do repositório, instala o grupo `ml`, baixa o dataset/modelo se
    necessário e roda o smoke de 20 imagens na GPU.

    O molab sincroniza **apenas este arquivo**, não o repositório. Por isso
    a primeira célula clona a branch para `/tmp/bressay-htr-bench`.

    ## Antes de rodar

    1. Anexe a GPU RTX Pro 6000 no botão de *specs* do notebook.
    2. O repositório está público; se ele voltar a ser privado, adicione um
       `GH_TOKEN` no painel **Secrets** do molab (não cole o token no código).
    3. Opcional: defina `BRESSAY_INDEX` e `BRESSAY_ROOT` se o dataset já
       estiver no sandbox, ou `BRESSAY_ARCHIVE` se você tiver o zip; senão o
       setup tenta baixar o dataset oficial (≈13 GB).
    4. Clique em **1. Preparar ambiente** e espere. Depois clique em
       **2. Rodar smoke**.

    O critério de aceite é exit 0, `20 ok, 0 errors` e menos de 300 s de
    wall-clock. Cole a saída da célula 2 e o `manifest.json` no PR.
    """)


@app.cell
def settings():
    import os
    from pathlib import Path

    REPO_URL = "https://github.com/rafaelmcavalcante/bressay-htr-bench.git"
    BRANCH = "feat/11-qwen-prompt-resolution"
    CHECKPOINT = "Qwen/Qwen3-VL-8B-Instruct"
    SAMPLES = 20
    REPO_DIR = Path("/tmp/bressay-htr-bench")
    OUTPUT_DIR = REPO_DIR / ".scratch/verify/11/molab/qwen-smoke"
    FETCH_DATA = os.environ.get("BRESSAY_FETCH_DATA", "1") != "0"
    return (
        BRANCH,
        CHECKPOINT,
        FETCH_DATA,
        OUTPUT_DIR,
        Path,
        REPO_DIR,
        REPO_URL,
        SAMPLES,
        os,
    )


@app.cell
def helpers():
    import json
    import subprocess
    import sys
    import time

    def redact(text, token):
        if token and text:
            return text.replace(token, "***")
        return text

    def run(cmd, cwd, token=""):
        proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
        if proc.stdout:
            print(redact(proc.stdout, token))
        if proc.stderr:
            print(redact(proc.stderr, token), file=sys.stderr)
        return proc

    return json, redact, run, subprocess, sys, time


@app.cell
def setup_button(mo):
    setup = mo.ui.run_button(label="1. Preparar ambiente (clone + uv sync + downloads)")
    setup  # noqa: B018
    return (setup,)


@app.cell
def setup_environment(
    BRANCH,
    CHECKPOINT,
    FETCH_DATA,
    Path,
    REPO_DIR,
    REPO_URL,
    mo,
    os,
    run,
    setup,
):
    mo.stop(not setup.value, mo.md("Clique em **1. Preparar ambiente**."))

    _token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN") or ""
    _repo_url = REPO_URL
    if _token:
        _repo_url = REPO_URL.replace("https://", f"https://x-access-token:{_token}@")

    if (REPO_DIR / ".git").is_dir():
        _fetch = run(["git", "-C", str(REPO_DIR), "fetch", "origin", BRANCH], REPO_DIR, _token)
        if _fetch.returncode != 0:
            raise RuntimeError("git fetch falhou; veja a saída acima")
        _reset = run(
            ["git", "-C", str(REPO_DIR), "reset", "--hard", "FETCH_HEAD"],
            REPO_DIR,
            _token,
        )
        if _reset.returncode != 0:
            raise RuntimeError("git reset falhou; veja a saída acima")
    else:
        if REPO_DIR.exists():
            raise RuntimeError(
                f"{REPO_DIR} existe e não é um clone git; remova o diretório ou mude REPO_DIR"
            )
        _clone = run(
            ["git", "clone", "--branch", BRANCH, "--depth", "1", _repo_url, str(REPO_DIR)],
            Path("/tmp"),
            _token,
        )
        if _clone.returncode != 0:
            raise RuntimeError(
                "git clone falhou; se o repo é privado, configure GH_TOKEN nos Secrets do molab"
            )

    _sync = run(["uv", "sync", "--group", "ml", "--locked"], REPO_DIR, _token)
    if _sync.returncode != 0:
        raise RuntimeError("uv sync falhou; veja a saída acima")

    _index = Path(os.environ.get("BRESSAY_INDEX", str(REPO_DIR / "data/bressay-index.jsonl")))
    _root = Path(os.environ.get("BRESSAY_ROOT", str(REPO_DIR / "data/bressay")))
    if not (_index.is_file() and (_root / "data").is_dir()):
        if not FETCH_DATA:
            raise RuntimeError(
                "dataset ausente e BRESSAY_FETCH_DATA=0; defina BRESSAY_INDEX/BRESSAY_ROOT"
            )
        _archive = os.environ.get("BRESSAY_ARCHIVE")
        _cmd = [str(REPO_DIR / ".venv/bin/python"), "-m", "htrbench", "data", "fetch"]
        _cmd.extend(["--config", "configs/dataset.yaml"])
        if _archive:
            _cmd.extend(["--archive", _archive])
        _fetch = run(_cmd, REPO_DIR, _token)
        if _fetch.returncode != 0:
            raise RuntimeError(
                "dataset ausente; use BRESSAY_ARCHIVE ou aponte BRESSAY_INDEX/BRESSAY_ROOT"
            )

    _hf = REPO_DIR / ".venv/bin/hf"
    if not _hf.is_file():
        _hf = REPO_DIR / ".venv/bin/huggingface-cli"
    if not _hf.is_file():
        raise RuntimeError("CLI do Hugging Face não encontrado no venv; rode uv sync --group ml")
    _download = run([str(_hf), "download", CHECKPOINT], REPO_DIR, _token)
    if _download.returncode != 0:
        raise RuntimeError("download do checkpoint falhou; veja a saída acima")

    _gpu = run(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
        REPO_DIR,
        _token,
    )
    if _gpu.returncode != 0:
        print("GPU não anexada. Anexe a RTX Pro 6000 no botão de specs e reexecute o setup.")

    print(f"repo={REPO_DIR}")
    print(f"index={_index}")
    print(f"root={_root}")
    print(f"checkpoint={CHECKPOINT}")
    print("ambiente pronto; clique em **2. Rodar smoke**.")


@app.cell
def benchmark_button(mo):
    bench = mo.ui.run_button(label="2. Rodar smoke de 20 imagens na GPU")
    bench  # noqa: B018
    return (bench,)


@app.cell
def run_smoke(
    CHECKPOINT,
    OUTPUT_DIR,
    Path,
    REPO_DIR,
    SAMPLES,
    bench,
    json,
    mo,
    os,
    redact,
    subprocess,
    sys,
    time,
):
    mo.stop(not bench.value, mo.md("Clique em **2. Rodar smoke** depois do setup."))

    _repo = REPO_DIR
    if not (_repo / ".venv/bin/python").is_file():
        mo.stop(True, mo.md("Rode o **1. Preparar ambiente** primeiro."))

    _gpu = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
        cwd=_repo,
        capture_output=True,
        text=True,
    )
    mo.stop(_gpu.returncode != 0, mo.md("GPU não anexada: use o botão de specs do molab."))

    _token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN") or ""
    _index = Path(os.environ.get("BRESSAY_INDEX", str(_repo / "data/bressay-index.jsonl")))
    _root = Path(os.environ.get("BRESSAY_ROOT", str(_repo / "data/bressay")))
    mo.stop(
        not _index.is_file() or not (_root / "data").is_dir(),
        mo.md("Dataset ausente: rode o **1. Preparar ambiente**."),
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    _cmd = [
        str(_repo / ".venv/bin/python"),
        "-m",
        "htrbench",
        "benchmark",
        "--index",
        str(_index),
        "--root",
        str(_root),
        "--output",
        str(OUTPUT_DIR),
        "--model",
        "qwen",
        "--level",
        "lines",
        "--samples",
        str(SAMPLES),
        "--seed",
        "42",
        "--device",
        "gpu",
        "--cost-config",
        "configs/custo.yaml",
        "--prompt",
        "faithful",
        "--resolution",
        "default",
        "--checkpoint",
        CHECKPOINT,
    ]
    _start = time.perf_counter()
    _proc = subprocess.run(_cmd, cwd=_repo, capture_output=True, text=True)
    _elapsed = time.perf_counter() - _start

    if _proc.stdout:
        print(redact(_proc.stdout, _token))
    if _proc.stderr:
        print(redact(_proc.stderr, _token), file=sys.stderr)
    print(f"elapsed_seconds={_elapsed:.2f}")

    _manifest_path = OUTPUT_DIR / "manifest.json"
    mo.stop(
        not _manifest_path.is_file(),
        mo.md("FAIL: manifest.json não foi escrito"),
    )
    _manifest = json.loads(_manifest_path.read_text(encoding="utf-8"))
    print(json.dumps(_manifest, ensure_ascii=False, indent=2))

    _counts = _manifest.get("counts", {})
    _expected = {"total": SAMPLES, "ok": SAMPLES, "errors": 0}
    _passed = _proc.returncode == 0 and _elapsed < 300 and _counts == _expected
    print(
        f"{'PASS' if _passed else 'FAIL'} counts={_counts} elapsed={_elapsed:.2f}s threshold=300s"
    )

    _parquet = OUTPUT_DIR / "predictions.parquet"
    if _parquet.is_file():
        _summary_code = (
            "import json, sys\n"
            "import pyarrow.parquet as pq\n"
            "table = pq.read_table(sys.argv[1])\n"
            "print(json.dumps({'rows': table.num_rows, "
            "'status': sorted(set(table.column('status').to_pylist()))}))\n"
        )
        _summary = subprocess.run(
            [str(_repo / ".venv/bin/python"), "-c", _summary_code, str(_parquet)],
            cwd=_repo,
            capture_output=True,
            text=True,
        )
        print(redact(_summary.stdout, _token))

    print("Cole a saída desta célula e o manifest.json no PR #33.")


if __name__ == "__main__":
    app.run()
