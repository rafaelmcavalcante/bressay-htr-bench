#!/usr/bin/env bash
# Create the isolated PaddleOCR environment (issue #47).
#
# The main .venv keeps numpy>=2.4.6 and opencv-python-headless; paddleocr's
# paddlex needs numpy<2.4 and opencv-contrib-python, so paddle never joins the
# main environment. CPU and GPU both run from this venv.
#
# Overrides:
#   HTRBENCH_PADDLE_VENV             venv directory (default: <repo>/.venv-paddle)
#   HTRBENCH_PADDLE_REQUIREMENTS     requirements file (default: envs/paddle/requirements.txt)
#   HTRBENCH_PADDLE_REPO             repository to install editable (default: repo root)
#   HTRBENCH_PADDLE_PYTHON_VERSION   interpreter version (default: 3.11)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_REPO="$(cd "${SCRIPT_DIR}/.." && pwd)"

VENV="${HTRBENCH_PADDLE_VENV:-${DEFAULT_REPO}/.venv-paddle}"
REQUIREMENTS="${HTRBENCH_PADDLE_REQUIREMENTS:-${DEFAULT_REPO}/envs/paddle/requirements.txt}"
REPO="${HTRBENCH_PADDLE_REPO:-${DEFAULT_REPO}}"
PYTHON_VERSION="${HTRBENCH_PADDLE_PYTHON_VERSION:-3.11}"

if ! command -v uv >/dev/null 2>&1; then
  echo "setup_paddle_env: 'uv' not found on PATH; install uv before preparing the paddle env" >&2
  exit 1
fi

uv venv --python "${PYTHON_VERSION}" "${VENV}"
uv pip install --python "${VENV}/bin/python" -r "${REQUIREMENTS}"
uv pip install --python "${VENV}/bin/python" --no-deps -e "${REPO}"

echo "setup_paddle_env: isolated paddle environment ready at ${VENV}"
