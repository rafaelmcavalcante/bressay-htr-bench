#!/usr/bin/env bash
# Create the isolated PaddleOCR environment (issue #47).
#
# The main .venv keeps numpy>=2.4.6 and opencv-python-headless; paddleocr's
# paddlex needs numpy<2.4 and opencv-contrib-python, so paddle never joins the
# main environment. CPU and GPU share this environment and differ only in the
# Paddle wheel selected below.
#
# Overrides:
#   HTRBENCH_PADDLE_VENV             venv directory (default: <repo>/.venv-paddle)
#   HTRBENCH_PADDLE_REQUIREMENTS     common requirements (default: envs/paddle/requirements.txt)
#   HTRBENCH_PADDLE_REPO             repository to install editable (default: repo root)
#   HTRBENCH_PADDLE_PYTHON_VERSION   interpreter version (default: 3.11)
#   HTRBENCH_PADDLE_VARIANT          auto (default) | cpu | gpu
#   HTRBENCH_PADDLE_PADDLE_INDEX     override the paddle package index URL
#   HTRBENCH_PADDLE_PADDLE_PACKAGE   override the paddle package specifier

set -euo pipefail

# Fail before touching any external binary: the no-uv test runs with an empty
# PATH and must see the missing-uv message, not "dirname: command not found".
if ! command -v uv >/dev/null 2>&1; then
  echo "setup_paddle_env: 'uv' not found on PATH; install uv before preparing the paddle env" >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_REPO="$(cd "${SCRIPT_DIR}/.." && pwd)"

VENV="${HTRBENCH_PADDLE_VENV:-${DEFAULT_REPO}/.venv-paddle}"
REQUIREMENTS="${HTRBENCH_PADDLE_REQUIREMENTS:-${DEFAULT_REPO}/envs/paddle/requirements.txt}"
TRAINING_REQUIREMENTS="${HTRBENCH_PADDLE_TRAINING_REQUIREMENTS:-$(dirname "${REQUIREMENTS}")/training-requirements.txt}"
REPO="${HTRBENCH_PADDLE_REPO:-${DEFAULT_REPO}}"
PYTHON_VERSION="${HTRBENCH_PADDLE_PYTHON_VERSION:-3.11}"
VARIANT="${HTRBENCH_PADDLE_VARIANT:-auto}"

case "${VARIANT}" in
  auto)
    if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
      VARIANT="gpu"
    else
      VARIANT="cpu"
    fi
    ;;
  cpu | gpu) ;;
  *)
    echo "setup_paddle_env: unknown HTRBENCH_PADDLE_VARIANT '${VARIANT}'; expected auto, cpu or gpu" >&2
    exit 1
    ;;
esac

if [ "${VARIANT}" = "gpu" ]; then
  # cu129 is the first stable Paddle index with Blackwell (sm_120) kernels.
  DEFAULT_PADDLE_INDEX="https://www.paddlepaddle.org.cn/packages/stable/cu129/"
  DEFAULT_PADDLE_PACKAGE="paddlepaddle-gpu==3.2.1"
else
  DEFAULT_PADDLE_INDEX="https://www.paddlepaddle.org.cn/packages/stable/cpu/"
  DEFAULT_PADDLE_PACKAGE="paddlepaddle==3.2.1"
fi

PADDLE_INDEX="${HTRBENCH_PADDLE_PADDLE_INDEX:-${DEFAULT_PADDLE_INDEX}}"
PADDLE_PACKAGE="${HTRBENCH_PADDLE_PADDLE_PACKAGE:-${DEFAULT_PADDLE_PACKAGE}}"

uv venv --python "${PYTHON_VERSION}" "${VENV}"
uv pip install --python "${VENV}/bin/python" -r "${REQUIREMENTS}"
if [ -f "${TRAINING_REQUIREMENTS}" ]; then
  # --no-deps keeps albumentations from pulling opencv-python-headless over the
  # pinned opencv-contrib-python; the closure is listed in the file.
  uv pip install --python "${VENV}/bin/python" --no-deps -r "${TRAINING_REQUIREMENTS}"
fi
uv pip install --python "${VENV}/bin/python" --index-url "${PADDLE_INDEX}" "${PADDLE_PACKAGE}"
if [ "${VARIANT}" = "gpu" ]; then
  # paddlepaddle-gpu (cu129) pulls nvidia-nccl-cu12, which installs the same
  # nvidia/nccl/lib/libnccl.so.2 path as torch's nvidia-nccl-cu13 and shadows
  # the newer ncclCommResume symbol torch needs. Reinstall torch's NCCL last
  # so a GPU sandbox imports both torch (transformers engine) and paddle.
  uv pip install --python "${VENV}/bin/python" -r "${REQUIREMENTS}" \
    --reinstall-package nvidia-nccl-cu13
fi
uv pip install --python "${VENV}/bin/python" --no-deps -e "${REPO}"

echo "setup_paddle_env: isolated paddle environment ready at ${VENV} (${VARIANT})"
