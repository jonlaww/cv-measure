#!/usr/bin/env bash
# Setup of a Google Cloud VM or accelerator host for the Python part of this
# repository and the MCP server. Supports Cloud TPU VMs (v5e, v5p, v6e, TPU7x),
# NVIDIA CUDA GPUs, AMD ROCm GPUs, Apple Silicon (MPS), and CPU-only VMs.
#
#   setup/setup_google_host.sh --tpu         TPU VM with JAX ("jax[tpu]")
#   setup/setup_google_host.sh --tpu-torch   TPU VM with PyTorch + TorchTPU (torch_tpu)
#   setup/setup_google_host.sh --tpu-all     TPU VM with both JAX TPU and TorchTPU
#   setup/setup_google_host.sh --cuda13      Linux NVIDIA GPU VM (CUDA 13, driver >= 580): JAX + PyTorch
#   setup/setup_google_host.sh --cuda12      Linux NVIDIA GPU VM (CUDA 12, driver >= 525): JAX + PyTorch
#   setup/setup_google_host.sh --rocm        Linux AMD ROCm GPU host: PyTorch ROCm
#   setup/setup_google_host.sh --torch       VM / macOS host without TPU/CUDA: PyTorch (CPU or Apple MPS)
#   setup/setup_google_host.sh               VM without accelerator: JAX for CPU (default)
#   setup/setup_google_host.sh --system-python   do not bootstrap Python 3.13 with uv on older Ubuntu images
#
# Why uv is used when system python3 != 3.13:
#   Managed Cloud TPU v5e/v6e images (ubuntu-accel-2204-amd64-tpu-v5e-v5p-v6e)
#   ship Ubuntu 22.04 with Python 3.10, which silently caps JAX at 0.6.2 and
#   cannot install modern TorchTPU / PyTorch wheels (Python >= 3.11, pinned on
#   3.13). Bootstrapping Python 3.13 via uv installs current libtpu / TorchTPU
#   wheels cleanly without altering system Python.
#
# What it does NOT install: the C++ compiler and Lean (see setup/setup_cpu_host.sh).
set -euo pipefail
cd "$(dirname "$0")/.."

MODE="jax-cpu"
USE_UV=1
for a in "$@"; do
  case "$a" in
    --tpu|--tpu-jax) MODE="tpu-jax" ;;
    --tpu-torch) MODE="tpu-torch" ;;
    --tpu-all) MODE="tpu-all" ;;
    --gpu|--cuda13) MODE="cuda13" ;;
    --cuda12) MODE="cuda12" ;;
    --rocm) MODE="rocm" ;;
    --torch) MODE="torch-host" ;;
    --cpu) MODE="jax-cpu" ;;
    --system-python) USE_UV=0 ;;
    *) echo "unknown option $a"; exit 2 ;;
  esac
done

SUDO=""; [ "$(id -u)" -ne 0 ] && command -v sudo >/dev/null 2>&1 && SUDO="sudo"

HOST_PYV="$(python3 -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null || echo none)"
CREATED_VENV=0
if [ "$HOST_PYV" != "3.13" ] && [ "$USE_UV" = 1 ]; then
  if ! command -v uv >/dev/null 2>&1 && [ ! -x "$HOME/.local/bin/uv" ] && [ ! -x "$HOME/.cargo/bin/uv" ]; then
    command -v curl >/dev/null 2>&1 || { $SUDO apt-get update && $SUDO apt-get install -y --no-install-recommends curl ca-certificates git; }
    echo "== Bootstrapping uv to provision Python 3.13 (system python3 is $HOST_PYV) =="
    curl -LsSf https://astral.sh/uv/install.sh | sh || true
  fi
  export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
  if command -v uv >/dev/null 2>&1; then
    uv venv --python 3.13 .venv --seed && CREATED_VENV=1
  fi
fi

if [ "$CREATED_VENV" = 0 ]; then
  python3 -m venv .venv 2>/dev/null || {
    $SUDO apt-get update && $SUDO apt-get install -y --no-install-recommends python3-venv python3-pip git && python3 -m venv .venv
  }
fi

PY=.venv/bin/python
$PY -m pip install --quiet --upgrade pip

PYV="$($PY -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
if [ "$PYV" = "3.13" ]; then
  $PY -m pip install --quiet -r requirements.txt -r requirements-mcp.txt
else
  echo "Python $PYV: the pinned versions in requirements.txt target Python 3.13; pip will select compatible versions."
  $PY -m pip install --quiet numpy opencv-python-headless mcp
fi

INSTALL_JAX=0
INSTALL_TORCH=0
REQUIRE_ACCEL=0
NEXT_BACKEND="jax"

case "$MODE" in
  tpu-jax)
    INSTALL_JAX=1; REQUIRE_ACCEL=1; NEXT_BACKEND="jax"
    $PY -m pip install --quiet --upgrade "jax[tpu]"
    ;;
  tpu-torch)
    INSTALL_TORCH=1; REQUIRE_ACCEL=1; NEXT_BACKEND="torch"
    # Official TorchTPU install (Google/Meta, replaces deprecated torch_xla; requires Python >= 3.11)
    $PY -m pip install --quiet --upgrade torch torch_tpu --extra-index-url https://download.pytorch.org/whl/cpu
    ;;
  tpu-all)
    INSTALL_JAX=1; INSTALL_TORCH=1; REQUIRE_ACCEL=1; NEXT_BACKEND="torch"
    $PY -m pip install --quiet --upgrade "jax[tpu]"
    $PY -m pip install --quiet --upgrade torch torch_tpu --extra-index-url https://download.pytorch.org/whl/cpu
    ;;
  cuda13)
    INSTALL_JAX=1; INSTALL_TORCH=1; REQUIRE_ACCEL=1; NEXT_BACKEND="torch"
    $PY -m pip install --quiet --upgrade "jax[cuda13]" torch
    ;;
  cuda12)
    INSTALL_JAX=1; INSTALL_TORCH=1; REQUIRE_ACCEL=1; NEXT_BACKEND="torch"
    $PY -m pip install --quiet --upgrade "jax[cuda12]"
    $PY -m pip install --quiet --upgrade torch --index-url https://download.pytorch.org/whl/cu128
    ;;
  rocm)
    INSTALL_TORCH=1; REQUIRE_ACCEL=1; NEXT_BACKEND="torch"
    $PY -m pip install --quiet --upgrade torch --index-url https://download.pytorch.org/whl/rocm6.4
    ;;
  torch-host)
    INSTALL_TORCH=1; NEXT_BACKEND="torch"
    if [ "$(uname -s)" = "Darwin" ]; then
      $PY -m pip install --quiet -r requirements-torch.txt
    else
      $PY -m pip install --quiet -r requirements-torch.txt --extra-index-url https://download.pytorch.org/whl/cpu
    fi
    ;;
  jax-cpu)
    INSTALL_JAX=1; NEXT_BACKEND="jax"
    if [ "$PYV" = "3.13" ]; then
      $PY -m pip install --quiet -r requirements-accel.txt
    else
      $PY -m pip install --quiet jax
    fi
    ;;
esac

if [ "$INSTALL_JAX" = 1 ]; then
  echo "== JAX device (isolated process) =="
  $PY -c "import jax; d = jax.devices(); print('JAX', jax.__version__, len(d), 'device(s):', d[0].platform, d[0].device_kind)"
fi
if [ "$INSTALL_TORCH" = 1 ]; then
  echo "== PyTorch / TorchTPU device (isolated process) =="
  $PY -c "import sys; sys.path.insert(0, 'python'); import accel; d = accel.probe_torch_device(); print('PyTorch', d['torch_version'], 'torch_tpu=' + str(d['torch_tpu_version']), d['device_count'], 'device(s):', d['platform'], d['device_kind'])"
fi

echo "== numerical checks (each output line compared with tests/expected_output.txt) =="
$PY python/cv_measure.py fixtures/measurements.json > /tmp/cv_measure_out.txt
diff /tmp/cv_measure_out.txt tests/expected_output.txt > /tmp/cv_measure_diff.txt \
  && echo "identical: $(wc -l < /tmp/cv_measure_out.txt | tr -d ' ') lines" \
  || { echo "DIFFERENT from the expected output with these package versions:"; head -20 /tmp/cv_measure_diff.txt; exit 1; }

REQ_FLAG=""
[ "$REQUIRE_ACCEL" = 1 ] && REQ_FLAG=" --require-accelerator"
echo "Setup complete. Next:  source .venv/bin/activate && tests/run_mcp.sh --backend ${NEXT_BACKEND}${REQ_FLAG}"
