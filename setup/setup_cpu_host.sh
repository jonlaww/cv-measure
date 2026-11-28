#!/usr/bin/env bash
# Reproducible setup of the CPU host (Ubuntu 24.04): Python, C++, OpenCV, Lean 4.
# CI runs this same script on a fresh virtual machine.
#
#   setup/setup_cpu_host.sh                 core pipeline (CPU only)
#   setup/setup_cpu_host.sh --with-accel    also the optional JAX accelerator path
#   setup/setup_cpu_host.sh --with-torch    also the optional PyTorch accelerator path (CPU wheel)
#   setup/setup_cpu_host.sh --with-mcp      also the optional MCP server (mcp_server/)
#   setup/setup_cpu_host.sh --no-lean       skip elan and the mathlib download
#
# After it: `source .venv/bin/activate` and add ~/.elan/bin to PATH.
set -euo pipefail
cd "$(dirname "$0")/.."
WITH_ACCEL=0; WITH_TORCH=0; WITH_LEAN=1; WITH_MCP=0
for a in "$@"; do
  case "$a" in
    --with-accel) WITH_ACCEL=1 ;;
    --with-torch) WITH_TORCH=1 ;;
    --with-mcp) WITH_MCP=1 ;;
    --no-lean) WITH_LEAN=0 ;;
    *) echo "unknown option $a"; exit 2 ;;
  esac
done
SUDO=""; [ "$(id -u)" -ne 0 ] && SUDO="sudo"

echo "== system packages: compiler and OpenCV C++ =="
$SUDO apt-get update
$SUDO apt-get install -y --no-install-recommends g++ pkg-config libopencv-dev git curl ca-certificates python3-venv
pkg-config --modversion opencv4 | grep -q '^4\.6\.' || { echo "OpenCV C++ is not 4.6.x: $(pkg-config --modversion opencv4)"; exit 1; }

echo "== Python environment (pinned in requirements.txt) =="
PYV="$(python3 -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
[ "$PYV" = "3.13" ] || echo "WARNING: python3 is $PYV. The pinned packages were tested with Python 3.13 only."
python3 -m venv .venv
.venv/bin/python -m pip install --quiet --upgrade pip
.venv/bin/python -m pip install --quiet -r requirements.txt
if [ "$WITH_ACCEL" = 1 ]; then
  .venv/bin/python -m pip install --quiet -r requirements-accel.txt
fi
if [ "$WITH_TORCH" = 1 ]; then
  .venv/bin/python -m pip install --quiet -r requirements-torch.txt --extra-index-url https://download.pytorch.org/whl/cpu
fi
if [ "$WITH_MCP" = 1 ]; then
  .venv/bin/python -m pip install --quiet -r requirements-mcp.txt
fi

if [ "$WITH_LEAN" = 1 ]; then
  echo "== Lean 4 (version from lean/lean-toolchain) and prebuilt mathlib =="
  if ! command -v elan >/dev/null 2>&1 && [ ! -x "$HOME/.elan/bin/elan" ]; then
    curl -sSfL https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh | sh -s -- -y --default-toolchain none
  fi
  export PATH="$HOME/.elan/bin:$PATH"
  (cd lean && lake exe cache get)
fi

echo "== record of this host =="
.venv/bin/python tools/record_environment.py --label "$(hostname)" --no-write
echo "setup complete"
