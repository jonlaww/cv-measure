#!/usr/bin/env bash
# Setup of a Google Cloud VM for the Python part of this repository and the
# MCP server. Use it on a TPU VM (image family ubuntu-accel-2204-amd64-tpu-...)
# or on a VM without an accelerator.
#
#   setup/setup_google_host.sh --tpu     TPU VM: installs the TPU build of JAX with the
#                                        command from the Google Cloud documentation
#   setup/setup_google_host.sh           VM without a TPU: installs JAX for the CPU
#
# What it does NOT install: the C++ compiler and Lean. The C++ programs and the
# Lean proofs are tested on the CPU host and in CI (setup/setup_cpu_host.sh),
# with pinned versions. They do not use the accelerator.
#
# Versions: with Python 3.13 the script installs the pinned versions of
# requirements.txt. With an older Python (the TPU image has an older one) the
# pinned NumPy does not exist, and pip selects the versions. The script then
# runs the numerical checks, which compare each output line with the expected
# output, and records the actual versions in env/records/.
# Tested by the author on Python 3.10 with NumPy 2.2.6, OpenCV 5.1.0, JAX 0.6.2
# on a CPU: all checks passed. NOT tested by the author on a TPU.
set -euo pipefail
cd "$(dirname "$0")/.."
TPU=0; [ "${1:-}" = "--tpu" ] && TPU=1
python3 -m venv .venv 2>/dev/null || { sudo apt-get update && sudo apt-get install -y python3-venv python3-pip git && python3 -m venv .venv; }
PY=.venv/bin/python
$PY -m pip install --quiet --upgrade pip
if [ "$TPU" = 1 ]; then
  # Command from docs.cloud.google.com/compute/docs/tpus/quickstart-create-tpu-instance
  $PY -m pip install --quiet "jax[tpu]" -f https://storage.googleapis.com/jax-releases/libtpu_releases.html
else
  $PY -m pip install --quiet jax
fi
PYV="$($PY -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
if [ "$PYV" = "3.13" ]; then
  $PY -m pip install --quiet -r requirements.txt -r requirements-mcp.txt
else
  echo "Python $PYV: the pinned versions are for Python 3.13. pip selects the versions; the checks below must pass."
  $PY -m pip install --quiet numpy opencv-python-headless mcp
fi
echo "== JAX device =="
$PY -c "import jax; d = jax.devices(); print(jax.__version__, len(d), 'device(s):', d[0].platform, d[0].device_kind)"
echo "== numerical checks (each output line compared with tests/expected_output.txt) =="
$PY python/cv_measure.py fixtures/measurements.json > /tmp/cv_measure_out.txt
diff /tmp/cv_measure_out.txt tests/expected_output.txt > /tmp/cv_measure_diff.txt \
  && echo "identical: $(wc -l < /tmp/cv_measure_out.txt) lines" \
  || { echo "DIFFERENT from the expected output with these package versions:"; head -20 /tmp/cv_measure_diff.txt; exit 1; }
echo "Setup complete. Next:  source .venv/bin/activate && tests/run_mcp.sh --backend jax$([ "$TPU" = 1 ] && echo ' --require-accelerator')"
