#!/usr/bin/env bash
# One command: process one representative inspection with the accelerator path
# and report which operations ran on the accelerator.
#
#   tests/run_accel.sh              runs with JAX on whatever device JAX finds
#   tests/run_accel.sh --require    exit code 3 if no operation ran on a GPU or TPU
#
# The result values must agree with the stored expected values.
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p results
EXTRA=""; [ "${1:-}" = "--require" ] && EXTRA="--require-accelerator"
python3 python/cad_inspect.py fixtures/cad/inspection.json results/cad_accel.json \
  --accel jax --scene flat --ops-report results/accel_ops.json $EXTRA > results/cad_accel.txt
code=$?
if [ "$code" = 4 ]; then echo "ACCELERATOR PATH: NOT RUN (JAX is not installed)"; exit 4; fi
python3 - <<'PY' || exit 1
import json
e = json.load(open("tests/expected_cad_values.json"))["values"]
a = json.load(open("results/cad_accel.json"))["values"]
limit = json.load(open("fixtures/cad/inspection.json"))["cross_language_limit_mm"]
d = max(abs(a[k] - e[k]) for k in a)
print(f"values compared with the expected values: {len(a)}, largest difference {d:.2e} mm (limit {limit})")
raise SystemExit(1 if d > limit else 0)
PY
grep '^summary' results/cad_accel.txt
if [ "$code" = 3 ]; then echo "ACCELERATOR PATH: results correct, but NO operation ran on a GPU or TPU"; exit 3; fi
[ "$code" = 0 ] || exit "$code"
echo "ACCELERATOR PATH: PASS (see the operation table above for where each operation ran)"
