#!/usr/bin/env bash
# One command: process one representative inspection with an accelerator backend
# and report which operations ran on the accelerator.
#
#   tests/run_accel.sh                           runs with JAX on whatever device JAX finds
#   tests/run_accel.sh --backend torch           runs with PyTorch / TorchTPU on whatever device PyTorch finds
#   tests/run_accel.sh --require                 exit code 3 if no operation ran on an accelerator (GPU, MPS or TPU)
#   tests/run_accel.sh --backend torch --require same requirement with PyTorch / TorchTPU
#
# The result values must agree with the stored expected values.
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p results
BACKEND="jax"
EXTRA=""
while [ $# -gt 0 ]; do
  case "$1" in
    --backend) BACKEND="${2:?missing backend name}"; shift 2 ;;
    --backend=*) BACKEND="${1#*=}"; shift ;;
    --require|--require-accelerator) EXTRA="--require-accelerator"; shift ;;
    *) echo "unknown option $1 (expected --backend jax|torch or --require)"; exit 2 ;;
  esac
done
python3 python/cad_inspect.py fixtures/cad/inspection.json results/cad_accel.json \
  --accel "$BACKEND" --scene flat --ops-report results/accel_ops.json $EXTRA > results/cad_accel.txt
code=$?
if [ "$code" = 4 ]; then echo "ACCELERATOR PATH ($BACKEND): NOT RUN ($BACKEND is not installed)"; exit 4; fi
python3 - <<'PY' || exit 1
import json
import math
e = json.load(open("tests/expected_cad_values.json"))["results"]
a = json.load(open("results/cad_accel.json"))["results"]
limit = json.load(open("fixtures/cad/inspection.json"))["cross_language_limit_mm"]
bad, worst = 0, 0.0
for k, r in a.items():
    x = e[k]
    if r["status"] != x["status"] or (r["value"] is None) != (x["value"] is None):
        bad += 1
        print("PROBLEM:", k, r, "expected", x)
    elif r["value"] is not None:
        if not math.isfinite(r["value"]):
            bad += 1
        else:
            worst = max(worst, abs(r["value"] - x["value"]))
print(f"results compared with the expected results (value and status): {len(a)}, largest difference {worst:.2e} mm (limit {limit})")
raise SystemExit(1 if bad or worst > limit or not a else 0)
PY
grep '^summary' results/cad_accel.txt
if [ "$code" = 3 ]; then echo "ACCELERATOR PATH ($BACKEND): results correct, but NO operation ran on an accelerator"; exit 3; fi
[ "$code" = 0 ] || exit "$code"
echo "ACCELERATOR PATH ($BACKEND): PASS (see the operation table above for where each operation ran)"
