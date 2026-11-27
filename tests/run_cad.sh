#!/usr/bin/env bash
# CAD-guided inspection: build the C++ program, run both implementations and
# the OpenCV baseline on the same synthetic captures, and compare
# (1) Python with C++ and (2) both with the stored expected values.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p build results

if pkg-config --exists opencv4 2>/dev/null; then
  OPENCV_FLAGS="$(pkg-config --cflags --libs opencv4)"
else
  OPENCV_FLAGS="-I/usr/include/opencv4 -lopencv_imgcodecs -lopencv_calib3d -lopencv_imgproc -lopencv_core"
fi
# shellcheck disable=SC2086
g++ -std=c++17 -O2 -Wall cpp/cad_inspect.cpp -o build/cad_inspect $OPENCV_FLAGS

FIX=fixtures/cad/inspection.json
(cd python && python3 cad_inspect.py "../$FIX" ../results/cad_python.json) > results/cad_python.txt 2> results/cad_python_timing.txt
./build/cad_inspect "$FIX" results/cad_cpp.json > results/cad_cpp.txt 2> results/cad_cpp_timing.txt

python3 tests/test_comparator.py tests/expected_cad_values.json
python3 tests/compare_cad.py results/cad_python.json results/cad_cpp.json tests/expected_cad_values.json "$FIX"
{
  echo "revision: $(git rev-parse HEAD 2>/dev/null || echo unknown)$(git diff --quiet 2>/dev/null || echo ' (with local changes)')"
  echo "status checks (expected ACCEPT or expected rejection): $(grep -c '^status_check\..* | MATCH$' results/cad_cpp.txt) match, $(grep -c '^status_check\..* | MISMATCH$' results/cad_cpp.txt || true) mismatch"
  echo "value checks: $(grep -c '^value_check\..* | MATCH$' results/cad_cpp.txt) match, $(grep -c '^value_check\..* | MISMATCH$' results/cad_cpp.txt || true) mismatch"
  grep '^summary' results/cad_cpp.txt
  echo "timing on THIS machine (not the target hardware):"
  sed 's/^/  C++    /' results/cad_cpp_timing.txt
  sed 's/^/  Python /' results/cad_python_timing.txt
} | tee results/cad_summary.txt
echo "CAD-GUIDED INSPECTION TESTS: PASS"
