#!/usr/bin/env bash
# Numerical tests: build the C++ program, run both implementations on the
# shared fixtures, and compare (1) Python with C++ and (2) both with the
# expected output that is stored in the repository.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p build results

if pkg-config --exists opencv4 2>/dev/null; then
  OPENCV_FLAGS="$(pkg-config --cflags --libs opencv4)"
else
  OPENCV_FLAGS="-I/usr/include/opencv4 -lopencv_calib3d -lopencv_imgproc -lopencv_core"
fi
# shellcheck disable=SC2086
g++ -std=c++17 -O2 -Wall cpp/cv_measure.cpp -o build/cv_measure $OPENCV_FLAGS

python3 python/cv_measure.py fixtures/measurements.json > results/python.txt
./build/cv_measure fixtures/measurements.json > results/cpp.txt

diff results/python.txt results/cpp.txt
diff results/python.txt tests/expected_output.txt

{
  echo "revision: $(git rev-parse HEAD 2>/dev/null || echo unknown)$(git diff --quiet 2>/dev/null || echo ' (with local changes)')"
  echo "python: $(python3 -c 'import sys, cv2, numpy; print(sys.version.split()[0], "opencv", cv2.__version__, "numpy", numpy.__version__)')"
  echo "c++: $(g++ --version | head -1), opencv $(pkg-config --modversion opencv4 2>/dev/null || echo 'version from system headers')"
  echo "lines: $(wc -l < results/python.txt)"
  echo "failure-case lines: $(grep -c FAIL results/python.txt)"
  echo "expected-value checks (T6): $(grep -c '^T6\..* | MATCH$' results/python.txt) (mismatches: $(grep -c '^T6\..* | MISMATCH$' results/python.txt || true))"
  echo "review cases, value and status (T7): $(grep -c '^T7\..* | MATCH | ' results/python.txt) (mismatches: $(grep -c '^T7\..* | MISMATCH | ' results/python.txt || true))"
  echo "python == c++: yes"
  echo "output == tests/expected_output.txt: yes"
} | tee results/numerical_summary.txt
echo "NUMERICAL TESTS: PASS"
