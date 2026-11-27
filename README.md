# cv-measure

Computer vision measurement functions for solid surfaces and physical objects,
with a built-in error checker. Equivalent implementations in Python and C++
(OpenCV), and Lean 4 proofs of the main formulas.

| Directory | Content |
| --- | --- |
| `python/cv_measure.py` | Python implementation and built-in tests |
| `cpp/cv_measure.cpp` | C++17 implementation and built-in tests (same function names) |
| `lean/` | Lean 4 project `CvMeasure`: specifications and proofs |
| `python/cad_inspect.py`, `cpp/cad_inspect.cpp` | Optional CAD-guided inspection mode and the OpenCV baseline (same function names) |
| `fixtures/measurements.json` | Shared synthetic inputs and expected values (read by both programs) |
| `fixtures/cad/` | Reference CAD model, cameras, 8 synthetic captures, and the empty real-capture comparison file |
| `fixtures/physical_plate_reference.json` | Independent reference measurements of the physical plate (empty: pending) |
| `tests/` | Test runners and the expected output |
| `tools/` | Fixture generator and physical validation |
| `.github/workflows/ci.yml` | Continuous integration |
| `VERIFICATION.md` | Results, each with the Git revision that produced it |

## Three kinds of evidence, reported separately

1. **Numerical tests.** The floating-point Python and C++ programs agree with
   each other and with the expected values on the test inputs.
2. **Lean proofs.** The formulas are correct for exact real coordinates, under
   the assumptions in each theorem. No executable code is formally verified.
3. **Physical validation.** The accuracy of a real capture and calibration
   against independent reference measurements. Status: PENDING.

## Pinned versions

| Item | Version | Where |
| --- | --- | --- |
| Python | 3.13 | CI workflow |
| NumPy | 2.5.3 | `requirements.txt` |
| OpenCV (Python) | opencv-python-headless 5.0.0.93 | `requirements.txt` |
| OpenCV (C++) | 4.6.x, package `libopencv-dev` of Ubuntu 24.04 | CI workflow |
| Lean | `leanprover/lean4:v4.36.0` | `lean/lean-toolchain` |
| mathlib | tag `v4.36.0`, commit `fc4f59e577feb1a4956671bc04ac18aaaf8cd842` | `lean/lake-manifest.json` |

## Run locally (the same commands as CI)

Ubuntu 24.04:

```bash
# dependencies
sudo apt-get update
sudo apt-get install -y --no-install-recommends g++ pkg-config libopencv-dev
python3 -m pip install -r requirements.txt

# 1. numerical tests: build C++, run both programs on the shared fixtures, compare
tests/run_numerical.sh

# 1b. CAD-guided inspection and the OpenCV baseline on the same captures
tests/run_cad.sh

# 2. Lean proofs
curl -sSfL https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh | sh -s -- -y --default-toolchain none
export PATH="$HOME/.elan/bin:$PATH"
(cd lean && lake exe cache get)     # prebuilt mathlib for the pinned revision
tests/run_lean.sh                   # runs `lake build` in lean/ and audits the axioms

# 3. physical validation status
python3 tools/physical_validation.py
python3 tools/compare_methods.py
```

Each runner writes a summary with the Git revision to `results/` (not tracked).
Commit your changes before you run the tests, so the revision in the summary
identifies the exact source that produced the result.

To run one program by hand:

```bash
python3 python/cv_measure.py                              # built-in tests T0-T5
python3 python/cv_measure.py fixtures/measurements.json   # T0-T5 and the fixture suite T6
g++ -std=c++17 -O2 cpp/cv_measure.cpp -o build/cv_measure $(pkg-config --cflags --libs opencv4)
./build/cv_measure fixtures/measurements.json
```

The exit code is 1 if an expected value of the fixture suite does not match.

To change the shared fixtures, edit `tools/make_fixtures.py`, run it, run both
programs, examine the differences, and then update `tests/expected_output.txt`
in the same commit.

## CAD-guided inspection mode (optional)

`cad_inspect` uses a reference CAD model to identify each rigid part, estimate
its pose from calibrated RGB or monochrome views, locate the measurement
regions, and measure each feature from the observed image edges. It reports
the as-built value, the nominal CAD value and the signed deviation, and it
flags features with insufficient visibility and poses that are ambiguous.

The stage structure follows 3PT (Kalra et al., "3D-Object Perception
Transformer", CVPR 2026): detection conditioned on the CAD model, object
generation from several views, and render-and-compare refinement on edges
with multi-view PnP and hypothesis scoring. This is NOT 3PT. It has no learned
model. The detector is a blob detector plus a chamfer search over rotations,
so it needs parts that separate from the background. 3PT works in clutter;
this does not.

The pose only locates the regions. The part plane comes from the agreement of
the views, and each dimension comes from observed edges. A pose is accurate to
some tenths of a millimetre; that is not sufficient for a 0.05 mm tolerance.

```bash
python3 python/cad_inspect.py fixtures/cad/inspection.json results/cad_python.json
build/cad_inspect fixtures/cad/inspection.json results/cad_cpp.json
```

Each program runs the CAD-guided mode and the OpenCV baseline (one view,
threshold, contours, homography from four fiducials) on the same captures and
prints the timing on standard error.

To use real captures, write a file with the same structure as
`fixtures/cad/inspection.json`: `cad` (outline, holes, features with nominal
and tolerance), `scenes` with one entry for each capture set (`views`: image
file, `K`, `R`, `t` from your calibration, world to camera, images already
undistorted), `fiducials_mm`, `baseline_view`, and
`calibration_rel_uncertainty`. Leave out `reference_synthetic`, `true_pose`
and `occluders`. To compare the two methods on real captures, enter the
independent reference dimensions, both results and the timing on the target
hardware in `fixtures/cad/physical_comparison.json` and run
`python3 tools/compare_methods.py`. Until then it reports `PENDING`.

Limits: planar parts (the top face only), bright part on a dark background,
at least 3 views for an object and 2 for a feature, no Lean proofs for this
mode. `InspectConfig.edge_blur_px` corrects a known bias of circular edges;
its default is for the synthetic captures, so measure it for your optics.

## Physical validation procedure

The synthetic fixtures cannot show that a camera setup is accurate. To validate
a capture and calibration against the stated tolerance (default 0.05 mm):

1. Measure the plate features in `fixtures/physical_plate_reference.json` with
   an instrument that is independent of the camera (CMM, micrometer, pin
   gauges, depth gauge). Record each value and its uncertainty. The reference
   uncertainty should be 1/4 of the tolerance or less.
2. Do not use these features for the scale reference or the camera calibration.
3. Capture the plate, measure the same features with this library, and record
   the measured values, their uncertainties, and the Git revision.
4. Run `python3 tools/physical_validation.py`. It reports the signed error of
   each feature and `MEETS TOLERANCE` or `DOES NOT MEET TOLERANCE`.

Until the reference values exist, the tool reports `PENDING`.

## Continuous integration

`.github/workflows/ci.yml` has two jobs on GitHub-hosted `ubuntu-24.04`
runners. Each job starts in a new virtual machine with a fresh checkout.

- `numerical`: installs the pinned dependencies, builds the C++ program, runs
  both implementations on the shared fixtures, compares them, and prints the
  physical validation status.
- `lean`: installs elan, downloads the prebuilt mathlib for the pinned
  revision, runs `lake build`, and audits the axioms.

Both jobs upload `results/` as an artifact named with the commit SHA.
