# cv-measure

Computer vision measurement functions for solid surfaces and physical objects,
with a built-in error checker. Equivalent implementations in Python and C++
(OpenCV), and Lean 4 proofs of the main formulas.

| Directory | Content |
| --- | --- |
| `python/cv_measure.py` | Python implementation and built-in tests |
| `cpp/cv_measure.cpp` | C++17 implementation and built-in tests (same function names) |
| `lean/` | Lean 4 project `CvMeasure`: specifications and proofs |
| `mcp_server/server.py`, `mcp_server/client_check.py` | MCP server (lets an agent or a script call the tools of this repository) and a client that tests it |
| `docs/GOOGLE_SETUP.md`, `notebooks/colab_tpu_check.ipynb`, `setup/setup_google_host.sh` | Use and test on Colab, a Cloud TPU VM and Antigravity |
| `python/cad_inspect.py`, `cpp/cad_inspect.cpp` | Optional CAD-guided inspection mode and the OpenCV baseline (same function names) |
| `fixtures/measurements.json` | Shared synthetic inputs and expected values (read by both programs) |
| `fixtures/cad/` | Reference CAD model, cameras, 8 synthetic captures, and the empty real-capture comparison file |
| `fixtures/physical_plate_reference.json` | Independent reference measurements of the physical plate (empty: pending) |
| `tests/` | Test runners and the expected output |
| `tools/` | Fixture generator and physical validation |
| `python/accel.py` | Optional JAX and PyTorch (`TorchTPU` / CUDA / ROCm / MPS) backends for the two tensor operations of the CAD-guided mode |
| `setup/setup_cpu_host.sh` | Reproducible setup of the CPU host (also used by CI) |
| `env/records/` | Recorded hardware and dependency versions of each host |
| `benchmarks/` | Benchmark results of each host |
| `docs/3PT_PORT_ASSESSMENT.md` | Access check for the original 3PT model, and where its operations would run |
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
| Python | 3.13 | CI workflow (`uv` bootstrap on older TPU VM images) |
| NumPy | 2.5.3 | `requirements.txt` |
| OpenCV (Python) | opencv-python-headless 5.0.0.93 | `requirements.txt` |
| JAX (optional) | 0.12.1 (CPU; `jax[tpu]` / `jax[cuda13]` / `jax[cuda12]` on accelerators) | `requirements-accel.txt` |
| PyTorch (optional) | 2.15.0 (CPU / CUDA / ROCm / MPS; plus `torch_tpu` on Cloud TPU) | `requirements-torch.txt` |
| OpenCV (C++) | 4.6.x, package `libopencv-dev` of Ubuntu 24.04 | CI workflow |
| Lean | `leanprover/lean4:v4.36.0` | `lean/lean-toolchain` |
| mathlib | tag `v4.36.0`, commit `fc4f59e577feb1a4956671bc04ac18aaaf8cd842` | `lean/lake-manifest.json` |

## Hardware and setup

The core 2D and 3D measurement pipeline needs a CPU host only: Python, C++,
OpenCV and Lean 4. An accelerator (for example a Google TPU through PyTorch
`TorchTPU` or JAX, an NVIDIA/AMD GPU, or Apple Metal MPS) is optional and is
used by one optional mode only (`python/cad_inspect.py --accel torch|jax`).

On the CPU host (Ubuntu 24.04, `python3` = Python 3.13):

```bash
setup/setup_cpu_host.sh                               # core: compiler, OpenCV C++ 4.6, .venv with pinned packages, elan, mathlib cache
setup/setup_cpu_host.sh --with-accel --with-torch     # also JAX and PyTorch for the optional accelerator paths
source .venv/bin/activate
export PATH="$HOME/.elan/bin:$PATH"
```

CI runs this same script on a fresh virtual machine.

## Run locally (the same commands as CI)

```bash
tests/run_numerical.sh      # 1.  build C++, run both programs on the shared fixtures, compare
tests/run_cad.sh            # 1b. CAD-guided inspection (3PT-inspired) and the OpenCV baseline, same captures
tests/run_mcp.sh            # 1c. MCP server: a real client calls each tool (stdio and HTTP API); needs requirements-mcp.txt
tests/run_lean.sh           # 2.  `lake build` in lean/ and the axiom audit
python3 tools/physical_validation.py    # 3. physical validation status
python3 tools/compare_methods.py
```

## Record the hardware, test the accelerator, benchmark

Run these on each host that you use, and commit the two files they write.
They record what the host actually has; nothing is assumed.

```bash
python3 tools/record_environment.py --label my-host    # writes env/records/my-host.json
tests/run_accel.sh --backend jax                       # one inspection via JAX; prints where each operation ran
tests/run_accel.sh --backend torch                     # one inspection via PyTorch / TorchTPU; prints where each operation ran
python3 tools/benchmark.py --label my-host             # writes benchmarks/my-host.json
```

On a host with access to a TPU or GPU (see `docs/GOOGLE_SETUP.md` for full matrix):

1. Run `setup/setup_google_host.sh --tpu-torch` (PyTorch `TorchTPU`),
   `--tpu` (JAX TPU), `--tpu-all` (both), `--cuda13`, `--cuda12`, `--rocm`, or
   `--torch` (CPU / macOS MPS).
2. `python3 tools/record_environment.py --label tpu-host --tpu-type "<type>" --tpu-memory-gb <n> --runtime "<image>"`.
   The record probes JAX and PyTorch in isolated child processes to read the
   device type, count and memory without holding single-process `libtpu` locks.
3. `tests/run_accel.sh --backend torch --require` (or `--backend jax --require`)
   has exit code 3 unless an operation ran on a TPU, GPU or MPS accelerator.
4. `python3 tools/benchmark.py --label tpu-host --transfer-cmd "<command that sends {files} to the accelerator>"`
   measures the cloud transfer time separately across available backends.

The benchmark reports cold start (a new process up to its first finished
inspection) separately from warm latency (median of repeated inspections in
one process). `benchmarks/dev-sandbox.json` is the development sandbox: 2 CPU
cores, no accelerator. No TPU has been used by this project yet. See
`docs/3PT_PORT_ASSESSMENT.md` for the access check of the original 3PT model:
it is not available, so the CAD-guided mode here is 3PT-inspired, not a port.

Each runner writes a summary with the Git revision to `results/` (not tracked).
Commit your changes before you run the tests, so the revision in the summary
identifies the exact source that produced the result.

To run one program by hand:

```bash
python3 python/cv_measure.py                              # built-in tests T0-T5
python3 python/cv_measure.py fixtures/measurements.json   # T0-T5, the fixture suite T6, the review cases T7 (value and status)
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

Each program runs the CAD-guided mode and the OpenCV baseline (threshold,
contours, homography from four fiducials) on the same captures and prints the
timing on standard error. The baseline with one view (`baseline_inspect`)
cannot show that a feature is in the fiducial plane: it returns
COLLECT_DIFFERENT_DATA unless you give a measured bound of the plane offset
(`plane_evidence`). `baseline_two_view` repeats the measurement in a second
calibrated view (`baseline_check_view`) and accepts only if the two values
agree. Agreement is evidence, not proof: see `VERIFICATION.md`.

The fixture file contains `expected_status` for each result. Each program
exits with code 1 if a decision status or an expected value is different.

To use real captures, write a file with the same structure as
`fixtures/cad/inspection.json`: `cad` (outline, holes, features with nominal
and tolerance), `scenes` with one entry for each capture set (`views`: image
file, `K`, `R`, `t` from your calibration, world to camera, images already
undistorted), `fiducials_mm`, `baseline_view`, `baseline_check_view`, and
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

## Use from an agent or a script (MCP server), and on Google systems

`mcp_server/server.py` gives 5 tools: `revision`, `environment`,
`run_numerical_checks`, `run_cad_inspection` and `measure`. Each measurement
comes back with value, units, uncertainty, decision status and reason.

```bash
python3 -m pip install -r requirements-mcp.txt     # or: setup/setup_cpu_host.sh --with-mcp
tests/run_mcp.sh                                   # a real client calls each tool: stdio, then HTTP on 127.0.0.1
python3 mcp_server/server.py --http                # HTTP API at http://127.0.0.1:8765/mcp (this machine only, no authentication)
```

Instructions for Colab (TPU runtime), a Cloud TPU VM with an SSH tunnel, and
Antigravity: `docs/GOOGLE_SETUP.md`. That file states what was tested and what
was not. On 2026-11-27 nothing in this repository was run on a real TPU.
