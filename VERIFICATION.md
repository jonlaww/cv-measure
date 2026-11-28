# Verification status

Three kinds of evidence are reported separately. Each result names the Git
revision of the source that produced it. Reproduce a result with
`git checkout <revision>` and the command in the same row.

All results below were produced at revision
`ef8f112ffa3db6297dab066c30150176c51d6845` in a development sandbox
(Ubuntu 24.04, 2 cores). Section 4 has the CI result.

## 1. Numerical tests — PASS

Command: `tests/run_numerical.sh`

| Item | Result |
| --- | --- |
| Revision | the commit that contains this file (review fixes after `09a434c`) |
| Python | 3.13.18, OpenCV 5.0.0, NumPy 2.5.3 |
| C++ | g++ 13.3.0, OpenCV 4.6.0 |
| Output lines, each program | 150 |
| Python output = C++ output | Yes |
| Output = `tests/expected_output.txt` | Yes |
| Expected-value checks of the fixture suite (T6) | 14 of 14 match |
| Review cases, value AND status (T7) | 17 of 17 match |
| Lines from failure cases (flagged as designed) | 24 |

What this establishes: the two floating-point implementations agree with each
other and with the expected values on synthetic inputs. It does not establish
correctness on other inputs, and it says nothing about a camera.

## 2. Lean proofs — PASS

Command: `tests/run_lean.sh` (runs `lake build` in `lean/`)

| Item | Result |
| --- | --- |
| Revision | the commit that contains this file (review fixes after `09a434c`) |
| Lean | 4.36.0 |
| mathlib | `v4.36.0`, commit `fc4f59e577feb1a4956671bc04ac18aaaf8cd842` |
| Theorems | 44, in 6 files |
| `sorry` or `axiom` in the source | None |
| Audited headline theorems | 22, each depends only on `propext`, `Classical.choice`, `Quot.sound` |
| mathlib oleans | Compiled from source here (the cache server was not reachable). `lake exe cache get` was not run. |

What this establishes: the mathematical statements are true for exact real
coordinates under the assumptions of each theorem. No executable Python or C++
code is formally verified; the link to the code is the numerical tests.

| Theorem | Operation | Paired test (both programs) |
| --- | --- | --- |
| `hole_edge_clearance_perp`, `min_clearance_segment` | Hole-to-edge clearance, endpoint case | `T5.segment_clearance_*`, `T5.brute_force_*`, `T6.clearance_mm` |
| `abs_signedDist_isLeast` | Point-to-plane distance, groove depth | `T5.abs_signed_distance`, `T5.distance_to_foot` |
| `surface_area_eq_sum_formula`, `measure_unionAll_eq_sum` | Sum of triangle areas | `T3.surface_actual_mm2`, `T3.area_triangles_mm2` |
| `clearance_error_bound`, `conformance_pass`, `conformance_fail` | Worst-case bound and decision | `T5.clearance_bound`, `T5.conformance_min_*`, `T6.plate_conformance_min_18.5` |
| `mosaic_union_area`, `mosaic_naive_sum_error` | 2D mosaic: area of a union | `T6.mosaic_union_mm2`, `T6.mosaic_union_identity_mm2`, `T6.mosaic_masks_identity_mm2`, `T6.naive_sum_double_counts_mm2` |
| `groove_depth_rigid_invariant`, `signedDist_rigid_invariant` | 3D: depth under a rigid change of coordinates | `T6.depth_change_after_rigid_mm`, `T6.max_depth_after_rigid_mm`, `T6.normal_length_after_rigid` |
| `grooveDepth_neg_normal` | Reversed plane normal | `T6.FAIL_orientation_lost`, `T6.max_depth_after_orient_normal` |

## 3. Physical measurement validation — PENDING

Command: `python3 tools/physical_validation.py`

| Item | Result |
| --- | --- |
| Status | PENDING |
| Reason | `fixtures/physical_plate_reference.json` has no independent reference measurements and no measured values from a real capture |
| Stated tolerance | 0.05 mm |
| Features to measure | Hole diameter, hole-to-edge clearance, plate length, groove width, groove maximum depth |

No statement about the accuracy of a capture or a calibration can be made
until this section has data. See "Physical validation procedure" in `README.md`.

## 4. Continuous integration — PASS

Repository: https://github.com/jonlaww/cv-measure

| Run | Revision | Jobs |
| --- | --- | --- |
| https://github.com/jonlaww/cv-measure/actions/runs/45914955804 | `90d7626` | `numerical` and `lean`: success (first run) |
| https://github.com/jonlaww/cv-measure/actions/runs/46013799107 | `de9507b` | `numerical` (now with the CAD-guided tests) and `lean`: success |
| https://github.com/jonlaww/cv-measure/actions/runs/46016288588 | `6d5b194` | `lean`: success. `numerical`: FAILED in the artifact copy step (two files with one name). All tests before it passed. |
| https://github.com/jonlaww/cv-measure/actions/runs/46016963289 | `cfb976d` | `numerical` (setup script, CAD tests, accelerator test on CPU, benchmark) and `lean`: success |

Each job runs in a fresh ubuntu-24.04 VM. The physical validation steps report PENDING, as designed.
For later revisions, read the status of each commit on the Actions page.

## 5. CAD-guided inspection mode — numerical PASS, physical comparison PENDING

Command: `tests/run_cad.sh`. Development sandbox; for the CI result read the status of the commit on the Actions page.

The captures are SYNTHETIC (rendered from an as-built part with known
deviations from the CAD: top faces only, no side walls, shadows or
highlights). The "reference" values below are the values used to render the
captures. They are not independent physical measurements.

| Item | Result |
| --- | --- |
| Captures | 2 scenes x 4 calibrated views (1 RGB, 7 monochrome), 1280 x 960, about 0.3 mm/pixel |
| Parts identified | 2 of 2 in each scene (`plate_A`, `bracket_B`), each matched in 4 views |
| Pose error | Rotation 0.06 deg or less, position 0.12 mm or less |
| CAD-guided features within 0.05 mm of the synthetic reference | 16 of 16 (8 features x 2 scenes); largest error 0.016 mm |
| Python = C++ | Text output identical; largest value difference 4.9e-10 mm |
| Failure cases flagged | Hidden hole: insufficient visibility. Both holes hidden: ambiguous pose (180 deg). The status of each line is asserted (all features of the part). |
| Hole near the end of an edge | Ends of the edge not known: 2.000 mm, COLLECT_DIFFERENT_DATA. Corners known from the adjacent edges: 4.831 mm, ACCEPT. |
| Lean proofs for this mode | None |

Decision-status checks (`expected_status` in the fixture file, asserted by
both programs): 52 of 52 match. The comparison of the result files
(`tests/compare_cad.py`) covers 59 results: 29 with status ACCEPT and a finite
value, 30 with an expected rejection status. A missing value cannot pass a
numerical comparison; `tests/test_comparator.py` damages the result file in
6 ways and confirms that the comparison detects each one.

Largest absolute error of each method against the synthetic reference (mm),
and the decision of the error checker:

| Scene | CAD-guided (4 views) | Baseline, sub-pixel edges | Baseline decision, 1 view | Baseline decision, 2 views |
| --- | --- | --- | --- | --- |
| `flat`: parts in the fiducial plane | 0.015, ACCEPT | 0.022 | COLLECT_DIFFERENT_DATA (no plane evidence) | ACCEPT, 7 of 7 features |
| `raised`: plate 3 mm higher and tilted 1.5 deg | 0.016, ACCEPT | 0.815 | Not ACCEPT | Plate: not ACCEPT, 6 of 6 features. Bracket (in the plane): ACCEPT |

The baseline with one view measures in the fiducial plane and cannot show
that the feature is in that plane. It now returns COLLECT_DIFFERENT_DATA
unless the caller gives a bound of the plane offset (`plane_evidence`).
`baseline_two_view` measures the feature in a second calibrated view and
accepts only if the two values agree. In the `raised` scene the two values of
the plate width differ by 0.850 mm (limit 0.082 mm) and the two values of the
length differ by 0.162 mm (limit 0.128 mm).

Limit of the two-view check: agreement of two views is evidence, not proof.
The sensitivity depends on the angle between the views and on the direction
of the feature. The length result above passes the limit by a small margin
only. A plane offset that changes both views equally is not detected. A
measured bound of the plane offset (height gauge, or the CAD-guided mode) is
the stronger evidence.

Timing in the development sandbox (2 cores, x86-64), NOT the target hardware:

| Program | CAD-guided, 4 views | Baseline, 2 views |
| --- | --- | --- |
| C++ | 0.4 s | 0.008 s |
| Python | 4.1 to 4.4 s | 0.12 to 0.13 s |

Pending, in `fixtures/cad/physical_comparison.json` (`python3 tools/compare_methods.py`):

- Both methods on identical REAL captures.
- Independent reference dimensions of the physical parts.
- Timing on the target hardware.

## 6. Hardware record, accelerator path and benchmark

Commands: `python3 tools/record_environment.py`, `tests/run_accel.sh`, `python3 tools/benchmark.py`.

| Item | Result |
| --- | --- |
| Original 3PT model (code, weights, license) | NOT AVAILABLE. Checked 2026-11-27, see `docs/3PT_PORT_ASSESSMENT.md`. The CAD-guided mode is 3PT-inspired, not a port. |
| Core pipeline on CPU only | Yes. JAX (`requirements-accel.txt`) and PyTorch (`requirements-torch.txt`) are optional and are not in `requirements.txt`. |
| Recorded host | `env/records/dev-sandbox.json`: Intel Xeon 2.10 GHz, 2 cores, 7.8 GB, Ubuntu 24.04.5, Python 3.13.18, NumPy 2.5.3, OpenCV 5.0.0 (Python) and 4.6.0 (C++), g++ 13.3.0, Lean 4.36.0, JAX 0.12.1 |
| TPU type, memory, runtime | NOT RECORDED. No TPU session has been used by this project. `tools/record_environment.py` probes both JAX and PyTorch (`TorchTPU` / `torch_tpu`) in isolated child processes when run on a TPU host. |
| Accelerator paths (`--accel jax`, `--accel torch`) | PASS on CPU (JAX and PyTorch) and on Apple Metal MPS (`--accel torch --require-accelerator`): all 59 result keys and statuses match within the 0.005 mm limit. On a real TPU (`jax[tpu]` / `torch_tpu`): NOT TESTED. |

Benchmark of identical captures (scene `flat`, 4 views, 2.93 MB), `benchmarks/dev-sandbox.json`:

| Configuration | Tensor operations on | Cold start (s) | Warm latency (s) | Largest error against the synthetic reference (mm) |
| --- | --- | --- | --- | --- |
| C++ | CPU | 0.50 | 0.41 | 0.0146 |
| Python, NumPy | CPU | 3.94 | 3.57 | 0.0146 |
| Python, JAX | CPU (no accelerator found) | 4.64 | 2.65 | 0.0146 |
| C++ (GitHub CI runner, run 46016288588) | CPU | 0.44 | 0.34 | 0.0146 |
| Python, NumPy (GitHub CI runner) | CPU | 3.59 | 3.33 | 0.0146 |
| Python, JAX (GitHub CI runner) | CPU (no accelerator found) | 3.08 | 2.12 | 0.0146 |
| Python, JAX on a TPU | | PENDING | PENDING | PENDING |
| Python, PyTorch (`TorchTPU`) on a TPU | | PENDING | PENDING | PENDING |

- Cloud transfer time: not applicable here (all on one host). PENDING for a remote TPU.
- Error against an independent physical reference: PENDING for all configurations.
- Context only, not comparable (other task, data and hardware): the 3PT paper
  reports 30.5 s per scene on an NVIDIA H100 for BOP-Industrial, and 1.6 s for
  5 instances when the object class is known.


## Review of `09a434c`: paths that returned ACCEPT without support — FIXED

Each case is in the shared fixtures. Both programs assert the value AND the
decision status (`T7.*` in `tests/expected_output.txt`, `status_check.*` and
`value_check.*` in the CAD programs).

| Finding | Before | Now |
| --- | --- | --- |
| CAD mode, hole beyond the end of an edge | 2.000 mm, ACCEPT | Ends not known: COLLECT_DIFFERENT_DATA. Corners known (adjacent edges fitted): 4.831 mm, ACCEPT |
| Stereo point behind both cameras | -1000 mm, ACCEPT | REPEAT_CAPTURE: finite point and positive depth in each view are required |
| Missing value (NaN) in the accuracy check and in the comparison of result files | ACCEPT, exit code 0 | COLLECT_DIFFERENT_DATA; `check_uncertainty` refuses a result that is not finite; the comparison fails on a missing value and asserts the status of each failure case |
| Baseline with one view, part not in the fiducial plane | 60.639 mm, ACCEPT (true 60.000) | COLLECT_DIFFERENT_DATA without plane evidence; two-view check rejects the raised plate |
| Plane fit of 8 identical points; hole outside the outline | ACCEPT | COLLECT_DIFFERENT_DATA (rank); REPEAT_CAPTURE (hole not inside, or holes overlap) |
| Two closed shells with opposite winding | Volume 0, ACCEPT | COLLECT_DIFFERENT_DATA; `mesh_shell_volumes` gives the volume of each shell |
| Found during the review: line fit of identical points; circle fit of collinear points | ACCEPT; unhandled exception (Python) | COLLECT_DIFFERENT_DATA |

No Lean theorem changed. The new checks are runtime code and are not proved.

## MCP server — PASS on CPU and Apple MPS; Cloud TPU systems NOT TESTED

Command: `tests/run_mcp.sh` (also a CI step).

| Item | Result |
| --- | --- |
| Client | The `Client` class of the `mcp` package 2.3.0 (a real MCP client, not a mock) |
| Transports | stdio, and HTTP on 127.0.0.1 (Streamable HTTP) |
| Tools found | 5 of 5 |
| `run_numerical_checks` through the client | 150 of 150 lines match |
| `run_cad_inspection`, scene `flat`, `numpy`, `jax`, and `torch` | 34 result keys, value and status agree with the stored expected results |
| `measure`: end of an edge, plane of one position, hole outside the outline, missing input | Value and status arrive at the client as expected (4.831 ACCEPT; 3 rejections with no value) |
| Python 3.10 with NumPy 2.2.6, OpenCV 5.1.0, JAX 0.6.2 (not the pinned versions) | Same results |
| Real TPU (Colab or Cloud TPU VM with `jax[tpu]` / `torch_tpu`), Google authentication, Antigravity | NOT TESTED: see the table in `docs/GOOGLE_SETUP.md` |
