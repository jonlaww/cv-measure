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
| Revision | `ef8f112` |
| Python | 3.13.18, OpenCV 5.0.0, NumPy 2.5.3 |
| C++ | g++ 13.3.0, OpenCV 4.6.0 |
| Output lines, each program | 132 |
| Python output = C++ output | Yes |
| Output = `tests/expected_output.txt` | Yes |
| Expected-value checks of the fixture suite (T6) | 14 of 14 match |
| Lines from failure cases (flagged as designed) | 24 |

What this establishes: the two floating-point implementations agree with each
other and with the expected values on synthetic inputs. It does not establish
correctness on other inputs, and it says nothing about a camera.

## 2. Lean proofs — PASS

Command: `tests/run_lean.sh` (runs `lake build` in `lean/`)

| Item | Result |
| --- | --- |
| Revision | `ef8f112` |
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

Command: `tests/run_cad.sh`. Revision `de9507b`, development sandbox, and the same result in CI run 46013799107.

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
| Failure cases flagged | Hidden hole: insufficient visibility. Both holes hidden: ambiguous pose (180 deg). |
| Lean proofs for this mode | None |

Largest absolute error of each method against the synthetic reference (mm):

| Scene | CAD-guided (4 views) | Baseline, sub-pixel edges (1 view) | Baseline, contour pixels only |
| --- | --- | --- | --- |
| `flat`: parts in the fiducial plane | 0.015 | 0.021 | 0.291 |
| `raised`: plate 3 mm higher and tilted 1.5 deg | 0.016 | 0.815 | 0.508 |

In the `raised` scene the baseline reports the plate length as
101.015 +/- 0.022 mm with status ACCEPT. The true value is 100.200 mm. The
baseline cannot see that the part left the fiducial plane.

Timing in the development sandbox (2 cores, x86-64), NOT the target hardware:

| Program | CAD-guided, 4 views | Baseline, 1 view |
| --- | --- | --- |
| C++ | 0.4 s | 0.005 s |
| Python | 6.6 to 6.9 s | 0.07 s |

Pending, in `fixtures/cad/physical_comparison.json` (`python3 tools/compare_methods.py`):

- Both methods on identical REAL captures.
- Independent reference dimensions of the physical parts.
- Timing on the target hardware.

## 6. Hardware record, accelerator path and benchmark

Commands: `python3 tools/record_environment.py`, `tests/run_accel.sh`, `python3 tools/benchmark.py`.

| Item | Result |
| --- | --- |
| Original 3PT model (code, weights, license) | NOT AVAILABLE. Checked 2026-11-27, see `docs/3PT_PORT_ASSESSMENT.md`. The CAD-guided mode is 3PT-inspired, not a port. |
| Core pipeline on CPU only | Yes. JAX is optional and is not in `requirements.txt`. |
| Recorded host | `env/records/dev-sandbox.json`: Intel Xeon 2.10 GHz, 2 cores, 7.8 GB, Ubuntu 24.04.5, Python 3.13.18, NumPy 2.5.3, OpenCV 5.0.0 (Python) and 4.6.0 (C++), g++ 13.3.0, Lean 4.36.0, JAX 0.12.1 |
| TPU type, memory, runtime | NOT RECORDED. No TPU session has been used by this project. The record tool writes them when it runs on a TPU host. |
| Accelerator path, one command | PASS on CPU: values within 6.6e-6 mm of the NumPy path. Both tensor operations ran through JAX on the CPU. On an accelerator: NOT TESTED. |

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

- Cloud transfer time: not applicable here (all on one host). PENDING for a remote TPU.
- Error against an independent physical reference: PENDING for all configurations.
- Context only, not comparable (other task, data and hardware): the 3PT paper
  reports 30.5 s per scene on an NVIDIA H100 for BOP-Industrial, and 1.6 s for
  5 instances when the object class is known.

