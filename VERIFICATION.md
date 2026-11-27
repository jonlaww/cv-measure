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

| Item | Result |
| --- | --- |
| Run | https://github.com/jonlaww/cv-measure/actions/runs/45914955804 |
| Revision | `90d7626378dbfa3328ed12ecbff954beae9db3fc` |
| Job `numerical` (fresh ubuntu-24.04 VM) | Success: pinned dependencies installed, C++ built, Python = C++ = expected output |
| Job `lean` (fresh ubuntu-24.04 VM) | Success: `lake exe cache get`, `lake build`, axiom audit |
| Physical validation step | Reports PENDING, as designed |

This was the first CI run. Sections 1 and 2 above are from the development
sandbox at revision `ef8f112`; the CI run repeats both checks from a fresh
checkout of `90d7626`, which has the same source plus this report.
For later revisions, read the status of each commit on the Actions page.
