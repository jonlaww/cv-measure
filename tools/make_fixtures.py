#!/usr/bin/env python3
"""Writes fixtures/measurements.json: the shared inputs and expected values
for the T6 suite of both implementations. Synthetic data, no camera."""
import json
import math
import os

alt = lambda i: 0.01 if i % 2 == 0 else -0.01
hole = [[40 + (6 + alt(i)) * math.cos(math.radians(15 * i)),
         25 + (6 + alt(i)) * math.sin(math.radians(15 * i))] for i in range(24)]
edge = [[5.0 * i, alt(i)] for i in range(20)]

depths = [1.5, 1.6, 1.4, 1.5, 1.5]
xs = [0.25 * i for i in range(81)]
ys = [10.0 * j for j in range(len(depths))]


def groove(x, dep):
    if 7 < x < 9:
        return dep * (x - 7) / 2
    if 9 <= x <= 11:
        return dep
    if 11 < x < 13:
        return dep * (13 - x) / 2
    return 0.0


z = [[0.02 * x + 0.01 * ys[j] + 5.0 - groove(x, depths[j]) + (0.005 if (i + j) % 2 == 0 else -0.005)
      for i, x in enumerate(xs)] for j in range(len(ys))]

fx = {
    "description": "Synthetic shared fixtures for cv_measure (Python and C++). Units: mm.",
    "plate": {"mm_per_px": 0.2, "hole_points": hole, "edge_points": edge,
              "edge_a": [0.0, 0.0], "edge_b": [100.0, 0.0], "min_clearance_mm": 18.5},
    "mosaic": {"available_data": ["common_metric_plane"],
               "region_a": [[0.0, 0.0], [60.0, 0.0], [60.0, 40.0], [0.0, 40.0]],
               "region_b": [[40.0, 10.0], [90.0, 10.0], [90.0, 50.0], [40.0, 50.0]],
               "mask_px_per_mm": 2, "mask_rows": 120, "mask_cols": 200,
               "FAIL_available_data": ["two_images_not_registered"],
               "FAIL_region_not_convex": [[0.0, 0.0], [60.0, 0.0], [60.0, 40.0], [30.0, 15.0], [0.0, 40.0]]},
    "groove": {"xs": xs, "ys": ys, "z": z, "intact_x_below": 6.0, "intact_x_above": 14.0,
               "threshold": 0.02},
    "rigid": {"rvec": [0.2, 3.0, -0.1], "t": [120.0, -45.0, 300.0]},
    "expected_tolerance": 0.001,
    "expected": {"clearance_mm": 19.000, "segment_clearance_mm": 19.000,
                 "mosaic_area_a_mm2": 2400.0, "mosaic_area_b_mm2": 2000.0,
                 "mosaic_overlap_mm2": 600.0, "mosaic_union_mm2": 3800.0,
                 "mosaic_union_identity_mm2": 0.0, "mosaic_union_masks_mm2": 3800.0,
                 "mosaic_masks_identity_mm2": 0.0,
                 "groove_max_depth_mm": 1.605, "removed_volume_mm3": 239.980,
                 "depth_change_after_rigid_mm": 0.0, "max_depth_after_rigid_mm": 1.605,
                 "normal_length_after_rigid": 1.0},
}
# Review cases: inputs that the geometry cannot support, and one valid control
# for each. Both programs must give the expected value AND the expected status.
# A case without "expected_value" must give no finite value.
circle = lambda c, r, n: [[c[0] + r * math.cos(2 * math.pi * i / n), c[1] + r * math.sin(2 * math.pi * i / n)] for i in range(n)]
tet = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]
tet_f = [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]
tet2 = [[5 + x, y, z] for x, y, z in tet]
tet2_f = [[a + 4, c + 4, b + 4] for a, b, c in tet_f]                # opposite winding
square = [[0, 0], [10, 0], [10, 10], [0, 10]]
fx["review_cases"] = [
    {"name": "stereo_point_in_front", "op": "stereo", "x1": [702.5, 335.0], "x2": [577.5, 335.0],
     "expected_value": 800.0, "expected_status": "ACCEPT"},
    {"name": "stereo_point_behind_cameras", "op": "stereo", "x1": [640.0, 360.0], "x2": [740.0, 360.0],
     "expected_value": -1000.0, "expected_status": "REPEAT_CAPTURE"},
    {"name": "accuracy_check_finite", "op": "accuracy", "measured": 25.01, "reference": 25.0,
     "expected_value": 0.01, "expected_status": "ACCEPT"},
    {"name": "accuracy_check_missing_value", "op": "accuracy", "reference": 25.0,
     "expected_status": "COLLECT_DIFFERENT_DATA"},
    {"name": "plane_fit_grid", "op": "fit_plane", "points": [[x, y, 0.5] for x in range(3) for y in range(3)],
     "expected_value": 0.0, "expected_status": "ACCEPT"},
    {"name": "plane_fit_one_position", "op": "fit_plane", "points": [[1, 2, 3]] * 8,
     "expected_status": "COLLECT_DIFFERENT_DATA"},
    {"name": "line_fit_one_position", "op": "fit_line", "points": [[1, 1]] * 8,
     "expected_status": "COLLECT_DIFFERENT_DATA"},
    {"name": "circle_fit_round", "op": "fit_circle", "points": circle([4, 5], 3.0, 12),
     "expected_value": 3.0, "expected_status": "ACCEPT"},
    {"name": "circle_fit_collinear", "op": "fit_circle", "points": [[i, 0.0] for i in range(8)],
     "expected_status": "COLLECT_DIFFERENT_DATA"},
    {"name": "region_hole_inside", "op": "region_area", "outer": square, "holes": [[[2, 2], [4, 2], [4, 4], [2, 4]]],
     "expected_value": 96.0, "expected_status": "ACCEPT"},
    {"name": "region_hole_outside", "op": "region_area", "outer": square, "holes": [[[20, 20], [22, 20], [22, 22], [20, 22]]],
     "expected_status": "REPEAT_CAPTURE"},
    {"name": "region_holes_overlap", "op": "region_area", "outer": square,
     "holes": [[[2, 2], [5, 2], [5, 5], [2, 5]], [[4, 4], [7, 4], [7, 7], [4, 7]]],
     "expected_status": "REPEAT_CAPTURE"},
    {"name": "volume_one_shell", "op": "mesh_volume", "vertices": tet, "faces": tet_f,
     "expected_value": 1.0 / 6.0, "expected_status": "ACCEPT"},
    {"name": "volume_two_shells_opposite_winding", "op": "mesh_volume", "vertices": tet + tet2, "faces": tet_f + tet2_f,
     "expected_status": "COLLECT_DIFFERENT_DATA"},
    {"name": "volume_sum_of_shells", "op": "shell_volume_sum", "vertices": tet + tet2, "faces": tet_f + tet2_f,
     "expected_value": 1.0 / 3.0, "expected_status": "ACCEPT"},
    {"name": "clearance_known_segment_endpoint", "op": "segment_clearance", "center": [15, 3], "radius": 1.0,
     "a": [0, 0], "b": [10, 0], "expected_value": math.hypot(5, 3) - 1.0, "expected_status": "ACCEPT"},
    {"name": "clearance_edge_points_foot_beyond_edge", "op": "edge_clearance", "hole_points": circle([15, 3], 1.0, 24),
     "edge_points": [[0.5 * i, 0.0] for i in range(21)], "expected_value": 2.0,
     "expected_status": "COLLECT_DIFFERENT_DATA"},
]

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fixtures", "measurements.json")
with open(out, "w") as f:
    json.dump(fx, f, indent=1)
print("wrote", os.path.normpath(out))
