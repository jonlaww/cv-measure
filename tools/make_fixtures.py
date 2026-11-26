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
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fixtures", "measurements.json")
with open(out, "w") as f:
    json.dump(fx, f, indent=1)
print("wrote", os.path.normpath(out))
