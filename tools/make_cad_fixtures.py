#!/usr/bin/env python3
"""Writes the CAD-guided inspection fixtures:
  fixtures/cad/inspection.json   reference CAD model, cameras, synthetic as-built values
  fixtures/cad/view_*.png        four synthetic calibrated captures (view 0 is RGB, the others mono)

The captures are rendered from an AS-BUILT part that differs from the nominal
CAD by known amounts. They are synthetic: top faces only, no side walls, no
shadows, no specular highlights."""
import json
import math
import os

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "fixtures", "cad")
W, H, F, SS = 1280, 960, 1500.0, 4          # image size, focal length (px), supersampling


def look_at(c, target=(0.0, 0.0, 0.0)):
    c, target = np.array(c, float), np.array(target, float)
    fwd = (target - c) / np.linalg.norm(target - c)
    right = np.cross(fwd, np.array([0.0, 1.0, 0.0]))
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.vstack([right, down, fwd])
    return R, -R @ c


def rz(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]])


def circle(center, d, n=240):
    return [[center[0] + d / 2 * math.cos(2 * math.pi * i / n),
             center[1] + d / 2 * math.sin(2 * math.pi * i / n)] for i in range(n)]


cad = {
    "plate_A": {
        "outline": [[0, 0], [100, 0], [100, 60], [0, 60]],
        "holes": [{"id": "H1", "center": [30, 25], "diameter": 12.0},
                  {"id": "H2", "center": [75, 40], "diameter": 8.0}],
        "features": [
            {"id": "length", "kind": "edge_distance", "edges": [3, 1], "nominal": 100.0, "tol": 0.10},
            {"id": "width", "kind": "edge_distance", "edges": [0, 2], "nominal": 60.0, "tol": 0.10},
            {"id": "H1_diameter", "kind": "hole_diameter", "hole": "H1", "nominal": 12.0, "tol": 0.05},
            {"id": "H2_diameter", "kind": "hole_diameter", "hole": "H2", "nominal": 8.0, "tol": 0.05},
            {"id": "H1_to_edge0", "kind": "hole_to_edge", "hole": "H1", "edge": 0, "nominal": 19.0, "tol": 0.10},
            {"id": "H1_H2_distance", "kind": "hole_distance", "holes": ["H1", "H2"],
             "nominal": round(math.hypot(45, 15), 4), "tol": 0.10}]},
    "bracket_B": {
        "outline": [[0, 0], [70, 0], [70, 20], [25, 20], [25, 50], [0, 50]],
        "holes": [{"id": "H1", "center": [12, 35], "diameter": 6.0}],
        "features": [
            {"id": "H1_diameter", "kind": "hole_diameter", "hole": "H1", "nominal": 6.0, "tol": 0.05},
            {"id": "leg_width", "kind": "edge_distance", "edges": [5, 3], "nominal": 25.0, "tol": 0.10}]},
}

# as-built parts: plate_A is 0.20 mm long, H1 is 0.10 mm large, H2 is 0.15 mm out of position
built = {
    "plate_A": {"outline": [[0, 0], [100.20, 0], [100.20, 60], [0, 60]],
                "holes": [([30, 25], 12.10), ([75.15, 40], 8.0)],
                },
    "bracket_B": {"outline": cad["bracket_B"]["outline"], "holes": [([12, 35], 6.0)]},
}
truth = {"plate_A": {"length": 100.20, "width": 60.0, "H1_diameter": 12.10, "H2_diameter": 8.0,
                     "H1_to_edge0": 25.0 - 6.05, "H1_H2_distance": math.hypot(45.15, 15.0)},
         "bracket_B": {"H1_diameter": 6.0, "leg_width": 25.0}}

cams = [look_at(c) for c in [(15, -25, 480), (250, -130, 400), (-240, -150, 400), (30, 270, 390)]]
K = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1.0]])
fiducials = [[-150, -105], [150, -105], [150, 105], [-150, 105]]      # on the plane z = 0


def rx(deg):
    a = math.radians(deg)
    return np.array([[1.0, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])


# scene "flat": both parts lie in the fiducial plane z = 0.
# scene "raised": plate_A sits on debris: 3 mm higher and tilted by 1.5 deg.
scene_poses = {
    "flat": {"plate_A": (rz(20.0), [-105.0, -45.0, 0.0]), "bracket_B": (rz(-35.0), [25.0, 5.0, 0.0])},
    "raised": {"plate_A": (rz(20.0) @ rx(1.5), [-105.0, -45.0, 3.0]), "bracket_B": (rz(-35.0), [25.0, 5.0, 0.0])},
}


def render(R, t, seed):
    img = np.full((H * SS, W * SS), 38, np.uint8)

    def poly(pts_world, value):
        # Exact scan conversion: a sub-pixel is filled if its CENTRE is inside the
        # polygon. cv2.fillPoly also fills the boundary pixels, which makes each
        # shape about 0.5 sub-pixel larger on each side: too much for a 0.05 mm test.
        x = (np.asarray(pts_world, float) @ R.T + t) @ K.T
        q = (x[:, :2] / x[:, 2:3] + 0.5) * SS - 0.5          # sub-pixel index coordinates
        qn = np.roll(q, -1, axis=0)
        for row in range(max(int(np.ceil(q[:, 1].min())), 0), min(int(np.floor(q[:, 1].max())), H * SS - 1) + 1):
            m = (q[:, 1] <= row) != (qn[:, 1] <= row)
            xs = np.sort(q[m, 0] + (row - q[m, 1]) * (qn[m, 0] - q[m, 0]) / (qn[m, 1] - q[m, 1]))
            for a, b in zip(xs[0::2], xs[1::2]):
                img[row, max(int(np.ceil(a)), 0):min(int(np.floor(b)), W * SS - 1) + 1] = value

    for name, part in built.items():
        Rp, tp = scene_poses[SCENE][name]
        to_world = lambda p2: np.column_stack([np.asarray(p2, float), np.zeros(len(p2))]) @ Rp.T + tp
        poly(to_world(part["outline"]), 205)
        for c, d in part["holes"]:
            poly(to_world(circle(c, d)), 38)
    for f in fiducials:
        poly(np.column_stack([np.asarray(circle(f, 5.0)), np.zeros(240)]), 235)
    small = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32)
    small = cv2.GaussianBlur(small, (0, 0), 0.7)
    small += np.random.default_rng(seed).normal(0.0, 1.5, small.shape).astype(np.float32)
    return np.clip(np.round(small), 0, 255).astype(np.uint8)


os.makedirs(OUT, exist_ok=True)
scenes = {}
for si, SCENE in enumerate(scene_poses):
    views = []
    for i, (R, t) in enumerate(cams):
        g = render(R, t, 100 + 10 * si + i)
        name = f"{SCENE}_view_{i}.png"
        if SCENE == "flat" and i == 0:      # an RGB camera: a different gain in each channel
            g = cv2.merge([np.clip(g * 0.95, 0, 255).astype(np.uint8), g, np.clip(g * 0.9, 0, 255).astype(np.uint8)])
        cv2.imwrite(os.path.join(OUT, name), g)
        views.append({"image": name, "K": K.tolist(), "R": R.tolist(), "t": t.tolist()})
    scenes[SCENE] = {"views": views,
                     "true_pose": {k: {"R": v[0].tolist(), "t": v[1]} for k, v in scene_poses[SCENE].items()}}

# Unit cases for the hole-to-edge feature: a hole of radius 1 at (15, 3) and an edge from (0, 0) to (10, 0).
hole_pts = circle([15, 3], 2.0, 24)
edge_pts = [[0.5 * i, 0.0] for i in range(21)]
edge_cases = [
    # the ends of the edge are not known: the perpendicular value (2.0) must not be accepted
    {"name": "hole_to_edge_ends_not_known", "kind": "hole_to_edge", "groups": [hole_pts, edge_pts]},
    # the neighbour edges give the corners (0, 0) and (10, 0): the nearest point is a corner
    {"name": "hole_to_edge_corners_known", "kind": "hole_to_edge",
     "groups": [hole_pts, edge_pts, [[0.0, -0.5 * i] for i in range(1, 17)], [[10.0, -0.5 * i] for i in range(1, 17)]]},
    # control: the foot is on the edge
    {"name": "hole_to_edge_foot_on_edge", "kind": "hole_to_edge", "groups": [circle([5, 3], 2.0, 24), edge_pts]},
]
A, D, R_ = "ACCEPT", "COLLECT_DIFFERENT_DATA", "REPEAT_CAPTURE"
plate = ["length", "width", "H1_diameter", "H2_diameter", "H1_to_edge0", "H1_H2_distance"]
expected_status = {"edge_case.hole_to_edge_ends_not_known": D, "edge_case.hole_to_edge_corners_known": A,
                   "edge_case.hole_to_edge_foot_on_edge": A,
                   "FAIL_hide_H1.plate_A.H1_diameter": D, "FAIL_hide_H1.plate_A.H1_to_edge0": D,
                   "FAIL_hide_H1.plate_A.H1_H2_distance": D,
                   "FAIL_hide_H1.plate_A.H2_diameter": A, "FAIL_hide_H1.plate_A.length": A, "FAIL_hide_H1.plate_A.width": A}
for f_ in plate:
    expected_status[f"FAIL_hide_both_holes.plate_A.{f_}"] = D        # ambiguous pose
    expected_status[f"flat.cad.plate_A.{f_}"] = A
    expected_status[f"raised.cad.plate_A.{f_}"] = A
    expected_status[f"flat.baseline1.plate_A.{f_}"] = D              # one view: no evidence of the plane
    expected_status[f"raised.baseline1.plate_A.{f_}"] = "NOT_ACCEPT"
    expected_status[f"flat.baseline2.plate_A.{f_}"] = A              # a second view agrees
    expected_status[f"raised.baseline2.plate_A.{f_}"] = "NOT_ACCEPT"  # the plate is off the fiducial plane
expected_status["raised.baseline2.bracket_B.H1_diameter"] = A        # the bracket stays in the plane

fx = {
    "description": "Synthetic fixtures for CAD-guided inspection. Units: mm and pixels.",
    "cad": cad,
    "scenes": scenes,
    "scene_order": list(scene_poses),
    "fiducials_mm": fiducials,
    "baseline_view": 0,
    "baseline_check_view": 1,
    "edge_cases": edge_cases,
    "expected_status": expected_status,
    "expected_value": {"edge_case.hole_to_edge_corners_known": math.hypot(5, 3) - 1.0,
                       "edge_case.hole_to_edge_foot_on_edge": 2.0},
    "expected_tolerance_mm": 0.001,
    "reference_synthetic": truth,
    "accuracy_limit_mm": 0.05,
    "calibration_rel_uncertainty": 0.0002,
    "cross_language_limit_mm": 0.005,
    "occluders": {
        "hide_H1": {"plate_A": [{"center": [30, 25], "size": 20.0}]},
        "hide_both_holes": {"plate_A": [{"center": [30, 25], "size": 20.0}, {"center": [75, 40], "size": 16.0}]}},
}
with open(os.path.join(OUT, "inspection.json"), "w") as f:
    json.dump(fx, f, indent=1)
print("wrote", os.path.normpath(OUT))
