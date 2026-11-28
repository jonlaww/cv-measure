#!/usr/bin/env python3
"""cad_inspect.py - optional CAD-guided inspection mode (Python / OpenCV).

The stage structure follows 3PT (Kalra et al., CVPR 2026), but with classical
geometry and NO learned model:

  3PT stage                      here
  -----------------------------  ----------------------------------------------
  Detection (3PT-D): CAD-        Blob detection, then a search over rotation
  conditioned transformer        hypotheses scored by chamfer distance between
                                 projected CAD edges and image edges.
  Object generation: epipolar    Centroids are triangulated across the
  matching, top-K rotations      calibrated views; top-K separated rotations.
  Refinement (3PT-R): render     Project CAD edges, search the image edge along
  and compare, edge matches,     each normal, multi-view Gauss-Newton on the
  MV-PnP, hypothesis scoring     6-DoF pose, score and halve the hypotheses.

The pose only LOCATES the measurement regions and gives the part plane.
Each as-built dimension comes from observed image edges, with the fits and
checks of cv_measure.py. A C++ twin is in cpp/cad_inspect.cpp.

Run:  python3 python/cad_inspect.py fixtures/cad/inspection.json [results.json]
"""
import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

import accel

from cv_measure import (ACCEPT, DIFFERENT, NAN, REPEAT, Noise, Result, Thresholds,
                        check_uncertainty, conformance, fit_circle_2d, fit_line_2d,
                        intersect_lines_2d, plane_homography, pixels_to_plane, point_segment_distance)


BACKEND = accel.NumpyBackend()      # the two tensor operations run here; see accel.py


def set_backend(name):
    """"none" / "numpy" = NumPy on the CPU host (default). "jax" = JAX. "torch" = PyTorch / TorchTPU."""
    global BACKEND
    BACKEND = accel.get_backend(name)
    return BACKEND


@dataclass
class InspectConfig:
    """Settings of the CAD-guided mode. Change them for your application."""
    sample_step: float = 2.0          # spacing of CAD edge samples (mm)
    corner_margin: float = 3.0        # no samples nearer than this to a corner (mm)
    n_normals: int = 300              # plane-normal directions in the coarse search
    inplane_step_deg: float = 10.0    # in-plane rotation step in the coarse search
    top_k: int = 8                    # pose hypotheses that go to refinement
    min_hyp_angle_deg: float = 20.0   # smallest angle between two kept hypotheses
    search_px: tuple = (40.0, 20.0, 10.0, 6.0, 4.0, 4.0)   # edge search half-range for each iteration
    measure_search_px: float = 6.0    # edge search half-range for the measurement
    min_gradient: float = 8.0         # grey levels per pixel for an edge
    inlier_px: float = 2.0
    min_blob_area_px: float = 1500.0
    min_views_object: int = 3         # an object must be matched in this many views
    min_visible: float = 0.6          # fraction of a feature's samples with an edge
    min_views_feature: int = 2
    max_view_spread: float = 0.05     # largest disagreement between views (mm), or
    view_spread_sigmas: float = 4.0   # this many single-view standard uncertainties, if larger
    edge_blur_px: float = 1.0         # sigma of the edge profile that edge_search sees (pixels)
    ambiguity_margin: float = 0.03    # relative score difference that is "the same"
    min_pose_score: float = 0.5


@dataclass
class Camera:
    K: np.ndarray
    R: np.ndarray       # world -> camera
    t: np.ndarray
    gray: np.ndarray    # float32 image
    P: np.ndarray = None
    C: np.ndarray = None

    def __post_init__(self):
        self.P = self.K @ np.hstack([self.R, self.t.reshape(3, 1)])
        self.C = -self.R.T @ self.t

    def project(self, X):
        x = np.asarray(X, np.float64).reshape(-1, 3) @ self.P[:, :3].T + self.P[:, 3]
        return x[:, :2] / x[:, 2:3]


def to_gray(img):
    """RGB (3 channels) or monochrome (1 channel) -> float32 grey image."""
    if img.ndim == 3:
        img = 0.114 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.299 * img[:, :, 2]
    return np.asarray(img, np.float32)


def bilinear(gray, x, y):
    """Grey value at sub-pixel positions. Positions must be inside the image."""
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = x - x0, y - y0
    return ((1 - fx) * (1 - fy) * gray[y0, x0] + fx * (1 - fy) * gray[y0, x0 + 1]
            + (1 - fx) * fy * gray[y0 + 1, x0] + fx * fy * gray[y0 + 1, x0 + 1])


def edge_search(gray, p, n, half_range, min_gradient):
    """Strongest edge on the line p + s n, |s| <= half_range (pixels).
    Sub-pixel position from a parabola through the gradient peak.
    Returns (found, s)."""
    m = int(round(half_range * 2))
    s = np.arange(-m - 1, m + 2) * 0.5
    x, y = p[0] + s * n[0], p[1] + s * n[1]
    h, w = gray.shape
    if x.min() < 1 or y.min() < 1 or x.max() > w - 2 or y.max() > h - 2:
        return False, 0.0
    v = bilinear(gray, x, y)
    g = np.abs(v[2:] - v[:-2])                 # gradient at s[1:-1], per pixel
    k = int(np.argmax(g))
    if g[k] < min_gradient:
        return False, 0.0
    d = 0.0
    if 0 < k < len(g) - 1:
        den = g[k - 1] - 2 * g[k] + g[k + 1]
        if den < 0:
            d = 0.5 * (g[k - 1] - g[k + 1]) / den
    return True, float(s[k + 1] + 0.5 * d)

# ---------------------------------------------------------------------------
# reference model
# ---------------------------------------------------------------------------


@dataclass
class ModelPoint:
    X: np.ndarray        # position in the part frame (z = 0: the top face)
    T: np.ndarray        # unit tangent of the edge
    feature: str         # "edge3" or "hole:H1"


def model_points(part, cfg):
    """Sample points on the CAD edges of one part (outline and holes)."""
    pts = []
    out = np.asarray(part["outline"], np.float64)
    for k in range(len(out)):
        a, b = out[k], out[(k + 1) % len(out)]
        length = float(np.linalg.norm(b - a))
        d = (b - a) / length
        n = max(int((length - 2 * cfg.corner_margin) / cfg.sample_step), 1)
        for i in range(n + 1):
            s = cfg.corner_margin + (length - 2 * cfg.corner_margin) * i / n
            q = a + s * d
            pts.append(ModelPoint(np.array([q[0], q[1], 0.0]), np.array([d[0], d[1], 0.0]), f"edge{k}"))
    for hdef in part["holes"]:
        c, r = np.asarray(hdef["center"], np.float64), hdef["diameter"] / 2.0
        n = max(int(2 * math.pi * r / cfg.sample_step), 12)
        for i in range(n):
            a = 2 * math.pi * i / n
            pts.append(ModelPoint(np.array([c[0] + r * math.cos(a), c[1] + r * math.sin(a), 0.0]),
                                  np.array([-math.sin(a), math.cos(a), 0.0]), "hole:" + hdef["id"]))
    return pts


def outline_centroid(part):
    """Area centroid of the outline polygon (holes ignored)."""
    p = np.asarray(part["outline"], np.float64)
    x, y = p[:, 0], p[:, 1]
    xn, yn = np.roll(x, -1), np.roll(y, -1)
    cr = x * yn - xn * y
    a = cr.sum() / 2.0
    return np.array([((x + xn) * cr).sum() / (6 * a), ((y + yn) * cr).sum() / (6 * a), 0.0])

# ---------------------------------------------------------------------------
# stage 1 and 2: detection and object generation
# ---------------------------------------------------------------------------


def detect_blobs(gray, cfg):
    """Bright regions of one view: list of centroids (pixels)."""
    g8 = np.clip(gray, 0, 255).astype(np.uint8)
    _, mask = cv2.threshold(g8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in contours:
        m = cv2.moments(c)
        if m["m00"] >= cfg.min_blob_area_px:
            out.append(np.array([m["m10"] / m["m00"], m["m01"] / m["m00"]]))
    out.sort(key=lambda q: (q[0], q[1]))
    return out


def triangulate_nview(cams, pts):
    """Linear triangulation of one point from two or more views."""
    A = []
    for cam, p in zip(cams, pts):
        A.append(p[0] * cam.P[2] - cam.P[0])
        A.append(p[1] * cam.P[2] - cam.P[1])
    _, _, vt = cv2.SVDecomp(np.asarray(A, np.float64), flags=cv2.SVD_FULL_UV)
    return vt[3, :3] / vt[3, 3]


def generate_objects(cams, cfg):
    """Match blob centroids across the calibrated views (epipolar consistency)
    and triangulate each object. Returns a list of (X, number_of_views)."""
    blobs = [detect_blobs(c.gray, cfg) for c in cams]
    objects = []
    for b0 in blobs[0]:
        use_c, use_p = [cams[0]], [b0]
        for v in range(1, len(cams)):
            best, best_err = None, 1e300
            for b in blobs[v]:
                X = triangulate_nview([cams[0], cams[v]], [b0, b])
                err = max(np.linalg.norm(cams[0].project(X)[0] - b0),
                          np.linalg.norm(cams[v].project(X)[0] - b))
                if err < best_err:
                    best, best_err = b, err
            if best is not None and best_err < 25.0:
                use_c.append(cams[v])
                use_p.append(best)
        if len(use_c) >= cfg.min_views_object:
            objects.append((triangulate_nview(use_c, use_p), len(use_c)))
    return objects


def rotation_hypotheses(cfg):
    """Rotations (part -> world) that cover plane normals on a sphere and
    in-plane angles. Deterministic."""
    out = []
    golden = math.pi * (3.0 - math.sqrt(5.0))
    for i in range(cfg.n_normals):
        z = 1.0 - 2.0 * (i + 0.5) / cfg.n_normals
        r = math.sqrt(max(0.0, 1.0 - z * z))
        n = np.array([r * math.cos(golden * i), r * math.sin(golden * i), z])
        a = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        e1 = np.cross(a, n)
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(n, e1)
        steps = int(round(360.0 / cfg.inplane_step_deg))
        for j in range(steps):
            g = math.radians(j * cfg.inplane_step_deg)
            u = math.cos(g) * e1 + math.sin(g) * e2
            out.append(np.column_stack([u, np.cross(n, u), n]))
    return out


def rotation_angle_deg(Ra, Rb):
    c = (np.trace(Ra.T @ Rb) - 1.0) / 2.0
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def coarse_poses(cams, dts, pts, centroid, X0, rots, cfg):
    """Score each rotation hypothesis by the mean truncated distance from the
    projected CAD edge samples to the nearest image edge (chamfer distance).
    Returns the top-K hypotheses [(score, R, t)], lower score = better.
    dts: distance transforms of all views, shape (views, rows, cols)."""
    M = np.array([p.X for p in pts])
    Rs = np.asarray(rots)
    ts = X0 - Rs @ centroid
    with accel.op("coarse_pose_scoring", BACKEND.where):
        scores = BACKEND.coarse_scores(Rs, ts, M, np.array([c.P for c in cams]), dts)
    scored = []
    for k, R in enumerate(rots):
        if any(R[:, 2] @ (c.C - X0) <= 0.17 * np.linalg.norm(c.C - X0) for c in cams):
            continue                                  # the top face must face each camera
        scored.append((float(scores[k]), R, ts[k]))
    scored.sort(key=lambda q: q[0])
    keep = []
    for q in scored:
        if all(rotation_angle_deg(q[1], k[1]) >= cfg.min_hyp_angle_deg for k in keep):
            keep.append(q)
            if len(keep) == cfg.top_k:
                break
    return keep

# ---------------------------------------------------------------------------
# stage 3: refinement (render and compare on edges, multi-view)
# ---------------------------------------------------------------------------


def rodrigues(w):
    return cv2.Rodrigues(np.asarray(w, np.float64).reshape(3, 1))[0]


def apply_delta(R, t, delta, pivot):
    """Small pose change: rotation delta[:3] about `pivot`, then translation delta[3:]."""
    dR = rodrigues(delta[:3])
    return dR @ R, dR @ (t - pivot) + pivot + delta[3:]


def observe(cams, pts, R, t, half_range, cfg):
    """For each view and each CAD sample: projected pixel, image normal, and
    the signed offset of the image edge along that normal.
    Returns a list of (view, point index, pixel, normal, offset)."""
    obs = []
    X = np.array([mp.X for mp in pts])
    T = np.array([mp.T for mp in pts])
    for v, c in enumerate(cams):
        if R[:, 2] @ (c.C - t) <= 0:
            continue
        with accel.op("cad_edge_projection"):
            Xw = X @ R.T + t
            p = c.project(Xw)
            tan = c.project(Xw + 0.5 * (T @ R.T)) - p
            ln = np.linalg.norm(tan, axis=1)
            good = ln >= 1e-9
            nrm = np.column_stack([-tan[:, 1], tan[:, 0]]) / np.where(good, ln, 1.0)[:, None]
        with accel.op("edge_search", BACKEND.where):
            found, off = BACKEND.edge_offsets(c.gray, p, nrm, half_range, cfg.min_gradient)
        for i in np.nonzero(found & good)[0]:
            obs.append((v, int(i), p[i], nrm[i], float(off[i])))
    return obs


def pose_score(obs, n_expected, cfg):
    """Inlier fraction divided by (1 + RMS residual in pixels). Higher = better."""
    r = np.array([o[4] for o in obs if abs(o[4]) <= cfg.inlier_px])
    if n_expected == 0 or len(r) == 0:
        return 0.0, NAN
    rms = float(np.sqrt((r ** 2).mean()))
    return len(r) / n_expected / (1.0 + rms), rms


def refine_step(cams, pts, R, t, half_range, cfg):
    """One Gauss-Newton step on the 6-DoF pose from edge offsets in all views.
    Returns (R, t, JtJ)."""
    obs = observe(cams, pts, R, t, half_range, cfg)
    if len(obs) < 12:
        return R, t, None
    with accel.op("pose_solve_gauss_newton"):
        return _solve_pose_step(cams, pts, obs, R, t)


def _solve_pose_step(cams, pts, obs, R, t):
    X = np.array([pts[o[1]].X for o in obs])
    vi = np.array([o[0] for o in obs])
    p0 = np.array([o[2] for o in obs])
    nr = np.array([o[3] for o in obs])
    r = np.array([o[4] for o in obs])
    wgt = np.where(np.abs(r) <= 1.5, 1.0, 1.5 / np.maximum(np.abs(r), 1e-12))     # Huber
    J = np.zeros((len(obs), 6))
    eps = [1e-5] * 3 + [1e-3] * 3
    for j in range(6):
        d = np.zeros(6)
        d[j] = eps[j]
        R2, t2 = apply_delta(R, t, d, t)
        Xw = X @ R2.T + t2
        for v, c in enumerate(cams):
            m = vi == v
            if m.any():
                J[m, j] = ((c.project(Xw[m]) - p0[m]) * nr[m]).sum(axis=1) / eps[j]
    JtJ = (J * wgt[:, None]).T @ J
    _, delta = cv2.solve(JtJ + 1e-9 * np.eye(6), ((J * wgt[:, None]).T @ r).reshape(6, 1), flags=cv2.DECOMP_SVD)
    R2, t2 = apply_delta(R, t, delta.ravel(), t)
    return R2, t2, JtJ


@dataclass
class PoseResult:
    part: str = ""
    R: np.ndarray = None
    t: np.ndarray = None
    score: float = 0.0
    rms_px: float = NAN
    cov: np.ndarray = None            # 6x6 covariance of the pose (rad, mm)
    runner_up_score: float = 0.0
    runner_up_angle_deg: float = 0.0
    plane_rms_mm: float = NAN         # agreement of the views after the plane refinement
    views: int = 0
    status: str = ACCEPT
    reason: str = "ok"


def estimate_pose(cams, dts, part_name, part, X0, n_views, rots, noise, cfg):
    """Coarse hypotheses, then refinement with hypothesis halving."""
    pts = model_points(part, cfg)
    datum = [p for p in pts if p.feature.startswith("edge")]     # holes do not steer the pose
    hyps = [(R, t) for _, R, t in coarse_poses(cams, dts, pts, outline_centroid(part), X0, rots, cfg)]
    res = PoseResult(part=part_name, views=n_views)
    if not hyps:
        res.status, res.reason = DIFFERENT, "no pose hypothesis has the top face toward all cameras"
        return res
    n_exp = len(pts) * len(cams)
    scores = [0.0] * len(hyps)
    for it, rng in enumerate(cfg.search_px):
        hyps = [refine_step(cams, datum, R, t, rng, cfg)[:2] for R, t in hyps]
        scores = [pose_score(observe(cams, pts, R, t, cfg.search_px[-1], cfg), n_exp, cfg)[0] for R, t in hyps]
        if it >= 1:
            # hypotheses that converged to the same pose count once; then drop the worse half
            order, kept = sorted(range(len(hyps)), key=lambda i: -scores[i]), []
            for i in order:
                if all(rotation_angle_deg(hyps[i][0], hyps[k][0]) >= 0.5 * cfg.min_hyp_angle_deg for k in kept):
                    kept.append(i)
            kept = kept[:max(2, (len(kept) + 1) // 2)]
            hyps, scores = [hyps[i] for i in kept], [scores[i] for i in kept]
    order = sorted(range(len(hyps)), key=lambda i: -scores[i])
    R, t = hyps[order[0]]
    obs = observe(cams, pts, R, t, cfg.search_px[-1], cfg)
    res.R, res.t = R, t
    res.score, res.rms_px = pose_score(obs, n_exp, cfg)
    _, _, JtJ = refine_step(cams, datum, R, t, cfg.search_px[-1], cfg)
    sigma = max(noise.edge_px, res.rms_px if math.isfinite(res.rms_px) else noise.edge_px)
    res.cov = sigma ** 2 * np.linalg.inv(JtJ + 1e-9 * np.eye(6)) if JtJ is not None else None
    for i in order[1:]:                               # best competitor that is a different pose
        ang = rotation_angle_deg(R, hyps[i][0])
        if ang >= cfg.min_hyp_angle_deg:
            res.runner_up_score, res.runner_up_angle_deg = scores[i], ang
            break
    if res.score < cfg.min_pose_score:
        res.status = REPEAT
        res.reason = f"pose score {res.score:.2f} is below {cfg.min_pose_score:.2f}; the CAD edges do not match the image"
    elif res.runner_up_score >= (1.0 - cfg.ambiguity_margin) * res.score:
        res.status = DIFFERENT
        res.reason = (f"ambiguous pose: a hypothesis {res.runner_up_angle_deg:.0f} deg away has score "
                      f"{res.runner_up_score:.2f} against {res.score:.2f}; an asymmetric feature must be visible")
    return res

# ---------------------------------------------------------------------------
# stage 4: as-built dimensions from observed edges
# ---------------------------------------------------------------------------


def backproject_to_part(cam, px, R, t):
    """Pixel -> point on the part plane (the top face), in part coordinates (x, y)."""
    ray = cam.R.T @ (np.linalg.inv(cam.K) @ np.array([px[0], px[1], 1.0]))
    n = R[:, 2]
    s = (n @ (t - cam.C)) / (n @ ray)
    return (R.T @ (cam.C + s * ray - t))[:2]


@dataclass
class FeatureResult:
    part: str
    feature: str
    kind: str
    nominal: float
    tol: float
    as_built: Result = None
    deviation: float = NAN            # as-built - nominal (signed)
    decision: str = "NOT MEASURED"    # PASS / FAIL / UNDECIDED against nominal +/- tol
    views_used: int = 0
    visible: float = 0.0              # best visible fraction in one view
    view_spread: float = NAN


def collect_edge_pixels(cams, pts, pose, cfg):
    """Observed edge pixels near each CAD sample: {feature: {view: [pixel]}} and
    the visible fraction {feature: {view: fraction}}."""
    obs = observe(cams, pts, pose.R, pose.t, cfg.measure_search_px, cfg)
    pix, count, total = {}, {}, {}
    for p in pts:
        total[p.feature] = total.get(p.feature, 0) + 1
    for v, i, p, nrm, off in obs:
        f = pts[i].feature
        pix.setdefault(f, {}).setdefault(v, []).append(p + off * nrm)
        count.setdefault(f, {})[v] = count.setdefault(f, {}).get(v, 0) + 1
    frac = {f: {v: count.get(f, {}).get(v, 0) / total[f] for v in range(len(cams))} for f in total}
    return pix, frac


def fit_circle_blur(pts, th, curv):
    """Circle fit with the blur correction. A gradient-peak edge detector finds
    a blurred circular edge nearer the centre by sigma^2 / (2 r). `curv` is
    sigma^2 in plane units (mm2). The radius is corrected by curv / (2 r)."""
    f = fit_circle_2d(pts, th)
    if f.center is not None:
        f.radius += curv / (2.0 * f.radius)
    return f


def measure_value(kind, groups, th, curv=0.0):
    """One dimension from point groups in part coordinates.
    Returns (value, u_fit_per_unit_noise, rms, status, reason)."""
    if kind == "hole_diameter":
        f = fit_circle_blur(groups[0], th, curv)
        if f.center is None:
            return NAN, NAN, NAN, f.status, f.reason
        return 2 * f.radius, 2 * math.sqrt(f.cov[2, 2]), f.rms, f.status, f.reason
    if kind == "edge_distance":
        a, b = fit_line_2d(groups[0], th), fit_line_2d(groups[1], th)
        for f in (a, b):
            if f.point is None:
                return NAN, NAN, NAN, f.status, f.reason
        na, nb = np.array([-a.dir[1], a.dir[0]]), np.array([-b.dir[1], b.dir[0]])
        d = 0.5 * (abs((b.point - a.point) @ na) + abs((a.point - b.point) @ nb))
        bad = a if a.status != ACCEPT else b
        return d, math.sqrt(1.0 / a.n + 1.0 / b.n), max(a.rms, b.rms), bad.status, bad.reason
    if kind == "hole_to_edge":
        c, l = fit_circle_blur(groups[0], th, curv), fit_line_2d(groups[1], th)
        if c.center is None or l.point is None:
            bad = c if c.center is None else l
            return NAN, NAN, NAN, bad.status, bad.reason
        nrm = np.array([-l.dir[1], l.dir[0]])
        w = c.center - l.point
        side = 1.0 if w @ nrm >= 0 else -1.0
        g = np.array([side * nrm[0], side * nrm[1], -1.0])
        bad = c if c.status != ACCEPT else l
        value, ufit = abs(w @ nrm) - c.radius, math.sqrt(float(g @ c.cov @ g) + 1.0 / l.n)
        status, reason = bad.status, bad.reason
        if len(groups) == 4:
            # The two neighbour edges are measured, so the physical ends of the edge are
            # known: its corners. Use the nearest point of the finite edge (cv_measure:
            # point_segment_distance; Lean: min_clearance_segment).
            ends = []
            for nb in groups[2:]:
                a = fit_line_2d(nb, th)
                if a.point is None or a.status != ACCEPT:
                    return NAN, NAN, NAN, a.status, "neighbour edge: " + a.reason
                ok, q = intersect_lines_2d(l.point, l.dir, a.point, a.dir)
                if not ok:
                    return NAN, NAN, NAN, DIFFERENT, "neighbour edge is parallel to the edge; no corner"
                ends.append(q[:2])
            dist, nearest, at_end = point_segment_distance(c.center, ends[0], ends[1])
            value = dist - c.radius
            if at_end:
                e = (c.center - nearest[:2]) / dist
                g = np.array([e[0], e[1], -1.0])
                ufit = math.sqrt(float(g @ c.cov @ g) + 2.0 / l.n)
                if status == ACCEPT:
                    reason = "ok; the nearest point is a corner of the edge"
        else:
            # The ends of the edge are not known. The perpendicular formula is valid only
            # if the foot is on the measured part of the edge (same check as hole_to_edge_clearance).
            s0 = w @ l.dir
            if status == ACCEPT and (s0 < l.s_min or s0 > l.s_max):
                out = l.s_min - s0 if s0 < l.s_min else s0 - l.s_max
                status = DIFFERENT
                reason = (f"perpendicular foot is {out:.3f} beyond the measured edge; "
                          "the nearest point can be a corner")
        if status == ACCEPT and value <= 0:
            status, reason = DIFFERENT, "hole touches or crosses the edge"
        return value, ufit, max(c.rms, l.rms), status, reason
    if kind == "hole_distance":
        a, b = fit_circle_2d(groups[0], th), fit_circle_2d(groups[1], th)
        for f in (a, b):
            if f.center is None:
                return NAN, NAN, NAN, f.status, f.reason
        w = b.center - a.center
        d = float(np.linalg.norm(w))
        e = np.array([w[0] / d, w[1] / d, 0.0])
        bad = a if a.status != ACCEPT else b
        return d, math.sqrt(float(e @ a.cov @ e) + float(e @ b.cov @ e)), max(a.rms, b.rms), bad.status, bad.reason
    raise ValueError(kind)


def plane_residuals(cams, pix, frac, R, t, th, cfg):
    """Distances (mm) from the back-projected edge pixels of all views to the
    line or circle fitted to them, for each CAD edge and hole. If the part
    plane is wrong, the views do not agree and these distances grow."""
    res = []
    for name in sorted(pix):
        views = [v for v in sorted(pix[name]) if frac[name][v] >= cfg.min_visible]
        if len(views) < 2:
            continue
        P = np.array([backproject_to_part(cams[v], p, R, t) for v in views for p in pix[name][v]])
        if len(P) < th.min_fit_points:
            continue
        if name.startswith("hole"):
            f = fit_circle_2d(P, th)
            res += list(np.hypot(P[:, 0] - f.center[0], P[:, 1] - f.center[1]) - f.radius)
        else:
            f = fit_line_2d(P, th)
            res += list((P[:, 0] - f.point[0]) * f.dir[1] - (P[:, 1] - f.point[1]) * f.dir[0])
    return np.array(res)


def plane_delta(R, pivot_dir, theta):
    """Pose change that moves only the part plane: tilt about the part x and y
    axes and shift along the normal. theta = (rx, ry, dz)."""
    return np.concatenate([R @ np.array([theta[0], theta[1], 0.0]), R[:, 2] * theta[2]])


def refine_plane(cams, pix, frac, pose, centroid, noise, th, cfg):
    """Find the part plane from the agreement of the views, not from the CAD
    dimensions: change tilt and height until the edge pixels of all views fall
    on common lines and circles. Returns (R, t, 3x3 covariance, RMS in mm)."""
    R, t = pose.R, pose.t
    eps = (1e-5, 1e-5, 1e-3)
    JtJ, r = None, plane_residuals(cams, pix, frac, R, t, th, cfg)
    if len(r) < 12:
        return R, t, None, NAN
    for _ in range(4):
        pivot = R @ centroid + t
        J = np.zeros((len(r), 3))
        for j in range(3):
            th3 = np.zeros(3)
            th3[j] = eps[j]
            R2, t2 = apply_delta(R, t, plane_delta(R, None, th3), pivot)
            J[:, j] = (plane_residuals(cams, pix, frac, R2, t2, th, cfg) - r) / eps[j]
        JtJ = J.T @ J
        _, d = cv2.solve(JtJ + 1e-12 * np.eye(3), (-J.T @ r).reshape(3, 1), flags=cv2.DECOMP_SVD)
        R, t = apply_delta(R, t, plane_delta(R, None, d.ravel()), pivot)
        r = plane_residuals(cams, pix, frac, R, t, th, cfg)
    rms = float(np.sqrt((r ** 2).mean()))
    return R, t, rms ** 2 * np.linalg.inv(JtJ + 1e-12 * np.eye(3)), rms


def feature_groups(fdef, n_edges=0):
    """Names of the point groups of a feature, and the names of optional
    extra groups (the two neighbour edges of a hole_to_edge feature)."""
    k = fdef["kind"]
    if k == "hole_diameter":
        return ["hole:" + fdef["hole"]], []
    if k == "edge_distance":
        return [f"edge{fdef['edges'][0]}", f"edge{fdef['edges'][1]}"], []
    if k == "hole_to_edge":
        e = fdef["edge"]
        return ["hole:" + fdef["hole"], f"edge{e}"], [f"edge{(e - 1) % n_edges}", f"edge{(e + 1) % n_edges}"]
    return ["hole:" + fdef["holes"][0], "hole:" + fdef["holes"][1]], []


def measure_part(cams, part_name, part, pose, noise, th, cfg):
    """As-built value, nominal value and signed deviation for each CAD feature."""
    with accel.op("plane_refinement_and_fits"):
        return _measure_part(cams, part_name, part, pose, noise, th, cfg)


def _measure_part(cams, part_name, part, pose, noise, th, cfg):
    pts = model_points(part, cfg)
    pix, frac = collect_edge_pixels(cams, pts, pose, cfg)
    centroid = outline_centroid(part)
    Rp, tp, plane_cov, plane_rms = (pose.R, pose.t, None, NAN)
    if pose.status == ACCEPT:
        Rp, tp, plane_cov, plane_rms = refine_plane(cams, pix, frac, pose, centroid, noise, th, cfg)
    pose.plane_rms_mm = plane_rms
    mm_per_px = float(np.mean([np.linalg.norm(c.C - pose.t) / c.K[0, 0] for c in cams]))
    sigma_pt = noise.edge_px * mm_per_px
    curv = (cfg.edge_blur_px * mm_per_px) ** 2
    out = []
    for fdef in part["features"]:
        names, extra = feature_groups(fdef, len(part["outline"]))
        fr = FeatureResult(part_name, fdef["id"], fdef["kind"], fdef["nominal"], fdef["tol"],
                           as_built=Result(fdef["id"], NAN, "mm"))
        views = [v for v in range(len(cams)) if all(frac[n][v] >= cfg.min_visible for n in names)]
        fr.views_used = len(views)
        fr.visible = max(min(frac[n][v] for n in names) for v in range(len(cams)))
        r = fr.as_built
        if pose.status != ACCEPT:
            r.status, r.reason = pose.status, "pose: " + pose.reason
            out.append(fr)
            continue
        if len(views) < cfg.min_views_feature:
            r.status = DIFFERENT
            r.reason = (f"insufficient visibility: edges found in {len(views)} view(s), needs "
                        f"{cfg.min_views_feature}; best visible fraction {fr.visible:.2f}, needs {cfg.min_visible:.2f}")
            out.append(fr)
            continue

        def group(n, R, t, use_views):
            return np.array([backproject_to_part(cams[v], p, R, t) for v in use_views
                             for p in pix.get(n, {}).get(v, [])]).reshape(-1, 2)

        # the neighbour edges are used if both have enough points in the views of this feature
        use_extra = bool(extra) and all(len(group(n, pose.R, pose.t, views)) >= th.min_fit_points for n in extra)

        def value_at(R, t, use_views):
            groups = [group(n, R, t, use_views) for n in names + (extra if use_extra else [])]
            return measure_value(fdef["kind"], groups, th, curv)

        val, ufit, rms, status, reason = value_at(Rp, tp, views)
        r.value, r.status, r.reason = val, status, reason
        if not math.isfinite(val):
            out.append(fr)
            continue
        per_view = [value_at(Rp, tp, [v])[0] for v in views]
        fr.view_spread = float(max(per_view) - min(per_view))
        # plane term: move the plane by one sigma along each principal direction
        u_pose2 = 0.0
        if plane_cov is not None:
            w_, vec = cv2.eigen(plane_cov)[1:]
            for j in range(3):
                d3 = math.sqrt(max(float(w_[j, 0]), 0.0)) * vec[j]
                R2, t2 = apply_delta(Rp, tp, plane_delta(Rp, None, d3), Rp @ centroid + tp)
                u_pose2 += (value_at(R2, t2, views)[0] - val) ** 2
        u_fit = max(sigma_pt, rms) * ufit
        # half of the blur correction of a hole is kept as uncertainty
        u_blur = 0.5 * curv / (val / 2.0) if fdef["kind"] == "hole_diameter" else 0.0
        r.u = math.sqrt(u_fit ** 2 + u_blur ** 2 + u_pose2 + (val * noise.calib_rel) ** 2)
        spread_limit = max(cfg.max_view_spread, cfg.view_spread_sigmas * u_fit * math.sqrt(len(views)))
        if r.status == ACCEPT and fr.view_spread > spread_limit:
            r.status = REPEAT
            r.reason = (f"views disagree by {fr.view_spread:.3f} mm, limit {spread_limit:.3f}; "
                        "check the calibration and the part plane")
        check_uncertainty(r, th)
        fr.deviation = val - fdef["nominal"]
        if r.status == ACCEPT:
            bound = th.coverage_k * r.u
            lo = conformance(val, bound, fdef["nominal"] - fdef["tol"])
            hi = conformance(-val, bound, -(fdef["nominal"] + fdef["tol"]))
            fr.decision = "PASS" if lo == "PASS" and hi == "PASS" else \
                ("FAIL" if "FAIL" in (lo, hi) else "UNDECIDED")
        out.append(fr)
    return out


def inspect(cams, cad, noise, th, cfg):
    """CAD-guided inspection of all objects in the views.
    Returns (list of PoseResult, list of FeatureResult)."""
    rots = rotation_hypotheses(cfg)
    with accel.op("canny_and_distance_transform"):
        dts = []
        for c in cams:
            edges = cv2.Canny(np.clip(c.gray, 0, 255).astype(np.uint8), 40, 100)
            dts.append(cv2.distanceTransform(255 - edges, cv2.DIST_L2, 3))
        dts = np.stack(dts)
    with accel.op("blob_detection_and_triangulation"):
        objects = generate_objects(cams, cfg)
    poses, feats = [], []
    for X0, nv in objects:
        best = None
        for name in sorted(cad):                       # identify the part: best pose score
            p = estimate_pose(cams, dts, name, cad[name], X0, nv, rots, noise, cfg)
            if best is None or p.score > best.score:
                best = p
        poses.append(best)
        if best.R is not None:
            feats += measure_part(cams, best.part, cad[best.part], best, noise, th, cfg)
    return poses, feats

# ---------------------------------------------------------------------------
# OpenCV baseline: one view, fiducial homography, contours
# ---------------------------------------------------------------------------


NO_PLANE_EVIDENCE = ("one view cannot show that the feature is in the fiducial plane; "
                     "use baseline_two_view, or give a bound of the plane offset")


def baseline_inspect(gray, fiducials_mm, cad, noise, th, cfg, subpixel=True, fid_px_hint=None, plane_evidence=None):
    """The plain OpenCV method on ONE view: threshold, contours, homography
    from four fiducials on the part plane, then the same fits.
    It has no CAD pose: it names a part by its number of holes, a hole by its
    size, and an edge pair by the sides of the minimum-area rectangle.

    A homography is valid only for points IN the fiducial plane, and one view
    cannot test that. So no result is accepted without evidence:
      plane_evidence = None            every result is COLLECT_DIFFERENT_DATA
      plane_evidence = (bound, standoff)   the feature is within `bound` mm of the
                                       fiducial plane (from a fixture or a second
                                       measurement) at camera distance `standoff` mm;
                                       the scale error bound / standoff goes into u
    fid_px_hint: approximate pixel positions of the fiducials, in the order of
    fiducials_mm (from a calibrated camera). Without it the fiducials are
    ordered by angle, which needs an upright view.
    Returns {part: {feature: Result}}."""
    g8 = np.clip(gray, 0, 255).astype(np.uint8)
    _, mask = cv2.threshold(g8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, hier = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    hier = hier[0]

    def refine(c):
        p = c.reshape(-1, 2).astype(np.float64)
        if not subpixel:
            return p
        out = []
        for i in range(len(p)):
            tan = p[(i + 3) % len(p)] - p[i - 3]
            ln = np.linalg.norm(tan)
            if ln < 1e-9:
                continue
            nrm = np.array([-tan[1], tan[0]]) / ln
            found, off = edge_search(gray, p[i], nrm, 3.0, cfg.min_gradient)
            if found:
                out.append(p[i] + off * nrm)
        return np.array(out)

    fid, parts = [], []
    for i, c in enumerate(contours):
        if hier[i][3] != -1:
            continue
        area = cv2.contourArea(c)
        if area >= cfg.min_blob_area_px:
            holes, k = [], hier[i][2]
            while k != -1:
                holes.append(contours[k])
                k = hier[k][0]
            parts.append((c, holes))
        elif area > 30:
            m = cv2.moments(c)
            fid.append([m["m10"] / m["m00"], m["m01"] / m["m00"]])
    out = {}
    if len(fid) != 4:
        return out
    fid = np.array(fid)
    fm = np.array(fiducials_mm, np.float64)
    if fid_px_hint is not None:
        order = [int(np.argmin(np.linalg.norm(fid - np.asarray(h), axis=1))) for h in fid_px_hint]
        if len(set(order)) != 4:
            return out
        fid = fid[order]
    else:
        ctr = fid.mean(axis=0)
        fid = fid[np.argsort(np.arctan2(fid[:, 1] - ctr[1], fid[:, 0] - ctr[0]))]
        fm = fm[np.argsort(np.arctan2(-(fm[:, 1] - fm[:, 1].mean()), fm[:, 0] - fm[:, 0].mean()))]
    Hm = plane_homography(fid, fm)
    mm_per_px = float(np.linalg.norm(fm[1] - fm[0]) / np.linalg.norm(fid[1] - fid[0]))
    sigma_pt = noise.edge_px * mm_per_px
    curv = (cfg.edge_blur_px * mm_per_px) ** 2 if subpixel else 0.0
    for outer, holes in parts:
        name = next((n for n in sorted(cad) if len(cad[n]["holes"]) == len(holes)), None)
        if name is None:
            continue
        op = pixels_to_plane(refine(outer), Hm)
        (cx, cy), (w, h), ang = cv2.minAreaRect(op.astype(np.float32))
        a = math.radians(ang)
        ax = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
        if h > w:
            ax, w, h = (ax[1], ax[0]), h, w
        rel = op - np.array([cx, cy])
        u, v = rel @ ax[0], rel @ ax[1]
        m = 3.0
        sides = {"long+": op[(v > h / 2 - 1.0) & (np.abs(u) < w / 2 - m)], "long-": op[(v < -h / 2 + 1.0) & (np.abs(u) < w / 2 - m)],
                 "short+": op[(u > w / 2 - 1.0) & (np.abs(v) < h / 2 - m)], "short-": op[(u < -w / 2 + 1.0) & (np.abs(v) < h / 2 - m)]}
        circles = sorted([pixels_to_plane(refine(hc), Hm) for hc in holes],
                         key=lambda q: -cv2.contourArea(q.astype(np.float32)))
        res = {}

        def put(fid_, kind, groups):
            val, ufit, rms, status, reason = measure_value(kind, groups, th, curv)
            r = Result(fid_, val, "mm", NAN, status, reason)
            if math.isfinite(val):
                u_plane = val * plane_evidence[0] / (plane_evidence[1] * math.sqrt(3)) if plane_evidence else 0.0
                r.u = math.sqrt((max(sigma_pt, rms) * ufit) ** 2 + (val * noise.scale_rel) ** 2 + u_plane ** 2)
            check_uncertainty(r, th)
            if r.status == ACCEPT and plane_evidence is None:
                r.status, r.reason = DIFFERENT, NO_PLANE_EVIDENCE
            res[fid_] = r

        if name == "plate_A" and len(circles) == 2:
            put("length", "edge_distance", [sides["short-"], sides["short+"]])
            put("width", "edge_distance", [sides["long-"], sides["long+"]])
            put("H1_diameter", "hole_diameter", [circles[0]])
            put("H2_diameter", "hole_diameter", [circles[1]])
            cands = [measure_value("hole_to_edge", [circles[0], sides[k]], th, curv) for k in ("long-", "long+")]
            best = min(range(2), key=lambda i: cands[i][0])
            put("H1_to_edge0", "hole_to_edge", [circles[0], sides[("long-", "long+")[best]]])
            put("H1_H2_distance", "hole_distance", [circles[0], circles[1]])
        elif len(circles) == 1:
            put("H1_diameter", "hole_diameter", [circles[0]])
        out[name] = res
    return out

def baseline_two_view(cam_a, cam_b, fiducials_mm, cad, noise, th, cfg):
    """The baseline with evidence of the plane from a second calibrated view.
    Each view has its own homography from the same fiducials. A feature in the
    fiducial plane has the same size in both. A feature off the plane does
    not (parallax). The value is from view a; it is accepted only if view b
    agrees. Agreement is evidence, not proof: two views with the same
    obliquity can agree on a part that is off the plane."""
    fid3 = np.array([(x, y, 0.0) for x, y in fiducials_mm])
    seen = (1.0, float("inf"))                          # evidence comes from the comparison below
    a = baseline_inspect(cam_a.gray, fiducials_mm, cad, noise, th, cfg, True, cam_a.project(fid3), seen)
    b = baseline_inspect(cam_b.gray, fiducials_mm, cad, noise, th, cfg, True, cam_b.project(fid3), seen)
    out = {}
    for part in a:
        out[part] = {}
        for fid_, r in a[part].items():
            other = b.get(part, {}).get(fid_)
            if r.status == ACCEPT:
                if other is None or not math.isfinite(other.value):
                    r.status, r.reason = DIFFERENT, "the feature was not measured in the second view; " + NO_PLANE_EVIDENCE
                else:
                    diff = abs(r.value - other.value)
                    limit = max(cfg.max_view_spread, cfg.view_spread_sigmas * math.hypot(r.u, other.u))
                    if diff > limit:
                        r.status = DIFFERENT
                        r.reason = (f"two views differ by {diff:.3f} mm, limit {limit:.3f}: "
                                    "the feature is not in the fiducial plane")
                    else:
                        r.reason = f"ok; a second view agrees within {diff:.3f} mm"
            out[part][fid_] = r
        # A part is rigid: if one of its features shows that it is off the plane, no
        # feature of that part is accepted. A small feature alone cannot show it: a
        # 0.6 % scale error is 0.6 mm on 100 mm, but only 0.05 mm on 8 mm.
        off = [(k, r.reason) for k, r in sorted(out[part].items()) if "not in the fiducial plane" in r.reason]
        if off:
            for k, r in out[part].items():
                if r.status == ACCEPT:
                    r.status = DIFFERENT
                    r.reason = f"the part is not in the fiducial plane (feature {off[0][0]}: {off[0][1].split(':')[0]})"
    return out


def edge_case_suite(fx, th):
    """Unit cases for the CAD measurement functions, from the fixture file.
    Returns {name: Result}."""
    out = {}
    for c in fx.get("edge_cases", []):
        val, _, _, status, reason = measure_value(c["kind"], [np.asarray(g, np.float64) for g in c["groups"]], th)
        out[c["name"]] = Result(c["name"], val, "mm", NAN, status, reason)
    return out

# ---------------------------------------------------------------------------
# command line: run both methods on the same captures and compare
# ---------------------------------------------------------------------------


def load_cameras(scene, folder):
    cams = []
    for v in scene["views"]:
        img = cv2.imread(os.path.join(folder, v["image"]), cv2.IMREAD_UNCHANGED)
        cams.append(Camera(np.array(v["K"], float), np.array(v["R"], float), np.array(v["t"], float), to_gray(img)))
    return cams


def paint_occluders(cams, scene, patches_by_part):
    """Failure cases: cover regions of a part with a patch of the part's own grey
    (tape over a hole). Uses the true pose of the synthetic scene."""
    out = []
    for c in cams:
        g = c.gray.copy()
        for part, patches in patches_by_part.items():
            R, t = np.array(scene["true_pose"][part]["R"]), np.array(scene["true_pose"][part]["t"])
            for pa in patches:
                h = pa["size"] / 2.0
                cx, cy = pa["center"]
                quad = np.array([[cx - h, cy - h, 0], [cx + h, cy - h, 0], [cx + h, cy + h, 0], [cx - h, cy + h, 0]]) @ R.T + t
                cv2.fillPoly(g, [np.rint(c.project(quad)).astype(np.int32)], 205.0)
        out.append(Camera(c.K, c.R, c.t, g))
    return out


def fmt_result(r):
    val = "n/a" if not math.isfinite(r.value) else f"{r.value:.3f}"
    unc = "n/a" if not math.isfinite(r.u) else f"{r.u:.4f}"
    return f"{val} +/- {unc} mm | {r.status} | {r.reason}"


def main(path, out_json=None, scenes=None):
    with open(path) as f:
        fx = json.load(f)
    folder = os.path.dirname(os.path.abspath(path))
    th, cfg = Thresholds(), InspectConfig()
    noise = Noise(calib_rel=fx["calibration_rel_uncertainty"], scale_rel=fx["calibration_rel_uncertainty"])
    # real captures have no synthetic reference and no true pose: those columns are then "n/a"
    truth, limit = fx.get("reference_synthetic"), fx.get("accuracy_limit_mm", 0.05)
    failed = 0
    record = {"results": {}, "timing_s": {}}

    def keep(key, r):
        record["results"][key] = {"value": r.value if math.isfinite(r.value) else None, "status": r.status}

    for sname in (scenes or fx["scene_order"]):
        scene = fx["scenes"][sname]
        with accel.op("image_decode_and_grey"):
            cams = load_cameras(scene, folder)
        t0 = time.perf_counter()
        poses, feats = inspect(cams, fx["cad"], noise, th, cfg)
        t_cad = time.perf_counter() - t0
        for p in poses:
            perr = "pose error n/a"
            if "true_pose" in scene and p.R is not None:
                rot_err = rotation_angle_deg(np.array(scene["true_pose"][p.part]["R"]), p.R)
                pos_err = float(np.linalg.norm(p.t - np.array(scene["true_pose"][p.part]["t"])))
                perr = f"rotation error {rot_err:.2f} deg | position error {pos_err:.2f} mm"
            print(f"{sname}.pose.{p.part} | views {p.views} | score {p.score:.2f} | edge RMS {p.rms_px:.2f} px | "
                  f"{perr} | "
                  f"runner-up {p.runner_up_score:.2f} at {p.runner_up_angle_deg:.0f} deg | "
                  f"view agreement {p.plane_rms_mm:.3f} mm | {p.status} | {p.reason}")
        for fr in feats:
            keep(f"{sname}.cad.{fr.part}.{fr.feature}", fr.as_built)
            print(f"{sname}.cad.{fr.part}.{fr.feature} = {fmt_result(fr.as_built)}")
            tail = "reference n/a"
            if truth:
                ref = truth[fr.part][fr.feature]
                err = fr.as_built.value - ref
                ok = fr.as_built.status == ACCEPT and math.isfinite(err) and abs(err) <= limit
                failed += 0 if ok else 1
                tail = f"reference {ref:.3f} | error {err:+.3f} | {'WITHIN' if ok else 'OUTSIDE'} {limit:.2f}"
            print(f"{sname}.cad.{fr.part}.{fr.feature}.report | nominal {fr.nominal:.3f} | deviation {fr.deviation:+.3f} | "
                  f"tol {fr.tol:.2f} | {fr.decision} | views {fr.views_used} | spread {fr.view_spread:.3f} | {tail}")
        cam0 = cams[fx["baseline_view"]]
        # baseline 1: one view, no evidence of the plane. baseline 2: a second view gives the evidence.
        one = baseline_inspect(cam0.gray, fx["fiducials_mm"], fx["cad"], noise, th, cfg, True)
        raw = baseline_inspect(cam0.gray, fx["fiducials_mm"], fx["cad"], noise, th, cfg, False)
        t0 = time.perf_counter()
        two = baseline_two_view(cam0, cams[fx["baseline_check_view"]], fx["fiducials_mm"], fx["cad"], noise, th, cfg)
        t_base = time.perf_counter() - t0
        for tag, base in (("baseline1", one), ("baseline2", two)):
            for part in sorted(base):
                for fid_ in sorted(base[part]):
                    r = base[part][fid_]
                    keep(f"{sname}.{tag}.{part}.{fid_}", r)
                    print(f"{sname}.{tag}.{part}.{fid_} = {fmt_result(r)}")
                    if truth and tag == "baseline2":
                        ref = truth[part][fid_]
                        print(f"{sname}.{tag}.{part}.{fid_}.report | reference {ref:.3f} | error {r.value - ref:+.3f} | "
                              f"error without sub-pixel edges {raw[part][fid_].value - ref:+.3f}")
        record["timing_s"][sname] = {"cad": t_cad, "baseline": t_base}
        print(f"timing | {sname} | CAD-guided {t_cad:.2f} s ({len(cams)} views) | baseline {t_base:.3f} s (2 views) | "
              "this machine, not the target hardware", file=sys.stderr)
        if sname == fx["scene_order"][0] and "occluders" in fx and "true_pose" in scene:   # failure cases, same captures
            for case in sorted(fx["occluders"]):
                poses2, feats2 = inspect(paint_occluders(cams, scene, fx["occluders"][case]), fx["cad"], noise, th, cfg)
                for p in poses2:
                    if p.part == "plate_A":
                        print(f"FAIL_{case}.pose | score {p.score:.2f} | runner-up {p.runner_up_score:.2f} at "
                              f"{p.runner_up_angle_deg:.0f} deg | {p.status} | {p.reason}")
                for fr in feats2:
                    if fr.part == "plate_A":
                        keep(f"FAIL_{case}.{fr.part}.{fr.feature}", fr.as_built)
                        print(f"FAIL_{case}.{fr.feature} = {fmt_result(fr.as_built)}")
    if not scenes:
        for name, r in edge_case_suite(fx, th).items():
            keep(f"edge_case.{name}", r)
            print(f"edge_case.{name} = {fmt_result(r)}")
        # the decision an operator relies on: each listed result must have the listed status,
        # and a result that is not accepted must never be compared as a number
        wrong = 0
        for key, exp in sorted(fx.get("expected_status", {}).items()):
            got = record["results"].get(key, {"status": "MISSING", "value": None})
            ok = (got["status"] not in (ACCEPT, "MISSING")) if exp == "NOT_ACCEPT" else \
                (got["status"] == exp and (exp != ACCEPT or got["value"] is not None))
            wrong += 0 if ok else 1
            print(f"status_check.{key} | expected {exp} | got {got['status']} | {'MATCH' if ok else 'MISMATCH'}")
        for key, exp in sorted(fx.get("expected_value", {}).items()):
            got = record["results"].get(key, {"value": None})["value"]
            ok = got is not None and abs(got - exp) <= fx["expected_tolerance_mm"]
            wrong += 0 if ok else 1
            print(f"value_check.{key} | expected {exp:.3f} | got {'n/a' if got is None else '%.3f' % got} | "
                  f"{'MATCH' if ok else 'MISMATCH'}")
        print(f"summary | {wrong} status or value checks failed")
        failed += wrong
    if truth:
        print(f"summary | {failed} failures in total (CAD-guided features outside {limit:.2f} mm of the synthetic "
              "reference or not accepted, plus status and value checks)")
    else:
        print("summary | no reference values in the fixture file; accuracy is not evaluated")
    if out_json:
        with open(out_json, "w") as f:
            json.dump(record, f, indent=1)
    return failed


def bench(path, scene_name, repeats):
    """Timing mode: load one scene once, run the inspection 1 + repeats times.
    Prints one JSON line. The first run includes compilation for the JAX backend."""
    with open(path) as f:
        fx = json.load(f)
    folder = os.path.dirname(os.path.abspath(path))
    th, cfg = Thresholds(), InspectConfig()
    noise = Noise(calib_rel=fx["calibration_rel_uncertainty"], scale_rel=fx["calibration_rel_uncertainty"])
    scene = fx["scenes"][scene_name or fx["scene_order"][0]]
    t0 = time.perf_counter()
    cams = load_cameras(scene, folder)
    load_s = time.perf_counter() - t0
    runs, feats = [], []
    for i in range(1 + repeats):
        if i == 1:
            accel.reset_log()                       # the operation log covers the warmed-up runs only
        t0 = time.perf_counter()
        _, feats = inspect(cams, fx["cad"], noise, th, cfg)
        runs.append(time.perf_counter() - t0)
    truth = fx.get("reference_synthetic")
    err = max(abs(f.as_built.value - truth[f.part][f.feature]) for f in feats) if truth else None
    n = max(repeats, 1)
    print(json.dumps({"backend": BACKEND.describe(), "load_s": load_s, "first_run_s": runs[0], "warm_runs_s": runs[1:],
                      "max_abs_error_mm": err,
                      "values": {f"{f.part}.{f.feature}": f.as_built.value for f in feats if math.isfinite(f.as_built.value)},
                      "ops": {k: {"where": v["where"], "calls_per_run": v["calls"] / n, "seconds_per_run": v["seconds"] / n}
                              for k, v in accel.LOG.items()}}))
    return 0


def print_ops_report(path=None):
    """Which operation ran where. Returns True if an operation ran on an accelerator."""
    print("operation | ran on | calls | seconds", file=sys.stderr)
    for k, v in accel.LOG.items():
        print(f"{k} | {v['where']} | {v['calls']} | {v['seconds']:.3f}", file=sys.stderr)
    on_acc = sorted(k for k, v in accel.LOG.items() if BACKEND.is_accelerator and v["where"] == BACKEND.where)
    if on_acc:
        acc_msg = ", ".join(on_acc)
    elif BACKEND.name == "jax":
        acc_msg = "none (JAX found no accelerator, the tensor operations ran on the CPU)"
    elif BACKEND.name == "torch":
        acc_msg = "none (PyTorch found no accelerator, the tensor operations ran on the CPU)"
    else:
        acc_msg = "none (NumPy backend)"
    print("operations on an accelerator: " + acc_msg, file=sys.stderr)
    if path:
        with open(path, "w") as f:
            json.dump({"backend": BACKEND.describe(), "ops": accel.LOG, "on_accelerator": on_acc}, f, indent=1)
    return bool(on_acc)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="CAD-guided inspection (3PT-inspired) and the OpenCV baseline")
    ap.add_argument("fixture")
    ap.add_argument("out_json", nargs="?")
    ap.add_argument("--accel", choices=["none", "numpy", "jax", "torch"], default="none",
                    help="where the two tensor operations run: NumPy on the CPU host, JAX, or PyTorch / TorchTPU")
    ap.add_argument("--scene", help="run this scene only")
    ap.add_argument("--bench", type=int, metavar="N", help="timing mode: 1 + N inspections of one scene, JSON output")
    ap.add_argument("--ops-report", metavar="FILE", help="write which operation ran where")
    ap.add_argument("--require-accelerator", action="store_true",
                    help="exit code 3 if no operation ran on a GPU, MPS or TPU")
    a = ap.parse_args()
    try:
        set_backend(a.accel)
    except ImportError:
        if a.accel == "torch":
            print("PyTorch is not installed: python3 -m pip install -r requirements-torch.txt --extra-index-url https://download.pytorch.org/whl/cpu", file=sys.stderr)
        else:
            print("JAX is not installed: python3 -m pip install -r requirements-accel.txt", file=sys.stderr)
        sys.exit(4)
    if a.bench is not None:
        sys.exit(bench(a.fixture, a.scene, a.bench))
    code = 1 if main(a.fixture, a.out_json, [a.scene] if a.scene else None) else 0
    if a.ops_report or a.accel not in ("none", "numpy") or a.require_accelerator:
        on_acc = print_ops_report(a.ops_report)
        if a.require_accelerator and not on_acc:
            code = 3
    sys.exit(code)
