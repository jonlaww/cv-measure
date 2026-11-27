#!/usr/bin/env python3
"""cv_measure.py - computer vision measurement functions with built-in checks.

Python / OpenCV. Every function has a C++ twin with the same name in
cv_measure.cpp. Run `python3 cv_measure.py`: the C++ program prints the same
lines, so `diff` checks one implementation against the other.

Every measurement returns a Result:
    value, units, u (standard uncertainty, 1 sigma, NaN = not supported),
    status (ACCEPT | REPEAT_CAPTURE | COLLECT_DIFFERENT_DATA), reason.

Units: pixel inputs are named *_px. All other lengths are in the unit of your
scale reference or calibration (millimetres in the examples).
"""
import json
import math
import sys
from dataclasses import dataclass, field

import cv2
import numpy as np

NAN = float("nan")
DEGENERATE = 1e-12      # relative size below which a point set has no extent
ACCEPT = "ACCEPT"
REPEAT = "REPEAT_CAPTURE"              # same setup, new image: noise, blur, bad match
DIFFERENT = "COLLECT_DIFFERENT_DATA"   # this data cannot support the measurement

# ---------------------------------------------------------------------------
# RESULT TYPE, THRESHOLDS, INPUT UNCERTAINTIES
# ---------------------------------------------------------------------------


@dataclass
class Thresholds:
    """Acceptance limits. Change them for your application."""
    max_fit_rms: float = 0.05           # line, circle, plane residual RMS (mm)
    min_fit_points: int = 6
    min_arc_deg: float = 90.0           # visible arc for a circle fit
    min_plane_aspect: float = 0.05      # spread of plane points: short / long
    max_reproj_px: float = 0.5          # stereo reprojection error
    min_ray_angle_deg: float = 2.0      # angle between the two stereo rays
    max_rel_uncertainty: float = 0.05   # k * u / |value|
    max_accuracy_error: float = 0.05    # independent check, signed error (mm)
    coverage_k: float = 2.0             # k = 2 is about 95 % for a normal error


@dataclass
class Noise:
    """Input standard uncertainties (1 sigma). Measure them for your setup."""
    edge_px: float = 0.25       # edge or point location in the image
    match_px: float = 0.25      # stereo match, each coordinate
    scale_rel: float = 0.002    # relative uncertainty of the plane scale
    calib_rel: float = 0.002    # relative uncertainty of f and of the baseline
    z: float = 0.01             # depth noise of a height map (mm)
    register: float = 0.05      # registration of one mosaic tile to the next (mm)


@dataclass
class Result:
    name: str
    value: float
    units: str
    u: float = NAN
    status: str = ACCEPT
    reason: str = "ok"
    bound: float = NAN      # worst-case absolute error bound (NaN = not supported)


def check_uncertainty(r, th):
    """Last gate of each measurement. An accepted result must be a finite
    number, and its expanded uncertainty must not be too large."""
    if r.status == ACCEPT and not math.isfinite(r.value):
        r.status, r.reason = DIFFERENT, "the result is not a finite number"
    if r.status == ACCEPT and math.isfinite(r.u) and r.value != 0:
        rel = th.coverage_k * r.u / abs(r.value)
        if rel > th.max_rel_uncertainty:
            r.status = DIFFERENT
            r.reason = (f"expanded uncertainty is {100 * rel:.1f} % of the value, "
                        f"limit {100 * th.max_rel_uncertainty:.1f} %")
    return r


# What each goal needs. Each entry is a list of alternatives.
REQUIREMENTS = {
    "planar_length": ["scale_on_plane", "homography"],
    "planar_area": ["scale_on_plane", "homography"],
    "physical_angle": ["fronto_parallel_view", "homography", "stereo_pair", "mesh"],
    "point_3d": ["stereo_pair"],
    "groove_depth": ["depth_profile", "stereo_pair", "height_map"],
    "surface_area": ["height_map", "mesh"],
    "removed_volume": ["height_map"],
    "enclosed_volume": ["closed_mesh", "open_mesh_and_base_plane"],
    "mosaic_area": ["common_metric_plane"],
}


def check_inputs(goal, available):
    """Input validity: do the available data support the requested goal?"""
    needs = REQUIREMENTS[goal]
    if any(n in available for n in needs):
        return Result(goal, NAN, "", NAN, ACCEPT, "ok")
    return Result(goal, NAN, "", NAN, DIFFERENT,
                  f"{goal} needs one of [{', '.join(needs)}], "
                  f"have [{', '.join(sorted(available))}]")


def accuracy_check(measured, reference, u_reference, th):
    """Independent accuracy check. `reference` is the known size of a feature
    that was NOT used for calibration or scale. value = signed error."""
    err = measured.value - reference
    u = math.hypot(measured.u if math.isfinite(measured.u) else 0.0, u_reference)
    r = Result("accuracy:" + measured.name, err, measured.units, u)
    if not (math.isfinite(measured.value) and math.isfinite(reference) and math.isfinite(u_reference)):
        r.status, r.reason = DIFFERENT, "the measured value or the reference is not a finite number"
    elif measured.status != ACCEPT:
        r.status, r.reason = measured.status, "measurement was not accepted: " + measured.reason
    elif abs(err) > th.max_accuracy_error:
        r.status = DIFFERENT
        r.reason = (f"signed error {err:+.3f} exceeds {th.max_accuracy_error:.3f}; "
                    "recalibrate or correct the scale")
    elif abs(err) > th.coverage_k * u:
        r.status = DIFFERENT
        r.reason = (f"signed error {err:+.3f} is outside the stated interval "
                    f"{th.coverage_k * u:.3f}; the uncertainty estimate is too small")
    return r

def clearance_error_bound(eps_d, eps_r):
    """Worst-case error of clearance = d - r, if |d error| <= eps_d and
    |r error| <= eps_r. No independence assumption.
    Lean: CvMeasure.clearance_error_bound."""
    return eps_d + eps_r


def conformance(value, bound, lower_limit):
    """Decision against a minimum limit with a worst-case bound.
    PASS: the true value is at least the limit   (Lean: conformance_pass).
    FAIL: the true value is below the limit      (Lean: conformance_fail).
    UNDECIDED: the measurement cannot decide; decrease the bound."""
    if not (math.isfinite(value) and math.isfinite(bound) and math.isfinite(lower_limit)):
        return "UNDECIDED"
    if value - bound >= lower_limit:
        return "PASS"
    if value + bound < lower_limit:
        return "FAIL"
    return "UNDECIDED"

# ---------------------------------------------------------------------------
# 0. SCALE: pixels -> physical units on a plane
# ---------------------------------------------------------------------------


def scale_from_reference(p1_px, p2_px, known_length, u_length, noise):
    """mm per pixel from two image points a known distance apart.
    Valid only on the plane of the reference, with that plane parallel to
    the sensor. u combines the reference tolerance and two edge locations."""
    d = math.hypot(p2_px[0] - p1_px[0], p2_px[1] - p1_px[1])
    s = known_length / d
    rel = math.hypot(u_length / known_length, math.sqrt(2) * noise.edge_px / d)
    return Result("scale", s, "mm/px", s * rel)


def measure_length(p_px, q_px, scale, noise, th):
    """Length in a scaled plane: L = s * d_px."""
    d = math.hypot(q_px[0] - p_px[0], q_px[1] - p_px[1])
    u = math.hypot(d * scale.u, scale.value * math.sqrt(2) * noise.edge_px)
    return check_uncertainty(Result("length", scale.value * d, "mm", u,
                                    scale.status, scale.reason), th)


def plane_homography(ref_px, ref_mm):
    """3x3 homography H: image pixels -> plane coordinates (mm). Needs >= 4
    reference points on the plane. Removes the perspective of an oblique view."""
    H, _ = cv2.findHomography(np.asarray(ref_px, np.float64),
                              np.asarray(ref_mm, np.float64), 0)
    return H


def pixels_to_plane(pts_px, H):
    """Apply H to Nx2 undistorted pixel points. Returns Nx2 plane points."""
    pts = np.asarray(pts_px, np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, H).reshape(-1, 2)

# ---------------------------------------------------------------------------
# 1. EUCLIDEAN GEOMETRY  (3-vectors; give 2D points as (x, y, 0))
# ---------------------------------------------------------------------------


def _v(p):
    p = np.asarray(p, np.float64).ravel()
    return np.array([p[0], p[1], p[2] if p.size > 2 else 0.0])


def _unit(d):
    d = _v(d)
    return d / np.linalg.norm(d)


def dist_points(p, q):
    """|q - p|"""
    return float(np.linalg.norm(_v(q) - _v(p)))


def project_point_line(p, a, d):
    """Foot of the perpendicular from p to the line a + t d."""
    a, d = _v(a), _unit(d)
    return a + ((_v(p) - a) @ d) * d


def dist_point_line(p, a, d):
    """Perpendicular distance from p to the line a + t d."""
    return float(np.linalg.norm(_v(p) - project_point_line(p, a, d)))


def dist_point_plane(p, c, n):
    """Signed distance from p to the plane through c with normal n."""
    return float((_v(p) - _v(c)) @ _unit(n))


def project_point_plane(p, c, n):
    """Foot of the perpendicular from p to the plane."""
    return _v(p) - dist_point_plane(p, c, n) * _unit(n)


def angle_between_deg(u, v):
    """Angle between two directions, 0..180 deg. Edges: use edge directions.
    Faces: use normals. The interior (dihedral) angle between two faces is
    180 deg minus the angle between their outward normals."""
    u, v = _v(u), _v(v)
    return math.degrees(math.atan2(np.linalg.norm(np.cross(u, v)), u @ v))


def intersect_lines_2d(a1, d1, a2, d2):
    """Intersection of two lines in a plane. Returns (ok, point).
    ok is False if the lines are parallel within 1e-9 rad."""
    a1, d1, a2, d2 = _v(a1), _unit(d1), _v(a2), _unit(d2)
    den = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(den) < 1e-9:
        return False, np.full(3, NAN)
    w = a2 - a1
    t = (w[0] * d2[1] - w[1] * d2[0]) / den
    return True, a1 + t * d1


def intersect_line_plane(a, d, c, n):
    """Point where the line a + t d meets the plane (c, n). Returns (ok, point).
    ok is False if the line is parallel to the plane."""
    a, d, n = _v(a), _unit(d), _unit(n)
    den = d @ n
    if abs(den) < 1e-9:
        return False, np.full(3, NAN)
    return True, a + (((_v(c) - a) @ n) / den) * d


def intersect_planes(c1, n1, c2, n2):
    """Line where two planes meet. Returns (ok, point, direction). The point
    is the point of the line nearest the origin. ok is False if parallel."""
    n1, n2 = _unit(n1), _unit(n2)
    d = np.cross(n1, n2)
    dd = d @ d
    if dd < 1e-18:
        return False, np.full(3, NAN), np.full(3, NAN)
    h1, h2 = _v(c1) @ n1, _v(c2) @ n2
    p = (h1 * np.cross(n2, d) + h2 * np.cross(d, n1)) / dd
    return True, p, d / math.sqrt(dd)

def point_segment_distance(p, a, b):
    """Distance from p to the finite segment a-b, in a plane.
    Project p on the line, then limit the parameter to [0, L]: if the foot is
    past an end, the nearest point is that endpoint.
    Returns (distance, nearest_point, at_endpoint).
    Lean: CvMeasure.nearestOnSegment, nearestOnSegment_le."""
    p, a, b = _v(p), _v(a), _v(b)
    length = float(np.linalg.norm(b - a))
    d = (b - a) / length
    t0 = float((p - a) @ d)
    q = a + max(0.0, min(length, t0)) * d
    return float(np.linalg.norm(p - q)), q, not (0.0 <= t0 <= length)


def hole_to_segment_clearance(center, radius, a, b):
    """Minimum clearance from a circle to a finite edge with KNOWN ends a, b:
    (distance from the centre to the nearest point of the segment) - radius.
    Valid for all positions of the foot. Lean: CvMeasure.min_clearance_segment."""
    dist, _, at_end = point_segment_distance(center, a, b)
    r = Result("clearance", dist - radius, "mm")
    if r.value <= 0:
        r.status, r.reason = DIFFERENT, "hole touches or crosses the edge"
    elif at_end:
        r.reason = "ok; the nearest point is an end of the edge (a corner)"
    return r

# --- fits with residuals and conditioning checks ---------------------------


@dataclass
class LineFit:
    point: np.ndarray = None      # centroid
    dir: np.ndarray = None        # unit direction, toward +x
    rms: float = NAN              # perpendicular residual RMS (n - 2 dof)
    n: int = 0
    s_min: float = NAN            # extent of the data along the line
    s_max: float = NAN
    sss: float = NAN              # sum of s^2 (for the uncertainty of the fit)
    status: str = ACCEPT
    reason: str = "ok"


def fit_line_2d(pts, th):
    """Total-least-squares line (principal axis of the points)."""
    P = np.asarray(pts, np.float64).reshape(-1, 2)
    f = LineFit(n=len(P))
    if f.n < th.min_fit_points:
        f.status = DIFFERENT
        f.reason = f"line fit has {f.n} points, needs {th.min_fit_points}"
        return f
    c = P.mean(axis=0)
    Q = P - c
    sxx, syy, sxy = (Q[:, 0] ** 2).sum(), (Q[:, 1] ** 2).sum(), (Q[:, 0] * Q[:, 1]).sum()
    if not np.isfinite(P).all() or sxx + syy <= DEGENERATE * max(1.0, float((c ** 2).sum())):
        f.status, f.reason = DIFFERENT, "line fit: the points are not finite or are all at one position"
        return f
    ang = 0.5 * math.atan2(2 * sxy, sxx - syy)
    d = np.array([math.cos(ang), math.sin(ang)])
    if d[0] < 0:
        d = -d
    s = Q @ d
    r = Q[:, 0] * d[1] - Q[:, 1] * d[0]
    f.point, f.dir = c, d
    f.rms = math.sqrt((r ** 2).sum() / (f.n - 2))
    f.s_min, f.s_max, f.sss = float(s.min()), float(s.max()), float((s ** 2).sum())
    if f.rms > th.max_fit_rms:
        f.status = REPEAT
        f.reason = f"line fit RMS {f.rms:.3f} exceeds {th.max_fit_rms:.3f}"
    return f


@dataclass
class CircleFit:
    center: np.ndarray = None
    radius: float = NAN
    rms: float = NAN              # radial residual RMS (n - 3 dof)
    arc_deg: float = NAN          # angular span that the points cover
    cov: np.ndarray = None        # covariance of (cx, cy, r) for unit point noise
    n: int = 0
    status: str = ACCEPT
    reason: str = "ok"


def fit_circle_2d(pts, th):
    """Algebraic (Kasa) circle fit: x^2 + y^2 = 2 a x + 2 b y + c."""
    P = np.asarray(pts, np.float64).reshape(-1, 2)
    f = CircleFit(n=len(P))
    if f.n < th.min_fit_points:
        f.status = DIFFERENT
        f.reason = f"circle fit has {f.n} points, needs {th.min_fit_points}"
        return f
    m = P.mean(axis=0)
    Q = P - m
    A = np.column_stack([2 * Q[:, 0], 2 * Q[:, 1], np.ones(f.n)])
    b = (Q ** 2).sum(axis=1).reshape(-1, 1)
    # the points must spread in two directions: one point or one straight line has no circle
    sv = cv2.SVDecomp(Q)[0].ravel() if np.isfinite(P).all() else np.zeros(2)
    if sv[0] <= 0 or sv[1] <= 1e-6 * sv[0]:
        f.status, f.reason = DIFFERENT, "circle fit: the points are not finite, at one position, or on one straight line"
        return f
    _, sol = cv2.solve(A, b, flags=cv2.DECOMP_SVD)
    a0, b0, c0 = sol.ravel()
    if not (np.isfinite(sol).all() and c0 + a0 * a0 + b0 * b0 > 0):
        f.status, f.reason = DIFFERENT, "circle fit: no finite circle through the points"
        return f
    f.center = m + np.array([a0, b0])
    f.radius = math.sqrt(c0 + a0 * a0 + b0 * b0)
    dx, dy = P[:, 0] - f.center[0], P[:, 1] - f.center[1]
    rho = np.hypot(dx, dy)
    f.rms = math.sqrt(((rho - f.radius) ** 2).sum() / (f.n - 3))
    ang = np.sort(np.degrees(np.arctan2(dy, dx)))
    gaps = np.diff(np.concatenate([ang, [ang[0] + 360.0]]))
    f.arc_deg = 360.0 - float(gaps.max())
    J = np.column_stack([dx / rho, dy / rho, np.ones(f.n)])
    f.cov = cv2.invert(J.T @ J, flags=cv2.DECOMP_SVD)[1]
    if f.arc_deg < th.min_arc_deg:
        f.status = DIFFERENT
        f.reason = (f"circle fit sees a {f.arc_deg:.1f} deg arc, "
                    f"needs {th.min_arc_deg:.1f} deg")
    elif f.rms > th.max_fit_rms:
        f.status = REPEAT
        f.reason = f"circle fit RMS {f.rms:.3f} exceeds {th.max_fit_rms:.3f}"
    return f


@dataclass
class PlaneFit:
    centroid: np.ndarray = None
    normal: np.ndarray = None     # unit normal with n_z >= 0
    rms: float = NAN              # perpendicular residual RMS (n - 3 dof)
    aspect: float = NAN           # in-plane spread: short axis / long axis
    n: int = 0
    status: str = ACCEPT
    reason: str = "ok"


def fit_plane_3d(pts, th):
    """Least-squares plane (SVD of the centred points)."""
    P = np.asarray(pts, np.float64).reshape(-1, 3)
    f = PlaneFit(n=len(P))
    if f.n < th.min_fit_points:
        f.status = DIFFERENT
        f.reason = f"plane fit has {f.n} points, needs {th.min_fit_points}"
        return f
    c = P.mean(axis=0)
    if not np.isfinite(P).all():
        f.status, f.reason = DIFFERENT, "plane fit: a point is not finite"
        return f
    w, _, vt = cv2.SVDecomp(P - c)
    w = w.ravel()
    if w[0] <= DEGENERATE * max(1.0, float(np.linalg.norm(c))):      # rank 0: before any division
        f.status, f.reason = DIFFERENT, "plane fit: all points are at one position"
        return f
    n = vt[2] if vt[2, 2] >= 0 else -vt[2]
    f.centroid, f.normal = c, n
    f.rms = math.sqrt((((P - c) @ n) ** 2).sum() / (f.n - 3))
    f.aspect = float(w[1] / w[0])
    if f.aspect < th.min_plane_aspect:
        f.status = DIFFERENT
        f.reason = (f"plane fit points are almost on one line "
                    f"(aspect {f.aspect:.3f}, needs {th.min_plane_aspect:.3f})")
    elif f.rms > th.max_fit_rms:
        f.status = REPEAT
        f.reason = f"plane fit RMS {f.rms:.3f} exceeds {th.max_fit_rms:.3f}"
    return f


def hole_to_edge_clearance(hole_pts, edge_pts, sigma_pt, scale_rel, th):
    """Shortest distance from a circular hole to a straight edge.
    clearance = (perpendicular distance from hole centre to edge) - radius.
    Points are in plane units (mm). sigma_pt = point noise in the same unit."""
    r = Result("clearance", NAN, "mm")
    cf, lf = fit_circle_2d(hole_pts, th), fit_line_2d(edge_pts, th)
    if cf.center is None:                     # too few points: no fit at all
        r.status, r.reason = cf.status, cf.reason
        return r
    if lf.point is None:
        r.status, r.reason = lf.status, lf.reason
        return r
    nrm = np.array([-lf.dir[1], lf.dir[0]])
    w = cf.center - lf.point
    side = 1.0 if w @ nrm >= 0 else -1.0
    r.value = abs(w @ nrm) - cf.radius
    s0 = w @ lf.dir
    sc, sl = max(sigma_pt, cf.rms), max(sigma_pt, lf.rms)
    g = np.array([side * nrm[0], side * nrm[1], -1.0])
    u_circle2 = sc * sc * float(g @ cf.cov @ g)
    u_line2 = sl * sl * (1.0 / lf.n + s0 * s0 / lf.sss)
    r.u = math.sqrt(u_circle2 + u_line2 + (r.value * scale_rel) ** 2)
    # worst-case bound: inputs within k sigma, no independence assumption
    gd = np.array([side * nrm[0], side * nrm[1], 0.0])
    k, dist = th.coverage_k, abs(w @ nrm)
    eps_d = k * math.sqrt(sc * sc * float(gd @ cf.cov @ gd) + u_line2) + dist * k * scale_rel
    eps_r = k * sc * math.sqrt(cf.cov[2, 2]) + cf.radius * k * scale_rel
    r.bound = clearance_error_bound(eps_d, eps_r)
    if cf.status != ACCEPT:
        r.status, r.reason = cf.status, cf.reason
    elif lf.status != ACCEPT:
        r.status, r.reason = lf.status, lf.reason
    elif s0 < lf.s_min or s0 > lf.s_max:
        out = lf.s_min - s0 if s0 < lf.s_min else s0 - lf.s_max
        r.status = DIFFERENT
        r.reason = (f"perpendicular foot is {out:.3f} beyond the measured edge; "
                    "the nearest point can be a corner")
    elif r.value <= 0:
        r.status, r.reason = DIFFERENT, "hole crosses the edge line"
    return check_uncertainty(r, th)

# ---------------------------------------------------------------------------
# 2. TRIGONOMETRY
# ---------------------------------------------------------------------------


def angle_at_vertex(a, v, b, sigma_pt=0.0):
    """Interior angle (deg) at v between rays v->a and v->b, from 2D points.
    u is the first-order effect of point noise sigma_pt on all three points."""
    ax, ay, bx, by = a[0] - v[0], a[1] - v[1], b[0] - v[0], b[1] - v[1]
    th_rad = math.atan2(abs(ax * by - ay * bx), ax * bx + ay * by)
    l1, l2 = math.hypot(ax, ay), math.hypot(bx, by)
    var = sigma_pt ** 2 * (2 / l1 ** 2 + 2 / l2 ** 2 - 2 * math.cos(th_rad) / (l1 * l2))
    return Result("angle", math.degrees(th_rad), "deg", math.degrees(math.sqrt(var)))


def height_from_base_angle(base, u_base, angle_deg, u_angle_deg, th):
    """Right triangle: h = b tan(theta).
    u_h^2 = (tan(theta) u_b)^2 + (b u_theta / cos^2(theta))^2."""
    t = math.radians(angle_deg)
    u = math.hypot(math.tan(t) * u_base,
                   base * math.radians(u_angle_deg) / math.cos(t) ** 2)
    return check_uncertainty(Result("height", base * math.tan(t), "mm", u), th)


def hypotenuse_from_base_angle(base, angle_deg):
    """Right triangle: c = b / cos(theta)."""
    return base / math.cos(math.radians(angle_deg))


def law_of_sines_side(known_side, angle_opp_known_deg, angle_opp_unknown_deg):
    """Any triangle: a / sin(A) = b / sin(B). One side and two angles."""
    return (known_side * math.sin(math.radians(angle_opp_unknown_deg))
            / math.sin(math.radians(angle_opp_known_deg)))


def law_of_cosines_side(a, b, included_angle_deg):
    """Any triangle: c^2 = a^2 + b^2 - 2ab cos(C). Two sides, included angle."""
    return math.sqrt(a * a + b * b
                     - 2 * a * b * math.cos(math.radians(included_angle_deg)))


def law_of_cosines_angle(a, b, c):
    """Any triangle: angle (deg) opposite side c from three sides."""
    return math.degrees(math.acos((a * a + b * b - c * c) / (2 * a * b)))


def ray_angle_deg(K, p_px, q_px):
    """Angle (deg) at the camera centre between the viewing rays of two
    undistorted pixels. Needs the intrinsic matrix K, no scale reference."""
    Kinv = np.linalg.inv(np.asarray(K, np.float64))
    return angle_between_deg(Kinv @ np.array([p_px[0], p_px[1], 1.0]),
                             Kinv @ np.array([q_px[0], q_px[1], 1.0]))

# ---------------------------------------------------------------------------
# 3. MENSURATION AND TRIANGULATION
# ---------------------------------------------------------------------------


def polygon_area_shoelace(poly):
    """Signed area of a polygon. Positive = counter-clockwise (y up)."""
    p = np.asarray(poly, np.float64).reshape(-1, 2)
    x, y = p[:, 0], p[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _cross2(o, a, b):
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def polygon_is_simple(poly):
    """True if no two non-adjacent edges cross."""
    p = [tuple(map(float, q)) for q in np.asarray(poly, np.float64).reshape(-1, 2)]
    n = len(p)
    for i in range(n):
        a, b = p[i], p[(i + 1) % n]
        for j in range(i + 1, n):
            if j == i or (j + 1) % n == i or (i + 1) % n == j:
                continue
            c, d = p[j], p[(j + 1) % n]
            if (_cross2(a, b, c) * _cross2(a, b, d) < 0
                    and _cross2(c, d, a) * _cross2(c, d, b) < 0):
                return False
    return True


def _edges_cross(a, b):
    """True if an edge of polygon a crosses an edge of polygon b."""
    for i in range(len(a)):
        p, q = a[i], a[(i + 1) % len(a)]
        for j in range(len(b)):
            c, d = b[j], b[(j + 1) % len(b)]
            if (_cross2(p, q, c) * _cross2(p, q, d) < 0 and _cross2(c, d, p) * _cross2(c, d, q) < 0):
                return True
    return False


def point_in_polygon(pt, poly):
    """True if pt is inside the polygon or on its boundary (cv2.pointPolygonTest)."""
    c = np.asarray(poly, np.float32).reshape(-1, 1, 2)
    return cv2.pointPolygonTest(c, (float(pt[0]), float(pt[1])), False) >= 0


def holes_valid(outer, holes):
    """Each hole must be inside the outer outline, and two holes must not
    overlap. Returns (ok, reason)."""
    for k, h in enumerate(holes):
        if _edges_cross(h, outer) or not all(point_in_polygon(q, outer) for q in h):
            return False, f"hole {k} is not inside the outer outline; check the segmentation"
        for m in range(k):
            g = holes[m]
            if _edges_cross(h, g) or point_in_polygon(h[0], g) or point_in_polygon(g[0], h):
                return False, f"holes {m} and {k} overlap; check the segmentation"
    return True, "ok"


def _in_triangle(p, a, b, c):
    return _cross2(a, b, p) >= 0 and _cross2(b, c, p) >= 0 and _cross2(c, a, p) >= 0


def triangulate_polygon(poly):
    """Ear clipping. Simple polygon (concave is fine, no holes) -> list of
    (i, j, k) vertex-index triangles. Always n - 2 triangles."""
    p = [tuple(map(float, q)) for q in np.asarray(poly, np.float64).reshape(-1, 2)]
    idx = list(range(len(p)))
    if polygon_area_shoelace(p) < 0:
        idx.reverse()
    tris = []
    while len(idx) > 3:
        n = len(idx)
        for k in range(n):
            i0, i1, i2 = idx[(k - 1) % n], idx[k], idx[(k + 1) % n]
            a, b, c = p[i0], p[i1], p[i2]
            if _cross2(a, b, c) <= 0:
                continue
            if any(_in_triangle(p[j], a, b, c) for j in idx if j not in (i0, i1, i2)):
                continue
            tris.append((i0, i1, i2))
            del idx[k]
            break
        else:
            raise ValueError("polygon is not simple")
    tris.append(tuple(idx))
    return tris


def triangles_area_2d(poly, tris):
    """Sum of triangle areas: A = sum 0.5 |(b - a) x (c - a)|."""
    return sum(0.5 * abs(_cross2(poly[i], poly[j], poly[k])) for i, j, k in tris)


def region_area_triangles(outer, holes):
    """Area of a region with holes: triangles(outer) - sum triangles(hole)."""
    a = triangles_area_2d(outer, triangulate_polygon(outer))
    return a - sum(triangles_area_2d(h, triangulate_polygon(h)) for h in holes)


@dataclass
class RegionMetrics:
    length: Result = None       # long side of the minimum-area rectangle
    width: Result = None        # short side
    perimeter: Result = None    # outer boundary + all hole boundaries
    area: Result = None         # outer area - hole areas


def region_metrics(outer, holes, sigma_edge, scale_rel, th):
    """Planar region in plane units (mm), with optional holes.
    sigma_edge = edge location uncertainty in mm. It is treated as a common
    offset of the whole boundary, which changes the area by perimeter * sigma."""
    names = ("length", "width", "perimeter", "area")
    units = ("mm", "mm", "mm", "mm2")
    loops = [np.asarray(outer, np.float64).reshape(-1, 2)] + \
            [np.asarray(h, np.float64).reshape(-1, 2) for h in holes]
    status, reason = ACCEPT, "ok"
    if any(len(q) < 3 for q in loops):
        status, reason = DIFFERENT, "an outline has fewer than 3 points"
    elif not all(np.isfinite(q).all() for q in loops):
        status, reason = DIFFERENT, "an outline has a point that is not finite"
    elif not all(polygon_is_simple(q) for q in loops):
        status, reason = REPEAT, "an outline crosses itself; check the segmentation"
    else:
        ok, why = holes_valid(loops[0], loops[1:])
        if not ok:
            status, reason = REPEAT, why
    if status != ACCEPT:
        return RegionMetrics(*[Result(n, NAN, un, NAN, status, reason)
                               for n, un in zip(names, units)])
    c = [q.astype(np.float32).reshape(-1, 1, 2) for q in loops]
    per = sum(cv2.arcLength(q, True) for q in c)
    area = cv2.contourArea(c[0]) - sum(cv2.contourArea(q) for q in c[1:])
    (_, _), (w, h), _ = cv2.minAreaRect(c[0])
    length, width = max(w, h), min(w, h)
    if area <= 0:
        status, reason = REPEAT, "holes are larger than the outer outline"
    e2 = math.sqrt(2) * sigma_edge
    vals = (length, width, per, area)
    us = (math.hypot(length * scale_rel, e2), math.hypot(width * scale_rel, e2),
          math.hypot(per * scale_rel, 2 * math.pi * sigma_edge * math.sqrt(len(loops))),
          math.hypot(2 * area * scale_rel, per * sigma_edge))
    return RegionMetrics(*[check_uncertainty(Result(n, v, un, u, status, reason), th)
                           for n, v, un, u in zip(names, vals, units, us)])


def regions_from_mask(mask):
    """Binary mask -> list of (outer, [holes]) pixel outlines.
    Uses cv2.findContours with RETR_CCOMP (two-level hierarchy)."""
    contours, hier = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    regions = []
    if hier is None:
        return regions
    hier = hier[0]
    for i, c in enumerate(contours):
        if hier[i][3] != -1:
            continue                                  # a hole, not an outer loop
        holes, k = [], hier[i][2]
        while k != -1:
            holes.append(contours[k].reshape(-1, 2).astype(np.float64))
            k = hier[k][0]
        regions.append((c.reshape(-1, 2).astype(np.float64), holes))
    return regions


@dataclass
class MosaicArea:
    area_a: float = NAN
    area_b: float = NAN
    overlap: float = NAN
    union: Result = None


def mosaic_union_area(poly_a, poly_b, sigma_edge, noise, th):
    """Area of the union of two CONVEX regions from two mosaic tiles.
    union = area(A) + area(B) - area(A and B).
    Both outlines must be in the SAME metric plane (one homography or one
    registered frame). The overlap comes from cv2.intersectConvexConvex.
    Lean: CvMeasure.mosaic_union_area."""
    a = np.asarray(poly_a, np.float32).reshape(-1, 1, 2)
    b = np.asarray(poly_b, np.float32).reshape(-1, 1, 2)
    m = MosaicArea(union=Result("union_area", NAN, "mm2"))
    if len(a) < 3 or len(b) < 3:
        m.union.status, m.union.reason = DIFFERENT, "an outline has fewer than 3 points"
        return m
    if not (cv2.isContourConvex(a) and cv2.isContourConvex(b)):
        m.union.status = DIFFERENT
        m.union.reason = ("a region is not convex; rasterise both regions on one grid "
                          "and use mosaic_union_area_masks")
        return m
    m.area_a, m.area_b = cv2.contourArea(a), cv2.contourArea(b)
    m.overlap, inter = cv2.intersectConvexConvex(a, b)
    per_overlap = cv2.arcLength(inter, True) if m.overlap > 0 else 0.0
    m.union.value = m.area_a + m.area_b - m.overlap
    per = cv2.arcLength(a, True) + cv2.arcLength(b, True)
    m.union.u = math.sqrt((2 * m.union.value * noise.scale_rel) ** 2 + (per * sigma_edge) ** 2
                          + (0.5 * per_overlap * noise.register) ** 2)
    if m.overlap <= 0:
        m.union.reason = "ok; the regions do not overlap"
    check_uncertainty(m.union, th)
    return m


def mosaic_union_area_masks(mask_a, mask_b, mm_per_px):
    """Union area of two regions of any shape, as masks on ONE common grid.
    Returns (area_a, area_b, overlap, union) in mm2. The pixel counts obey
    union = a + b - overlap exactly."""
    s2 = mm_per_px * mm_per_px
    return (cv2.countNonZero(mask_a) * s2, cv2.countNonZero(mask_b) * s2,
            cv2.countNonZero(cv2.bitwise_and(mask_a, mask_b)) * s2,
            cv2.countNonZero(cv2.bitwise_or(mask_a, mask_b)) * s2)


def triangulate_stereo(P1, P2, pts1_px, pts2_px):
    """Linear (DLT) triangulation. P1, P2 = 3x4 projection matrices K[R|t].
    pts*_px = Nx2 matching UNDISTORTED pixels. Returns Nx3 points in the
    frame and unit of the calibration (the unit of the baseline)."""
    x1 = np.asarray(pts1_px, np.float64).reshape(-1, 2).T
    x2 = np.asarray(pts2_px, np.float64).reshape(-1, 2).T
    Xh = cv2.triangulatePoints(np.asarray(P1, np.float64),
                               np.asarray(P2, np.float64), x1, x2)
    return (Xh[:3] / Xh[3]).T


def _reproject(P, X):
    x = np.asarray(P, np.float64) @ np.append(X, 1.0)
    return x[:2] / x[2]


def _camera_centre(P):
    _, _, vt = cv2.SVDecomp(np.asarray(P, np.float64), flags=cv2.SVD_FULL_UV)
    return vt[3, :3] / vt[3, 3]


@dataclass
class StereoPoint:
    X: np.ndarray = None          # 3D point
    reproj1_px: float = NAN       # reprojection error in image 1
    reproj2_px: float = NAN
    ray_angle_deg: float = NAN    # angle between the two viewing rays
    z: Result = None              # depth with uncertainty and status


def stereo_point(P1, P2, x1_px, x2_px, noise, th):
    """Triangulate one match and check it.
    - reprojection error: is the 3D point consistent with both pixels?
    - ray angle: is the geometry strong enough to fix the depth?
    - u(Z): match noise propagated numerically through the triangulation,
      plus the focal length and baseline uncertainty (Z scales with both)."""
    x1, x2 = np.asarray(x1_px, np.float64), np.asarray(x2_px, np.float64)
    X = triangulate_stereo(P1, P2, x1, x2)[0]
    sp = StereoPoint(X=X)
    sp.reproj1_px = float(np.linalg.norm(_reproject(P1, X) - x1))
    sp.reproj2_px = float(np.linalg.norm(_reproject(P2, X) - x2))
    sp.ray_angle_deg = angle_between_deg(X - _camera_centre(P1), X - _camera_centre(P2))
    var = 0.0
    for k in range(4):                    # perturb x1, y1, x2, y2 by one sigma
        a, b = x1.copy(), x2.copy()
        (a if k < 2 else b)[k % 2] += noise.match_px
        var += (triangulate_stereo(P1, P2, a, b)[0][2] - X[2]) ** 2
    var += 2 * (X[2] * noise.calib_rel) ** 2
    sp.z = Result("depth_Z", float(X[2]), "mm", math.sqrt(var))
    worst = max(sp.reproj1_px, sp.reproj2_px)
    # depth of the point in each camera frame: third component of P [X, 1] (for P = K [R | t])
    depths = [float(np.asarray(P, np.float64)[2] @ np.append(X, 1.0)) for P in (P1, P2)]
    if not (np.isfinite(X).all() and math.isfinite(worst) and math.isfinite(sp.z.u)):
        sp.z.status, sp.z.reason = REPEAT, "triangulation did not give a finite point; the rays are parallel or the match is wrong"
    elif min(depths) <= 0:
        sp.z.status = REPEAT
        sp.z.reason = (f"the point is behind a camera (depth {depths[0]:.1f} and {depths[1]:.1f}); "
                       "wrong match: the disparity has the wrong sign")
    elif worst > th.max_reproj_px:
        sp.z.status = REPEAT
        sp.z.reason = (f"reprojection error {worst:.2f} px exceeds "
                       f"{th.max_reproj_px:.2f} px; wrong match or old calibration")
    elif sp.ray_angle_deg < th.min_ray_angle_deg:
        sp.z.status = DIFFERENT
        sp.z.reason = (f"ray angle {sp.ray_angle_deg:.2f} deg is below "
                       f"{th.min_ray_angle_deg:.2f} deg; increase the baseline or move nearer")
    check_uncertainty(sp.z, th)
    return sp


def mesh_surface_area(vertices, faces):
    """True surface area: sum of 3D triangle areas 0.5 |(b - a) x (c - a)|."""
    V, F = np.asarray(vertices, np.float64), np.asarray(faces, np.int64)
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    return 0.5 * float(np.linalg.norm(n, axis=1).sum())


def projected_area(vertices, faces, direction):
    """Area of the mesh shadow along `direction`: sum 0.5 |n_i . d|.
    Valid for a surface with no overhangs along d."""
    V, F = np.asarray(vertices, np.float64), np.asarray(faces, np.int64)
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    return 0.5 * float(np.abs(n @ _unit(direction)).sum())


def mesh_boundary_edges(faces):
    """Number of edges that are not shared by exactly two triangles with
    opposite directions. 0 = closed mesh with consistent winding."""
    count = {}
    for f in faces:
        for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
            count[(a, b)] = count.get((a, b), 0) + 1
    return sum(1 for (a, b), c in count.items() if c != 1 or count.get((b, a), 0) != 1)


def mesh_shells(faces):
    """Groups the triangles into connected shells (triangles that share a
    vertex are in one shell). Returns a list of lists of face indices."""
    parent = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for f in faces:
        parent[find(f[1])] = find(f[0])
        parent[find(f[2])] = find(f[0])
    shells = {}
    for i, f in enumerate(faces):
        shells.setdefault(find(f[0]), []).append(i)
    return [shells[k] for k in sorted(shells, key=lambda r: shells[r][0])]


def mesh_shell_volumes(vertices, faces):
    """|volume| of each connected shell, alone. The caller decides if a shell
    is a separate solid (add) or a cavity inside another shell (subtract)."""
    V, F = np.asarray(vertices, np.float64), np.asarray(faces, np.int64)
    out = []
    for idx in mesh_shells(F.tolist()):
        a, b, c = V[F[idx, 0]], V[F[idx, 1]], V[F[idx, 2]]
        out.append(abs(float(np.einsum('ij,ij->i', a, np.cross(b, c)).sum())) / 6.0)
    return out


def mesh_volume(vertices, faces):
    """Enclosed volume of ONE closed shell: V = (1/6) |sum a . (b x c)|.
    A mesh with two or more shells is refused: signed volumes of shells with
    opposite winding cancel, and a shell can be a solid or a cavity."""
    V, F = np.asarray(vertices, np.float64), np.asarray(faces, np.int64)
    if len(F) == 0 or not np.isfinite(V).all():
        return Result("volume", NAN, "mm3", NAN, DIFFERENT, "mesh is empty or has a vertex that is not finite")
    open_edges = mesh_boundary_edges(F.tolist())
    if open_edges:
        return Result("volume", NAN, "mm3", NAN, DIFFERENT,
                      f"mesh is open ({open_edges} boundary edges); scan the hidden "
                      "faces or use volume_above_plane with a base plane")
    shells = len(mesh_shells(F.tolist()))
    if shells > 1:
        return Result("volume", NAN, "mm3", NAN, DIFFERENT,
                      f"mesh has {shells} separate closed shells; measure one shell, or use "
                      "mesh_shell_volumes and decide which shells are solids and which are cavities")
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    return check_uncertainty(Result("volume", abs(float(np.einsum('ij,ij->i', a, np.cross(b, c)).sum())) / 6.0, "mm3"),
                             Thresholds())


def volume_above_plane(vertices, faces, c, n):
    """Volume between an OPEN surface and a base plane (c, n):
    sum of (projected triangle area) x (mean height of its 3 vertices).
    Valid if the surface has no overhangs along n."""
    V, F = np.asarray(vertices, np.float64), np.asarray(faces, np.int64)
    n = _unit(n)
    h = (V - _v(c)) @ n
    nn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    return float((0.5 * np.abs(nn @ n) * h[F].mean(axis=1)).sum())

# ---------------------------------------------------------------------------
# 4. SURFACE PROFILES AND CROSS-SECTIONS
# ---------------------------------------------------------------------------


def groove_section(s, d, threshold):
    """One cross-section. s = position across the groove, d = depth below
    the reference (+ = into the material). The edges are where d crosses
    `threshold` (linear interpolation).
    Returns (code, width, max_depth, area, edge_slope_left, edge_slope_right).
    code: 0 ok, 1 no groove, 2 groove reaches the end of the profile."""
    s, d = np.asarray(s, np.float64), np.asarray(d, np.float64)
    k = int(np.argmax(d))
    if d[k] <= threshold:
        return 1, 0.0, 0.0, 0.0, NAN, NAN
    i = j = k
    while i > 0 and d[i - 1] > threshold:
        i -= 1
    while j < len(d) - 1 and d[j + 1] > threshold:
        j += 1
    if i == 0 or j == len(d) - 1:
        return 2, NAN, float(d[k]), NAN, NAN, NAN
    ml = (d[i] - d[i - 1]) / (s[i] - s[i - 1])
    mr = (d[j] - d[j + 1]) / (s[j + 1] - s[j])
    sl = s[i - 1] + (threshold - d[i - 1]) / ml
    sr = s[j] + (d[j] - threshold) / mr
    ss = np.concatenate([[sl], s[i:j + 1], [sr]])
    dd = np.concatenate([[threshold], d[i:j + 1], [threshold]])
    area = float(np.sum(0.5 * (dd[1:] + dd[:-1]) * np.diff(ss)))
    return 0, float(sr - sl), float(d[k]), area, float(ml), float(mr)


def integrate_sections(areas, stations):
    """V = sum 0.5 (A_i + A_i+1) (t_i+1 - t_i)   (trapezoid rule)."""
    a, t = np.asarray(areas, np.float64), np.asarray(stations, np.float64)
    return float(np.sum(0.5 * (a[1:] + a[:-1]) * np.diff(t)))


@dataclass
class GrooveReport:
    plane: PlaneFit = None
    width: Result = None          # mean over the sections
    max_depth: Result = None      # deepest point, perpendicular to the plane
    areas: list = field(default_factory=list)      # one Result for each section
    stations: list = field(default_factory=list)   # position of each section
    volume: Result = None


def groove_from_heightmap(xs, ys, Z, intact, threshold, noise, th):
    """Groove that runs along y in a height map Z[row j][column i] = z(x_i, y_j).
    intact = boolean mask (same shape) of the undamaged surface.
    1. Fit the reference plane to the intact samples.
    2. depth = perpendicular distance below that plane.
    3. Each row is one cross-section: width, depth, area.
    4. Integrate the areas along the groove axis for the removed volume.
    NaN in Z = no data (occlusion or dropout)."""
    xs, ys = np.asarray(xs, np.float64), np.asarray(ys, np.float64)
    Z, intact = np.asarray(Z, np.float64), np.asarray(intact, bool)
    rep = GrooveReport(width=Result("groove_width", NAN, "mm"),
                       max_depth=Result("groove_max_depth", NAN, "mm"),
                       volume=Result("removed_volume", NAN, "mm3"))

    def fail(status, reason):
        for r in (rep.width, rep.max_depth, rep.volume):
            r.status, r.reason = status, reason
        return rep

    XX, YY = np.meshgrid(xs, ys)
    ok = np.isfinite(Z)
    rep.plane = fit_plane_3d(np.column_stack([XX[intact & ok], YY[intact & ok],
                                              Z[intact & ok]]), th)
    if rep.plane.status != ACCEPT:
        return fail(rep.plane.status, "reference " + rep.plane.reason)
    missing = int((~intact & ~ok).sum())
    if missing:
        return fail(DIFFERENT, f"{missing} samples are missing inside the groove window; "
                               "depth and area would be too small; change the view angle")
    c, n = rep.plane.centroid, rep.plane.normal
    e_s = np.array([1.0, 0.0, 0.0]) - n[0] * n
    e_s /= np.linalg.norm(e_s)                 # across the groove, in the plane
    e_t = np.cross(n, e_s)                     # along the groove, in the plane
    sig_z = max(noise.z, rep.plane.rms)
    u_ref = sig_z / math.sqrt(rep.plane.n)     # height of the fitted plane
    widths, u_widths, depth = [], [], 0.0
    for j in range(len(ys)):
        P = np.column_stack([xs, np.full(len(xs), ys[j]), Z[j]]) - c
        code, w, dmax, area, ml, mr = groove_section(P @ e_s, -(P @ n), threshold)
        if code == 1:
            return fail(REPEAT, f"section {j}: no depth above the threshold {threshold:.3f}")
        if code == 2:
            return fail(DIFFERENT, f"section {j}: the groove reaches the end of the "
                                   "profile; widen the field of view")
        ds = float(np.mean(np.diff(P @ e_s)))
        u_area = math.sqrt((w * u_ref) ** 2 + sig_z ** 2 * ds * w
                           + (area * 2 * noise.scale_rel) ** 2)
        rep.areas.append(check_uncertainty(Result(f"section{j}_area", area, "mm2", u_area), th))
        rep.stations.append(float(np.mean(P @ e_t)))
        widths.append(w)
        u_widths.append(math.sqrt((sig_z / ml) ** 2 + (sig_z / mr) ** 2
                                  + (w * noise.scale_rel) ** 2))
        depth = max(depth, dmax)
    wm = float(np.mean(widths))
    rep.width.value, rep.width.u = wm, float(np.sqrt(np.mean(np.square(u_widths))))
    rep.max_depth.value = depth
    rep.max_depth.u = math.sqrt(sig_z ** 2 + u_ref ** 2 + (depth * noise.scale_rel) ** 2)
    a = [r.value for r in rep.areas]
    vol = integrate_sections(a, rep.stations)
    length = rep.stations[-1] - rep.stations[0]
    # station spacing error: compare with every second station (Richardson)
    u_disc = (abs(vol - integrate_sections(a[::2], rep.stations[::2])) / 3.0
              if len(a) >= 3 and len(a) % 2 == 1 else 0.0)
    rep.volume.value = vol
    rep.volume.u = math.sqrt((length * wm * u_ref) ** 2 + u_disc ** 2
                             + (vol * math.sqrt(3) * noise.scale_rel) ** 2)
    for r in (rep.width, rep.max_depth, rep.volume):
        check_uncertainty(r, th)
    return rep

# --- rigid change of coordinates ------------------------------------------


def rigid_transform(points, rvec, t):
    """x -> R x + t for Nx3 points. R = cv2.Rodrigues(rvec)."""
    R = cv2.Rodrigues(np.asarray(rvec, np.float64))[0]
    return np.asarray(points, np.float64).reshape(-1, 3) @ R.T + np.asarray(t, np.float64)


def transform_plane(c, n, rvec, t):
    """The same rigid change applied to an oriented plane: (R c + t, R n)."""
    R = cv2.Rodrigues(np.asarray(rvec, np.float64))[0]
    return R @ _v(c) + np.asarray(t, np.float64), R @ _v(n)


def orient_normal(n, toward):
    """Make the normal point to the side of `toward` (for example the sensor)."""
    n = _v(n)
    return n if n @ _v(toward) >= 0 else -n


def depths_below_plane(points, c, n):
    """Depth of Nx3 points below the oriented plane (c, n): -(p - c) . n."""
    return -(np.asarray(points, np.float64).reshape(-1, 3) - _v(c)) @ _unit(n)


def max_depth_below_plane(points, c, n, threshold, noise, th):
    """Deepest point below an oriented reference plane, with an orientation check.
    The value does not change if the points and the plane have the same rigid
    change of coordinates. Lean: CvMeasure.groove_depth_rigid_invariant."""
    d = depths_below_plane(points, c, n)
    r = Result("max_depth", float(d.max()), "mm", noise.z)
    if d.max() <= threshold and d.min() < -threshold:
        r.status = DIFFERENT
        r.reason = ("the plane normal points into the material; orient the normal "
                    "toward the sensor with orient_normal")
    elif d.max() <= threshold:
        r.status, r.reason = REPEAT, f"no depth above the threshold {threshold:.3f}"
    return check_uncertainty(r, th)

# ---------------------------------------------------------------------------
# TEST CASES - the C++ program prints the same lines
# ---------------------------------------------------------------------------


def _z(x, tol):
    return 0.0 if abs(x) < tol else x


def show(name, value):
    print(f"{name} = {_z(value, 5e-4):.3f}")


def show_r(tag, r):
    val = "n/a" if not math.isfinite(r.value) else f"{_z(r.value, 5e-4):.3f}"
    unc = "n/a" if not math.isfinite(r.u) else f"{_z(r.u, 5e-5):.4f}"
    print(f"{tag} = {val} +/- {unc} {r.units} | {r.status} | {r.reason}")


def show_s(tag, status, reason):
    print(f"{tag} | {status} | {reason}")


def groove_heightmap(depths, missing_floor=False):
    """Synthetic machined groove along y. Trapezoid section: 6 mm wide at the
    top, 2 mm at the bottom. Surface z = 0.02 x + 0.01 y + 5, with a
    +/-0.005 mm checkerboard ripple as repeatable noise."""
    xs = np.arange(81) * 0.25
    ys = np.arange(len(depths)) * 10.0
    Z = np.zeros((len(ys), len(xs)))
    for j, dep in enumerate(depths):
        g = np.interp(xs, [0, 7, 9, 11, 13, 20], [0, 0, dep, dep, 0, 0])
        ripple = 0.005 * np.where((np.arange(81) + j) % 2 == 0, 1.0, -1.0)
        Z[j] = 0.02 * xs + 0.01 * ys[j] + 5.0 - g + ripple
    intact = np.tile((xs < 6.0) | (xs > 14.0), (len(ys), 1))
    if missing_floor:
        Z[:, 38:43] = NAN            # the groove floor is hidden from the sensor
    return xs, ys, Z, intact


def main():
    th, noise = Thresholds(), Noise()
    K = np.array([[1000.0, 0, 640], [0, 1000, 360], [0, 0, 1]])
    rvec = np.array([math.radians(30.0), 0, 0])           # camera tilted 30 deg
    tvec = np.array([-50.0, -30.0, 500.0])

    def project(pts_mm):
        obj = np.array([(x, y, 0.0) for x, y in pts_mm])
        return cv2.projectPoints(obj, rvec, tvec, K, None)[0].reshape(-1, 2)

    # --- T0: scale, input validity, independent accuracy check -----------
    scale = scale_from_reference((100, 500), (500, 500), 80.0, 0.01, noise)
    show_r("T0.scale", scale)
    show_r("T0.length", measure_length((200, 300), (325.05, 300), scale, noise, th))
    r = check_inputs("planar_area", {"scale_on_plane"})
    show_s("T0.inputs_area", r.status, r.reason)
    r = check_inputs("groove_depth", {"scale_on_plane"})
    show_s("T0.FAIL_inputs_groove_depth", r.status, r.reason)
    good = measure_length((200, 300), (325.05, 300), scale, noise, th)
    show_r("T0.accuracy_check", accuracy_check(good, 25.000, 0.002, th))
    bad = measure_length((200, 300), (325.40, 300), scale, noise, th)
    show_r("T0.FAIL_accuracy_check", accuracy_check(bad, 25.000, 0.002, th))

    # --- T1: Euclidean geometry -------------------------------------------
    show("T1.dist_points", dist_points((0, 0, 0), (3, 4, 12)))
    show("T1.dist_point_line", dist_point_line((3, 4, 0), (0, 0, 0), (1, 0, 0)))
    show("T1.dist_point_plane", dist_point_plane((1, 2, 5), (0, 0, 1), (0, 0, 1)))
    q = project_point_line((3, 4, 0), (0, 0, 0), (1, 1, 0))
    show("T1.project_line_x", q[0]); show("T1.project_line_y", q[1])
    q = project_point_plane((1, 2, 5), (0, 0, 1), (0, 0, 1))
    show("T1.project_plane_z", q[2])
    show("T1.angle_edges_deg", angle_between_deg((1, 0, 0), (1, 1, 0)))
    show("T1.angle_face_normals_deg", angle_between_deg((0, 0, 1), (0, 1, 1)))
    ok, q = intersect_lines_2d((0, 0), (1, 1), (10, 0), (-1, 1))
    show("T1.lines_ok", float(ok)); show("T1.lines_x", q[0]); show("T1.lines_y", q[1])
    ok, q = intersect_lines_2d((0, 0), (1, 1), (0, 5), (2, 2))
    show("T1.FAIL_parallel_lines_ok", float(ok))
    ok, q = intersect_line_plane((0, 0, 10), (1, 0, -1), (0, 0, 0), (0, 0, 1))
    show("T1.line_plane_x", q[0]); show("T1.line_plane_z", q[2])
    ok, q, d = intersect_planes((0, 0, 0), (0, 0, 1), (2, 0, 0), (1, 0, 0))
    show("T1.planes_point_x", q[0]); show("T1.planes_dir_y", d[1])

    # worked example: hole (centre (40, 25), r = 6) and edge y = 0, in mm
    # repeatable noise: +/-0.01 mm alternating on every point
    alt = lambda i: 0.01 if i % 2 == 0 else -0.01
    hole = [(40 + (6 + alt(i)) * math.cos(math.radians(15 * i)),
             25 + (6 + alt(i)) * math.sin(math.radians(15 * i))) for i in range(24)]
    edge = [(5.0 * i, alt(i)) for i in range(20)]
    sigma_pt = noise.edge_px * scale.value                  # 0.25 px * 0.2 mm/px
    cf = fit_circle_2d(hole, th)
    show("T1.hole_cx", cf.center[0]); show("T1.hole_cy", cf.center[1])
    show("T1.hole_radius", cf.radius); show("T1.hole_fit_rms", cf.rms)
    show("T1.hole_arc_deg", cf.arc_deg)
    lf = fit_line_2d(edge, th)
    show("T1.edge_fit_rms", lf.rms)
    show_r("T1.clearance", hole_to_edge_clearance(hole, edge, sigma_pt, noise.scale_rel, th))
    # failure 1: only a 40 deg arc of the hole is visible
    arc = [(40 + 6 * math.cos(math.radians(5 * i)), 25 + 6 * math.sin(math.radians(5 * i)))
           for i in range(9)]
    show_r("T1.FAIL_short_arc", hole_to_edge_clearance(arc, edge, sigma_pt, noise.scale_rel, th))
    # failure 2: the measured edge stops before the point under the hole
    show_r("T1.FAIL_edge_too_short",
           hole_to_edge_clearance(hole, edge[:7], sigma_pt, noise.scale_rel, th))
    # failure 3: rough edge (burr): +/-0.2 mm
    rough = [(5.0 * i, 20 * alt(i)) for i in range(20)]
    show_r("T1.FAIL_rough_edge", hole_to_edge_clearance(hole, rough, sigma_pt, noise.scale_rel, th))

    # --- T2: trigonometry ---------------------------------------------------
    A_px, B_px, C_px = (100, 500), (500, 500), (500, 220)   # right angle at B
    ang = angle_at_vertex(B_px, A_px, C_px, noise.edge_px)
    show_r("T2.angle_at_A", ang)
    show_r("T2.angle_at_B", angle_at_vertex(A_px, B_px, C_px, noise.edge_px))
    show_r("T2.height", height_from_base_angle(80.0, 0.01, ang.value, ang.u, th))
    show("T2.hypotenuse_mm", hypotenuse_from_base_angle(80.0, ang.value))
    show("T2.law_of_sines_mm", law_of_sines_side(80.0, 90.0 - ang.value, ang.value))
    show("T2.law_of_cosines_mm", law_of_cosines_side(80.0, 56.0, 90.0))
    show("T2.law_of_cosines_angle_deg", law_of_cosines_angle(80.0, 97.652, 56.0))
    show("T2.ray_angle_deg", ray_angle_deg(K, (640, 360), (1140, 360)))
    # the same wedge on a plate that the camera sees at a 30 deg tilt
    wedge_mm = [(0, 0), (80, 0), (80, 56)]
    ref_mm = [(0, 0), (100, 0), (100, 60), (0, 60)]
    w_px = project(wedge_mm)
    show_r("T2.oblique_raw_angle_NOT_PHYSICAL", angle_at_vertex(w_px[1], w_px[0], w_px[2], noise.edge_px))
    r = check_inputs("physical_angle", {"oblique_view"})
    show_s("T2.FAIL_inputs_angle", r.status, r.reason)
    H = plane_homography(project(ref_mm), ref_mm)
    w_mm = pixels_to_plane(w_px, H)
    show_r("T2.rectified_angle", angle_at_vertex(w_mm[1], w_mm[0], w_mm[2], sigma_pt))
    # failure: angle near 90 deg, the tangent is too sensitive
    show_r("T2.FAIL_steep_angle", height_from_base_angle(80.0, 0.01, 88.0, 0.5, th))

    # --- T3: mensuration and triangulation ---------------------------------
    outer = [(0, 0), (100, 0), (100, 40), (40, 40), (40, 80), (0, 80)]   # concave L, mm
    holes = [[(10, 10), (30, 10), (30, 20), (10, 20)]]
    m = region_metrics(outer, holes, sigma_pt, noise.scale_rel, th)
    show_r("T3.length", m.length); show_r("T3.width", m.width)
    show_r("T3.perimeter", m.perimeter); show_r("T3.area", m.area)
    show("T3.outer_triangles", len(triangulate_polygon(outer)))
    show("T3.area_triangles_mm2", region_area_triangles(outer, holes))
    show("T3.area_shoelace_mm2", abs(polygon_area_shoelace(outer)) - abs(polygon_area_shoelace(holes[0])))
    bow = [(0, 0), (40, 40), (40, 0), (0, 40)]
    show_r("T3.FAIL_self_crossing", region_metrics(bow, [], sigma_pt, noise.scale_rel, th).area)
    # the same shape as a mask: 2 px per mm, hole 40 x 20 px
    mask = np.zeros((220, 260), np.uint8)
    cv2.fillPoly(mask, [np.array([(20, 20), (220, 20), (220, 100), (100, 100),
                                  (100, 180), (20, 180)], np.int32)], 255)
    cv2.rectangle(mask, (40, 40), (79, 59), 0, -1)
    regs = regions_from_mask(mask)
    show("T3.mask_regions", len(regs)); show("T3.mask_holes", len(regs[0][1]))
    show("T3.mask_area_px2", abs(polygon_area_shoelace(regs[0][0]))
         - sum(abs(polygon_area_shoelace(h)) for h in regs[0][1]))

    P1 = K @ np.hstack([np.eye(3), np.zeros((3, 1))])
    P2 = K @ np.hstack([np.eye(3), np.array([[-100.0], [0], [0]])])   # B = 100 mm
    sp = stereo_point(P1, P2, (702.5, 335.0), (577.5, 335.0), noise, th)
    show("T3.point_X_mm", sp.X[0]); show("T3.point_Y_mm", sp.X[1])
    show("T3.reproj_px", max(sp.reproj1_px, sp.reproj2_px))
    show("T3.ray_angle_deg", sp.ray_angle_deg)
    show_r("T3.depth", sp.z)
    sp2 = stereo_point(P1, P2, (760.0, 390.0), (660.0, 390.0), noise, th)
    show("T3.distance_mm", dist_points(sp.X, sp2.X))
    bad = stereo_point(P1, P2, (702.5, 335.0), (577.5, 338.0), noise, th)
    show("T3.FAIL_mismatch_reproj_px", max(bad.reproj1_px, bad.reproj2_px))
    show_r("T3.FAIL_mismatch", bad.z)
    far = stereo_point(P1, P2, (652.5, 366.25), (640.0, 366.25), noise, th)
    show("T3.FAIL_weak_reproj_px", max(far.reproj1_px, far.reproj2_px))
    show("T3.FAIL_weak_ray_angle_deg", far.ray_angle_deg)
    show_r("T3.FAIL_weak_geometry", far.z)

    ridge_v = [(0, 0, 0), (20, 0, 15), (40, 0, 0), (0, 40, 0), (20, 40, 15), (40, 40, 0)]
    ridge_f = [(0, 1, 4), (0, 4, 3), (1, 2, 5), (1, 5, 4)]
    show("T3.surface_actual_mm2", mesh_surface_area(ridge_v, ridge_f))
    show("T3.surface_projected_mm2", projected_area(ridge_v, ridge_f, (0, 0, 1)))
    show_r("T3.FAIL_open_mesh_volume", mesh_volume(ridge_v, ridge_f))
    show("T3.volume_above_plane_mm3", volume_above_plane(ridge_v, ridge_f, (0, 0, 0), (0, 0, 1)))
    box_v = [(0, 0, 0), (30, 0, 0), (30, 20, 0), (0, 20, 0),
             (0, 0, 10), (30, 0, 10), (30, 20, 10), (0, 20, 10)]
    box_f = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4),
             (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7)]
    show("T3.box_surface_mm2", mesh_surface_area(box_v, box_f))
    show_r("T3.box_volume", mesh_volume(box_v, box_f))

    # --- T4: groove in a height map ----------------------------------------
    depths = [1.5, 1.6, 1.4, 1.5, 1.5]
    xs, ys, Z, intact = groove_heightmap(depths)
    g = groove_from_heightmap(xs, ys, Z, intact, 0.02, noise, th)
    show("T4.plane_rms_mm", g.plane.rms)
    show("T4.plane_normal_x", g.plane.normal[0]); show("T4.plane_normal_y", g.plane.normal[1])
    show("T4.naive_depth_mm", float(Z.max() - Z.min()))
    show_r("T4.width", g.width)
    show_r("T4.max_depth", g.max_depth)
    for j, a in enumerate(g.areas):
        show_r(f"T4.section{j}_area", a)
    show_r("T4.removed_volume", g.volume)
    xs, ys, Z, intact = groove_heightmap(depths, missing_floor=True)
    show_r("T4.FAIL_hidden_floor", groove_from_heightmap(xs, ys, Z, intact, 0.02, noise, th).max_depth)
    xs, ys, Z, intact = groove_heightmap(depths)
    Z[:, :24:2] += 0.4                                       # debris on the reference surface
    show_r("T4.FAIL_bad_reference", groove_from_heightmap(xs, ys, Z, intact, 0.02, noise, th).volume)
    xs, ys, Z, intact = groove_heightmap(depths)
    show_r("T4.FAIL_groove_cut_off",
           groove_from_heightmap(xs[:48], ys, Z[:, :48], intact[:, :48], 0.02, noise, th).width)
    strict = Thresholds(max_rel_uncertainty=0.01)
    xs, ys, Z, intact = groove_heightmap(depths)
    show_r("T4.FAIL_strict_threshold",
           groove_from_heightmap(xs, ys, Z, intact, 0.02, noise, strict).max_depth)

    # --- T5: numerical checks of the Lean specifications --------------------
    def brute_min(c, r, a, b):
        """Smallest distance between sampled circle points and sampled segment points."""
        ang = np.radians(np.arange(3600) * 0.1)
        cp = np.column_stack([c[0] + r * np.cos(ang), c[1] + r * np.sin(ang)])
        t = np.arange(2001) / 2000.0
        sp = np.column_stack([a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])])
        best = 1e300
        for q in sp:
            best = min(best, float(np.min(np.hypot(cp[:, 0] - q[0], cp[:, 1] - q[1]))))
        return best

    e0, e1 = (0.0, 0.0), (100.0, 0.0)
    show_r("T5.segment_clearance_foot_on_edge", hole_to_segment_clearance((40, 25), 6.0, e0, e1))
    show("T5.brute_force_foot_on_edge", brute_min((40, 25), 6.0, e0, e1))
    show_r("T5.segment_clearance_endpoint", hole_to_segment_clearance((-5, 4), 2.0, e0, e1))
    show("T5.brute_force_endpoint", brute_min((-5, 4), 2.0, e0, e1))
    show("T5.perpendicular_formula_at_endpoint_WRONG", dist_point_line((-5, 4), e0, (1, 0, 0)) - 2.0)
    show_r("T5.FAIL_hole_crosses_edge", hole_to_segment_clearance((40, 5), 6.0, e0, e1))
    pp, pc, pn = (3.0, -2.0, 7.5), (1.0, 1.0, 2.0), _unit((0.02, -0.01, 1.0))
    foot = project_point_plane(pp, pc, pn)
    show("T5.abs_signed_distance", abs(dist_point_plane(pp, pc, pn)))
    show("T5.distance_to_foot", dist_points(pp, foot))
    show("T5.foot_signed_distance", dist_point_plane(foot, pc, pn))
    tri = [(1.0, 2.0, 0.5), (4.0, -1.0, 2.0), (0.0, 3.0, 5.0)]
    show("T5.triangle_area_abc", mesh_surface_area(tri, [(0, 1, 2)]))
    show("T5.triangle_area_bca", mesh_surface_area(tri, [(1, 2, 0)]))
    cl = hole_to_edge_clearance(hole, edge, sigma_pt, noise.scale_rel, th)
    show("T5.clearance_bound", cl.bound)
    show("T5.bound_is_reached", abs((25.0 + 0.137 - (6.0 - 0.044)) - (25.0 - 6.0)))
    show("T5.bound_formula", clearance_error_bound(0.137, 0.044))
    for lim in (18.5, 18.9, 19.5):
        print(f"T5.conformance_min_{lim:.1f} | {conformance(cl.value, cl.bound, lim)}")


def fixture_suite(path):
    """T6: shared fixtures. Both programs read the same JSON file, print the
    same lines and compare them with the expected values in the file.
    Returns the number of checks that failed."""
    with open(path) as f:
        fx = json.load(f)
    th, noise = Thresholds(), Noise()
    exp, tol = fx["expected"], fx["expected_tolerance"]
    failed = 0

    def check(name, value):
        nonlocal failed
        ok = abs(value - exp[name]) <= tol
        failed += 0 if ok else 1
        print(f"T6.{name} = {_z(value, 5e-4):.3f} | expected {exp[name]:.3f} | "
              f"{'MATCH' if ok else 'MISMATCH'}")

    # plate with hole
    pl = fx["plate"]
    sigma_pt = noise.edge_px * pl["mm_per_px"]
    cl = hole_to_edge_clearance(pl["hole_points"], pl["edge_points"], sigma_pt, noise.scale_rel, th)
    show_r("T6.plate_clearance", cl)
    check("clearance_mm", cl.value)
    cf = fit_circle_2d(pl["hole_points"], th)
    seg = hole_to_segment_clearance(cf.center, cf.radius, pl["edge_a"], pl["edge_b"])
    check("segment_clearance_mm", seg.value)
    print(f"T6.plate_conformance_min_{pl['min_clearance_mm']:.1f} | "
          f"{conformance(cl.value, cl.bound, pl['min_clearance_mm'])}")

    # 2D mosaic: union of two tiles in one metric plane
    mo = fx["mosaic"]
    r = check_inputs("mosaic_area", set(mo["available_data"]))
    show_s("T6.mosaic_inputs", r.status, r.reason)
    m = mosaic_union_area(mo["region_a"], mo["region_b"], sigma_pt, noise, th)
    show_r("T6.mosaic_union", m.union)
    check("mosaic_area_a_mm2", m.area_a)
    check("mosaic_area_b_mm2", m.area_b)
    check("mosaic_overlap_mm2", m.overlap)
    check("mosaic_union_mm2", m.union.value)
    check("mosaic_union_identity_mm2", m.area_a + m.area_b - m.overlap - m.union.value)
    ppm = mo["mask_px_per_mm"]
    masks = []
    for reg in (mo["region_a"], mo["region_b"]):
        mk = np.zeros((mo["mask_rows"], mo["mask_cols"]), np.uint8)
        x0, y0 = [int(round(v * ppm)) for v in reg[0]]
        x1, y1 = [int(round(v * ppm)) for v in reg[2]]
        cv2.rectangle(mk, (x0, y0), (x1 - 1, y1 - 1), 255, -1)
        masks.append(mk)
    a_mm2, b_mm2, ov_mm2, un_mm2 = mosaic_union_area_masks(masks[0], masks[1], 1.0 / ppm)
    check("mosaic_union_masks_mm2", un_mm2)
    check("mosaic_masks_identity_mm2", a_mm2 + b_mm2 - ov_mm2 - un_mm2)
    r = check_inputs("mosaic_area", set(mo["FAIL_available_data"]))
    show_s("T6.FAIL_mosaic_unregistered", r.status, r.reason)
    show_r("T6.FAIL_mosaic_not_convex",
           mosaic_union_area(mo["FAIL_region_not_convex"], mo["region_b"], sigma_pt, noise, th).union)
    show("T6.naive_sum_double_counts_mm2", m.area_a + m.area_b)

    # 3D: groove depth and a rigid change of coordinates
    gr, rg = fx["groove"], fx["rigid"]
    xs, ys, Z = np.array(gr["xs"]), np.array(gr["ys"]), np.array(gr["z"])
    intact = np.tile((xs < gr["intact_x_below"]) | (xs > gr["intact_x_above"]), (len(ys), 1))
    g = groove_from_heightmap(xs, ys, Z, intact, gr["threshold"], noise, th)
    show_r("T6.groove_max_depth", g.max_depth)
    check("groove_max_depth_mm", g.max_depth.value)
    check("removed_volume_mm3", g.volume.value)
    XX, YY = np.meshgrid(xs, ys)
    P = np.column_stack([XX.ravel(), YY.ravel(), Z.ravel()])
    c, n = g.plane.centroid, g.plane.normal
    d0 = depths_below_plane(P, c, n)
    P2 = rigid_transform(P, rg["rvec"], rg["t"])
    c2, n2 = transform_plane(c, n, rg["rvec"], rg["t"])
    d1 = depths_below_plane(P2, c2, n2)
    check("depth_change_after_rigid_mm", float(np.abs(d1 - d0).max()))
    moved = max_depth_below_plane(P2, c2, n2, gr["threshold"], noise, th)
    show_r("T6.max_depth_after_rigid", moved)
    check("max_depth_after_rigid_mm", moved.value)
    check("normal_length_after_rigid", float(np.linalg.norm(n2)))
    # failure: the plane is fitted again in the new frame and its orientation is lost
    refit = fit_plane_3d(P2[intact.ravel()], th)
    show("T6.refit_normal_dot_moved_normal", float(refit.normal @ n2))
    show_r("T6.FAIL_orientation_lost",
           max_depth_below_plane(P2, refit.centroid, refit.normal, gr["threshold"], noise, th))
    sensor = transform_plane((0, 0, 0), (0, 0, 1), rg["rvec"], rg["t"])[1]
    fixed = max_depth_below_plane(P2, refit.centroid, orient_normal(refit.normal, sensor),
                                  gr["threshold"], noise, th)
    show_r("T6.max_depth_after_orient_normal", fixed)
    print(f"T6.summary | {failed} of the expected-value checks failed")
    return failed + review_suite(fx)


def review_suite(fx):
    """T7: inputs that the geometry cannot support, and one valid control for
    each. Each case must give the expected value AND the expected status.
    Returns the number of cases that failed."""
    th, noise = Thresholds(), Noise()
    K = np.array([[1000.0, 0, 640], [0, 1000, 360], [0, 0, 1]])
    P1 = K @ np.hstack([np.eye(3), np.zeros((3, 1))])
    P2 = K @ np.hstack([np.eye(3), np.array([[-100.0], [0], [0]])])
    tol, failed = fx["expected_tolerance"], 0
    for c in fx["review_cases"]:
        op = c["op"]
        if op == "stereo":
            r = stereo_point(P1, P2, c["x1"], c["x2"], noise, th).z
        elif op == "accuracy":
            r = accuracy_check(Result("gauge", c.get("measured", NAN), "mm", 0.01), c["reference"], 0.002, th)
        elif op == "fit_plane":
            f = fit_plane_3d(c["points"], th)
            r = Result(op, f.rms, "mm", NAN, f.status, f.reason)
        elif op == "fit_line":
            f = fit_line_2d(c["points"], th)
            r = Result(op, f.rms, "mm", NAN, f.status, f.reason)
        elif op == "fit_circle":
            f = fit_circle_2d(c["points"], th)
            r = Result(op, f.radius, "mm", NAN, f.status, f.reason)
        elif op == "region_area":
            r = region_metrics(c["outer"], c["holes"], 0.001, 0.0002, th).area
        elif op == "mesh_volume":
            r = mesh_volume(c["vertices"], c["faces"])
        elif op == "shell_volume_sum":
            r = Result(op, sum(mesh_shell_volumes(c["vertices"], c["faces"])), "mm3")
        elif op == "segment_clearance":
            r = hole_to_segment_clearance(c["center"], c["radius"], c["a"], c["b"])
        elif op == "edge_clearance":
            r = hole_to_edge_clearance(c["hole_points"], c["edge_points"], 0.001, 0.0002, th)
        else:
            raise ValueError(op)
        exp_v, exp_s = c.get("expected_value"), c["expected_status"]
        ok = r.status == exp_s and ((exp_v is None and not math.isfinite(r.value))
                                    or (exp_v is not None and math.isfinite(r.value) and abs(r.value - exp_v) <= tol))
        failed += 0 if ok else 1
        val = "n/a" if not math.isfinite(r.value) else f"{_z(r.value, 5e-4):.3f}"
        exp = "n/a" if exp_v is None else f"{exp_v:.3f}"
        print(f"T7.{c['name']} = {val} | {r.status} | expected {exp}, {exp_s} | {'MATCH' if ok else 'MISMATCH'} | {r.reason}")
    print(f"T7.summary | {failed} of {len(fx['review_cases'])} review cases failed")
    return failed


if __name__ == "__main__":
    main()
    if len(sys.argv) > 1:
        sys.exit(1 if fixture_suite(sys.argv[1]) else 0)
