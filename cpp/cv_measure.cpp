// cv_measure.cpp - computer vision measurement functions with built-in checks.
//
// C++17 / OpenCV 4. Every function has a Python twin with the same name in
// cv_measure.py. The two programs print the same lines.
//
// Build:  g++ -std=c++17 -O2 cv_measure.cpp -o cv_measure $(pkg-config --cflags --libs opencv4)
//
// Every measurement returns a Result:
//     value, units, u (standard uncertainty, 1 sigma, NaN = not supported),
//     status (ACCEPT | REPEAT_CAPTURE | COLLECT_DIFFERENT_DATA), reason.
//
// Units: pixel inputs are named *_px. All other lengths are in the unit of
// your scale reference or calibration (millimetres in the examples).
#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <functional>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using Pt2 = cv::Point2d;
using V3 = cv::Vec3d;                 // give 2D points as V3(x, y, 0)
using Tri = std::array<int, 3>;

static const double NaN = std::numeric_limits<double>::quiet_NaN();
static const double DEGENERATE = 1e-12;   // relative size below which a point set has no extent
static const double PI = 3.14159265358979323846;
static double rad(double d) { return d * PI / 180.0; }
static double deg(double r) { return r * 180.0 / PI; }

static const std::string ACCEPT = "ACCEPT";
static const std::string REPEAT = "REPEAT_CAPTURE";             // same setup, new image
static const std::string DIFFERENT = "COLLECT_DIFFERENT_DATA";  // data cannot support it

static std::string fmt(const char* f, ...) {
    char buf[512];
    va_list ap;
    va_start(ap, f);
    std::vsnprintf(buf, sizeof buf, f, ap);
    va_end(ap);
    return buf;
}

// ---------------------------------------------------------------------------
// RESULT TYPE, THRESHOLDS, INPUT UNCERTAINTIES
// ---------------------------------------------------------------------------

// Acceptance limits. Change them for your application.
struct Thresholds {
    double max_fit_rms = 0.05;          // line, circle, plane residual RMS (mm)
    int min_fit_points = 6;
    double min_arc_deg = 90.0;          // visible arc for a circle fit
    double min_plane_aspect = 0.05;     // spread of plane points: short / long
    double max_reproj_px = 0.5;         // stereo reprojection error
    double min_ray_angle_deg = 2.0;     // angle between the two stereo rays
    double max_rel_uncertainty = 0.05;  // k * u / |value|
    double max_accuracy_error = 0.05;   // independent check, signed error (mm)
    double coverage_k = 2.0;            // k = 2 is about 95 % for a normal error
};

// Input standard uncertainties (1 sigma). Measure them for your setup.
struct Noise {
    double edge_px = 0.25;      // edge or point location in the image
    double match_px = 0.25;     // stereo match, each coordinate
    double scale_rel = 0.002;   // relative uncertainty of the plane scale
    double calib_rel = 0.002;   // relative uncertainty of f and of the baseline
    double z = 0.01;            // depth noise of a height map (mm)
    double reg = 0.05;          // registration of one mosaic tile to the next (mm)
};

struct Result {
    std::string name;
    double value = NaN;
    std::string units;
    double u = NaN;
    std::string status = ACCEPT;
    std::string reason = "ok";
    double bound = NaN;     // worst-case absolute error bound (NaN = not supported)
};

// Last gate of each measurement. An accepted result must be a finite number,
// and its expanded uncertainty must not be too large.
Result check_uncertainty(Result r, const Thresholds& th) {
    if (r.status == ACCEPT && !std::isfinite(r.value)) {
        r.status = DIFFERENT;
        r.reason = "the result is not a finite number";
    }
    if (r.status == ACCEPT && std::isfinite(r.u) && r.value != 0) {
        double rel = th.coverage_k * r.u / std::abs(r.value);
        if (rel > th.max_rel_uncertainty) {
            r.status = DIFFERENT;
            r.reason = fmt("expanded uncertainty is %.1f %% of the value, limit %.1f %%",
                           100 * rel, 100 * th.max_rel_uncertainty);
        }
    }
    return r;
}

static std::string join(const std::vector<std::string>& v) {
    std::string s;
    for (size_t i = 0; i < v.size(); ++i) s += (i ? ", " : "") + v[i];
    return s;
}

// What each goal needs. Each entry is a list of alternatives.
static const std::map<std::string, std::vector<std::string>> REQUIREMENTS = {
    {"planar_length", {"scale_on_plane", "homography"}},
    {"planar_area", {"scale_on_plane", "homography"}},
    {"physical_angle", {"fronto_parallel_view", "homography", "stereo_pair", "mesh"}},
    {"point_3d", {"stereo_pair"}},
    {"groove_depth", {"depth_profile", "stereo_pair", "height_map"}},
    {"surface_area", {"height_map", "mesh"}},
    {"removed_volume", {"height_map"}},
    {"enclosed_volume", {"closed_mesh", "open_mesh_and_base_plane"}},
    {"mosaic_area", {"common_metric_plane"}},
};

// Input validity: do the available data support the requested goal?
Result check_inputs(const std::string& goal, const std::set<std::string>& available) {
    const auto& needs = REQUIREMENTS.at(goal);
    Result r{goal, NaN, "", NaN, ACCEPT, "ok"};
    for (const auto& n : needs)
        if (available.count(n)) return r;
    r.status = DIFFERENT;
    r.reason = goal + " needs one of [" + join(needs) + "], have [" +
               join(std::vector<std::string>(available.begin(), available.end())) + "]";
    return r;
}

// Independent accuracy check. `reference` is the known size of a feature that
// was NOT used for calibration or scale. value = signed error.
Result accuracy_check(const Result& measured, double reference, double u_reference,
                      const Thresholds& th) {
    double err = measured.value - reference;
    double u = std::hypot(std::isfinite(measured.u) ? measured.u : 0.0, u_reference);
    Result r{"accuracy:" + measured.name, err, measured.units, u, ACCEPT, "ok"};
    if (!(std::isfinite(measured.value) && std::isfinite(reference) && std::isfinite(u_reference))) {
        r.status = DIFFERENT;
        r.reason = "the measured value or the reference is not a finite number";
    } else if (measured.status != ACCEPT) {
        r.status = measured.status;
        r.reason = "measurement was not accepted: " + measured.reason;
    } else if (std::abs(err) > th.max_accuracy_error) {
        r.status = DIFFERENT;
        r.reason = fmt("signed error %+.3f exceeds %.3f; recalibrate or correct the scale",
                       err, th.max_accuracy_error);
    } else if (std::abs(err) > th.coverage_k * u) {
        r.status = DIFFERENT;
        r.reason = fmt("signed error %+.3f is outside the stated interval %.3f; "
                       "the uncertainty estimate is too small", err, th.coverage_k * u);
    }
    return r;
}

// Worst-case error of clearance = d - r, if |d error| <= eps_d and
// |r error| <= eps_r. No independence assumption.
// Lean: CvMeasure.clearance_error_bound.
double clearance_error_bound(double eps_d, double eps_r) { return eps_d + eps_r; }

// Decision against a minimum limit with a worst-case bound.
// PASS: the true value is at least the limit   (Lean: conformance_pass).
// FAIL: the true value is below the limit      (Lean: conformance_fail).
// UNDECIDED: the measurement cannot decide; decrease the bound.
std::string conformance(double value, double bound, double lower_limit) {
    if (!(std::isfinite(value) && std::isfinite(bound) && std::isfinite(lower_limit))) return "UNDECIDED";
    if (value - bound >= lower_limit) return "PASS";
    if (value + bound < lower_limit) return "FAIL";
    return "UNDECIDED";
}

// ---------------------------------------------------------------------------
// 0. SCALE: pixels -> physical units on a plane
// ---------------------------------------------------------------------------

// mm per pixel from two image points a known distance apart. Valid only on
// the plane of the reference, with that plane parallel to the sensor.
Result scale_from_reference(Pt2 p1_px, Pt2 p2_px, double known_length, double u_length,
                            const Noise& noise) {
    double d = std::hypot(p2_px.x - p1_px.x, p2_px.y - p1_px.y);
    double s = known_length / d;
    double rel = std::hypot(u_length / known_length, std::sqrt(2.0) * noise.edge_px / d);
    return {"scale", s, "mm/px", s * rel, ACCEPT, "ok"};
}

// Length in a scaled plane: L = s * d_px.
Result measure_length(Pt2 p_px, Pt2 q_px, const Result& scale, const Noise& noise,
                      const Thresholds& th) {
    double d = std::hypot(q_px.x - p_px.x, q_px.y - p_px.y);
    double u = std::hypot(d * scale.u, scale.value * std::sqrt(2.0) * noise.edge_px);
    return check_uncertainty({"length", scale.value * d, "mm", u, scale.status, scale.reason}, th);
}

// 3x3 homography H: image pixels -> plane coordinates (mm). Needs >= 4
// reference points on the plane. Removes the perspective of an oblique view.
cv::Mat plane_homography(const std::vector<Pt2>& ref_px, const std::vector<Pt2>& ref_mm) {
    return cv::findHomography(ref_px, ref_mm, 0);
}

// Apply H to undistorted pixel points. Returns plane points.
std::vector<Pt2> pixels_to_plane(const std::vector<Pt2>& pts_px, const cv::Mat& H) {
    std::vector<Pt2> out;
    cv::perspectiveTransform(pts_px, out, H);
    return out;
}

// ---------------------------------------------------------------------------
// 1. EUCLIDEAN GEOMETRY
// ---------------------------------------------------------------------------

static V3 unit(const V3& d) { return d * (1.0 / cv::norm(d)); }

// |q - p|
double dist_points(const V3& p, const V3& q) { return cv::norm(q - p); }

// Foot of the perpendicular from p to the line a + t d.
V3 project_point_line(const V3& p, const V3& a, const V3& d) {
    V3 e = unit(d);
    return a + (p - a).dot(e) * e;
}

// Perpendicular distance from p to the line a + t d.
double dist_point_line(const V3& p, const V3& a, const V3& d) {
    return cv::norm(p - project_point_line(p, a, d));
}

// Signed distance from p to the plane through c with normal n.
double dist_point_plane(const V3& p, const V3& c, const V3& n) { return (p - c).dot(unit(n)); }

// Foot of the perpendicular from p to the plane.
V3 project_point_plane(const V3& p, const V3& c, const V3& n) {
    return p - dist_point_plane(p, c, n) * unit(n);
}

// Angle between two directions, 0..180 deg. Edges: use edge directions.
// Faces: use normals. The interior (dihedral) angle between two faces is
// 180 deg minus the angle between their outward normals.
double angle_between_deg(const V3& u, const V3& v) {
    return deg(std::atan2(cv::norm(u.cross(v)), u.dot(v)));
}

// Intersection of two lines in a plane. Returns false if they are parallel.
bool intersect_lines_2d(const V3& a1, const V3& d1, const V3& a2, const V3& d2, V3& out) {
    V3 e1 = unit(d1), e2 = unit(d2);
    double den = e1[0] * e2[1] - e1[1] * e2[0];
    if (std::abs(den) < 1e-9) { out = V3(NaN, NaN, NaN); return false; }
    V3 w = a2 - a1;
    out = a1 + ((w[0] * e2[1] - w[1] * e2[0]) / den) * e1;
    return true;
}

// Point where the line a + t d meets the plane (c, n). False if parallel.
bool intersect_line_plane(const V3& a, const V3& d, const V3& c, const V3& n, V3& out) {
    V3 e = unit(d), m = unit(n);
    double den = e.dot(m);
    if (std::abs(den) < 1e-9) { out = V3(NaN, NaN, NaN); return false; }
    out = a + ((c - a).dot(m) / den) * e;
    return true;
}

// Line where two planes meet. `point` is the point of the line nearest the
// origin. False if the planes are parallel.
bool intersect_planes(const V3& c1, const V3& n1, const V3& c2, const V3& n2, V3& point, V3& dir) {
    V3 m1 = unit(n1), m2 = unit(n2), d = m1.cross(m2);
    double dd = d.dot(d);
    if (dd < 1e-18) { point = dir = V3(NaN, NaN, NaN); return false; }
    point = (c1.dot(m1) * m2.cross(d) + c2.dot(m2) * d.cross(m1)) * (1.0 / dd);
    dir = d * (1.0 / std::sqrt(dd));
    return true;
}

struct SegmentDistance {
    double distance = NaN;
    V3 nearest;
    bool at_endpoint = false;
};

// Distance from p to the finite segment a-b, in a plane. Project p on the
// line, then limit the parameter to [0, L]: if the foot is past an end, the
// nearest point is that endpoint.
// Lean: CvMeasure.nearestOnSegment, nearestOnSegment_le.
SegmentDistance point_segment_distance(const V3& p, const V3& a, const V3& b) {
    double length = cv::norm(b - a);
    V3 d = (b - a) * (1.0 / length);
    double t0 = (p - a).dot(d);
    SegmentDistance r;
    r.nearest = a + std::max(0.0, std::min(length, t0)) * d;
    r.distance = cv::norm(p - r.nearest);
    r.at_endpoint = !(0.0 <= t0 && t0 <= length);
    return r;
}

// Minimum clearance from a circle to a finite edge with KNOWN ends a, b:
// (distance from the centre to the nearest point of the segment) - radius.
// Valid for all positions of the foot. Lean: CvMeasure.min_clearance_segment.
Result hole_to_segment_clearance(const V3& center, double radius, const V3& a, const V3& b) {
    SegmentDistance sd = point_segment_distance(center, a, b);
    Result r{"clearance", sd.distance - radius, "mm", NaN, ACCEPT, "ok"};
    if (r.value <= 0) { r.status = DIFFERENT; r.reason = "hole touches or crosses the edge"; }
    else if (sd.at_endpoint) r.reason = "ok; the nearest point is an end of the edge (a corner)";
    return r;
}

// --- fits with residuals and conditioning checks -----------------------------

struct LineFit {
    bool valid = false;
    Pt2 point, dir;                 // centroid; unit direction toward +x
    double rms = NaN;               // perpendicular residual RMS (n - 2 dof)
    int n = 0;
    double s_min = NaN, s_max = NaN;   // extent of the data along the line
    double sss = NaN;               // sum of s^2 (for the uncertainty of the fit)
    std::string status = ACCEPT, reason = "ok";
};

// Total-least-squares line (principal axis of the points).
LineFit fit_line_2d(const std::vector<Pt2>& P, const Thresholds& th) {
    LineFit f;
    f.n = static_cast<int>(P.size());
    if (f.n < th.min_fit_points) {
        f.status = DIFFERENT;
        f.reason = fmt("line fit has %d points, needs %d", f.n, th.min_fit_points);
        return f;
    }
    Pt2 c(0, 0);
    for (const Pt2& p : P) c += p;
    c *= 1.0 / f.n;
    double sxx = 0, syy = 0, sxy = 0;
    for (const Pt2& p : P) {
        Pt2 q = p - c;
        sxx += q.x * q.x; syy += q.y * q.y; sxy += q.x * q.y;
    }
    bool finite = true;
    for (const Pt2& p : P) finite = finite && std::isfinite(p.x) && std::isfinite(p.y);
    if (!finite || sxx + syy <= DEGENERATE * std::max(1.0, c.x * c.x + c.y * c.y)) {
        f.status = DIFFERENT;
        f.reason = "line fit: the points are not finite or are all at one position";
        return f;
    }
    double ang = 0.5 * std::atan2(2 * sxy, sxx - syy);
    Pt2 d(std::cos(ang), std::sin(ang));
    if (d.x < 0) d = -d;
    double rr = 0;
    f.s_min = 1e300; f.s_max = -1e300; f.sss = 0;
    for (const Pt2& p : P) {
        Pt2 q = p - c;
        double s = q.x * d.x + q.y * d.y, r = q.x * d.y - q.y * d.x;
        rr += r * r; f.sss += s * s;
        f.s_min = std::min(f.s_min, s); f.s_max = std::max(f.s_max, s);
    }
    f.valid = true;
    f.point = c; f.dir = d;
    f.rms = std::sqrt(rr / (f.n - 2));
    if (f.rms > th.max_fit_rms) {
        f.status = REPEAT;
        f.reason = fmt("line fit RMS %.3f exceeds %.3f", f.rms, th.max_fit_rms);
    }
    return f;
}

struct CircleFit {
    bool valid = false;
    Pt2 center;
    double radius = NaN;
    double rms = NaN;               // radial residual RMS (n - 3 dof)
    double arc_deg = NaN;           // angular span that the points cover
    cv::Matx33d cov;                // covariance of (cx, cy, r) for unit point noise
    int n = 0;
    std::string status = ACCEPT, reason = "ok";
};

// Algebraic (Kasa) circle fit: x^2 + y^2 = 2 a x + 2 b y + c.
CircleFit fit_circle_2d(const std::vector<Pt2>& P, const Thresholds& th) {
    CircleFit f;
    f.n = static_cast<int>(P.size());
    if (f.n < th.min_fit_points) {
        f.status = DIFFERENT;
        f.reason = fmt("circle fit has %d points, needs %d", f.n, th.min_fit_points);
        return f;
    }
    Pt2 m(0, 0);
    for (const Pt2& p : P) m += p;
    m *= 1.0 / f.n;
    cv::Mat A(f.n, 3, CV_64F), b(f.n, 1, CV_64F), sol;
    for (int i = 0; i < f.n; ++i) {
        Pt2 q = P[i] - m;
        A.at<double>(i, 0) = 2 * q.x; A.at<double>(i, 1) = 2 * q.y; A.at<double>(i, 2) = 1;
        b.at<double>(i) = q.x * q.x + q.y * q.y;
    }
    // the points must spread in two directions: one point or one straight line has no circle
    bool finite = true;
    cv::Mat Q(f.n, 2, CV_64F), sv;
    for (int i = 0; i < f.n; ++i) {
        finite = finite && std::isfinite(P[i].x) && std::isfinite(P[i].y);
        Q.at<double>(i, 0) = P[i].x - m.x;
        Q.at<double>(i, 1) = P[i].y - m.y;
    }
    if (finite) cv::SVD::compute(Q, sv, cv::SVD::NO_UV);
    if (!finite || sv.at<double>(0) <= 0 || sv.at<double>(1) <= 1e-6 * sv.at<double>(0)) {
        f.status = DIFFERENT;
        f.reason = "circle fit: the points are not finite, at one position, or on one straight line";
        return f;
    }
    cv::solve(A, b, sol, cv::DECOMP_SVD);
    double a0 = sol.at<double>(0), b0 = sol.at<double>(1), c0 = sol.at<double>(2);
    if (!(std::isfinite(a0) && std::isfinite(b0) && std::isfinite(c0) && c0 + a0 * a0 + b0 * b0 > 0)) {
        f.status = DIFFERENT;
        f.reason = "circle fit: no finite circle through the points";
        return f;
    }
    f.valid = true;
    f.center = m + Pt2(a0, b0);
    f.radius = std::sqrt(c0 + a0 * a0 + b0 * b0);
    double rr = 0;
    std::vector<double> ang;
    cv::Matx33d JtJ = cv::Matx33d::zeros();
    for (const Pt2& p : P) {
        double dx = p.x - f.center.x, dy = p.y - f.center.y, rho = std::hypot(dx, dy);
        rr += (rho - f.radius) * (rho - f.radius);
        ang.push_back(deg(std::atan2(dy, dx)));
        cv::Vec3d j(dx / rho, dy / rho, 1.0);
        JtJ += j * j.t();
    }
    f.rms = std::sqrt(rr / (f.n - 3));
    std::sort(ang.begin(), ang.end());
    double gap = ang.front() + 360.0 - ang.back();
    for (size_t i = 0; i + 1 < ang.size(); ++i) gap = std::max(gap, ang[i + 1] - ang[i]);
    f.arc_deg = 360.0 - gap;
    f.cov = JtJ.inv(cv::DECOMP_SVD);
    if (f.arc_deg < th.min_arc_deg) {
        f.status = DIFFERENT;
        f.reason = fmt("circle fit sees a %.1f deg arc, needs %.1f deg", f.arc_deg, th.min_arc_deg);
    } else if (f.rms > th.max_fit_rms) {
        f.status = REPEAT;
        f.reason = fmt("circle fit RMS %.3f exceeds %.3f", f.rms, th.max_fit_rms);
    }
    return f;
}

struct PlaneFit {
    bool valid = false;
    V3 centroid, normal;            // unit normal with n_z >= 0
    double rms = NaN;               // perpendicular residual RMS (n - 3 dof)
    double aspect = NaN;            // in-plane spread: short axis / long axis
    int n = 0;
    std::string status = ACCEPT, reason = "ok";
};

// Least-squares plane (SVD of the centred points).
PlaneFit fit_plane_3d(const std::vector<V3>& P, const Thresholds& th) {
    PlaneFit f;
    f.n = static_cast<int>(P.size());
    if (f.n < th.min_fit_points) {
        f.status = DIFFERENT;
        f.reason = fmt("plane fit has %d points, needs %d", f.n, th.min_fit_points);
        return f;
    }
    V3 c(0, 0, 0);
    for (const V3& p : P) c += p;
    c *= 1.0 / f.n;
    cv::Mat A(f.n, 3, CV_64F), w, u, vt;
    for (int i = 0; i < f.n; ++i)
        for (int k = 0; k < 3; ++k) A.at<double>(i, k) = P[i][k] - c[k];
    bool finite = true;
    for (const V3& p : P) finite = finite && std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]);
    if (!finite) {
        f.status = DIFFERENT;
        f.reason = "plane fit: a point is not finite";
        return f;
    }
    cv::SVD::compute(A, w, u, vt);
    if (w.at<double>(0) <= DEGENERATE * std::max(1.0, cv::norm(c))) {      // rank 0: before any division
        f.status = DIFFERENT;
        f.reason = "plane fit: all points are at one position";
        return f;
    }
    V3 n(vt.at<double>(2, 0), vt.at<double>(2, 1), vt.at<double>(2, 2));
    if (n[2] < 0) n = -n;
    double rr = 0;
    for (const V3& p : P) rr += std::pow((p - c).dot(n), 2);
    f.valid = true;
    f.centroid = c; f.normal = n;
    f.rms = std::sqrt(rr / (f.n - 3));
    f.aspect = w.at<double>(1) / w.at<double>(0);
    if (f.aspect < th.min_plane_aspect) {
        f.status = DIFFERENT;
        f.reason = fmt("plane fit points are almost on one line (aspect %.3f, needs %.3f)",
                       f.aspect, th.min_plane_aspect);
    } else if (f.rms > th.max_fit_rms) {
        f.status = REPEAT;
        f.reason = fmt("plane fit RMS %.3f exceeds %.3f", f.rms, th.max_fit_rms);
    }
    return f;
}

// Shortest distance from a circular hole to a straight edge.
// clearance = (perpendicular distance from hole centre to edge) - radius.
// Points are in plane units (mm). sigma_pt = point noise in the same unit.
Result hole_to_edge_clearance(const std::vector<Pt2>& hole_pts, const std::vector<Pt2>& edge_pts,
                              double sigma_pt, double scale_rel, const Thresholds& th) {
    Result r{"clearance", NaN, "mm", NaN, ACCEPT, "ok"};
    CircleFit cf = fit_circle_2d(hole_pts, th);
    LineFit lf = fit_line_2d(edge_pts, th);
    if (!cf.valid) { r.status = cf.status; r.reason = cf.reason; return r; }   // no fit at all
    if (!lf.valid) { r.status = lf.status; r.reason = lf.reason; return r; }
    Pt2 nrm(-lf.dir.y, lf.dir.x), w = cf.center - lf.point;
    double side = w.dot(nrm) >= 0 ? 1.0 : -1.0;
    r.value = std::abs(w.dot(nrm)) - cf.radius;
    double s0 = w.dot(lf.dir);
    double sc = std::max(sigma_pt, cf.rms), sl = std::max(sigma_pt, lf.rms);
    cv::Vec3d g(side * nrm.x, side * nrm.y, -1.0);
    double u_circle2 = sc * sc * g.dot(cf.cov * g);
    double u_line2 = sl * sl * (1.0 / lf.n + s0 * s0 / lf.sss);
    r.u = std::sqrt(u_circle2 + u_line2 + std::pow(r.value * scale_rel, 2));
    // worst-case bound: inputs within k sigma, no independence assumption
    cv::Vec3d gd(side * nrm.x, side * nrm.y, 0.0);
    double k = th.coverage_k, dist = std::abs(w.dot(nrm));
    double eps_d = k * std::sqrt(sc * sc * gd.dot(cf.cov * gd) + u_line2) + dist * k * scale_rel;
    double eps_r = k * sc * std::sqrt(cf.cov(2, 2)) + cf.radius * k * scale_rel;
    r.bound = clearance_error_bound(eps_d, eps_r);
    if (cf.status != ACCEPT) { r.status = cf.status; r.reason = cf.reason; }
    else if (lf.status != ACCEPT) { r.status = lf.status; r.reason = lf.reason; }
    else if (s0 < lf.s_min || s0 > lf.s_max) {
        double out = s0 < lf.s_min ? lf.s_min - s0 : s0 - lf.s_max;
        r.status = DIFFERENT;
        r.reason = fmt("perpendicular foot is %.3f beyond the measured edge; "
                       "the nearest point can be a corner", out);
    } else if (r.value <= 0) { r.status = DIFFERENT; r.reason = "hole crosses the edge line"; }
    return check_uncertainty(r, th);
}

// ---------------------------------------------------------------------------
// 2. TRIGONOMETRY
// ---------------------------------------------------------------------------

// Interior angle (deg) at v between rays v->a and v->b, from 2D points.
// u is the first-order effect of point noise sigma_pt on all three points.
Result angle_at_vertex(Pt2 a, Pt2 v, Pt2 b, double sigma_pt = 0.0) {
    Pt2 p = a - v, q = b - v;
    double t = std::atan2(std::abs(p.x * q.y - p.y * q.x), p.x * q.x + p.y * q.y);
    double l1 = std::hypot(p.x, p.y), l2 = std::hypot(q.x, q.y);
    double var = sigma_pt * sigma_pt * (2 / (l1 * l1) + 2 / (l2 * l2) - 2 * std::cos(t) / (l1 * l2));
    return {"angle", deg(t), "deg", deg(std::sqrt(var)), ACCEPT, "ok"};
}

// Right triangle: h = b tan(theta).
// u_h^2 = (tan(theta) u_b)^2 + (b u_theta / cos^2(theta))^2.
Result height_from_base_angle(double base, double u_base, double angle_deg, double u_angle_deg,
                              const Thresholds& th) {
    double t = rad(angle_deg);
    double u = std::hypot(std::tan(t) * u_base, base * rad(u_angle_deg) / std::pow(std::cos(t), 2));
    return check_uncertainty({"height", base * std::tan(t), "mm", u, ACCEPT, "ok"}, th);
}

// Right triangle: c = b / cos(theta).
double hypotenuse_from_base_angle(double base, double angle_deg) {
    return base / std::cos(rad(angle_deg));
}

// Any triangle: a / sin(A) = b / sin(B). One side and two angles.
double law_of_sines_side(double known_side, double angle_opp_known_deg,
                         double angle_opp_unknown_deg) {
    return known_side * std::sin(rad(angle_opp_unknown_deg)) / std::sin(rad(angle_opp_known_deg));
}

// Any triangle: c^2 = a^2 + b^2 - 2ab cos(C). Two sides, included angle.
double law_of_cosines_side(double a, double b, double included_angle_deg) {
    return std::sqrt(a * a + b * b - 2 * a * b * std::cos(rad(included_angle_deg)));
}

// Any triangle: angle (deg) opposite side c from three sides.
double law_of_cosines_angle(double a, double b, double c) {
    return deg(std::acos((a * a + b * b - c * c) / (2 * a * b)));
}

// Angle (deg) at the camera centre between the viewing rays of two
// undistorted pixels. Needs the intrinsic matrix K, no scale reference.
double ray_angle_deg(const cv::Matx33d& K, Pt2 p_px, Pt2 q_px) {
    cv::Matx33d Kinv = K.inv();
    return angle_between_deg(Kinv * V3(p_px.x, p_px.y, 1.0), Kinv * V3(q_px.x, q_px.y, 1.0));
}

// ---------------------------------------------------------------------------
// 3. MENSURATION AND TRIANGULATION
// ---------------------------------------------------------------------------

// Signed area of a polygon. Positive = counter-clockwise (y up).
double polygon_area_shoelace(const std::vector<Pt2>& p) {
    double a = 0;
    for (size_t i = 0, n = p.size(); i < n; ++i) {
        const Pt2& q = p[(i + 1) % n];
        a += p[i].x * q.y - p[i].y * q.x;
    }
    return 0.5 * a;
}

static double cross2(Pt2 o, Pt2 a, Pt2 b) {
    return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
}

// True if no two non-adjacent edges cross.
bool polygon_is_simple(const std::vector<Pt2>& p) {
    const int n = static_cast<int>(p.size());
    for (int i = 0; i < n; ++i) {
        Pt2 a = p[i], b = p[(i + 1) % n];
        for (int j = i + 1; j < n; ++j) {
            if ((j + 1) % n == i || (i + 1) % n == j) continue;
            Pt2 c = p[j], d = p[(j + 1) % n];
            if (cross2(a, b, c) * cross2(a, b, d) < 0 && cross2(c, d, a) * cross2(c, d, b) < 0)
                return false;
        }
    }
    return true;
}

// True if an edge of polygon a crosses an edge of polygon b.
static bool edges_cross(const std::vector<Pt2>& a, const std::vector<Pt2>& b) {
    for (size_t i = 0; i < a.size(); ++i) {
        Pt2 p = a[i], q = a[(i + 1) % a.size()];
        for (size_t j = 0; j < b.size(); ++j) {
            Pt2 c = b[j], d = b[(j + 1) % b.size()];
            if (cross2(p, q, c) * cross2(p, q, d) < 0 && cross2(c, d, p) * cross2(c, d, q) < 0) return true;
        }
    }
    return false;
}

// True if pt is inside the polygon or on its boundary (cv::pointPolygonTest).
bool point_in_polygon(Pt2 pt, const std::vector<Pt2>& poly) {
    std::vector<cv::Point2f> c(poly.begin(), poly.end());
    return cv::pointPolygonTest(c, cv::Point2f(static_cast<float>(pt.x), static_cast<float>(pt.y)), false) >= 0;
}

// Each hole must be inside the outer outline, and two holes must not overlap.
bool holes_valid(const std::vector<Pt2>& outer, const std::vector<std::vector<Pt2>>& holes, std::string& reason) {
    for (size_t k = 0; k < holes.size(); ++k) {
        bool inside = !edges_cross(holes[k], outer);
        for (const Pt2& q : holes[k]) inside = inside && point_in_polygon(q, outer);
        if (!inside) {
            reason = fmt("hole %d is not inside the outer outline; check the segmentation", static_cast<int>(k));
            return false;
        }
        for (size_t m = 0; m < k; ++m)
            if (edges_cross(holes[k], holes[m]) || point_in_polygon(holes[k][0], holes[m]) ||
                point_in_polygon(holes[m][0], holes[k])) {
                reason = fmt("holes %d and %d overlap; check the segmentation", static_cast<int>(m), static_cast<int>(k));
                return false;
            }
    }
    reason = "ok";
    return true;
}

static bool in_triangle(Pt2 p, Pt2 a, Pt2 b, Pt2 c) {
    return cross2(a, b, p) >= 0 && cross2(b, c, p) >= 0 && cross2(c, a, p) >= 0;
}

// Ear clipping. Simple polygon (concave is fine, no holes) -> vertex-index
// triangles. Always n - 2 triangles.
std::vector<Tri> triangulate_polygon(const std::vector<Pt2>& p) {
    std::vector<int> idx(p.size());
    for (size_t i = 0; i < p.size(); ++i) idx[i] = static_cast<int>(i);
    if (polygon_area_shoelace(p) < 0) std::reverse(idx.begin(), idx.end());
    std::vector<Tri> tris;
    while (idx.size() > 3) {
        const int n = static_cast<int>(idx.size());
        bool clipped = false;
        for (int k = 0; k < n && !clipped; ++k) {
            int i0 = idx[(k + n - 1) % n], i1 = idx[k], i2 = idx[(k + 1) % n];
            if (cross2(p[i0], p[i1], p[i2]) <= 0) continue;
            bool ear = true;
            for (int j : idx)
                if (j != i0 && j != i1 && j != i2 && in_triangle(p[j], p[i0], p[i1], p[i2])) {
                    ear = false;
                    break;
                }
            if (!ear) continue;
            tris.push_back({i0, i1, i2});
            idx.erase(idx.begin() + k);
            clipped = true;
        }
        if (!clipped) throw std::runtime_error("polygon is not simple");
    }
    tris.push_back({idx[0], idx[1], idx[2]});
    return tris;
}

// Sum of triangle areas: A = sum 0.5 |(b - a) x (c - a)|.
double triangles_area_2d(const std::vector<Pt2>& p, const std::vector<Tri>& tris) {
    double a = 0;
    for (const Tri& t : tris) a += 0.5 * std::abs(cross2(p[t[0]], p[t[1]], p[t[2]]));
    return a;
}

// Area of a region with holes: triangles(outer) - sum triangles(hole).
double region_area_triangles(const std::vector<Pt2>& outer,
                             const std::vector<std::vector<Pt2>>& holes) {
    double a = triangles_area_2d(outer, triangulate_polygon(outer));
    for (const auto& h : holes) a -= triangles_area_2d(h, triangulate_polygon(h));
    return a;
}

struct RegionMetrics {
    Result length;      // long side of the minimum-area rectangle
    Result width;       // short side
    Result perimeter;   // outer boundary + all hole boundaries
    Result area;        // outer area - hole areas
};

// Planar region in plane units (mm), with optional holes.
// sigma_edge = edge location uncertainty in mm. It is treated as a common
// offset of the whole boundary, which changes the area by perimeter * sigma.
RegionMetrics region_metrics(const std::vector<Pt2>& outer,
                             const std::vector<std::vector<Pt2>>& holes, double sigma_edge,
                             double scale_rel, const Thresholds& th) {
    std::vector<std::vector<Pt2>> loops{outer};
    loops.insert(loops.end(), holes.begin(), holes.end());
    std::string status = ACCEPT, reason = "ok";
    bool short_loop = false, crossing = false, not_finite = false;
    for (const auto& q : loops) {
        for (const Pt2& p : q) not_finite = not_finite || !(std::isfinite(p.x) && std::isfinite(p.y));
        if (q.size() < 3) short_loop = true;
    }
    if (!short_loop && !not_finite)
        for (const auto& q : loops) crossing = crossing || !polygon_is_simple(q);
    std::string why;
    if (short_loop) { status = DIFFERENT; reason = "an outline has fewer than 3 points"; }
    else if (not_finite) { status = DIFFERENT; reason = "an outline has a point that is not finite"; }
    else if (crossing) { status = REPEAT; reason = "an outline crosses itself; check the segmentation"; }
    else if (!holes_valid(outer, holes, why)) { status = REPEAT; reason = why; }
    if (status != ACCEPT)
        return {{"length", NaN, "mm", NaN, status, reason}, {"width", NaN, "mm", NaN, status, reason},
                {"perimeter", NaN, "mm", NaN, status, reason}, {"area", NaN, "mm2", NaN, status, reason}};
    double per = 0, area = 0;
    cv::RotatedRect rect;
    for (size_t i = 0; i < loops.size(); ++i) {
        std::vector<cv::Point2f> c(loops[i].begin(), loops[i].end());
        per += cv::arcLength(c, true);
        area += (i == 0 ? 1.0 : -1.0) * cv::contourArea(c);
        if (i == 0) rect = cv::minAreaRect(c);
    }
    double length = std::max(rect.size.width, rect.size.height);
    double width = std::min(rect.size.width, rect.size.height);
    if (area <= 0) { status = REPEAT; reason = "holes are larger than the outer outline"; }
    double e2 = std::sqrt(2.0) * sigma_edge;
    return {
        check_uncertainty({"length", length, "mm", std::hypot(length * scale_rel, e2), status, reason}, th),
        check_uncertainty({"width", width, "mm", std::hypot(width * scale_rel, e2), status, reason}, th),
        check_uncertainty({"perimeter", per, "mm",
                           std::hypot(per * scale_rel,
                                      2 * PI * sigma_edge * std::sqrt(static_cast<double>(loops.size()))),
                           status, reason}, th),
        check_uncertainty({"area", area, "mm2", std::hypot(2 * area * scale_rel, per * sigma_edge),
                           status, reason}, th)};
}

struct Region {
    std::vector<Pt2> outer;
    std::vector<std::vector<Pt2>> holes;
};

// Binary mask -> pixel outlines with their holes.
// Uses cv::findContours with RETR_CCOMP (two-level hierarchy).
std::vector<Region> regions_from_mask(const cv::Mat& mask) {
    std::vector<std::vector<cv::Point>> contours;
    std::vector<cv::Vec4i> hier;                    // [next, previous, first child, parent]
    cv::findContours(mask, contours, hier, cv::RETR_CCOMP, cv::CHAIN_APPROX_NONE);
    std::vector<Region> regions;
    for (size_t i = 0; i < contours.size(); ++i) {
        if (hier[i][3] != -1) continue;             // a hole, not an outer loop
        Region r;
        r.outer.assign(contours[i].begin(), contours[i].end());
        for (int k = hier[i][2]; k != -1; k = hier[k][0])
            r.holes.emplace_back(contours[k].begin(), contours[k].end());
        regions.push_back(r);
    }
    return regions;
}

struct MosaicArea {
    double area_a = NaN, area_b = NaN, overlap = NaN;
    Result union_area{"union_area", NaN, "mm2"};
};

// Area of the union of two CONVEX regions from two mosaic tiles.
// union = area(A) + area(B) - area(A and B).
// Both outlines must be in the SAME metric plane (one homography or one
// registered frame). The overlap comes from cv::intersectConvexConvex.
// Lean: CvMeasure.mosaic_union_area.
MosaicArea mosaic_union_area(const std::vector<Pt2>& poly_a, const std::vector<Pt2>& poly_b,
                             double sigma_edge, const Noise& noise, const Thresholds& th) {
    MosaicArea m;
    std::vector<cv::Point2f> a(poly_a.begin(), poly_a.end()), b(poly_b.begin(), poly_b.end()), inter;
    if (a.size() < 3 || b.size() < 3) {
        m.union_area.status = DIFFERENT;
        m.union_area.reason = "an outline has fewer than 3 points";
        return m;
    }
    if (!(cv::isContourConvex(a) && cv::isContourConvex(b))) {
        m.union_area.status = DIFFERENT;
        m.union_area.reason = "a region is not convex; rasterise both regions on one grid "
                              "and use mosaic_union_area_masks";
        return m;
    }
    m.area_a = cv::contourArea(a);
    m.area_b = cv::contourArea(b);
    m.overlap = cv::intersectConvexConvex(a, b, inter);
    double per_overlap = m.overlap > 0 ? cv::arcLength(inter, true) : 0.0;
    m.union_area.value = m.area_a + m.area_b - m.overlap;
    double per = cv::arcLength(a, true) + cv::arcLength(b, true);
    m.union_area.u = std::sqrt(std::pow(2 * m.union_area.value * noise.scale_rel, 2) +
                               std::pow(per * sigma_edge, 2) + std::pow(0.5 * per_overlap * noise.reg, 2));
    if (m.overlap <= 0) m.union_area.reason = "ok; the regions do not overlap";
    m.union_area = check_uncertainty(m.union_area, th);
    return m;
}

// Union area of two regions of any shape, as masks on ONE common grid.
// Returns {area_a, area_b, overlap, union} in mm2. The pixel counts obey
// union = a + b - overlap exactly.
std::array<double, 4> mosaic_union_area_masks(const cv::Mat& mask_a, const cv::Mat& mask_b,
                                              double mm_per_px) {
    cv::Mat both, any;
    cv::bitwise_and(mask_a, mask_b, both);
    cv::bitwise_or(mask_a, mask_b, any);
    double s2 = mm_per_px * mm_per_px;
    return {cv::countNonZero(mask_a) * s2, cv::countNonZero(mask_b) * s2,
            cv::countNonZero(both) * s2, cv::countNonZero(any) * s2};
}

// Linear (DLT) triangulation. P1, P2 = 3x4 projection matrices K[R|t].
// pts*_px = matching UNDISTORTED pixels. Returns 3D points in the frame and
// unit of the calibration (the unit of the baseline).
std::vector<V3> triangulate_stereo(const cv::Mat& P1, const cv::Mat& P2,
                                   const std::vector<Pt2>& pts1_px,
                                   const std::vector<Pt2>& pts2_px) {
    cv::Mat Xh;
    cv::triangulatePoints(P1, P2, pts1_px, pts2_px, Xh);   // 4xN homogeneous
    Xh.convertTo(Xh, CV_64F);
    std::vector<V3> X;
    for (int i = 0; i < Xh.cols; ++i) {
        double w = Xh.at<double>(3, i);
        X.emplace_back(Xh.at<double>(0, i) / w, Xh.at<double>(1, i) / w, Xh.at<double>(2, i) / w);
    }
    return X;
}

static Pt2 reproject(const cv::Mat& P, const V3& X) {
    cv::Mat x = P * cv::Mat(cv::Vec4d(X[0], X[1], X[2], 1.0));
    return {x.at<double>(0) / x.at<double>(2), x.at<double>(1) / x.at<double>(2)};
}

static V3 camera_centre(const cv::Mat& P) {
    cv::Mat w, u, vt;
    cv::SVD::compute(P, w, u, vt, cv::SVD::FULL_UV);
    double h = vt.at<double>(3, 3);
    return {vt.at<double>(3, 0) / h, vt.at<double>(3, 1) / h, vt.at<double>(3, 2) / h};
}

struct StereoPoint {
    V3 X;                           // 3D point
    double reproj1_px = NaN;        // reprojection error in image 1
    double reproj2_px = NaN;
    double ray_angle_deg = NaN;     // angle between the two viewing rays
    Result z;                       // depth with uncertainty and status
};

// Triangulate one match and check it.
// - reprojection error: is the 3D point consistent with both pixels?
// - ray angle: is the geometry strong enough to fix the depth?
// - u(Z): match noise propagated numerically through the triangulation,
//   plus the focal length and baseline uncertainty (Z scales with both).
StereoPoint stereo_point(const cv::Mat& P1, const cv::Mat& P2, Pt2 x1, Pt2 x2,
                         const Noise& noise, const Thresholds& th) {
    StereoPoint sp;
    sp.X = triangulate_stereo(P1, P2, {x1}, {x2})[0];
    sp.reproj1_px = cv::norm(reproject(P1, sp.X) - x1);
    sp.reproj2_px = cv::norm(reproject(P2, sp.X) - x2);
    sp.ray_angle_deg = angle_between_deg(sp.X - camera_centre(P1), sp.X - camera_centre(P2));
    double var = 0;
    for (int k = 0; k < 4; ++k) {                   // perturb x1, y1, x2, y2 by one sigma
        Pt2 a = x1, b = x2;
        Pt2& t = k < 2 ? a : b;
        (k % 2 == 0 ? t.x : t.y) += noise.match_px;
        var += std::pow(triangulate_stereo(P1, P2, {a}, {b})[0][2] - sp.X[2], 2);
    }
    var += 2 * std::pow(sp.X[2] * noise.calib_rel, 2);
    sp.z = {"depth_Z", sp.X[2], "mm", std::sqrt(var), ACCEPT, "ok"};
    double worst = std::max(sp.reproj1_px, sp.reproj2_px);
    // depth of the point in each camera frame: third component of P [X, 1] (for P = K [R | t])
    auto depth_in = [&](const cv::Mat& P) {
        return P.at<double>(2, 0) * sp.X[0] + P.at<double>(2, 1) * sp.X[1] + P.at<double>(2, 2) * sp.X[2] + P.at<double>(2, 3);
    };
    double z1 = depth_in(P1), z2 = depth_in(P2);
    bool finite = std::isfinite(sp.X[0]) && std::isfinite(sp.X[1]) && std::isfinite(sp.X[2]) &&
                  std::isfinite(worst) && std::isfinite(sp.z.u);
    if (!finite) {
        sp.z.status = REPEAT;
        sp.z.reason = "triangulation did not give a finite point; the rays are parallel or the match is wrong";
    } else if (std::min(z1, z2) <= 0) {
        sp.z.status = REPEAT;
        sp.z.reason = fmt("the point is behind a camera (depth %.1f and %.1f); wrong match: the disparity has "
                          "the wrong sign", z1, z2);
    } else if (worst > th.max_reproj_px) {
        sp.z.status = REPEAT;
        sp.z.reason = fmt("reprojection error %.2f px exceeds %.2f px; wrong match or old calibration",
                          worst, th.max_reproj_px);
    } else if (sp.ray_angle_deg < th.min_ray_angle_deg) {
        sp.z.status = DIFFERENT;
        sp.z.reason = fmt("ray angle %.2f deg is below %.2f deg; increase the baseline or move nearer",
                          sp.ray_angle_deg, th.min_ray_angle_deg);
    }
    sp.z = check_uncertainty(sp.z, th);
    return sp;
}

// True surface area: sum of 3D triangle areas 0.5 |(b - a) x (c - a)|.
double mesh_surface_area(const std::vector<V3>& V, const std::vector<Tri>& F) {
    double a = 0;
    for (const Tri& f : F) a += 0.5 * cv::norm((V[f[1]] - V[f[0]]).cross(V[f[2]] - V[f[0]]));
    return a;
}

// Area of the mesh shadow along `direction`: sum 0.5 |n_i . d|.
// Valid for a surface with no overhangs along d.
double projected_area(const std::vector<V3>& V, const std::vector<Tri>& F, const V3& direction) {
    V3 d = unit(direction);
    double a = 0;
    for (const Tri& f : F)
        a += 0.5 * std::abs((V[f[1]] - V[f[0]]).cross(V[f[2]] - V[f[0]]).dot(d));
    return a;
}

// Number of edges that are not shared by exactly two triangles with opposite
// directions. 0 = closed mesh with consistent winding.
int mesh_boundary_edges(const std::vector<Tri>& F) {
    std::map<std::pair<int, int>, int> count;
    for (const Tri& f : F)
        for (int k = 0; k < 3; ++k) ++count[{f[k], f[(k + 1) % 3]}];
    int open = 0;
    for (const auto& [e, c] : count) {
        auto it = count.find({e.second, e.first});
        if (c != 1 || it == count.end() || it->second != 1) ++open;
    }
    return open;
}

// Groups the triangles into connected shells (triangles that share a vertex
// are in one shell). Returns lists of face indices.
std::vector<std::vector<int>> mesh_shells(const std::vector<Tri>& F) {
    std::map<int, int> parent;
    std::function<int(int)> find = [&](int x) {
        if (!parent.count(x)) parent[x] = x;
        while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; }
        return x;
    };
    for (const Tri& f : F) { parent[find(f[1])] = find(f[0]); parent[find(f[2])] = find(f[0]); }
    std::vector<int> roots;
    std::map<int, std::vector<int>> shells;
    for (size_t i = 0; i < F.size(); ++i) {
        int r = find(F[i][0]);
        if (!shells.count(r)) roots.push_back(r);
        shells[r].push_back(static_cast<int>(i));
    }
    std::vector<std::vector<int>> out;
    for (int r : roots) out.push_back(shells[r]);
    return out;
}

// |volume| of each connected shell, alone. The caller decides if a shell is a
// separate solid (add) or a cavity inside another shell (subtract).
std::vector<double> mesh_shell_volumes(const std::vector<V3>& V, const std::vector<Tri>& F) {
    std::vector<double> out;
    for (const auto& idx : mesh_shells(F)) {
        double v = 0;
        for (int i : idx) v += V[F[i][0]].dot(V[F[i][1]].cross(V[F[i][2]]));
        out.push_back(std::abs(v) / 6.0);
    }
    return out;
}

// Enclosed volume of ONE closed shell: V = (1/6) |sum a . (b x c)|. A mesh
// with two or more shells is refused: signed volumes of shells with opposite
// winding cancel, and a shell can be a solid or a cavity.
Result mesh_volume(const std::vector<V3>& V, const std::vector<Tri>& F) {
    bool finite = !F.empty();
    for (const V3& p : V) finite = finite && std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]);
    if (!finite)
        return {"volume", NaN, "mm3", NaN, DIFFERENT, "mesh is empty or has a vertex that is not finite"};
    int open_edges = mesh_boundary_edges(F);
    if (open_edges)
        return {"volume", NaN, "mm3", NaN, DIFFERENT,
                fmt("mesh is open (%d boundary edges); scan the hidden faces or use "
                    "volume_above_plane with a base plane", open_edges)};
    int shells = static_cast<int>(mesh_shells(F).size());
    if (shells > 1)
        return {"volume", NaN, "mm3", NaN, DIFFERENT,
                fmt("mesh has %d separate closed shells; measure one shell, or use mesh_shell_volumes "
                    "and decide which shells are solids and which are cavities", shells)};
    double v = 0;
    for (const Tri& f : F) v += V[f[0]].dot(V[f[1]].cross(V[f[2]]));
    return check_uncertainty({"volume", std::abs(v) / 6.0, "mm3", NaN, ACCEPT, "ok"}, Thresholds());
}

// Volume between an OPEN surface and a base plane (c, n): sum of
// (projected triangle area) x (mean height of its 3 vertices).
// Valid if the surface has no overhangs along n.
double volume_above_plane(const std::vector<V3>& V, const std::vector<Tri>& F, const V3& c,
                          const V3& n) {
    V3 m = unit(n);
    double v = 0;
    for (const Tri& f : F) {
        double h = ((V[f[0]] - c).dot(m) + (V[f[1]] - c).dot(m) + (V[f[2]] - c).dot(m)) / 3.0;
        v += 0.5 * std::abs((V[f[1]] - V[f[0]]).cross(V[f[2]] - V[f[0]]).dot(m)) * h;
    }
    return v;
}

// ---------------------------------------------------------------------------
// 4. SURFACE PROFILES AND CROSS-SECTIONS
// ---------------------------------------------------------------------------

struct Section {
    int code = 0;                   // 0 ok, 1 no groove, 2 groove reaches the profile end
    double width = 0, max_depth = 0, area = 0;
    double slope_left = NaN, slope_right = NaN;
};

// One cross-section. s = position across the groove, d = depth below the
// reference (+ = into the material). The edges are where d crosses
// `threshold` (linear interpolation).
Section groove_section(const std::vector<double>& s, const std::vector<double>& d, double threshold) {
    Section r;
    const int n = static_cast<int>(d.size());
    int k = static_cast<int>(std::max_element(d.begin(), d.end()) - d.begin());
    if (d[k] <= threshold) { r.code = 1; return r; }
    int i = k, j = k;
    while (i > 0 && d[i - 1] > threshold) --i;
    while (j < n - 1 && d[j + 1] > threshold) ++j;
    r.max_depth = d[k];
    if (i == 0 || j == n - 1) { r.code = 2; r.width = r.area = NaN; return r; }
    r.slope_left = (d[i] - d[i - 1]) / (s[i] - s[i - 1]);
    r.slope_right = (d[j] - d[j + 1]) / (s[j + 1] - s[j]);
    double sl = s[i - 1] + (threshold - d[i - 1]) / r.slope_left;
    double sr = s[j] + (d[j] - threshold) / r.slope_right;
    std::vector<double> ss{sl}, dd{threshold};
    for (int m = i; m <= j; ++m) { ss.push_back(s[m]); dd.push_back(d[m]); }
    ss.push_back(sr); dd.push_back(threshold);
    for (size_t m = 0; m + 1 < ss.size(); ++m) r.area += 0.5 * (dd[m] + dd[m + 1]) * (ss[m + 1] - ss[m]);
    r.width = sr - sl;
    return r;
}

// V = sum 0.5 (A_i + A_i+1) (t_i+1 - t_i)   (trapezoid rule).
double integrate_sections(const std::vector<double>& areas, const std::vector<double>& stations) {
    double v = 0;
    for (size_t i = 0; i + 1 < areas.size(); ++i)
        v += 0.5 * (areas[i] + areas[i + 1]) * (stations[i + 1] - stations[i]);
    return v;
}

struct GrooveReport {
    PlaneFit plane;
    Result width{"groove_width", NaN, "mm"};          // mean over the sections
    Result max_depth{"groove_max_depth", NaN, "mm"};  // deepest point, perpendicular to the plane
    std::vector<Result> areas;                        // one for each section
    std::vector<double> stations;                     // position of each section
    Result volume{"removed_volume", NaN, "mm3"};
};

// Groove that runs along y in a height map Z(row j, column i) = z(x_i, y_j).
// intact = mask (same size, non-zero = undamaged surface).
// 1. Fit the reference plane to the intact samples.
// 2. depth = perpendicular distance below that plane.
// 3. Each row is one cross-section: width, depth, area.
// 4. Integrate the areas along the groove axis for the removed volume.
// NaN in Z = no data (occlusion or dropout).
GrooveReport groove_from_heightmap(const std::vector<double>& xs, const std::vector<double>& ys,
                                   const cv::Mat1d& Z, const cv::Mat1b& intact, double threshold,
                                   const Noise& noise, const Thresholds& th) {
    GrooveReport rep;
    auto fail = [&](const std::string& status, const std::string& reason) {
        for (Result* r : {&rep.width, &rep.max_depth, &rep.volume}) { r->status = status; r->reason = reason; }
        return rep;
    };
    const int rows = Z.rows, cols = Z.cols;
    std::vector<V3> ref;
    int missing = 0;
    for (int j = 0; j < rows; ++j)
        for (int i = 0; i < cols; ++i) {
            bool ok = std::isfinite(Z(j, i));
            if (intact(j, i) && ok) ref.emplace_back(xs[i], ys[j], Z(j, i));
            if (!intact(j, i) && !ok) ++missing;
        }
    rep.plane = fit_plane_3d(ref, th);
    if (rep.plane.status != ACCEPT) return fail(rep.plane.status, "reference " + rep.plane.reason);
    if (missing)
        return fail(DIFFERENT, fmt("%d samples are missing inside the groove window; depth and area "
                                   "would be too small; change the view angle", missing));
    const V3 c = rep.plane.centroid, n = rep.plane.normal;
    V3 e_s = unit(V3(1, 0, 0) - n[0] * n);      // across the groove, in the plane
    V3 e_t = n.cross(e_s);                      // along the groove, in the plane
    double sig_z = std::max(noise.z, rep.plane.rms);
    double u_ref = sig_z / std::sqrt(static_cast<double>(rep.plane.n));   // height of the fitted plane
    double w_sum = 0, uw2_sum = 0, depth = 0;
    std::vector<double> a;
    for (int j = 0; j < rows; ++j) {
        std::vector<double> s(cols), d(cols);
        double t_sum = 0;
        for (int i = 0; i < cols; ++i) {
            V3 p = V3(xs[i], ys[j], Z(j, i)) - c;
            s[i] = p.dot(e_s); d[i] = -p.dot(n); t_sum += p.dot(e_t);
        }
        Section sec = groove_section(s, d, threshold);
        if (sec.code == 1) return fail(REPEAT, fmt("section %d: no depth above the threshold %.3f", j, threshold));
        if (sec.code == 2)
            return fail(DIFFERENT, fmt("section %d: the groove reaches the end of the profile; "
                                       "widen the field of view", j));
        double ds = (s[cols - 1] - s[0]) / (cols - 1);
        double u_area = std::sqrt(std::pow(sec.width * u_ref, 2) + sig_z * sig_z * ds * sec.width +
                                  std::pow(sec.area * 2 * noise.scale_rel, 2));
        rep.areas.push_back(check_uncertainty({fmt("section%d_area", j), sec.area, "mm2", u_area, ACCEPT, "ok"}, th));
        rep.stations.push_back(t_sum / cols);
        a.push_back(sec.area);
        w_sum += sec.width;
        uw2_sum += std::pow(sig_z / sec.slope_left, 2) + std::pow(sig_z / sec.slope_right, 2) +
                   std::pow(sec.width * noise.scale_rel, 2);
        depth = std::max(depth, sec.max_depth);
    }
    double wm = w_sum / rows;
    rep.width.value = wm;
    rep.width.u = std::sqrt(uw2_sum / rows);
    rep.max_depth.value = depth;
    rep.max_depth.u = std::sqrt(sig_z * sig_z + u_ref * u_ref + std::pow(depth * noise.scale_rel, 2));
    double vol = integrate_sections(a, rep.stations);
    double length = rep.stations.back() - rep.stations.front();
    // station spacing error: compare with every second station (Richardson)
    double u_disc = 0;
    if (a.size() >= 3 && a.size() % 2 == 1) {
        std::vector<double> a2, t2;
        for (size_t i = 0; i < a.size(); i += 2) { a2.push_back(a[i]); t2.push_back(rep.stations[i]); }
        u_disc = std::abs(vol - integrate_sections(a2, t2)) / 3.0;
    }
    rep.volume.value = vol;
    rep.volume.u = std::sqrt(std::pow(length * wm * u_ref, 2) + u_disc * u_disc +
                             std::pow(vol * std::sqrt(3.0) * noise.scale_rel, 2));
    rep.width = check_uncertainty(rep.width, th);
    rep.max_depth = check_uncertainty(rep.max_depth, th);
    rep.volume = check_uncertainty(rep.volume, th);
    return rep;
}

// --- rigid change of coordinates ---------------------------------------------

// x -> R x + t. R = cv::Rodrigues(rvec).
std::vector<V3> rigid_transform(const std::vector<V3>& points, const V3& rvec, const V3& t) {
    cv::Matx33d R;
    cv::Rodrigues(rvec, R);
    std::vector<V3> out;
    for (const V3& p : points) out.push_back(R * p + t);
    return out;
}

// The same rigid change applied to an oriented plane: (R c + t, R n).
void transform_plane(const V3& c, const V3& n, const V3& rvec, const V3& t, V3& c_out, V3& n_out) {
    cv::Matx33d R;
    cv::Rodrigues(rvec, R);
    c_out = R * c + t;
    n_out = R * n;
}

// Make the normal point to the side of `toward` (for example the sensor).
V3 orient_normal(const V3& n, const V3& toward) { return n.dot(toward) >= 0 ? n : -n; }

// Depth of points below the oriented plane (c, n): -(p - c) . n.
std::vector<double> depths_below_plane(const std::vector<V3>& points, const V3& c, const V3& n) {
    V3 m = unit(n);
    std::vector<double> d;
    for (const V3& p : points) d.push_back(-(p - c).dot(m));
    return d;
}

// Deepest point below an oriented reference plane, with an orientation check.
// The value does not change if the points and the plane have the same rigid
// change of coordinates. Lean: CvMeasure.groove_depth_rigid_invariant.
Result max_depth_below_plane(const std::vector<V3>& points, const V3& c, const V3& n,
                             double threshold, const Noise& noise, const Thresholds& th) {
    std::vector<double> d = depths_below_plane(points, c, n);
    double dmax = *std::max_element(d.begin(), d.end()), dmin = *std::min_element(d.begin(), d.end());
    Result r{"max_depth", dmax, "mm", noise.z, ACCEPT, "ok"};
    if (dmax <= threshold && dmin < -threshold) {
        r.status = DIFFERENT;
        r.reason = "the plane normal points into the material; orient the normal "
                   "toward the sensor with orient_normal";
    } else if (dmax <= threshold) {
        r.status = REPEAT;
        r.reason = fmt("no depth above the threshold %.3f", threshold);
    }
    return check_uncertainty(r, th);
}

#ifndef CV_MEASURE_NO_MAIN   // cad_inspect.cpp includes this file for its functions only
// ---------------------------------------------------------------------------
// TEST CASES - the Python program prints the same lines
// ---------------------------------------------------------------------------

static double zz(double x, double tol) { return std::abs(x) < tol ? 0.0 : x; }

static void show(const std::string& name, double value) {
    std::printf("%s = %.3f\n", name.c_str(), zz(value, 5e-4));
}

static void show_r(const std::string& tag, const Result& r) {
    std::string val = std::isfinite(r.value) ? fmt("%.3f", zz(r.value, 5e-4)) : "n/a";
    std::string unc = std::isfinite(r.u) ? fmt("%.4f", zz(r.u, 5e-5)) : "n/a";
    std::printf("%s = %s +/- %s %s | %s | %s\n", tag.c_str(), val.c_str(), unc.c_str(),
                r.units.c_str(), r.status.c_str(), r.reason.c_str());
}

static void show_s(const std::string& tag, const Result& r) {
    std::printf("%s | %s | %s\n", tag.c_str(), r.status.c_str(), r.reason.c_str());
}

// Synthetic machined groove along y. Trapezoid section: 6 mm wide at the top,
// 2 mm at the bottom. Surface z = 0.02 x + 0.01 y + 5, with a +/-0.005 mm
// checkerboard ripple as repeatable noise.
static void groove_heightmap(const std::vector<double>& depths, std::vector<double>& xs,
                             std::vector<double>& ys, cv::Mat1d& Z, cv::Mat1b& intact,
                             bool missing_floor = false) {
    xs.clear(); ys.clear();
    for (int i = 0; i <= 80; ++i) xs.push_back(i * 0.25);
    for (size_t j = 0; j < depths.size(); ++j) ys.push_back(j * 10.0);
    Z = cv::Mat1d(static_cast<int>(ys.size()), 81);
    intact = cv::Mat1b(static_cast<int>(ys.size()), 81);
    for (int j = 0; j < Z.rows; ++j)
        for (int i = 0; i <= 80; ++i) {
            double x = xs[i], g = 0, dep = depths[j];
            if (x > 7 && x < 9) g = dep * (x - 7) / 2;
            else if (x >= 9 && x <= 11) g = dep;
            else if (x > 11 && x < 13) g = dep * (13 - x) / 2;
            double ripple = ((i + j) % 2 == 0) ? 0.005 : -0.005;
            Z(j, i) = 0.02 * x + 0.01 * ys[j] + 5.0 - g + ripple;
            intact(j, i) = (x < 6.0 || x > 14.0) ? 1 : 0;
            if (missing_floor && i >= 38 && i < 43) Z(j, i) = NaN;   // floor hidden from the sensor
        }
}

static std::vector<double> read_numbers(const cv::FileNode& n) {
    std::vector<double> v;
    for (const auto& e : n) v.push_back(static_cast<double>(e));
    return v;
}

static std::vector<Pt2> read_points(const cv::FileNode& n) {
    std::vector<Pt2> v;
    for (const auto& e : n) v.emplace_back(static_cast<double>(e[0]), static_cast<double>(e[1]));
    return v;
}

static std::set<std::string> read_strings(const cv::FileNode& n) {
    std::set<std::string> v;
    for (const auto& e : n) v.insert(static_cast<std::string>(e));
    return v;
}

static std::vector<V3> read_points3(const cv::FileNode& n) {
    std::vector<V3> v;
    for (const auto& e : n) v.emplace_back(static_cast<double>(e[0]), static_cast<double>(e[1]), static_cast<double>(e[2]));
    return v;
}

static std::vector<Tri> read_faces(const cv::FileNode& n) {
    std::vector<Tri> v;
    for (const auto& e : n) v.push_back({static_cast<int>(e[0]), static_cast<int>(e[1]), static_cast<int>(e[2])});
    return v;
}

// T7: inputs that the geometry cannot support, and one valid control for each.
// Each case must give the expected value AND the expected status.
// Returns the number of cases that failed.
static int review_suite(cv::FileStorage& fx) {
    const Thresholds th;
    const Noise noise;
    const cv::Matx33d K(1000, 0, 640, 0, 1000, 360, 0, 0, 1);
    cv::Mat P1 = cv::Mat(K * cv::Matx34d(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0));
    cv::Mat P2 = cv::Mat(K * cv::Matx34d(1, 0, 0, -100.0, 0, 1, 0, 0, 0, 0, 1, 0));
    const double tol = static_cast<double>(fx["expected_tolerance"]);
    int failed = 0, count = 0;
    for (const auto& c : fx["review_cases"]) {
        const std::string op = static_cast<std::string>(c["op"]);
        Result r;
        if (op == "stereo") {
            std::vector<double> a = read_numbers(c["x1"]), b = read_numbers(c["x2"]);
            r = stereo_point(P1, P2, {a[0], a[1]}, {b[0], b[1]}, noise, th).z;
        } else if (op == "accuracy") {
            double m = c["measured"].empty() ? NaN : static_cast<double>(c["measured"]);
            r = accuracy_check({"gauge", m, "mm", 0.01, ACCEPT, "ok"}, static_cast<double>(c["reference"]), 0.002, th);
        } else if (op == "fit_plane") {
            PlaneFit f = fit_plane_3d(read_points3(c["points"]), th);
            r = {op, f.rms, "mm", NaN, f.status, f.reason};
        } else if (op == "fit_line") {
            LineFit f = fit_line_2d(read_points(c["points"]), th);
            r = {op, f.rms, "mm", NaN, f.status, f.reason};
        } else if (op == "fit_circle") {
            CircleFit f = fit_circle_2d(read_points(c["points"]), th);
            r = {op, f.radius, "mm", NaN, f.status, f.reason};
        } else if (op == "region_area") {
            std::vector<std::vector<Pt2>> holes;
            for (const auto& h : c["holes"]) holes.push_back(read_points(h));
            r = region_metrics(read_points(c["outer"]), holes, 0.001, 0.0002, th).area;
        } else if (op == "mesh_volume") {
            r = mesh_volume(read_points3(c["vertices"]), read_faces(c["faces"]));
        } else if (op == "shell_volume_sum") {
            double sum = 0;
            for (double v : mesh_shell_volumes(read_points3(c["vertices"]), read_faces(c["faces"]))) sum += v;
            r = {op, sum, "mm3", NaN, ACCEPT, "ok"};
        } else if (op == "segment_clearance") {
            std::vector<double> ce = read_numbers(c["center"]), a = read_numbers(c["a"]), b = read_numbers(c["b"]);
            r = hole_to_segment_clearance({ce[0], ce[1], 0}, static_cast<double>(c["radius"]), {a[0], a[1], 0}, {b[0], b[1], 0});
        } else if (op == "edge_clearance") {
            r = hole_to_edge_clearance(read_points(c["hole_points"]), read_points(c["edge_points"]), 0.001, 0.0002, th);
        } else {
            throw std::runtime_error("unknown review case " + op);
        }
        const bool has_v = !c["expected_value"].empty();
        const double exp_v = has_v ? static_cast<double>(c["expected_value"]) : NaN;
        const std::string exp_s = static_cast<std::string>(c["expected_status"]);
        bool ok = r.status == exp_s && ((!has_v && !std::isfinite(r.value)) ||
                                        (has_v && std::isfinite(r.value) && std::abs(r.value - exp_v) <= tol));
        failed += ok ? 0 : 1;
        ++count;
        std::string val = std::isfinite(r.value) ? fmt("%.3f", zz(r.value, 5e-4)) : "n/a";
        std::string exp = has_v ? fmt("%.3f", exp_v) : "n/a";
        std::printf("T7.%s = %s | %s | expected %s, %s | %s | %s\n", static_cast<std::string>(c["name"]).c_str(),
                    val.c_str(), r.status.c_str(), exp.c_str(), exp_s.c_str(), ok ? "MATCH" : "MISMATCH", r.reason.c_str());
    }
    std::printf("T7.summary | %d of %d review cases failed\n", failed, count);
    return failed;
}

// T6: shared fixtures. Both programs read the same JSON file, print the same
// lines and compare them with the expected values in the file.
// Returns the number of checks that failed.
static int fixture_suite(const std::string& path) {
    cv::FileStorage fx(path, cv::FileStorage::READ | cv::FileStorage::FORMAT_JSON);
    if (!fx.isOpened()) { std::printf("T6.summary | cannot open %s\n", path.c_str()); return 1; }
    const Thresholds th;
    const Noise noise;
    cv::FileNode expn = fx["expected"];
    const double tol = static_cast<double>(fx["expected_tolerance"]);
    int failed = 0;
    auto check = [&](const std::string& name, double value) {
        double e = static_cast<double>(expn[name]);
        bool ok = std::abs(value - e) <= tol;
        failed += ok ? 0 : 1;
        std::printf("T6.%s = %.3f | expected %.3f | %s\n", name.c_str(), zz(value, 5e-4), e,
                    ok ? "MATCH" : "MISMATCH");
    };

    // plate with hole
    cv::FileNode pl = fx["plate"];
    const double sigma_pt = noise.edge_px * static_cast<double>(pl["mm_per_px"]);
    std::vector<Pt2> hole = read_points(pl["hole_points"]), edge = read_points(pl["edge_points"]);
    Result cl = hole_to_edge_clearance(hole, edge, sigma_pt, noise.scale_rel, th);
    show_r("T6.plate_clearance", cl);
    check("clearance_mm", cl.value);
    CircleFit cf = fit_circle_2d(hole, th);
    std::vector<double> ea = read_numbers(pl["edge_a"]), eb = read_numbers(pl["edge_b"]);
    Result seg = hole_to_segment_clearance({cf.center.x, cf.center.y, 0}, cf.radius,
                                           {ea[0], ea[1], 0}, {eb[0], eb[1], 0});
    check("segment_clearance_mm", seg.value);
    const double min_cl = static_cast<double>(pl["min_clearance_mm"]);
    std::printf("T6.plate_conformance_min_%.1f | %s\n", min_cl, conformance(cl.value, cl.bound, min_cl).c_str());

    // 2D mosaic: union of two tiles in one metric plane
    cv::FileNode mo = fx["mosaic"];
    show_s("T6.mosaic_inputs", check_inputs("mosaic_area", read_strings(mo["available_data"])));
    std::vector<Pt2> ra = read_points(mo["region_a"]), rb = read_points(mo["region_b"]);
    MosaicArea m = mosaic_union_area(ra, rb, sigma_pt, noise, th);
    show_r("T6.mosaic_union", m.union_area);
    check("mosaic_area_a_mm2", m.area_a);
    check("mosaic_area_b_mm2", m.area_b);
    check("mosaic_overlap_mm2", m.overlap);
    check("mosaic_union_mm2", m.union_area.value);
    check("mosaic_union_identity_mm2", m.area_a + m.area_b - m.overlap - m.union_area.value);
    const int ppm = static_cast<int>(mo["mask_px_per_mm"]);
    std::vector<cv::Mat> masks;
    for (const auto& reg : {ra, rb}) {
        cv::Mat mk = cv::Mat::zeros(static_cast<int>(mo["mask_rows"]), static_cast<int>(mo["mask_cols"]), CV_8U);
        cv::rectangle(mk, cv::Point(cvRound(reg[0].x * ppm), cvRound(reg[0].y * ppm)),
                      cv::Point(cvRound(reg[2].x * ppm) - 1, cvRound(reg[2].y * ppm) - 1), 255, -1);
        masks.push_back(mk);
    }
    std::array<double, 4> mm = mosaic_union_area_masks(masks[0], masks[1], 1.0 / ppm);
    check("mosaic_union_masks_mm2", mm[3]);
    check("mosaic_masks_identity_mm2", mm[0] + mm[1] - mm[2] - mm[3]);
    show_s("T6.FAIL_mosaic_unregistered", check_inputs("mosaic_area", read_strings(mo["FAIL_available_data"])));
    show_r("T6.FAIL_mosaic_not_convex",
           mosaic_union_area(read_points(mo["FAIL_region_not_convex"]), rb, sigma_pt, noise, th).union_area);
    show("T6.naive_sum_double_counts_mm2", m.area_a + m.area_b);

    // 3D: groove depth and a rigid change of coordinates
    cv::FileNode gr = fx["groove"], rg = fx["rigid"];
    std::vector<double> xs = read_numbers(gr["xs"]), ys = read_numbers(gr["ys"]);
    const double x_lo = static_cast<double>(gr["intact_x_below"]), x_hi = static_cast<double>(gr["intact_x_above"]);
    const double thr = static_cast<double>(gr["threshold"]);
    cv::Mat1d Z(static_cast<int>(ys.size()), static_cast<int>(xs.size()));
    cv::Mat1b intact(Z.rows, Z.cols);
    std::vector<V3> P;
    std::vector<bool> is_intact;
    int j = 0;
    for (const auto& row : gr["z"]) {
        std::vector<double> zr = read_numbers(row);
        for (int i = 0; i < Z.cols; ++i) {
            Z(j, i) = zr[i];
            intact(j, i) = (xs[i] < x_lo || xs[i] > x_hi) ? 1 : 0;
            P.emplace_back(xs[i], ys[j], zr[i]);
            is_intact.push_back(intact(j, i) != 0);
        }
        ++j;
    }
    GrooveReport g = groove_from_heightmap(xs, ys, Z, intact, thr, noise, th);
    show_r("T6.groove_max_depth", g.max_depth);
    check("groove_max_depth_mm", g.max_depth.value);
    check("removed_volume_mm3", g.volume.value);
    std::vector<double> rv = read_numbers(rg["rvec"]), tv = read_numbers(rg["t"]);
    const V3 rvec(rv[0], rv[1], rv[2]), t(tv[0], tv[1], tv[2]);
    const V3 c = g.plane.centroid, n = g.plane.normal;
    std::vector<double> d0 = depths_below_plane(P, c, n);
    std::vector<V3> P2 = rigid_transform(P, rvec, t);
    V3 c2, n2;
    transform_plane(c, n, rvec, t, c2, n2);
    std::vector<double> d1 = depths_below_plane(P2, c2, n2);
    double change = 0;
    for (size_t i = 0; i < d0.size(); ++i) change = std::max(change, std::abs(d1[i] - d0[i]));
    check("depth_change_after_rigid_mm", change);
    Result moved = max_depth_below_plane(P2, c2, n2, thr, noise, th);
    show_r("T6.max_depth_after_rigid", moved);
    check("max_depth_after_rigid_mm", moved.value);
    check("normal_length_after_rigid", cv::norm(n2));
    // failure: the plane is fitted again in the new frame and its orientation is lost
    std::vector<V3> P2_intact;
    for (size_t i = 0; i < P2.size(); ++i)
        if (is_intact[i]) P2_intact.push_back(P2[i]);
    PlaneFit refit = fit_plane_3d(P2_intact, th);
    show("T6.refit_normal_dot_moved_normal", refit.normal.dot(n2));
    show_r("T6.FAIL_orientation_lost", max_depth_below_plane(P2, refit.centroid, refit.normal, thr, noise, th));
    V3 origin2, sensor;
    transform_plane({0, 0, 0}, {0, 0, 1}, rvec, t, origin2, sensor);
    show_r("T6.max_depth_after_orient_normal",
           max_depth_below_plane(P2, refit.centroid, orient_normal(refit.normal, sensor), thr, noise, th));
    std::printf("T6.summary | %d of the expected-value checks failed\n", failed);
    return failed + review_suite(fx);
}

static int builtin_tests() {
    const Thresholds th;
    const Noise noise;
    const cv::Matx33d K(1000, 0, 640, 0, 1000, 360, 0, 0, 1);
    const cv::Vec3d rvec(rad(30.0), 0, 0), tvec(-50.0, -30.0, 500.0);   // camera tilted 30 deg
    auto project = [&](const std::vector<Pt2>& pts_mm) {
        std::vector<cv::Point3d> obj;
        for (const Pt2& p : pts_mm) obj.emplace_back(p.x, p.y, 0.0);
        std::vector<Pt2> img;
        cv::projectPoints(obj, rvec, tvec, K, cv::noArray(), img);
        return img;
    };

    // --- T0: scale, input validity, independent accuracy check -------------
    Result scale = scale_from_reference({100, 500}, {500, 500}, 80.0, 0.01, noise);
    show_r("T0.scale", scale);
    show_r("T0.length", measure_length({200, 300}, {325.05, 300}, scale, noise, th));
    show_s("T0.inputs_area", check_inputs("planar_area", {"scale_on_plane"}));
    show_s("T0.FAIL_inputs_groove_depth", check_inputs("groove_depth", {"scale_on_plane"}));
    Result good = measure_length({200, 300}, {325.05, 300}, scale, noise, th);
    show_r("T0.accuracy_check", accuracy_check(good, 25.000, 0.002, th));
    Result bad_len = measure_length({200, 300}, {325.40, 300}, scale, noise, th);
    show_r("T0.FAIL_accuracy_check", accuracy_check(bad_len, 25.000, 0.002, th));

    // --- T1: Euclidean geometry ----------------------------------------------
    show("T1.dist_points", dist_points({0, 0, 0}, {3, 4, 12}));
    show("T1.dist_point_line", dist_point_line({3, 4, 0}, {0, 0, 0}, {1, 0, 0}));
    show("T1.dist_point_plane", dist_point_plane({1, 2, 5}, {0, 0, 1}, {0, 0, 1}));
    V3 q = project_point_line({3, 4, 0}, {0, 0, 0}, {1, 1, 0});
    show("T1.project_line_x", q[0]); show("T1.project_line_y", q[1]);
    q = project_point_plane({1, 2, 5}, {0, 0, 1}, {0, 0, 1});
    show("T1.project_plane_z", q[2]);
    show("T1.angle_edges_deg", angle_between_deg({1, 0, 0}, {1, 1, 0}));
    show("T1.angle_face_normals_deg", angle_between_deg({0, 0, 1}, {0, 1, 1}));
    bool ok = intersect_lines_2d({0, 0, 0}, {1, 1, 0}, {10, 0, 0}, {-1, 1, 0}, q);
    show("T1.lines_ok", ok); show("T1.lines_x", q[0]); show("T1.lines_y", q[1]);
    ok = intersect_lines_2d({0, 0, 0}, {1, 1, 0}, {0, 5, 0}, {2, 2, 0}, q);
    show("T1.FAIL_parallel_lines_ok", ok);
    intersect_line_plane({0, 0, 10}, {1, 0, -1}, {0, 0, 0}, {0, 0, 1}, q);
    show("T1.line_plane_x", q[0]); show("T1.line_plane_z", q[2]);
    V3 dir;
    intersect_planes({0, 0, 0}, {0, 0, 1}, {2, 0, 0}, {1, 0, 0}, q, dir);
    show("T1.planes_point_x", q[0]); show("T1.planes_dir_y", dir[1]);

    // worked example: hole (centre (40, 25), r = 6) and edge y = 0, in mm
    // repeatable noise: +/-0.01 mm alternating on every point
    auto alt = [](int i) { return i % 2 == 0 ? 0.01 : -0.01; };
    std::vector<Pt2> hole, edge, arc, rough;
    for (int i = 0; i < 24; ++i)
        hole.emplace_back(40 + (6 + alt(i)) * std::cos(rad(15.0 * i)),
                          25 + (6 + alt(i)) * std::sin(rad(15.0 * i)));
    for (int i = 0; i < 20; ++i) edge.emplace_back(5.0 * i, alt(i));
    const double sigma_pt = noise.edge_px * scale.value;      // 0.25 px * 0.2 mm/px
    CircleFit cf = fit_circle_2d(hole, th);
    show("T1.hole_cx", cf.center.x); show("T1.hole_cy", cf.center.y);
    show("T1.hole_radius", cf.radius); show("T1.hole_fit_rms", cf.rms);
    show("T1.hole_arc_deg", cf.arc_deg);
    LineFit lf = fit_line_2d(edge, th);
    show("T1.edge_fit_rms", lf.rms);
    show_r("T1.clearance", hole_to_edge_clearance(hole, edge, sigma_pt, noise.scale_rel, th));
    // failure 1: only a 40 deg arc of the hole is visible
    for (int i = 0; i < 9; ++i)
        arc.emplace_back(40 + 6 * std::cos(rad(5.0 * i)), 25 + 6 * std::sin(rad(5.0 * i)));
    show_r("T1.FAIL_short_arc", hole_to_edge_clearance(arc, edge, sigma_pt, noise.scale_rel, th));
    // failure 2: the measured edge stops before the point under the hole
    std::vector<Pt2> short_edge(edge.begin(), edge.begin() + 7);
    show_r("T1.FAIL_edge_too_short", hole_to_edge_clearance(hole, short_edge, sigma_pt, noise.scale_rel, th));
    // failure 3: rough edge (burr): +/-0.2 mm
    for (int i = 0; i < 20; ++i) rough.emplace_back(5.0 * i, 20 * alt(i));
    show_r("T1.FAIL_rough_edge", hole_to_edge_clearance(hole, rough, sigma_pt, noise.scale_rel, th));

    // --- T2: trigonometry ------------------------------------------------------
    Pt2 A_px(100, 500), B_px(500, 500), C_px(500, 220);       // right angle at B
    Result ang = angle_at_vertex(B_px, A_px, C_px, noise.edge_px);
    show_r("T2.angle_at_A", ang);
    show_r("T2.angle_at_B", angle_at_vertex(A_px, B_px, C_px, noise.edge_px));
    show_r("T2.height", height_from_base_angle(80.0, 0.01, ang.value, ang.u, th));
    show("T2.hypotenuse_mm", hypotenuse_from_base_angle(80.0, ang.value));
    show("T2.law_of_sines_mm", law_of_sines_side(80.0, 90.0 - ang.value, ang.value));
    show("T2.law_of_cosines_mm", law_of_cosines_side(80.0, 56.0, 90.0));
    show("T2.law_of_cosines_angle_deg", law_of_cosines_angle(80.0, 97.652, 56.0));
    show("T2.ray_angle_deg", ray_angle_deg(K, {640, 360}, {1140, 360}));
    // the same wedge on a plate that the camera sees at a 30 deg tilt
    std::vector<Pt2> wedge_mm{{0, 0}, {80, 0}, {80, 56}};
    std::vector<Pt2> ref_mm{{0, 0}, {100, 0}, {100, 60}, {0, 60}};
    std::vector<Pt2> w_px = project(wedge_mm);
    show_r("T2.oblique_raw_angle_NOT_PHYSICAL", angle_at_vertex(w_px[1], w_px[0], w_px[2], noise.edge_px));
    show_s("T2.FAIL_inputs_angle", check_inputs("physical_angle", {"oblique_view"}));
    cv::Mat H = plane_homography(project(ref_mm), ref_mm);
    std::vector<Pt2> w_mm = pixels_to_plane(w_px, H);
    show_r("T2.rectified_angle", angle_at_vertex(w_mm[1], w_mm[0], w_mm[2], sigma_pt));
    // failure: angle near 90 deg, the tangent is too sensitive
    show_r("T2.FAIL_steep_angle", height_from_base_angle(80.0, 0.01, 88.0, 0.5, th));

    // --- T3: mensuration and triangulation ------------------------------------
    std::vector<Pt2> outer{{0, 0}, {100, 0}, {100, 40}, {40, 40}, {40, 80}, {0, 80}};   // concave L, mm
    std::vector<std::vector<Pt2>> holes{{{10, 10}, {30, 10}, {30, 20}, {10, 20}}};
    RegionMetrics m = region_metrics(outer, holes, sigma_pt, noise.scale_rel, th);
    show_r("T3.length", m.length); show_r("T3.width", m.width);
    show_r("T3.perimeter", m.perimeter); show_r("T3.area", m.area);
    show("T3.outer_triangles", static_cast<double>(triangulate_polygon(outer).size()));
    show("T3.area_triangles_mm2", region_area_triangles(outer, holes));
    show("T3.area_shoelace_mm2", std::abs(polygon_area_shoelace(outer)) - std::abs(polygon_area_shoelace(holes[0])));
    std::vector<Pt2> bow{{0, 0}, {40, 40}, {40, 0}, {0, 40}};
    show_r("T3.FAIL_self_crossing", region_metrics(bow, {}, sigma_pt, noise.scale_rel, th).area);
    // the same shape as a mask: 2 px per mm, hole 40 x 20 px
    cv::Mat mask = cv::Mat::zeros(220, 260, CV_8U);
    std::vector<std::vector<cv::Point>> poly{{{20, 20}, {220, 20}, {220, 100}, {100, 100}, {100, 180}, {20, 180}}};
    cv::fillPoly(mask, poly, 255);
    cv::rectangle(mask, cv::Point(40, 40), cv::Point(79, 59), 0, -1);
    std::vector<Region> regs = regions_from_mask(mask);
    show("T3.mask_regions", static_cast<double>(regs.size()));
    show("T3.mask_holes", static_cast<double>(regs[0].holes.size()));
    double mask_area = std::abs(polygon_area_shoelace(regs[0].outer));
    for (const auto& h : regs[0].holes) mask_area -= std::abs(polygon_area_shoelace(h));
    show("T3.mask_area_px2", mask_area);

    cv::Matx34d Rt1(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0);
    cv::Matx34d Rt2(1, 0, 0, -100.0, 0, 1, 0, 0, 0, 0, 1, 0);     // B = 100 mm
    cv::Mat P1 = cv::Mat(K * Rt1), P2 = cv::Mat(K * Rt2);
    StereoPoint sp = stereo_point(P1, P2, {702.5, 335.0}, {577.5, 335.0}, noise, th);
    show("T3.point_X_mm", sp.X[0]); show("T3.point_Y_mm", sp.X[1]);
    show("T3.reproj_px", std::max(sp.reproj1_px, sp.reproj2_px));
    show("T3.ray_angle_deg", sp.ray_angle_deg);
    show_r("T3.depth", sp.z);
    StereoPoint sp2 = stereo_point(P1, P2, {760.0, 390.0}, {660.0, 390.0}, noise, th);
    show("T3.distance_mm", dist_points(sp.X, sp2.X));
    StereoPoint bad = stereo_point(P1, P2, {702.5, 335.0}, {577.5, 338.0}, noise, th);
    show("T3.FAIL_mismatch_reproj_px", std::max(bad.reproj1_px, bad.reproj2_px));
    show_r("T3.FAIL_mismatch", bad.z);
    StereoPoint far = stereo_point(P1, P2, {652.5, 366.25}, {640.0, 366.25}, noise, th);
    show("T3.FAIL_weak_reproj_px", std::max(far.reproj1_px, far.reproj2_px));
    show("T3.FAIL_weak_ray_angle_deg", far.ray_angle_deg);
    show_r("T3.FAIL_weak_geometry", far.z);

    std::vector<V3> ridge_v{{0, 0, 0}, {20, 0, 15}, {40, 0, 0}, {0, 40, 0}, {20, 40, 15}, {40, 40, 0}};
    std::vector<Tri> ridge_f{{0, 1, 4}, {0, 4, 3}, {1, 2, 5}, {1, 5, 4}};
    show("T3.surface_actual_mm2", mesh_surface_area(ridge_v, ridge_f));
    show("T3.surface_projected_mm2", projected_area(ridge_v, ridge_f, {0, 0, 1}));
    show_r("T3.FAIL_open_mesh_volume", mesh_volume(ridge_v, ridge_f));
    show("T3.volume_above_plane_mm3", volume_above_plane(ridge_v, ridge_f, {0, 0, 0}, {0, 0, 1}));
    std::vector<V3> box_v{{0, 0, 0}, {30, 0, 0}, {30, 20, 0}, {0, 20, 0},
                          {0, 0, 10}, {30, 0, 10}, {30, 20, 10}, {0, 20, 10}};
    std::vector<Tri> box_f{{0, 2, 1}, {0, 3, 2}, {4, 5, 6}, {4, 6, 7}, {0, 1, 5}, {0, 5, 4},
                           {1, 2, 6}, {1, 6, 5}, {2, 3, 7}, {2, 7, 6}, {3, 0, 4}, {3, 4, 7}};
    show("T3.box_surface_mm2", mesh_surface_area(box_v, box_f));
    show_r("T3.box_volume", mesh_volume(box_v, box_f));

    // --- T4: groove in a height map --------------------------------------------
    std::vector<double> depths{1.5, 1.6, 1.4, 1.5, 1.5}, xs, ys;
    cv::Mat1d Z;
    cv::Mat1b intact;
    groove_heightmap(depths, xs, ys, Z, intact);
    GrooveReport g = groove_from_heightmap(xs, ys, Z, intact, 0.02, noise, th);
    show("T4.plane_rms_mm", g.plane.rms);
    show("T4.plane_normal_x", g.plane.normal[0]); show("T4.plane_normal_y", g.plane.normal[1]);
    double zmin, zmax;
    cv::minMaxLoc(Z, &zmin, &zmax);
    show("T4.naive_depth_mm", zmax - zmin);
    show_r("T4.width", g.width);
    show_r("T4.max_depth", g.max_depth);
    for (size_t j = 0; j < g.areas.size(); ++j) show_r(fmt("T4.section%d_area", static_cast<int>(j)), g.areas[j]);
    show_r("T4.removed_volume", g.volume);
    groove_heightmap(depths, xs, ys, Z, intact, true);
    show_r("T4.FAIL_hidden_floor", groove_from_heightmap(xs, ys, Z, intact, 0.02, noise, th).max_depth);
    groove_heightmap(depths, xs, ys, Z, intact);
    for (int j = 0; j < Z.rows; ++j)
        for (int i = 0; i < 24; i += 2) Z(j, i) += 0.4;       // debris on the reference surface
    show_r("T4.FAIL_bad_reference", groove_from_heightmap(xs, ys, Z, intact, 0.02, noise, th).volume);
    groove_heightmap(depths, xs, ys, Z, intact);
    std::vector<double> xs_cut(xs.begin(), xs.begin() + 48);
    show_r("T4.FAIL_groove_cut_off",
           groove_from_heightmap(xs_cut, ys, cv::Mat1d(Z.colRange(0, 48).clone()),
                                 cv::Mat1b(intact.colRange(0, 48).clone()), 0.02, noise, th).width);
    Thresholds strict;
    strict.max_rel_uncertainty = 0.01;
    show_r("T4.FAIL_strict_threshold", groove_from_heightmap(xs, ys, Z, intact, 0.02, noise, strict).max_depth);

    // --- T5: numerical checks of the Lean specifications -----------------------
    // smallest distance between sampled circle points and sampled segment points
    auto brute_min = [](Pt2 c, double r, Pt2 a, Pt2 b) {
        double best = 1e300;
        for (int j = 0; j <= 2000; ++j) {
            double t = j / 2000.0;
            Pt2 q(a.x + t * (b.x - a.x), a.y + t * (b.y - a.y));
            for (int i = 0; i < 3600; ++i) {
                double an = rad(i * 0.1);
                best = std::min(best, std::hypot(c.x + r * std::cos(an) - q.x, c.y + r * std::sin(an) - q.y));
            }
        }
        return best;
    };
    const V3 e0(0, 0, 0), e1(100, 0, 0);
    show_r("T5.segment_clearance_foot_on_edge", hole_to_segment_clearance({40, 25, 0}, 6.0, e0, e1));
    show("T5.brute_force_foot_on_edge", brute_min({40, 25}, 6.0, {0, 0}, {100, 0}));
    show_r("T5.segment_clearance_endpoint", hole_to_segment_clearance({-5, 4, 0}, 2.0, e0, e1));
    show("T5.brute_force_endpoint", brute_min({-5, 4}, 2.0, {0, 0}, {100, 0}));
    show("T5.perpendicular_formula_at_endpoint_WRONG", dist_point_line({-5, 4, 0}, e0, {1, 0, 0}) - 2.0);
    show_r("T5.FAIL_hole_crosses_edge", hole_to_segment_clearance({40, 5, 0}, 6.0, e0, e1));
    const V3 pp(3.0, -2.0, 7.5), pc(1.0, 1.0, 2.0), pn = unit({0.02, -0.01, 1.0});
    V3 foot = project_point_plane(pp, pc, pn);
    show("T5.abs_signed_distance", std::abs(dist_point_plane(pp, pc, pn)));
    show("T5.distance_to_foot", dist_points(pp, foot));
    show("T5.foot_signed_distance", dist_point_plane(foot, pc, pn));
    std::vector<V3> tri{{1.0, 2.0, 0.5}, {4.0, -1.0, 2.0}, {0.0, 3.0, 5.0}};
    show("T5.triangle_area_abc", mesh_surface_area(tri, {{0, 1, 2}}));
    show("T5.triangle_area_bca", mesh_surface_area(tri, {{1, 2, 0}}));
    Result cl = hole_to_edge_clearance(hole, edge, sigma_pt, noise.scale_rel, th);
    show("T5.clearance_bound", cl.bound);
    show("T5.bound_is_reached", std::abs((25.0 + 0.137 - (6.0 - 0.044)) - (25.0 - 6.0)));
    show("T5.bound_formula", clearance_error_bound(0.137, 0.044));
    for (double lim : {18.5, 18.9, 19.5})
        std::printf("T5.conformance_min_%.1f | %s\n", lim, conformance(cl.value, cl.bound, lim).c_str());
    return 0;
}

int main(int argc, char** argv) {
    builtin_tests();
    if (argc > 1) return fixture_suite(argv[1]) ? 1 : 0;
    return 0;
}
#endif  // CV_MEASURE_NO_MAIN
