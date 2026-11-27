// cad_inspect.cpp - optional CAD-guided inspection mode (C++17 / OpenCV 4).
//
// C++ twin of python/cad_inspect.py: the same functions with the same names.
// The stage structure follows 3PT (Kalra et al., CVPR 2026) with classical
// geometry and NO learned model. See the Python file for the stage table.
//
// The pose only LOCATES the measurement regions and gives the part plane.
// Each as-built dimension comes from observed image edges.
//
// Build:  g++ -std=c++17 -O2 cpp/cad_inspect.cpp -o build/cad_inspect $(pkg-config --cflags --libs opencv4)
// Run:    build/cad_inspect fixtures/cad/inspection.json [results.json]
#define CV_MEASURE_NO_MAIN
#include "cv_measure.cpp"

#include <opencv2/imgcodecs.hpp>

#include <chrono>
#include <fstream>

// Settings of the CAD-guided mode. Change them for your application.
struct InspectConfig {
    double sample_step = 2.0;          // spacing of CAD edge samples (mm)
    double corner_margin = 3.0;        // no samples nearer than this to a corner (mm)
    int n_normals = 300;               // plane-normal directions in the coarse search
    double inplane_step_deg = 10.0;    // in-plane rotation step in the coarse search
    int top_k = 8;                     // pose hypotheses that go to refinement
    double min_hyp_angle_deg = 20.0;   // smallest angle between two kept hypotheses
    std::vector<double> search_px{40.0, 20.0, 10.0, 6.0, 4.0, 4.0};   // edge search half-range, each iteration
    double measure_search_px = 6.0;    // edge search half-range for the measurement
    double min_gradient = 8.0;         // grey levels per pixel for an edge
    double inlier_px = 2.0;
    double min_blob_area_px = 1500.0;
    int min_views_object = 3;          // an object must be matched in this many views
    double min_visible = 0.6;          // fraction of a feature's samples with an edge
    int min_views_feature = 2;
    double max_view_spread = 0.05;     // largest disagreement between views (mm), or
    double view_spread_sigmas = 4.0;   // this many single-view standard uncertainties, if larger
    double edge_blur_px = 1.0;         // sigma of the edge profile that edge_search sees (pixels)
    double ambiguity_margin = 0.03;    // relative score difference that is "the same"
    double min_pose_score = 0.5;
};

using M33 = cv::Matx33d;

struct Camera {
    M33 K, R;            // R: world -> camera
    V3 t;
    cv::Mat1f gray;
    cv::Matx34d P;
    V3 C;
    Camera(const M33& K_, const M33& R_, const V3& t_, const cv::Mat1f& g) : K(K_), R(R_), t(t_), gray(g) {
        cv::Matx34d Rt(R(0, 0), R(0, 1), R(0, 2), t[0], R(1, 0), R(1, 1), R(1, 2), t[1],
                       R(2, 0), R(2, 1), R(2, 2), t[2]);
        P = K * Rt;
        C = -(R.t() * t);
    }
    Pt2 project(const V3& X) const {
        cv::Vec3d x = P * cv::Vec4d(X[0], X[1], X[2], 1.0);
        return {x[0] / x[2], x[1] / x[2]};
    }
};

// RGB (3 channels) or monochrome (1 channel) -> float32 grey image.
cv::Mat1f to_gray(const cv::Mat& img) {
    cv::Mat1f g(img.rows, img.cols);
    for (int y = 0; y < img.rows; ++y)
        for (int x = 0; x < img.cols; ++x) {
            if (img.channels() == 3) {
                const cv::Vec3b& p = img.at<cv::Vec3b>(y, x);
                g(y, x) = static_cast<float>(0.114 * p[0] + 0.587 * p[1] + 0.299 * p[2]);
            } else {
                g(y, x) = static_cast<float>(img.at<uchar>(y, x));
            }
        }
    return g;
}

// Grey value at a sub-pixel position. The position must be inside the image.
static double bilinear(const cv::Mat1f& gray, double x, double y) {
    int x0 = static_cast<int>(std::floor(x)), y0 = static_cast<int>(std::floor(y));
    double fx = x - x0, fy = y - y0;
    return (1 - fx) * (1 - fy) * gray(y0, x0) + fx * (1 - fy) * gray(y0, x0 + 1) +
           (1 - fx) * fy * gray(y0 + 1, x0) + fx * fy * gray(y0 + 1, x0 + 1);
}

// Strongest edge on the line p + s n, |s| <= half_range (pixels). Sub-pixel
// position from a parabola through the gradient peak. Returns found; offset in s.
bool edge_search(const cv::Mat1f& gray, Pt2 p, Pt2 n, double half_range, double min_gradient, double& s_out) {
    const int m = static_cast<int>(std::lround(half_range * 2));
    const int count = 2 * m + 3;
    std::vector<double> v(count);
    for (int i = 0; i < count; ++i) {
        double s = (i - m - 1) * 0.5, x = p.x + s * n.x, y = p.y + s * n.y;
        if (x < 1 || y < 1 || x > gray.cols - 2 || y > gray.rows - 2) return false;
        v[i] = bilinear(gray, x, y);
    }
    int k = 0;
    double best = -1;
    std::vector<double> g(count - 2);
    for (int i = 0; i < count - 2; ++i) {
        g[i] = std::abs(v[i + 2] - v[i]);
        if (g[i] > best) { best = g[i]; k = i; }
    }
    if (best < min_gradient) return false;
    double d = 0;
    if (k > 0 && k < count - 3) {
        double den = g[k - 1] - 2 * g[k] + g[k + 1];
        if (den < 0) d = 0.5 * (g[k - 1] - g[k + 1]) / den;
    }
    s_out = (k + 1 - m - 1) * 0.5 + 0.5 * d;
    return true;
}

// ---------------------------------------------------------------------------
// reference model
// ---------------------------------------------------------------------------

struct Hole { std::string id; Pt2 center; double diameter; };
struct Feature { std::string id, kind, a, b, c, d; double nominal, tol; };   // a, b: group names; c, d: neighbour edges
struct Part {
    std::string name;
    std::vector<Pt2> outline;
    std::vector<Hole> holes;
    std::vector<Feature> features;
};
struct ModelPoint { V3 X, T; std::string feature; };

// Sample points on the CAD edges of one part (outline and holes).
std::vector<ModelPoint> model_points(const Part& part, const InspectConfig& cfg) {
    std::vector<ModelPoint> pts;
    const int n_out = static_cast<int>(part.outline.size());
    for (int k = 0; k < n_out; ++k) {
        Pt2 a = part.outline[k], b = part.outline[(k + 1) % n_out];
        double length = cv::norm(b - a);
        Pt2 d = (b - a) * (1.0 / length);
        int n = std::max(static_cast<int>((length - 2 * cfg.corner_margin) / cfg.sample_step), 1);
        for (int i = 0; i <= n; ++i) {
            double s = cfg.corner_margin + (length - 2 * cfg.corner_margin) * i / n;
            Pt2 q = a + s * d;
            pts.push_back({V3(q.x, q.y, 0), V3(d.x, d.y, 0), "edge" + std::to_string(k)});
        }
    }
    for (const Hole& h : part.holes) {
        double r = h.diameter / 2.0;
        int n = std::max(static_cast<int>(2 * PI * r / cfg.sample_step), 12);
        for (int i = 0; i < n; ++i) {
            double a = 2 * PI * i / n;
            pts.push_back({V3(h.center.x + r * std::cos(a), h.center.y + r * std::sin(a), 0),
                           V3(-std::sin(a), std::cos(a), 0), "hole:" + h.id});
        }
    }
    return pts;
}

// Area centroid of the outline polygon (holes ignored).
V3 outline_centroid(const Part& part) {
    double a = 0, cx = 0, cy = 0;
    const size_t n = part.outline.size();
    for (size_t i = 0; i < n; ++i) {
        Pt2 p = part.outline[i], q = part.outline[(i + 1) % n];
        double cr = p.x * q.y - q.x * p.y;
        a += cr; cx += (p.x + q.x) * cr; cy += (p.y + q.y) * cr;
    }
    a /= 2.0;
    return {cx / (6 * a), cy / (6 * a), 0};
}

// ---------------------------------------------------------------------------
// stage 1 and 2: detection and object generation
// ---------------------------------------------------------------------------

static cv::Mat to_u8(const cv::Mat1f& gray) {
    cv::Mat g8(gray.rows, gray.cols, CV_8U);
    for (int y = 0; y < gray.rows; ++y)
        for (int x = 0; x < gray.cols; ++x)
            g8.at<uchar>(y, x) = static_cast<uchar>(std::min(255.0f, std::max(0.0f, gray(y, x))));
    return g8;
}

// Bright regions of one view: centroids (pixels).
std::vector<Pt2> detect_blobs(const cv::Mat1f& gray, const InspectConfig& cfg) {
    cv::Mat mask;
    cv::threshold(to_u8(gray), mask, 0, 255, cv::THRESH_BINARY + cv::THRESH_OTSU);
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    std::vector<Pt2> out;
    for (const auto& c : contours) {
        cv::Moments m = cv::moments(c);
        if (m.m00 >= cfg.min_blob_area_px) out.emplace_back(m.m10 / m.m00, m.m01 / m.m00);
    }
    std::sort(out.begin(), out.end(), [](Pt2 a, Pt2 b) { return a.x != b.x ? a.x < b.x : a.y < b.y; });
    return out;
}

// Linear triangulation of one point from two or more views.
V3 triangulate_nview(const std::vector<const Camera*>& cams, const std::vector<Pt2>& pts) {
    cv::Mat A(static_cast<int>(2 * cams.size()), 4, CV_64F);
    for (size_t i = 0; i < cams.size(); ++i)
        for (int k = 0; k < 4; ++k) {
            A.at<double>(static_cast<int>(2 * i), k) = pts[i].x * cams[i]->P(2, k) - cams[i]->P(0, k);
            A.at<double>(static_cast<int>(2 * i + 1), k) = pts[i].y * cams[i]->P(2, k) - cams[i]->P(1, k);
        }
    cv::Mat w, u, vt;
    cv::SVD::compute(A, w, u, vt, cv::SVD::FULL_UV);
    double h = vt.at<double>(3, 3);
    return {vt.at<double>(3, 0) / h, vt.at<double>(3, 1) / h, vt.at<double>(3, 2) / h};
}

struct ObjectSeed { V3 X; int views; };

// Match blob centroids across the calibrated views (epipolar consistency) and
// triangulate each object.
std::vector<ObjectSeed> generate_objects(const std::vector<Camera>& cams, const InspectConfig& cfg) {
    std::vector<std::vector<Pt2>> blobs;
    for (const Camera& c : cams) blobs.push_back(detect_blobs(c.gray, cfg));
    std::vector<ObjectSeed> objects;
    for (const Pt2& b0 : blobs[0]) {
        std::vector<const Camera*> use_c{&cams[0]};
        std::vector<Pt2> use_p{b0};
        for (size_t v = 1; v < cams.size(); ++v) {
            double best_err = 1e300;
            Pt2 best;
            for (const Pt2& b : blobs[v]) {
                V3 X = triangulate_nview({&cams[0], &cams[v]}, {b0, b});
                double err = std::max(cv::norm(cams[0].project(X) - b0), cv::norm(cams[v].project(X) - b));
                if (err < best_err) { best_err = err; best = b; }
            }
            if (best_err < 25.0) { use_c.push_back(&cams[v]); use_p.push_back(best); }
        }
        if (static_cast<int>(use_c.size()) >= cfg.min_views_object)
            objects.push_back({triangulate_nview(use_c, use_p), static_cast<int>(use_c.size())});
    }
    return objects;
}

static M33 from_columns(const V3& a, const V3& b, const V3& c) {
    return M33(a[0], b[0], c[0], a[1], b[1], c[1], a[2], b[2], c[2]);
}
static V3 column(const M33& R, int j) { return {R(0, j), R(1, j), R(2, j)}; }

// Rotations (part -> world) that cover plane normals on a sphere and in-plane angles.
std::vector<M33> rotation_hypotheses(const InspectConfig& cfg) {
    std::vector<M33> out;
    const double golden = PI * (3.0 - std::sqrt(5.0));
    for (int i = 0; i < cfg.n_normals; ++i) {
        double z = 1.0 - 2.0 * (i + 0.5) / cfg.n_normals, r = std::sqrt(std::max(0.0, 1.0 - z * z));
        V3 n(r * std::cos(golden * i), r * std::sin(golden * i), z);
        V3 a = std::abs(n[0]) < 0.9 ? V3(1, 0, 0) : V3(0, 1, 0);
        V3 e1 = unit(a.cross(n)), e2 = n.cross(e1);
        int steps = static_cast<int>(std::lround(360.0 / cfg.inplane_step_deg));
        for (int j = 0; j < steps; ++j) {
            double g = rad(j * cfg.inplane_step_deg);
            V3 u = std::cos(g) * e1 + std::sin(g) * e2;
            out.push_back(from_columns(u, n.cross(u), n));
        }
    }
    return out;
}

double rotation_angle_deg(const M33& Ra, const M33& Rb) {
    double c = (cv::trace(Ra.t() * Rb) - 1.0) / 2.0;
    return deg(std::acos(std::max(-1.0, std::min(1.0, c))));
}

struct Hyp { double score; M33 R; V3 t; };

// Score each rotation hypothesis by the mean truncated distance from the
// projected CAD edge samples to the nearest image edge (chamfer distance).
// Returns the top-K hypotheses, lower score = better.
std::vector<Hyp> coarse_poses(const std::vector<Camera>& cams, const std::vector<cv::Mat1f>& dts,
                              const std::vector<ModelPoint>& pts, const V3& centroid, const V3& X0,
                              const std::vector<M33>& rots, const InspectConfig& cfg) {
    std::vector<Hyp> scored;
    for (const M33& R : rots) {
        V3 n = column(R, 2);
        bool facing = true;
        for (const Camera& c : cams)
            if (n.dot(c.C - X0) <= 0.17 * cv::norm(c.C - X0)) facing = false;
        if (!facing) continue;                       // the top face must face each camera
        V3 t = X0 - R * centroid;
        double total = 0;
        for (size_t v = 0; v < cams.size(); ++v) {
            double sum = 0;
            for (const ModelPoint& mp : pts) {
                Pt2 p = cams[v].project(R * mp.X + t);
                int x = cvRound(p.x), y = cvRound(p.y);
                double d = 20.0;
                if (x >= 0 && x < dts[v].cols && y >= 0 && y < dts[v].rows)
                    d = std::min(static_cast<double>(dts[v](y, x)), 20.0);
                sum += d;
            }
            total += sum / pts.size();
        }
        scored.push_back({total / cams.size(), R, t});
    }
    std::stable_sort(scored.begin(), scored.end(), [](const Hyp& a, const Hyp& b) { return a.score < b.score; });
    std::vector<Hyp> keep;
    for (const Hyp& s : scored) {
        bool far = true;
        for (const Hyp& k : keep)
            if (rotation_angle_deg(s.R, k.R) < cfg.min_hyp_angle_deg) far = false;
        if (far) {
            keep.push_back(s);
            if (static_cast<int>(keep.size()) == cfg.top_k) break;
        }
    }
    return keep;
}

// ---------------------------------------------------------------------------
// stage 3: refinement (render and compare on edges, multi-view)
// ---------------------------------------------------------------------------

using Vec6 = cv::Vec<double, 6>;

static M33 rodrigues(const V3& w) {
    M33 R;
    cv::Rodrigues(w, R);
    return R;
}

// Small pose change: rotation delta[0..2] about `pivot`, then translation delta[3..5].
void apply_delta(const M33& R, const V3& t, const Vec6& delta, const V3& pivot, M33& R2, V3& t2) {
    M33 dR = rodrigues(V3(delta[0], delta[1], delta[2]));
    R2 = dR * R;
    t2 = dR * (t - pivot) + pivot + V3(delta[3], delta[4], delta[5]);
}

struct Obs { int view, index; Pt2 p, n; double off; };

// For each view and each CAD sample: projected pixel, image normal, and the
// signed offset of the image edge along that normal.
std::vector<Obs> observe(const std::vector<Camera>& cams, const std::vector<ModelPoint>& pts,
                         const M33& R, const V3& t, double half_range, const InspectConfig& cfg) {
    std::vector<Obs> obs;
    for (size_t v = 0; v < cams.size(); ++v) {
        const Camera& c = cams[v];
        if (column(R, 2).dot(c.C - t) <= 0) continue;
        for (size_t i = 0; i < pts.size(); ++i) {
            V3 Xw = R * pts[i].X + t;
            Pt2 p = c.project(Xw), q = c.project(Xw + 0.5 * (R * pts[i].T));
            Pt2 tan = q - p;
            double ln = cv::norm(tan);
            if (ln < 1e-9) continue;
            Pt2 nrm(-tan.y / ln, tan.x / ln);
            double off;
            if (edge_search(c.gray, p, nrm, half_range, cfg.min_gradient, off))
                obs.push_back({static_cast<int>(v), static_cast<int>(i), p, nrm, off});
        }
    }
    return obs;
}

// Inlier fraction divided by (1 + RMS residual in pixels). Higher = better.
double pose_score(const std::vector<Obs>& obs, size_t n_expected, const InspectConfig& cfg, double& rms) {
    double ss = 0;
    int n = 0;
    for (const Obs& o : obs)
        if (std::abs(o.off) <= cfg.inlier_px) { ss += o.off * o.off; ++n; }
    rms = NaN;
    if (n_expected == 0 || n == 0) return 0.0;
    rms = std::sqrt(ss / n);
    return static_cast<double>(n) / n_expected / (1.0 + rms);
}

// One Gauss-Newton step on the 6-DoF pose from edge offsets in all views.
bool refine_step(const std::vector<Camera>& cams, const std::vector<ModelPoint>& pts, M33& R, V3& t,
                 double half_range, const InspectConfig& cfg, cv::Matx<double, 6, 6>& JtJ) {
    std::vector<Obs> obs = observe(cams, pts, R, t, half_range, cfg);
    if (obs.size() < 12) return false;
    const int n = static_cast<int>(obs.size());
    cv::Mat J(n, 6, CV_64F);
    const double eps[6] = {1e-5, 1e-5, 1e-5, 1e-3, 1e-3, 1e-3};
    for (int j = 0; j < 6; ++j) {
        Vec6 d = Vec6::all(0);
        d[j] = eps[j];
        M33 R2;
        V3 t2;
        apply_delta(R, t, d, t, R2, t2);
        for (int i = 0; i < n; ++i) {
            Pt2 q = cams[obs[i].view].project(R2 * pts[obs[i].index].X + t2) - obs[i].p;
            J.at<double>(i, j) = (q.x * obs[i].n.x + q.y * obs[i].n.y) / eps[j];
        }
    }
    cv::Matx<double, 6, 6> A = cv::Matx<double, 6, 6>::zeros();
    cv::Matx<double, 6, 1> b = cv::Matx<double, 6, 1>::zeros();
    for (int i = 0; i < n; ++i) {
        double r = obs[i].off;
        double w = std::abs(r) <= 1.5 ? 1.0 : 1.5 / std::max(std::abs(r), 1e-12);   // Huber
        for (int a = 0; a < 6; ++a) {
            b(a, 0) += w * J.at<double>(i, a) * r;
            for (int c = 0; c < 6; ++c) A(a, c) += w * J.at<double>(i, a) * J.at<double>(i, c);
        }
    }
    JtJ = A;
    cv::Mat delta;
    cv::solve(cv::Mat(A + 1e-9 * cv::Matx<double, 6, 6>::eye()), cv::Mat(b), delta, cv::DECOMP_SVD);
    Vec6 d;
    for (int a = 0; a < 6; ++a) d[a] = delta.at<double>(a);
    M33 R2;
    V3 t2;
    apply_delta(R, t, d, t, R2, t2);
    R = R2;
    t = t2;
    return true;
}

struct PoseResult {
    std::string part;
    bool valid = false;
    M33 R;
    V3 t;
    double score = 0, rms_px = NaN;
    double runner_up_score = 0, runner_up_angle_deg = 0;
    double plane_rms_mm = NaN;         // agreement of the views after the plane refinement
    int views = 0;
    std::string status = ACCEPT, reason = "ok";
};

// Coarse hypotheses, then refinement with hypothesis halving.
PoseResult estimate_pose(const std::vector<Camera>& cams, const std::vector<cv::Mat1f>& dts, const Part& part,
                         const V3& X0, int n_views, const std::vector<M33>& rots, const InspectConfig& cfg) {
    std::vector<ModelPoint> pts = model_points(part, cfg), datum;
    for (const ModelPoint& p : pts)
        if (p.feature.rfind("edge", 0) == 0) datum.push_back(p);     // holes do not steer the pose
    std::vector<Hyp> hyps = coarse_poses(cams, dts, pts, outline_centroid(part), X0, rots, cfg);
    PoseResult res;
    res.part = part.name;
    res.views = n_views;
    if (hyps.empty()) {
        res.status = DIFFERENT;
        res.reason = "no pose hypothesis has the top face toward all cameras";
        return res;
    }
    const size_t n_exp = pts.size() * cams.size();
    const double last = cfg.search_px.back();
    cv::Matx<double, 6, 6> JtJ;
    double rms;
    auto by_score = [](const Hyp& a, const Hyp& b) { return a.score > b.score; };
    for (size_t it = 0; it < cfg.search_px.size(); ++it) {
        for (Hyp& h : hyps) {
            refine_step(cams, datum, h.R, h.t, cfg.search_px[it], cfg, JtJ);
            h.score = pose_score(observe(cams, pts, h.R, h.t, last, cfg), n_exp, cfg, rms);
        }
        if (it >= 1) {
            // hypotheses that converged to the same pose count once; then drop the worse half
            std::stable_sort(hyps.begin(), hyps.end(), by_score);
            std::vector<Hyp> kept;
            for (const Hyp& h : hyps) {
                bool distinct = true;
                for (const Hyp& k : kept)
                    if (rotation_angle_deg(h.R, k.R) < 0.5 * cfg.min_hyp_angle_deg) distinct = false;
                if (distinct) kept.push_back(h);
            }
            kept.resize(std::min(kept.size(), std::max<size_t>(2, (kept.size() + 1) / 2)));
            hyps = kept;
        }
    }
    std::stable_sort(hyps.begin(), hyps.end(), by_score);
    res.valid = true;
    res.R = hyps[0].R;
    res.t = hyps[0].t;
    res.score = pose_score(observe(cams, pts, res.R, res.t, last, cfg), n_exp, cfg, res.rms_px);
    for (size_t i = 1; i < hyps.size(); ++i) {       // best competitor that is a different pose
        double ang = rotation_angle_deg(res.R, hyps[i].R);
        if (ang >= cfg.min_hyp_angle_deg) {
            res.runner_up_score = hyps[i].score;
            res.runner_up_angle_deg = ang;
            break;
        }
    }
    if (res.score < cfg.min_pose_score) {
        res.status = REPEAT;
        res.reason = fmt("pose score %.2f is below %.2f; the CAD edges do not match the image", res.score,
                         cfg.min_pose_score);
    } else if (res.runner_up_score >= (1.0 - cfg.ambiguity_margin) * res.score) {
        res.status = DIFFERENT;
        res.reason = fmt("ambiguous pose: a hypothesis %.0f deg away has score %.2f against %.2f; "
                         "an asymmetric feature must be visible",
                         res.runner_up_angle_deg, res.runner_up_score, res.score);
    }
    return res;
}

// ---------------------------------------------------------------------------
// stage 4: as-built dimensions from observed edges
// ---------------------------------------------------------------------------

// Pixel -> point on the part plane (the top face), in part coordinates (x, y).
Pt2 backproject_to_part(const Camera& cam, Pt2 px, const M33& R, const V3& t) {
    V3 ray = cam.R.t() * (cam.K.inv() * V3(px.x, px.y, 1.0));
    V3 n = column(R, 2);
    double s = n.dot(t - cam.C) / n.dot(ray);
    V3 q = R.t() * (cam.C + s * ray - t);
    return {q[0], q[1]};
}

using PixelMap = std::map<std::string, std::map<int, std::vector<Pt2>>>;
using FracMap = std::map<std::string, std::vector<double>>;

// Observed edge pixels near each CAD sample, and the visible fraction of each
// feature in each view.
void collect_edge_pixels(const std::vector<Camera>& cams, const std::vector<ModelPoint>& pts, const M33& R,
                         const V3& t, const InspectConfig& cfg, PixelMap& pix, FracMap& frac) {
    std::map<std::string, int> total;
    for (const ModelPoint& p : pts) ++total[p.feature];
    for (const auto& kv : total) frac[kv.first] = std::vector<double>(cams.size(), 0.0);
    for (const Obs& o : observe(cams, pts, R, t, cfg.measure_search_px, cfg)) {
        const std::string& f = pts[o.index].feature;
        pix[f][o.view].push_back(o.p + o.off * o.n);
        frac[f][o.view] += 1.0 / total[f];
    }
}

// Circle fit with the blur correction. A gradient-peak edge detector finds a
// blurred circular edge nearer the centre by sigma^2 / (2 r). `curv` is sigma^2
// in plane units (mm2). The radius is corrected by curv / (2 r).
CircleFit fit_circle_blur(const std::vector<Pt2>& pts, const Thresholds& th, double curv) {
    CircleFit f = fit_circle_2d(pts, th);
    if (f.valid) f.radius += curv / (2.0 * f.radius);
    return f;
}

struct Measured { double value = NaN, ufit = NaN, rms = NaN; std::string status = ACCEPT, reason = "ok"; };

// One dimension from point groups in part coordinates.
Measured measure_value(const std::string& kind, const std::vector<std::vector<Pt2>>& groups,
                       const Thresholds& th, double curv = 0.0) {
    Measured m;
    auto fail = [&](const std::string& s, const std::string& r) { m.status = s; m.reason = r; return m; };
    auto none = [](const std::string& s, const std::string& r) { Measured x; x.status = s; x.reason = r; return x; };
    if (kind == "hole_diameter") {
        CircleFit f = fit_circle_blur(groups[0], th, curv);
        if (!f.valid) return fail(f.status, f.reason);
        m = {2 * f.radius, 2 * std::sqrt(f.cov(2, 2)), f.rms, f.status, f.reason};
    } else if (kind == "edge_distance") {
        LineFit a = fit_line_2d(groups[0], th), b = fit_line_2d(groups[1], th);
        if (!a.valid) return fail(a.status, a.reason);
        if (!b.valid) return fail(b.status, b.reason);
        Pt2 na(-a.dir.y, a.dir.x), nb(-b.dir.y, b.dir.x);
        double d = 0.5 * (std::abs((b.point - a.point).dot(na)) + std::abs((a.point - b.point).dot(nb)));
        const LineFit& bad = a.status != ACCEPT ? a : b;
        m = {d, std::sqrt(1.0 / a.n + 1.0 / b.n), std::max(a.rms, b.rms), bad.status, bad.reason};
    } else if (kind == "hole_to_edge") {
        CircleFit c = fit_circle_blur(groups[0], th, curv);
        LineFit l = fit_line_2d(groups[1], th);
        if (!c.valid) return fail(c.status, c.reason);
        if (!l.valid) return fail(l.status, l.reason);
        Pt2 nrm(-l.dir.y, l.dir.x), w = c.center - l.point;
        double side = w.dot(nrm) >= 0 ? 1.0 : -1.0;
        cv::Vec3d g(side * nrm.x, side * nrm.y, -1.0);
        m = {std::abs(w.dot(nrm)) - c.radius, std::sqrt(g.dot(c.cov * g) + 1.0 / l.n), std::max(c.rms, l.rms),
             c.status != ACCEPT ? c.status : l.status, c.status != ACCEPT ? c.reason : l.reason};
        if (groups.size() == 4) {
            // The two neighbour edges are measured, so the physical ends of the edge are known:
            // its corners. Use the nearest point of the finite edge (cv_measure:
            // point_segment_distance; Lean: min_clearance_segment).
            V3 ends[2];
            for (int k = 0; k < 2; ++k) {
                LineFit a = fit_line_2d(groups[2 + k], th);
                if (!a.valid || a.status != ACCEPT) return none(a.status, "neighbour edge: " + a.reason);
                if (!intersect_lines_2d({l.point.x, l.point.y, 0}, {l.dir.x, l.dir.y, 0}, {a.point.x, a.point.y, 0},
                                        {a.dir.x, a.dir.y, 0}, ends[k]))
                    return none(DIFFERENT, "neighbour edge is parallel to the edge; no corner");
            }
            SegmentDistance sd = point_segment_distance({c.center.x, c.center.y, 0}, ends[0], ends[1]);
            m.value = sd.distance - c.radius;
            if (sd.at_endpoint) {
                cv::Vec3d e((c.center.x - sd.nearest[0]) / sd.distance, (c.center.y - sd.nearest[1]) / sd.distance, -1.0);
                m.ufit = std::sqrt(e.dot(c.cov * e) + 2.0 / l.n);
                if (m.status == ACCEPT) m.reason = "ok; the nearest point is a corner of the edge";
            }
        } else {
            // The ends of the edge are not known. The perpendicular formula is valid only if the
            // foot is on the measured part of the edge (same check as hole_to_edge_clearance).
            double s0 = w.dot(l.dir);
            if (m.status == ACCEPT && (s0 < l.s_min || s0 > l.s_max)) {
                m.status = DIFFERENT;
                m.reason = fmt("perpendicular foot is %.3f beyond the measured edge; the nearest point can be a corner",
                               s0 < l.s_min ? l.s_min - s0 : s0 - l.s_max);
            }
        }
        if (m.status == ACCEPT && m.value <= 0) { m.status = DIFFERENT; m.reason = "hole touches or crosses the edge"; }
    } else {   // hole_distance
        CircleFit a = fit_circle_blur(groups[0], th, curv), b = fit_circle_blur(groups[1], th, curv);
        if (!a.valid) return fail(a.status, a.reason);
        if (!b.valid) return fail(b.status, b.reason);
        Pt2 w = b.center - a.center;
        double d = cv::norm(w);
        cv::Vec3d e(w.x / d, w.y / d, 0.0);
        m = {d, std::sqrt(e.dot(a.cov * e) + e.dot(b.cov * e)), std::max(a.rms, b.rms),
             a.status != ACCEPT ? a.status : b.status, a.status != ACCEPT ? a.reason : b.reason};
    }
    return m;
}

// Distances (mm) from the back-projected edge pixels of all views to the line
// or circle fitted to them, for each CAD edge and hole. If the part plane is
// wrong, the views do not agree and these distances grow.
std::vector<double> plane_residuals(const std::vector<Camera>& cams, const PixelMap& pix, const FracMap& frac,
                                    const M33& R, const V3& t, const Thresholds& th, const InspectConfig& cfg) {
    std::vector<double> res;
    for (const auto& kv : pix) {
        std::vector<Pt2> P;
        int views = 0;
        for (const auto& vv : kv.second)
            if (frac.at(kv.first)[vv.first] >= cfg.min_visible) ++views;
        if (views < 2) continue;
        for (const auto& vv : kv.second)
            if (frac.at(kv.first)[vv.first] >= cfg.min_visible)
                for (const Pt2& p : vv.second) P.push_back(backproject_to_part(cams[vv.first], p, R, t));
        if (static_cast<int>(P.size()) < th.min_fit_points) continue;
        if (kv.first.rfind("hole", 0) == 0) {
            CircleFit f = fit_circle_2d(P, th);
            for (const Pt2& p : P) res.push_back(std::hypot(p.x - f.center.x, p.y - f.center.y) - f.radius);
        } else {
            LineFit f = fit_line_2d(P, th);
            for (const Pt2& p : P) res.push_back((p.x - f.point.x) * f.dir.y - (p.y - f.point.y) * f.dir.x);
        }
    }
    return res;
}

// Pose change that moves only the part plane: tilt about the part x and y
// axes and shift along the normal. theta = (rx, ry, dz).
Vec6 plane_delta(const M33& R, const V3& theta) {
    V3 w = R * V3(theta[0], theta[1], 0.0), d = column(R, 2) * theta[2];
    return Vec6(w[0], w[1], w[2], d[0], d[1], d[2]);
}

// Find the part plane from the agreement of the views, not from the CAD
// dimensions: change tilt and height until the edge pixels of all views fall
// on common lines and circles.
bool refine_plane(const std::vector<Camera>& cams, const PixelMap& pix, const FracMap& frac, const V3& centroid,
                  const Thresholds& th, const InspectConfig& cfg, M33& R, V3& t, M33& cov, double& rms) {
    const double eps[3] = {1e-5, 1e-5, 1e-3};
    std::vector<double> r = plane_residuals(cams, pix, frac, R, t, th, cfg);
    rms = NaN;
    if (r.size() < 12) return false;
    M33 JtJ = M33::zeros();
    for (int iter = 0; iter < 4; ++iter) {
        V3 pivot = R * centroid + t;
        std::vector<std::vector<double>> J(3);
        for (int j = 0; j < 3; ++j) {
            V3 th3(0, 0, 0);
            th3[j] = eps[j];
            M33 R2;
            V3 t2;
            apply_delta(R, t, plane_delta(R, th3), pivot, R2, t2);
            J[j] = plane_residuals(cams, pix, frac, R2, t2, th, cfg);
            for (size_t i = 0; i < r.size(); ++i) J[j][i] = (J[j][i] - r[i]) / eps[j];
        }
        JtJ = M33::zeros();
        V3 g(0, 0, 0);
        for (size_t i = 0; i < r.size(); ++i)
            for (int a = 0; a < 3; ++a) {
                g[a] -= J[a][i] * r[i];
                for (int b = 0; b < 3; ++b) JtJ(a, b) += J[a][i] * J[b][i];
            }
        cv::Mat d;
        cv::solve(cv::Mat(JtJ + 1e-12 * M33::eye()), cv::Mat(g), d, cv::DECOMP_SVD);
        M33 R2;
        V3 t2;
        apply_delta(R, t, plane_delta(R, V3(d.at<double>(0), d.at<double>(1), d.at<double>(2))), pivot, R2, t2);
        R = R2;
        t = t2;
        r = plane_residuals(cams, pix, frac, R, t, th, cfg);
    }
    double ss = 0;
    for (double x : r) ss += x * x;
    rms = std::sqrt(ss / r.size());
    cov = (rms * rms) * (JtJ + 1e-12 * M33::eye()).inv();
    return true;
}

struct FeatureResult {
    std::string part, feature, kind;
    double nominal = NaN, tol = NaN;
    Result as_built;
    double deviation = NaN;                  // as-built - nominal (signed)
    std::string decision = "NOT MEASURED";   // PASS / FAIL / UNDECIDED against nominal +/- tol
    int views_used = 0;
    double visible = 0;                      // best visible fraction in one view
    double view_spread = NaN;
};

// As-built value, nominal value and signed deviation for each CAD feature.
std::vector<FeatureResult> measure_part(const std::vector<Camera>& cams, const Part& part, PoseResult& pose,
                                        const Noise& noise, const Thresholds& th, const InspectConfig& cfg) {
    std::vector<ModelPoint> pts = model_points(part, cfg);
    PixelMap pix;
    FracMap frac;
    collect_edge_pixels(cams, pts, pose.R, pose.t, cfg, pix, frac);
    const V3 centroid = outline_centroid(part);
    M33 Rp = pose.R, plane_cov;
    V3 tp = pose.t;
    bool have_cov = false;
    if (pose.status == ACCEPT) have_cov = refine_plane(cams, pix, frac, centroid, th, cfg, Rp, tp, plane_cov, pose.plane_rms_mm);
    double mm_per_px = 0;
    for (const Camera& c : cams) mm_per_px += cv::norm(c.C - pose.t) / c.K(0, 0) / cams.size();
    const double sigma_pt = noise.edge_px * mm_per_px, curv = std::pow(cfg.edge_blur_px * mm_per_px, 2);
    std::vector<FeatureResult> out;
    for (const Feature& fdef : part.features) {
        std::vector<std::string> names{fdef.a};
        if (!fdef.b.empty()) names.push_back(fdef.b);
        FeatureResult fr;
        fr.part = part.name; fr.feature = fdef.id; fr.kind = fdef.kind;
        fr.nominal = fdef.nominal; fr.tol = fdef.tol;
        fr.as_built = Result{fdef.id, NaN, "mm"};
        Result& r = fr.as_built;
        std::vector<int> views;
        for (int v = 0; v < static_cast<int>(cams.size()); ++v) {
            double worst = 1e300;
            for (const auto& n : names) worst = std::min(worst, frac[n][v]);
            if (worst >= cfg.min_visible) views.push_back(v);
            fr.visible = std::max(fr.visible, worst);
        }
        fr.views_used = static_cast<int>(views.size());
        if (pose.status != ACCEPT) {
            r.status = pose.status; r.reason = "pose: " + pose.reason;
            out.push_back(fr);
            continue;
        }
        if (fr.views_used < cfg.min_views_feature) {
            r.status = DIFFERENT;
            r.reason = fmt("insufficient visibility: edges found in %d view(s), needs %d; best visible fraction "
                           "%.2f, needs %.2f", fr.views_used, cfg.min_views_feature, fr.visible, cfg.min_visible);
            out.push_back(fr);
            continue;
        }
        auto group = [&](const std::string& n, const M33& R, const V3& t, const std::vector<int>& use_views) {
            std::vector<Pt2> g;
            auto it = pix.find(n);
            if (it == pix.end()) return g;
            for (int v : use_views) {
                auto iv = it->second.find(v);
                if (iv == it->second.end()) continue;
                for (const Pt2& p : iv->second) g.push_back(backproject_to_part(cams[v], p, R, t));
            }
            return g;
        };
        // the neighbour edges are used if both have enough points in the views of this feature
        std::vector<std::string> all_names = names;
        if (!fdef.c.empty() && static_cast<int>(group(fdef.c, pose.R, pose.t, views).size()) >= th.min_fit_points &&
            static_cast<int>(group(fdef.d, pose.R, pose.t, views).size()) >= th.min_fit_points) {
            all_names.push_back(fdef.c);
            all_names.push_back(fdef.d);
        }
        auto value_at = [&](const M33& R, const V3& t, const std::vector<int>& use_views) {
            std::vector<std::vector<Pt2>> groups;
            for (const auto& n : all_names) groups.push_back(group(n, R, t, use_views));
            return measure_value(fdef.kind, groups, th, curv);
        };
        Measured m = value_at(Rp, tp, views);
        r.value = m.value; r.status = m.status; r.reason = m.reason;
        if (!std::isfinite(m.value)) { out.push_back(fr); continue; }
        double lo = 1e300, hi = -1e300;
        for (int v : views) {
            double x = value_at(Rp, tp, {v}).value;
            lo = std::min(lo, x); hi = std::max(hi, x);
        }
        fr.view_spread = hi - lo;
        // plane term: move the plane by one sigma along each principal direction
        double u_pose2 = 0;
        if (have_cov) {
            cv::Mat w, vec;
            cv::eigen(cv::Mat(plane_cov), w, vec);
            for (int j = 0; j < 3; ++j) {
                double s = std::sqrt(std::max(w.at<double>(j), 0.0));
                V3 d3(s * vec.at<double>(j, 0), s * vec.at<double>(j, 1), s * vec.at<double>(j, 2));
                M33 R2;
                V3 t2;
                apply_delta(Rp, tp, plane_delta(Rp, d3), Rp * centroid + tp, R2, t2);
                u_pose2 += std::pow(value_at(R2, t2, views).value - m.value, 2);
            }
        }
        double u_fit = std::max(sigma_pt, m.rms) * m.ufit;
        // half of the blur correction of a hole is kept as uncertainty
        double u_blur = fdef.kind == "hole_diameter" ? 0.5 * curv / (m.value / 2.0) : 0.0;
        r.u = std::sqrt(u_fit * u_fit + u_blur * u_blur + u_pose2 + std::pow(m.value * noise.calib_rel, 2));
        double spread_limit = std::max(cfg.max_view_spread,
                                       cfg.view_spread_sigmas * u_fit * std::sqrt(static_cast<double>(views.size())));
        if (r.status == ACCEPT && fr.view_spread > spread_limit) {
            r.status = REPEAT;
            r.reason = fmt("views disagree by %.3f mm, limit %.3f; check the calibration and the part plane",
                           fr.view_spread, spread_limit);
        }
        r = check_uncertainty(r, th);
        fr.deviation = m.value - fdef.nominal;
        if (r.status == ACCEPT) {
            double bound = th.coverage_k * r.u;
            std::string a = conformance(m.value, bound, fdef.nominal - fdef.tol);
            std::string b = conformance(-m.value, bound, -(fdef.nominal + fdef.tol));
            fr.decision = (a == "PASS" && b == "PASS") ? "PASS" : ((a == "FAIL" || b == "FAIL") ? "FAIL" : "UNDECIDED");
        }
        out.push_back(fr);
    }
    return out;
}

// CAD-guided inspection of all objects in the views.
void inspect(const std::vector<Camera>& cams, const std::vector<Part>& cad, const Noise& noise, const Thresholds& th,
             const InspectConfig& cfg, std::vector<PoseResult>& poses, std::vector<FeatureResult>& feats) {
    std::vector<M33> rots = rotation_hypotheses(cfg);
    std::vector<cv::Mat1f> dts;
    for (const Camera& c : cams) {
        cv::Mat edges, dt;
        cv::Canny(to_u8(c.gray), edges, 40, 100);
        cv::distanceTransform(255 - edges, dt, cv::DIST_L2, 3);
        dts.push_back(dt);
    }
    for (const ObjectSeed& o : generate_objects(cams, cfg)) {
        PoseResult best;
        const Part* best_part = nullptr;
        for (const Part& part : cad) {                   // identify the part: best pose score
            PoseResult p = estimate_pose(cams, dts, part, o.X, o.views, rots, cfg);
            if (!best_part || p.score > best.score) { best = p; best_part = &part; }
        }
        if (best.valid) {
            std::vector<FeatureResult> f = measure_part(cams, *best_part, best, noise, th, cfg);
            feats.insert(feats.end(), f.begin(), f.end());
        }
        poses.push_back(best);
    }
}

// ---------------------------------------------------------------------------
// OpenCV baseline: one view, fiducial homography, contours
// ---------------------------------------------------------------------------

static const std::string NO_PLANE_EVIDENCE =
    "one view cannot show that the feature is in the fiducial plane; use baseline_two_view, or give a bound of "
    "the plane offset";

using BaselineResults = std::map<std::string, std::map<std::string, Result>>;

// Evidence that a feature is in the fiducial plane: it is within `bound` mm of
// the plane (from a fixture or a second measurement) at camera distance `standoff` mm.
struct PlaneEvidence { bool given = false; double bound = 0, standoff = 1; };

// The plain OpenCV method on ONE view: threshold, contours, homography from
// four fiducials on the part plane, then the same fits. It has no CAD pose: it
// names a part by its number of holes, a hole by its size, and an edge pair by
// the sides of the minimum-area rectangle.
//
// A homography is valid only for points IN the fiducial plane, and one view
// cannot test that. So no result is accepted without evidence: with
// evidence.given == false, every result is COLLECT_DIFFERENT_DATA.
// fid_px_hint: approximate pixel positions of the fiducials, in the order of
// fiducials_mm (from a calibrated camera). If it is empty, the fiducials are
// ordered by angle, which needs an upright view.
BaselineResults baseline_inspect(
    const cv::Mat1f& gray, const std::vector<Pt2>& fiducials_mm, const std::vector<Part>& cad, const Noise& noise,
    const Thresholds& th, const InspectConfig& cfg, bool subpixel, const std::vector<Pt2>& fid_px_hint = {},
    const PlaneEvidence& evidence = {}) {
    cv::Mat mask;
    cv::threshold(to_u8(gray), mask, 0, 255, cv::THRESH_BINARY + cv::THRESH_OTSU);
    std::vector<std::vector<cv::Point>> contours;
    std::vector<cv::Vec4i> hier;
    cv::findContours(mask, contours, hier, cv::RETR_CCOMP, cv::CHAIN_APPROX_NONE);
    auto refine = [&](const std::vector<cv::Point>& c) {
        std::vector<Pt2> p(c.begin(), c.end()), out;
        if (!subpixel) return p;
        const int n = static_cast<int>(p.size());
        for (int i = 0; i < n; ++i) {
            Pt2 tan = p[(i + 3) % n] - p[((i - 3) % n + n) % n];
            double ln = cv::norm(tan), off;
            if (ln < 1e-9) continue;
            Pt2 nrm(-tan.y / ln, tan.x / ln);
            if (edge_search(gray, p[i], nrm, 3.0, cfg.min_gradient, off)) out.push_back(p[i] + off * nrm);
        }
        return out;
    };
    std::vector<Pt2> fid;
    std::vector<std::pair<int, std::vector<int>>> parts;
    for (size_t i = 0; i < contours.size(); ++i) {
        if (hier[i][3] != -1) continue;
        double area = cv::contourArea(contours[i]);
        if (area >= cfg.min_blob_area_px) {
            std::vector<int> holes;
            for (int k = hier[i][2]; k != -1; k = hier[k][0]) holes.push_back(k);
            parts.push_back({static_cast<int>(i), holes});
        } else if (area > 30) {
            cv::Moments m = cv::moments(contours[i]);
            fid.emplace_back(m.m10 / m.m00, m.m01 / m.m00);
        }
    }
    std::map<std::string, std::map<std::string, Result>> out;
    if (fid.size() != 4) return out;
    auto sort_by_angle = [](std::vector<Pt2> v, double ysign) {
        Pt2 c(0, 0);
        for (const Pt2& p : v) c += p * 0.25;
        std::sort(v.begin(), v.end(), [&](Pt2 a, Pt2 b) {
            return std::atan2(ysign * (a.y - c.y), a.x - c.x) < std::atan2(ysign * (b.y - c.y), b.x - c.x);
        });
        return v;
    };
    std::vector<Pt2> fm = fiducials_mm;
    if (!fid_px_hint.empty()) {
        std::vector<Pt2> ordered;
        std::set<int> used;
        for (const Pt2& h : fid_px_hint) {
            int best = 0;
            for (int k = 1; k < 4; ++k)
                if (cv::norm(fid[k] - h) < cv::norm(fid[best] - h)) best = k;
            used.insert(best);
            ordered.push_back(fid[best]);
        }
        if (used.size() != 4) return out;
        fid = ordered;
    } else {
        fid = sort_by_angle(fid, 1.0);
        fm = sort_by_angle(fiducials_mm, -1.0);
    }
    cv::Mat Hm = plane_homography(fid, fm);
    const double mm_per_px = cv::norm(fm[1] - fm[0]) / cv::norm(fid[1] - fid[0]);
    const double sigma_pt = noise.edge_px * mm_per_px, curv = subpixel ? std::pow(cfg.edge_blur_px * mm_per_px, 2) : 0.0;
    for (const auto& pr : parts) {
        const Part* part = nullptr;
        for (const Part& p : cad)
            if (!part && p.holes.size() == pr.second.size()) part = &p;
        if (!part) continue;
        std::vector<Pt2> op = pixels_to_plane(refine(contours[pr.first]), Hm);
        std::vector<cv::Point2f> opf(op.begin(), op.end());
        cv::RotatedRect rect = cv::minAreaRect(opf);
        double a = rad(rect.angle), w = rect.size.width, h = rect.size.height;
        Pt2 ax0(std::cos(a), std::sin(a)), ax1(-std::sin(a), std::cos(a));
        if (h > w) { std::swap(ax0, ax1); std::swap(w, h); }
        const double mrg = 3.0;
        std::map<std::string, std::vector<Pt2>> sides;
        for (const Pt2& p : op) {
            Pt2 rel = p - Pt2(rect.center.x, rect.center.y);
            double u = rel.dot(ax0), v = rel.dot(ax1);
            if (v > h / 2 - 1.0 && std::abs(u) < w / 2 - mrg) sides["long+"].push_back(p);
            if (v < -h / 2 + 1.0 && std::abs(u) < w / 2 - mrg) sides["long-"].push_back(p);
            if (u > w / 2 - 1.0 && std::abs(v) < h / 2 - mrg) sides["short+"].push_back(p);
            if (u < -w / 2 + 1.0 && std::abs(v) < h / 2 - mrg) sides["short-"].push_back(p);
        }
        std::vector<std::vector<Pt2>> circles;
        for (int k : pr.second) circles.push_back(pixels_to_plane(refine(contours[k]), Hm));
        std::stable_sort(circles.begin(), circles.end(), [](const std::vector<Pt2>& p, const std::vector<Pt2>& q) {
            return cv::contourArea(std::vector<cv::Point2f>(p.begin(), p.end())) >
                   cv::contourArea(std::vector<cv::Point2f>(q.begin(), q.end()));
        });
        std::map<std::string, Result> res;
        auto put = [&](const std::string& id, const std::string& kind, const std::vector<std::vector<Pt2>>& groups) {
            Measured m = measure_value(kind, groups, th, curv);
            Result r{id, m.value, "mm", NaN, m.status, m.reason};
            if (std::isfinite(m.value)) {
                double u_plane = evidence.given ? m.value * evidence.bound / (evidence.standoff * std::sqrt(3.0)) : 0.0;
                r.u = std::sqrt(std::pow(std::max(sigma_pt, m.rms) * m.ufit, 2) + std::pow(m.value * noise.scale_rel, 2) +
                                u_plane * u_plane);
            }
            r = check_uncertainty(r, th);
            if (r.status == ACCEPT && !evidence.given) { r.status = DIFFERENT; r.reason = NO_PLANE_EVIDENCE; }
            res[id] = r;
        };
        if (part->name == "plate_A" && circles.size() == 2) {
            put("length", "edge_distance", {sides["short-"], sides["short+"]});
            put("width", "edge_distance", {sides["long-"], sides["long+"]});
            put("H1_diameter", "hole_diameter", {circles[0]});
            put("H2_diameter", "hole_diameter", {circles[1]});
            double c0 = measure_value("hole_to_edge", {circles[0], sides["long-"]}, th, curv).value;
            double c1 = measure_value("hole_to_edge", {circles[0], sides["long+"]}, th, curv).value;
            put("H1_to_edge0", "hole_to_edge", {circles[0], sides[c0 <= c1 ? "long-" : "long+"]});
            put("H1_H2_distance", "hole_distance", {circles[0], circles[1]});
        } else if (circles.size() == 1) {
            put("H1_diameter", "hole_diameter", {circles[0]});
        }
        out[part->name] = res;
    }
    return out;
}

// The baseline with evidence of the plane from a second calibrated view. Each
// view has its own homography from the same fiducials. A feature in the
// fiducial plane has the same size in both. A feature off the plane does not
// (parallax). The value is from view a; it is accepted only if view b agrees.
// Agreement is evidence, not proof: two views with the same obliquity can
// agree on a part that is off the plane.
BaselineResults baseline_two_view(const Camera& cam_a, const Camera& cam_b, const std::vector<Pt2>& fiducials_mm,
                                  const std::vector<Part>& cad, const Noise& noise, const Thresholds& th,
                                  const InspectConfig& cfg) {
    std::vector<Pt2> ha, hb;
    for (const Pt2& f : fiducials_mm) {
        ha.push_back(cam_a.project({f.x, f.y, 0}));
        hb.push_back(cam_b.project({f.x, f.y, 0}));
    }
    PlaneEvidence seen;                                 // evidence comes from the comparison below
    seen.given = true;
    seen.bound = 0;
    BaselineResults a = baseline_inspect(cam_a.gray, fiducials_mm, cad, noise, th, cfg, true, ha, seen);
    BaselineResults b = baseline_inspect(cam_b.gray, fiducials_mm, cad, noise, th, cfg, true, hb, seen);
    for (auto& pa : a) {
        std::string off_feature, off_reason;
        for (auto& fa : pa.second) {
            Result& r = fa.second;
            if (r.status != ACCEPT) continue;
            auto pb = b.find(pa.first);
            bool have = pb != b.end() && pb->second.count(fa.first) && std::isfinite(pb->second[fa.first].value);
            if (!have) {
                r.status = DIFFERENT;
                r.reason = "the feature was not measured in the second view; " + NO_PLANE_EVIDENCE;
                continue;
            }
            const Result& other = pb->second[fa.first];
            double diff = std::abs(r.value - other.value);
            double limit = std::max(cfg.max_view_spread, cfg.view_spread_sigmas * std::hypot(r.u, other.u));
            if (diff > limit) {
                r.status = DIFFERENT;
                std::string head = fmt("two views differ by %.3f mm, limit %.3f", diff, limit);
                r.reason = head + ": the feature is not in the fiducial plane";
                if (off_feature.empty()) { off_feature = fa.first; off_reason = head; }
            } else {
                r.reason = fmt("ok; a second view agrees within %.3f mm", diff);
            }
        }
        // A part is rigid: if one of its features shows that it is off the plane, no feature
        // of that part is accepted. A small feature alone cannot show it.
        if (!off_feature.empty())
            for (auto& fa : pa.second)
                if (fa.second.status == ACCEPT) {
                    fa.second.status = DIFFERENT;
                    fa.second.reason = "the part is not in the fiducial plane (feature " + off_feature + ": " + off_reason + ")";
                }
    }
    return a;
}

// ---------------------------------------------------------------------------
// command line: run both methods on the same captures and compare
// ---------------------------------------------------------------------------

static M33 read_m33(const cv::FileNode& n) {
    M33 m;
    int i = 0;
    for (const auto& row : n) {
        int j = 0;
        for (const auto& e : row) m(i, j++) = static_cast<double>(e);
        ++i;
    }
    return m;
}

static V3 read_v3(const cv::FileNode& n) {
    return {static_cast<double>(n[0]), static_cast<double>(n[1]), static_cast<double>(n[2])};
}

static std::vector<Part> read_cad(const cv::FileNode& cad) {
    std::vector<Part> parts;
    for (const auto& pn : cad) {
        Part p;
        p.name = pn.name();
        for (const auto& q : pn["outline"]) p.outline.emplace_back(static_cast<double>(q[0]), static_cast<double>(q[1]));
        for (const auto& h : pn["holes"])
            p.holes.push_back({static_cast<std::string>(h["id"]),
                               Pt2(static_cast<double>(h["center"][0]), static_cast<double>(h["center"][1])),
                               static_cast<double>(h["diameter"])});
        for (const auto& f : pn["features"]) {
            Feature ft;
            ft.id = static_cast<std::string>(f["id"]);
            ft.kind = static_cast<std::string>(f["kind"]);
            ft.nominal = static_cast<double>(f["nominal"]);
            ft.tol = static_cast<double>(f["tol"]);
            if (ft.kind == "hole_diameter") ft.a = "hole:" + static_cast<std::string>(f["hole"]);
            if (ft.kind == "edge_distance") {
                ft.a = "edge" + std::to_string(static_cast<int>(f["edges"][0]));
                ft.b = "edge" + std::to_string(static_cast<int>(f["edges"][1]));
            }
            if (ft.kind == "hole_to_edge") {
                const int e = static_cast<int>(f["edge"]), ne = static_cast<int>(p.outline.size());
                ft.a = "hole:" + static_cast<std::string>(f["hole"]);
                ft.b = "edge" + std::to_string(e);
                ft.c = "edge" + std::to_string((e - 1 + ne) % ne);
                ft.d = "edge" + std::to_string((e + 1) % ne);
            }
            if (ft.kind == "hole_distance") {
                ft.a = "hole:" + static_cast<std::string>(f["holes"][0]);
                ft.b = "hole:" + static_cast<std::string>(f["holes"][1]);
            }
            p.features.push_back(ft);
        }
        parts.push_back(p);
    }
    std::sort(parts.begin(), parts.end(), [](const Part& a, const Part& b) { return a.name < b.name; });
    return parts;
}

static std::vector<Camera> load_cameras(const cv::FileNode& scene, const std::string& folder) {
    std::vector<Camera> cams;
    for (const auto& v : scene["views"]) {
        cv::Mat img = cv::imread(folder + "/" + static_cast<std::string>(v["image"]), cv::IMREAD_UNCHANGED);
        cams.emplace_back(read_m33(v["K"]), read_m33(v["R"]), read_v3(v["t"]), to_gray(img));
    }
    return cams;
}

// Failure cases: cover regions of a part with a patch of the part's own grey
// (tape over a hole). Uses the true pose of the synthetic scene.
static std::vector<Camera> paint_occluders(const std::vector<Camera>& cams, const cv::FileNode& scene,
                                           const cv::FileNode& patches_by_part) {
    std::vector<Camera> out;
    for (const Camera& c : cams) {
        cv::Mat1f g = c.gray.clone();
        for (const auto& pn : patches_by_part) {
            M33 R = read_m33(scene["true_pose"][pn.name()]["R"]);
            V3 t = read_v3(scene["true_pose"][pn.name()]["t"]);
            for (const auto& pa : pn) {
                double h = static_cast<double>(pa["size"]) / 2.0;
                double cx = static_cast<double>(pa["center"][0]), cy = static_cast<double>(pa["center"][1]);
                std::vector<cv::Point> quad;
                for (const Pt2& q : {Pt2(cx - h, cy - h), Pt2(cx + h, cy - h), Pt2(cx + h, cy + h), Pt2(cx - h, cy + h)}) {
                    Pt2 p = c.project(R * V3(q.x, q.y, 0) + t);
                    quad.emplace_back(cvRound(p.x), cvRound(p.y));
                }
                cv::fillPoly(g, std::vector<std::vector<cv::Point>>{quad}, cv::Scalar(205.0));
            }
        }
        out.emplace_back(c.K, c.R, c.t, g);
    }
    return out;
}

static std::string fmt_result(const Result& r) {
    std::string val = std::isfinite(r.value) ? fmt("%.3f", r.value) : "n/a";
    std::string unc = std::isfinite(r.u) ? fmt("%.4f", r.u) : "n/a";
    return val + " +/- " + unc + " mm | " + r.status + " | " + r.reason;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("usage: cad_inspect fixtures/cad/inspection.json [results.json] [--bench N] [--scene NAME]\n");
        return 2;
    }
    const std::string path = argv[1];
    int bench_n = -1;
    std::string only_scene, out_json;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--bench" && i + 1 < argc) bench_n = std::atoi(argv[++i]);
        else if (a == "--scene" && i + 1 < argc) only_scene = argv[++i];
        else out_json = a;
    }
    cv::FileStorage fx(path, cv::FileStorage::READ | cv::FileStorage::FORMAT_JSON);
    if (!fx.isOpened()) { std::printf("cannot open %s\n", path.c_str()); return 2; }
    const std::string folder = path.substr(0, path.find_last_of('/'));
    const Thresholds th;
    const InspectConfig cfg;
    Noise noise;
    noise.calib_rel = noise.scale_rel = static_cast<double>(fx["calibration_rel_uncertainty"]);
    const std::vector<Part> cad = read_cad(fx["cad"]);
    // real captures have no synthetic reference and no true pose: those columns are then "n/a"
    cv::FileNode truth = fx["reference_synthetic"];
    const bool has_truth = !truth.empty();
    const double limit = fx["accuracy_limit_mm"].empty() ? 0.05 : static_cast<double>(fx["accuracy_limit_mm"]);
    const int base_view = static_cast<int>(fx["baseline_view"]);
    std::vector<Pt2> fiducials;
    for (const auto& f : fx["fiducials_mm"]) fiducials.emplace_back(static_cast<double>(f[0]), static_cast<double>(f[1]));
    struct Rec { std::string key; double value; std::string status; };
    std::vector<Rec> results;
    std::vector<std::pair<std::string, double>> timing;
    auto keep = [&](const std::string& key, const Result& r) { results.push_back({key, r.value, r.status}); };
    int failed = 0;
    bool first = true;
    auto seconds = [](std::chrono::steady_clock::time_point t0) {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    };
    if (bench_n >= 0) {
        // Timing mode: load one scene once, run the inspection 1 + N times, print one JSON line.
        const std::string sname = only_scene.empty() ? static_cast<std::string>(fx["scene_order"][0]) : only_scene;
        auto t0 = std::chrono::steady_clock::now();
        std::vector<Camera> cams = load_cameras(fx["scenes"][sname], folder);
        double load_s = seconds(t0), err = 0;
        std::vector<double> runs;
        std::vector<FeatureResult> feats;
        for (int i = 0; i <= bench_n; ++i) {
            std::vector<PoseResult> poses;
            feats.clear();
            t0 = std::chrono::steady_clock::now();
            inspect(cams, cad, noise, th, cfg, poses, feats);
            runs.push_back(seconds(t0));
        }
        std::string vals;
        for (size_t i = 0; i < feats.size(); ++i) {
            const FeatureResult& fr = feats[i];
            if (has_truth) err = std::max(err, std::abs(fr.as_built.value - static_cast<double>(truth[fr.part][fr.feature])));
            if (std::isfinite(fr.as_built.value))
                vals += fmt("%s\"%s.%s\": %.9f", vals.empty() ? "" : ", ", fr.part.c_str(), fr.feature.c_str(), fr.as_built.value);
        }
        std::string warm;
        for (size_t i = 1; i < runs.size(); ++i) warm += fmt("%s%.6f", i > 1 ? ", " : "", runs[i]);
        std::printf("{\"backend\": {\"backend\": \"c++\", \"platform\": \"cpu\"}, \"load_s\": %.6f, \"first_run_s\": %.6f, "
                    "\"warm_runs_s\": [%s], \"max_abs_error_mm\": %s, \"values\": {%s}, \"ops\": {}}\n",
                    load_s, runs[0], warm.c_str(), has_truth ? fmt("%.9f", err).c_str() : "null", vals.c_str());
        return 0;
    }
    for (const auto& sn : fx["scene_order"]) {
        const std::string sname = static_cast<std::string>(sn);
        if (!only_scene.empty() && sname != only_scene) continue;
        cv::FileNode scene = fx["scenes"][sname];
        std::vector<Camera> cams = load_cameras(scene, folder);
        std::vector<PoseResult> poses;
        std::vector<FeatureResult> feats;
        auto t0 = std::chrono::steady_clock::now();
        inspect(cams, cad, noise, th, cfg, poses, feats);
        double t_cad = seconds(t0);
        const bool has_pose = !scene["true_pose"].empty();
        for (const PoseResult& p : poses) {
            std::string perr = "pose error n/a";
            if (has_pose && p.valid)
                perr = fmt("rotation error %.2f deg | position error %.2f mm",
                           rotation_angle_deg(read_m33(scene["true_pose"][p.part]["R"]), p.R),
                           cv::norm(p.t - read_v3(scene["true_pose"][p.part]["t"])));
            std::printf("%s.pose.%s | views %d | score %.2f | edge RMS %.2f px | %s | runner-up %.2f at %.0f deg | "
                        "view agreement %.3f mm | %s | %s\n",
                        sname.c_str(), p.part.c_str(), p.views, p.score, p.rms_px, perr.c_str(), p.runner_up_score,
                        p.runner_up_angle_deg, p.plane_rms_mm, p.status.c_str(), p.reason.c_str());
        }
        for (const FeatureResult& fr : feats) {
            keep(sname + ".cad." + fr.part + "." + fr.feature, fr.as_built);
            std::printf("%s.cad.%s.%s = %s\n", sname.c_str(), fr.part.c_str(), fr.feature.c_str(), fmt_result(fr.as_built).c_str());
            std::string tail = "reference n/a";
            if (has_truth) {
                double ref = static_cast<double>(truth[fr.part][fr.feature]), err = fr.as_built.value - ref;
                bool ok = fr.as_built.status == ACCEPT && std::isfinite(err) && std::abs(err) <= limit;
                failed += ok ? 0 : 1;
                tail = fmt("reference %.3f | error %+.3f | %s %.2f", ref, err, ok ? "WITHIN" : "OUTSIDE", limit);
            }
            std::printf("%s.cad.%s.%s.report | nominal %.3f | deviation %+.3f | tol %.2f | %s | views %d | spread %.3f | %s\n",
                        sname.c_str(), fr.part.c_str(), fr.feature.c_str(), fr.nominal, fr.deviation, fr.tol,
                        fr.decision.c_str(), fr.views_used, fr.view_spread, tail.c_str());
        }
        // baseline 1: one view, no evidence of the plane. baseline 2: a second view gives the evidence.
        const Camera& cam0 = cams[base_view];
        BaselineResults one = baseline_inspect(cam0.gray, fiducials, cad, noise, th, cfg, true);
        BaselineResults raw = baseline_inspect(cam0.gray, fiducials, cad, noise, th, cfg, false);
        t0 = std::chrono::steady_clock::now();
        BaselineResults two = baseline_two_view(cam0, cams[static_cast<int>(fx["baseline_check_view"])], fiducials, cad, noise, th, cfg);
        double t_base = seconds(t0);
        for (int pass = 0; pass < 2; ++pass) {
            const std::string tag = pass == 0 ? "baseline1" : "baseline2";
            for (const auto& pb : pass == 0 ? one : two)
                for (const auto& fb : pb.second) {
                    keep(sname + "." + tag + "." + pb.first + "." + fb.first, fb.second);
                    std::printf("%s.%s.%s.%s = %s\n", sname.c_str(), tag.c_str(), pb.first.c_str(), fb.first.c_str(),
                                fmt_result(fb.second).c_str());
                    if (!has_truth || pass == 0) continue;
                    double ref = static_cast<double>(truth[pb.first][fb.first]);
                    std::printf("%s.%s.%s.%s.report | reference %.3f | error %+.3f | error without sub-pixel edges %+.3f\n",
                                sname.c_str(), tag.c_str(), pb.first.c_str(), fb.first.c_str(), ref, fb.second.value - ref,
                                raw[pb.first][fb.first].value - ref);
                }
        }
        timing.push_back({sname + ".cad", t_cad});
        timing.push_back({sname + ".baseline", t_base});
        std::fprintf(stderr, "timing | %s | CAD-guided %.2f s (%d views) | baseline %.3f s (2 views) | this machine, "
                             "not the target hardware\n", sname.c_str(), t_cad, static_cast<int>(cams.size()), t_base);
        const bool run_cases = first && has_pose && !fx["occluders"].empty();
        first = false;
        if (run_cases) {                                 // failure cases on the same captures
            std::vector<std::string> cases;
            for (const auto& cn : fx["occluders"]) cases.push_back(cn.name());
            std::sort(cases.begin(), cases.end());
            for (const std::string& cs : cases) {
                std::vector<PoseResult> poses2;
                std::vector<FeatureResult> feats2;
                inspect(paint_occluders(cams, scene, fx["occluders"][cs]), cad, noise, th, cfg, poses2, feats2);
                for (const PoseResult& p : poses2)
                    if (p.part == "plate_A")
                        std::printf("FAIL_%s.pose | score %.2f | runner-up %.2f at %.0f deg | %s | %s\n", cs.c_str(),
                                    p.score, p.runner_up_score, p.runner_up_angle_deg, p.status.c_str(), p.reason.c_str());
                for (const FeatureResult& fr : feats2)
                    if (fr.part == "plate_A") {
                        keep("FAIL_" + cs + "." + fr.part + "." + fr.feature, fr.as_built);
                        std::printf("FAIL_%s.%s = %s\n", cs.c_str(), fr.feature.c_str(), fmt_result(fr.as_built).c_str());
                    }
            }
        }
    }
    if (only_scene.empty()) {
        // unit cases for the CAD measurement functions, from the fixture file
        for (const auto& c : fx["edge_cases"]) {
            std::vector<std::vector<Pt2>> groups;
            for (const auto& g : c["groups"]) {
                std::vector<Pt2> pts;
                for (const auto& q : g) pts.emplace_back(static_cast<double>(q[0]), static_cast<double>(q[1]));
                groups.push_back(pts);
            }
            Measured m = measure_value(static_cast<std::string>(c["kind"]), groups, th);
            const std::string name = static_cast<std::string>(c["name"]);
            Result r{name, m.value, "mm", NaN, m.status, m.reason};
            keep("edge_case." + name, r);
            std::printf("edge_case.%s = %s\n", name.c_str(), fmt_result(r).c_str());
        }
        // the decision an operator relies on: each listed result must have the listed status,
        // and a result that is not accepted must never be compared as a number
        auto find = [&](const std::string& key) -> const Rec* {
            for (const Rec& r : results)
                if (r.key == key) return &r;
            return nullptr;
        };
        int wrong = 0;
        std::vector<std::string> keys;
        for (const auto& e : fx["expected_status"]) keys.push_back(e.name());
        std::sort(keys.begin(), keys.end());
        for (const std::string& key : keys) {
            const std::string exp = static_cast<std::string>(fx["expected_status"][key]);
            const Rec* got = find(key);
            const std::string st = got ? got->status : "MISSING";
            bool ok = exp == "NOT_ACCEPT" ? (st != ACCEPT && st != "MISSING")
                                          : (st == exp && (exp != ACCEPT || std::isfinite(got->value)));
            wrong += ok ? 0 : 1;
            std::printf("status_check.%s | expected %s | got %s | %s\n", key.c_str(), exp.c_str(), st.c_str(), ok ? "MATCH" : "MISMATCH");
        }
        keys.clear();
        for (const auto& e : fx["expected_value"]) keys.push_back(e.name());
        std::sort(keys.begin(), keys.end());
        const double vtol = fx["expected_tolerance_mm"].empty() ? 0.001 : static_cast<double>(fx["expected_tolerance_mm"]);
        for (const std::string& key : keys) {
            const double exp = static_cast<double>(fx["expected_value"][key]);
            const Rec* got = find(key);
            bool ok = got && std::isfinite(got->value) && std::abs(got->value - exp) <= vtol;
            wrong += ok ? 0 : 1;
            std::printf("value_check.%s | expected %.3f | got %s | %s\n", key.c_str(), exp,
                        got && std::isfinite(got->value) ? fmt("%.3f", got->value).c_str() : "n/a", ok ? "MATCH" : "MISMATCH");
        }
        std::printf("summary | %d status or value checks failed\n", wrong);
        failed += wrong;
    }
    if (has_truth)
        std::printf("summary | %d failures in total (CAD-guided features outside %.2f mm of the synthetic reference or "
                    "not accepted, plus status and value checks)\n", failed, limit);
    else
        std::printf("summary | no reference values in the fixture file; accuracy is not evaluated\n");
    if (!out_json.empty()) {
        std::ofstream f(out_json);
        f << "{\n \"results\": {\n";
        for (size_t i = 0; i < results.size(); ++i)
            f << fmt("  \"%s\": {\"value\": %s, \"status\": \"%s\"}%s\n", results[i].key.c_str(),
                     std::isfinite(results[i].value) ? fmt("%.9f", results[i].value).c_str() : "null",
                     results[i].status.c_str(), i + 1 < results.size() ? "," : "");
        f << " },\n \"timing_s\": {\n";
        for (size_t i = 0; i < timing.size(); ++i)
            f << fmt("  \"%s\": %.4f%s\n", timing[i].first.c_str(), timing[i].second, i + 1 < timing.size() ? "," : "");
        f << " }\n}\n";
    }
    return failed ? 1 : 0;
}
