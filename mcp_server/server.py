#!/usr/bin/env python3
"""MCP server for this repository.

MCP (Model Context Protocol) is a standard way for an AI agent or a script
(the "client") to call functions (the "tools") of another program (the
"server"). This server makes the measurement functions and the test programs
of this repository available as tools.

  python3 mcp_server/server.py                 stdio: the client starts this program and
                                               talks to it through its standard input and output
  python3 mcp_server/server.py --http          HTTP API at http://127.0.0.1:8765/mcp
  python3 mcp_server/server.py --http --port N

The HTTP server listens on 127.0.0.1 only (this machine). It has no
authentication. To reach it from another machine, use an SSH tunnel
(docs/GOOGLE_SETUP.md). Do not open the port to the internet.

Rule for each tool: a measurement is returned as value, units, standard
uncertainty u, decision status and reason. A client must read the status.
A value with a status that is not ACCEPT is not a measurement result.
"""
import argparse
import json
import math
import os
import subprocess
import sys
from typing import Any

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))

from mcp.server.mcpserver import MCPServer  # noqa: E402

server = MCPServer(
    "cv-measure",
    instructions="Computer vision measurement tools. Each measurement has a decision status: ACCEPT, "
                 "REPEAT_CAPTURE or COLLECT_DIFFERENT_DATA. Report the status and the reason with each value. "
                 "Do not report a value as a measurement result if its status is not ACCEPT.")


def _run(cmd, timeout=600):
    """Runs a program of the repository. Its output never goes to this server's standard output."""
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout)
    return p.returncode, p.stdout, p.stderr


def _num(x):
    """JSON has no NaN: a value that is not finite becomes null (None)."""
    return float(x) if isinstance(x, (int, float)) and math.isfinite(x) else None


def _result(r):
    return {"name": r.name, "value": _num(r.value), "units": r.units, "u": _num(r.u),
            "status": r.status, "reason": r.reason, "worst_case_bound": _num(r.bound)}


@server.tool()
def revision() -> dict[str, Any]:
    """Git revision of the repository that this server runs from, and whether the files have local changes."""
    code, rev, _ = _run(["git", "rev-parse", "HEAD"])
    _, dirty, _ = _run(["git", "status", "--porcelain", "--untracked-files=no"])
    _, url, _ = _run(["git", "config", "--get", "remote.origin.url"])
    return {"revision": rev.strip() if code == 0 else None, "local_changes": bool(dirty.strip()),
            "remote": url.strip() or None, "repository_root": ROOT}


@server.tool()
def environment() -> dict[str, Any]:
    """Software versions on this host and the accelerators that JAX and PyTorch find (TPU, GPU, MPS, or none).
    Accelerator probes run in separate child processes; the core pipeline does not need them."""
    import importlib.metadata
    import cv2
    import numpy

    def _ver(pkg):
        try:
            return importlib.metadata.version(pkg)
        except Exception:
            return None

    code, out, err = _run([sys.executable, "-c",
                           "import sys, json; sys.path.insert(0, 'tools'); import record_environment as r; "
                           "print(json.dumps(r.accelerator(), default=str))"], timeout=120)
    acc = json.loads(out.strip().splitlines()[-1]) if code == 0 and out.strip() else {"error": err[-500:]}
    return {"python": sys.version.split()[0], "numpy": numpy.__version__, "opencv_python": cv2.__version__,
            "jax": _ver("jax"), "torch": _ver("torch"), "torch_tpu": _ver("torch-tpu") or _ver("torch_tpu"),
            "accelerator": acc}


@server.tool()
def run_numerical_checks() -> dict[str, Any]:
    """Runs the Python measurement library on the shared fixtures (tests T0 to T7) and compares each
    output line with tests/expected_output.txt. Takes some seconds. pass = true only if all lines match."""
    code, out, err = _run([sys.executable, "python/cv_measure.py", "fixtures/measurements.json"])
    got = out.splitlines()
    with open(os.path.join(ROOT, "tests", "expected_output.txt")) as f:
        exp = f.read().splitlines()
    diff = [{"line": i + 1, "expected": e, "got": g} for i, (e, g) in enumerate(zip(exp, got)) if e != g]
    ok = code == 0 and len(got) == len(exp) and not diff
    return {"pass": ok, "exit_code": code, "lines": len(got), "expected_lines": len(exp),
            "lines_that_match": sum(1 for e, g in zip(exp, got) if e == g), "first_differences": diff[:5],
            "review_cases_summary": next((x for x in got if x.startswith("T7.summary")), None),
            "error_output": err[-500:] if code != 0 else None}


@server.tool()
def run_cad_inspection(scene: str = "flat", backend: str = "numpy", require_accelerator: bool = False) -> dict[str, Any]:
    """CAD-guided inspection (3PT-inspired) of one scene of the SYNTHETIC test captures in fixtures/cad
    (scene: "flat" or "raised"). backend "numpy" = CPU. backend "jax" = JAX (TPU/GPU/CPU). backend "torch" =
    PyTorch / TorchTPU (TPU/GPU/MPS/CPU). With require_accelerator the tool fails if no operation ran on a
    TPU, GPU or MPS accelerator. Returns each result (value in mm or null, status), a comparison with the
    stored expected results, and where each operation ran. Takes 5 to 60 seconds."""
    if backend not in ("numpy", "jax", "torch"):
        return {"pass": False, "error": 'backend must be "numpy", "jax", or "torch"'}
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    out_json, ops_json = "results/mcp_cad.json", "results/mcp_cad_ops.json"
    for p in (out_json, ops_json):
        if os.path.exists(os.path.join(ROOT, p)):
            os.remove(os.path.join(ROOT, p))
    cmd = [sys.executable, "python/cad_inspect.py", "fixtures/cad/inspection.json", out_json,
           "--scene", scene, "--accel", "none" if backend == "numpy" else backend, "--ops-report", ops_json]
    if require_accelerator:
        cmd.append("--require-accelerator")
    code, out, err = _run(cmd)
    if not os.path.exists(os.path.join(ROOT, out_json)):
        why = {3: "no operation ran on an accelerator", 4: f"{backend} is not installed"}.get(code, "the program failed")
        return {"pass": False, "exit_code": code, "error": why, "error_output": err[-800:]}
    with open(os.path.join(ROOT, out_json)) as f:
        res = json.load(f)["results"]
    with open(os.path.join(ROOT, "tests", "expected_cad_values.json")) as f:
        exp = json.load(f)["results"]
    with open(os.path.join(ROOT, "fixtures", "cad", "inspection.json")) as f:
        limit = json.load(f)["cross_language_limit_mm"]
    problems, worst = [], 0.0
    for k, r in res.items():
        e = exp.get(k)
        if e is None or r["status"] != e["status"] or (r["value"] is None) != (e["value"] is None):
            problems.append({"key": k, "got": r, "expected": e})
        elif r["value"] is not None:
            d = abs(r["value"] - e["value"])
            worst = max(worst, d)
            if not d <= limit:
                problems.append({"key": k, "got": r, "expected": e})
    ops = None
    if os.path.exists(os.path.join(ROOT, ops_json)):
        with open(os.path.join(ROOT, ops_json)) as f:
            ops = json.load(f)
    return {"pass": code == 0 and bool(res) and not problems, "exit_code": code, "scene": scene, "backend": backend,
            "captures": "synthetic (rendered); not a physical validation",
            "result_keys": len(res), "accepted": sum(1 for r in res.values() if r["status"] == "ACCEPT"),
            "largest_difference_from_expected_mm": worst, "limit_mm": limit, "problems": problems[:10],
            "results": res, "operations": ops,
            "timing": next((x for x in err.splitlines() if x.startswith("timing")), None)}


OPERATIONS = {
    "hole_to_segment_clearance": "center [x, y], radius, a [x, y], b [x, y]: exact clearance from a circular hole to "
                                 "the straight edge from a to b, with the end of the edge taken into account",
    "hole_to_edge_clearance": "hole_points [[x, y], ...], edge_points [[x, y], ...], sigma_point (default 0.01), "
                              "scale_rel (default 0.0002): clearance from measured points on the hole and on the edge",
    "fit_circle": "points [[x, y], ...], sigma_point (default 0.01): radius of the best circle (uncertainty from the fit covariance)",
    "fit_line": "points [[x, y], ...]: RMS distance of the points from the best line",
    "fit_plane": "points [[x, y, z], ...]: RMS distance of the points from the best plane",
    "region_area": "outer [[x, y], ...], holes [[[x, y], ...], ...], sigma_edge (default 0.01), scale_rel "
                   "(default 0.0002): area of a planar region with holes",
    "mesh_volume": "vertices [[x, y, z], ...], faces [[i, j, k], ...]: volume of ONE closed triangle mesh",
    "height_from_base_angle": "base, u_base, angle_deg, u_angle_deg: h = base * tan(angle)",
    "stereo_point": "P1, P2 (3 x 4 projection matrices), x1 [u, v], x2 [u, v] in pixels: depth of one matched point",
    "accuracy_check": "measured, u_measured, reference, u_reference: compare a result with an independent reference",
}


@server.tool()
def measure(operation: str, inputs: dict) -> dict[str, Any]:
    """One measurement with the error checker of the library. Lengths are in the unit of your inputs
    (millimetres in the examples); points must already be in physical units, not pixels (stereo_point excepted).
    Call with operation "list" to get the operations and their inputs. The answer has value, units,
    standard uncertainty u, status (ACCEPT, REPEAT_CAPTURE, COLLECT_DIFFERENT_DATA) and reason."""
    import numpy as np
    import cv_measure as cm
    th, noise = cm.Thresholds(), cm.Noise()
    if operation == "list" or operation not in OPERATIONS:
        return {"operations": OPERATIONS, "error": None if operation == "list" else f"unknown operation {operation}"}
    c = inputs
    try:
        if operation == "hole_to_segment_clearance":
            r = cm.hole_to_segment_clearance(c["center"], c["radius"], c["a"], c["b"])
        elif operation == "hole_to_edge_clearance":
            r = cm.hole_to_edge_clearance(c["hole_points"], c["edge_points"], c.get("sigma_point", 0.01),
                                          c.get("scale_rel", 0.0002), th)
        elif operation == "fit_circle":
            f = cm.fit_circle_2d(c["points"], th)
            u = c.get("sigma_point", 0.01) * math.sqrt(f.cov[2][2]) if f.cov is not None else math.nan
            r = cm.Result("radius", f.radius, "mm", u, f.status, f.reason)
        elif operation == "fit_line":
            f = cm.fit_line_2d(c["points"], th)
            r = cm.Result("line_fit_rms", f.rms, "mm", math.nan, f.status, f.reason)
        elif operation == "fit_plane":
            f = cm.fit_plane_3d(c["points"], th)
            r = cm.Result("plane_fit_rms", f.rms, "mm", math.nan, f.status, f.reason)
        elif operation == "region_area":
            r = cm.region_metrics(c["outer"], c.get("holes", []), c.get("sigma_edge", 0.01),
                                  c.get("scale_rel", 0.0002), th).area
        elif operation == "mesh_volume":
            r = cm.mesh_volume(c["vertices"], c["faces"])
        elif operation == "height_from_base_angle":
            r = cm.height_from_base_angle(c["base"], c["u_base"], c["angle_deg"], c["u_angle_deg"], th)
        elif operation == "stereo_point":
            r = cm.stereo_point(np.array(c["P1"], float), np.array(c["P2"], float), c["x1"], c["x2"], noise, th).z
        else:
            r = cm.accuracy_check(cm.Result("measured", c["measured"], "mm", c["u_measured"]),
                                  c["reference"], c["u_reference"], th)
    except KeyError as e:
        return {"status": cm.DIFFERENT, "value": None,
                "reason": f"input {e} is missing; inputs of {operation}: {OPERATIONS[operation]}"}
    except (TypeError, ValueError, IndexError) as e:
        return {"status": cm.DIFFERENT, "value": None, "reason": f"inputs not valid: {e}"}
    out = _result(r)
    if out["value"] is None and out["status"] == cm.ACCEPT:      # never ACCEPT without a finite value
        out["status"], out["reason"] = cm.DIFFERENT, "the result is not a finite number"
    out["operation"] = operation
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--http", action="store_true", help="HTTP API (Streamable HTTP transport) on 127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    if a.http:
        server.run("streamable-http", host="127.0.0.1", port=a.port)
    else:
        server.run("stdio")
