#!/usr/bin/env python3
"""CAD-guided inspection against the OpenCV baseline on real captures, with
independent reference dimensions and timing on the target hardware.

Reads fixtures/cad/physical_comparison.json. While a value is missing, the
result is PENDING. This is not an error.
Exit code: 0 = PENDING or both evaluated, 1 = the file cannot be read."""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
from cv_measure import ACCEPT, Result, Thresholds, accuracy_check  # noqa: E402


def main(path):
    with open(path) as f:
        d = json.load(f)
    tol = d["tolerance_mm"]
    th = Thresholds(max_accuracy_error=tol)
    keys = ("reference_mm", "u_reference_mm", "cad_mm", "u_cad_mm", "baseline_mm", "u_baseline_mm")
    missing = [f["name"] for f in d["features"] if any(f[k] is None for k in keys)]
    t = d["timing_s"]
    print(f"tolerance: {tol} mm   target hardware: {d['target_hardware']}   capture revision: {d['capture_revision']}")
    if missing or any(t[k] is None for k in ("cad_guided", "baseline", "views")) or d["target_hardware"] is None:
        print(f"features without all values: {', '.join(missing) if missing else 'none'}")
        print("METHOD COMPARISON ON REAL CAPTURES: PENDING")
        return 0
    fails = {"cad": 0, "baseline": 0}
    for f in d["features"]:
        row = [f"{f['name']}: reference {f['reference_mm']:.3f}"]
        for m in ("cad", "baseline"):
            r = accuracy_check(Result(f["name"], f[m + "_mm"], "mm", f["u_" + m + "_mm"]),
                               f["reference_mm"], f["u_reference_mm"], th)
            fails[m] += 0 if r.status == ACCEPT else 1
            row.append(f"{m} error {r.value:+.3f} mm ({'ok' if r.status == ACCEPT else 'outside'})")
        print(" | ".join(row))
    print(f"timing on {d['target_hardware']}: CAD-guided {t['cad_guided']} s ({t['views']} views), baseline {t['baseline']} s")
    for m, name in (("cad", "CAD-GUIDED"), ("baseline", "BASELINE")):
        print(f"{name}: " + ("MEETS TOLERANCE" if fails[m] == 0 else f"DOES NOT MEET TOLERANCE ({fails[m]} features)"))
    return 0


if __name__ == "__main__":
    default = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fixtures", "cad",
                           "physical_comparison.json")
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else default))
