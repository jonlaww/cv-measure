#!/usr/bin/env python3
"""Physical measurement validation against independent reference measurements.

Reads fixtures/physical_plate_reference.json. While a reference or a measured
value is missing, the result is PENDING. This is not an error.

With all values present, each feature gets an independent accuracy check
(signed error = measured - reference) against the stated tolerance.
Exit code: 0 = PENDING or MEETS TOLERANCE, 1 = DOES NOT MEET TOLERANCE.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
from cv_measure import ACCEPT, Result, Thresholds, accuracy_check  # noqa: E402


def main(path):
    with open(path) as f:
        ref = json.load(f)
    tol = ref["tolerance_mm"]
    th = Thresholds(max_accuracy_error=tol)
    need = ("reference_mm", "u_reference_mm", "measured_mm", "u_measured_mm")
    missing = [f["name"] for f in ref["features"] if any(f[k] is None for k in need)]
    print(f"tolerance: {tol} mm")
    print(f"plate: {ref['plate_id']}   instrument: {ref['reference_instrument']}   "
          f"capture revision: {ref['capture_revision']}")
    if missing:
        print(f"features without reference or measured values: {', '.join(missing)}")
        print("PHYSICAL VALIDATION: PENDING")
        return 0
    worst = 0
    for f in ref["features"]:
        m = Result(f["name"], f["measured_mm"], "mm", f["u_measured_mm"])
        r = accuracy_check(m, f["reference_mm"], f["u_reference_mm"], th)
        note = ""
        if f["u_reference_mm"] > tol / 4:
            note = " | reference uncertainty is more than 1/4 of the tolerance"
        print(f"{f['name']}: measured {m.value:.3f}, reference {f['reference_mm']:.3f}, "
              f"signed error {r.value:+.3f} mm | {r.status} | {r.reason}{note}")
        worst += 0 if r.status == ACCEPT else 1
    print("PHYSICAL VALIDATION: " + ("MEETS TOLERANCE" if worst == 0 else "DOES NOT MEET TOLERANCE"))
    return 1 if worst else 0


if __name__ == "__main__":
    default = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fixtures",
                           "physical_plate_reference.json")
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else default))
