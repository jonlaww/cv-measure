#!/usr/bin/env python3
"""Compares the CAD-guided inspection results of the two implementations with
each other and with the stored expected results.

A result is a value AND a status. For each key in the three files:
  - the status must be the same in all three;
  - if the expected status is ACCEPT, each value must be a finite number and
    within the limit of the fixture file;
  - if the expected value is missing (null), the other values must be missing too.
A missing or not-a-number value never passes a numerical comparison.

Exit code 1 on any difference.  Usage: compare_cad.py python.json cpp.json expected.json fixture.json
"""
import json
import math
import sys


def finite(v):
    return isinstance(v, (int, float)) and math.isfinite(v)


def compare(py, cpp, expected, limit):
    """Returns a list of problems. Empty = the three files agree."""
    a, b, e = py["results"], cpp["results"], expected["results"]
    problems = []
    if set(a) != set(e) or set(b) != set(e):
        problems.append("the three files do not have the same keys: "
                        + ", ".join(sorted((set(a) ^ set(e)) | (set(b) ^ set(e)))[:5]))
        return problems, 0.0
    worst = 0.0
    for k in sorted(e):
        st = {a[k]["status"], b[k]["status"], e[k]["status"]}
        if len(st) != 1:
            problems.append(f"{k}: status python {a[k]['status']}, c++ {b[k]['status']}, expected {e[k]['status']}")
            continue
        vals = (a[k]["value"], b[k]["value"], e[k]["value"])
        if e[k]["status"] == "ACCEPT" and not all(finite(v) for v in vals):
            problems.append(f"{k}: ACCEPT without a finite value: {vals}")
        elif finite(e[k]["value"]):
            if not (finite(vals[0]) and finite(vals[1])):
                problems.append(f"{k}: expected {e[k]['value']:.6f}, got {vals[0]} and {vals[1]}")
            else:
                d = max(abs(vals[0] - vals[2]), abs(vals[1] - vals[2]), abs(vals[0] - vals[1]))
                worst = max(worst, d)
                if d > limit:
                    problems.append(f"{k}: values differ by {d:.3e} mm (limit {limit})")
        elif finite(vals[0]) or finite(vals[1]):
            problems.append(f"{k}: expected no value, got {vals[0]} and {vals[1]}")
    return problems, worst


if __name__ == "__main__":
    py, cpp, expected, fixture = (json.load(open(p)) for p in sys.argv[1:5])
    problems, worst = compare(py, cpp, expected, fixture["cross_language_limit_mm"])
    n = len(expected["results"])
    acc = sum(1 for r in expected["results"].values() if r["status"] == "ACCEPT")
    print(f"results compared: {n} ({acc} accepted, {n - acc} with an expected rejection status)")
    print(f"largest value difference between Python, C++ and the expected file: {worst:.2e} mm "
          f"(limit {fixture['cross_language_limit_mm']})")
    for p in problems:
        print("PROBLEM:", p)
    sys.exit(1 if problems else 0)
