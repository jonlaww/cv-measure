#!/usr/bin/env python3
"""Compares the CAD-guided inspection values of the two implementations with
each other and with the stored expected values. Exit code 1 on a difference
larger than the limit in the fixture file."""
import json
import sys

py, cpp, expected, fixture = (json.load(open(p)) for p in sys.argv[1:5])
limit = fixture["cross_language_limit_mm"]
a, b, e = py["values"], cpp["values"], expected["values"]
bad = 0
if set(a) != set(b) or set(a) != set(e):
    print("the three result files do not have the same features")
    bad += 1
else:
    d_lang = max(abs(a[k] - b[k]) for k in a)
    d_exp = max(max(abs(a[k] - e[k]), abs(b[k] - e[k])) for k in a)
    print(f"values compared: {len(a)}")
    print(f"largest Python - C++ difference: {d_lang:.2e} mm (limit {limit})")
    print(f"largest difference from tests/expected_cad_values.json: {d_exp:.2e} mm (limit {limit})")
    bad += (d_lang > limit) + (d_exp > limit)
sys.exit(1 if bad else 0)
