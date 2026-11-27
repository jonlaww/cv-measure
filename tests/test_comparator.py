#!/usr/bin/env python3
"""Self-test of tests/compare_cad.py: it must REJECT damaged result files.
Each case damages a copy of the expected results in one way."""
import copy
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare_cad import compare  # noqa: E402

exp = json.load(open(sys.argv[1]))
accepted = sorted(k for k, r in exp["results"].items() if r["status"] == "ACCEPT")
rejected = sorted(k for k, r in exp["results"].items() if r["status"] != "ACCEPT")
cases = {
    "unchanged files pass": (lambda d: None, False),
    "accepted value replaced by null": (lambda d: d["results"][accepted[0]].update(value=None), True),
    "accepted value replaced by NaN": (lambda d: d["results"][accepted[0]].update(value=float("nan")), True),
    "accepted value moved by 0.1 mm": (lambda d: d["results"][accepted[1]].update(value=d["results"][accepted[1]]["value"] + 0.1), True),
    "rejection status changed to ACCEPT": (lambda d: d["results"][rejected[0]].update(status="ACCEPT"), True),
    "rejection status changed to another status": (lambda d: d["results"][rejected[0]].update(
        status="REPEAT_CAPTURE" if exp["results"][rejected[0]]["status"] != "REPEAT_CAPTURE" else "COLLECT_DIFFERENT_DATA"), True),
    "one result removed": (lambda d: d["results"].pop(accepted[2]), True),
}
bad = 0
for name, (damage, must_fail) in cases.items():
    d = copy.deepcopy(exp)
    damage(d)
    problems, _ = compare(d, copy.deepcopy(exp), exp, 0.005)
    ok = bool(problems) == must_fail
    bad += 0 if ok else 1
    print(f"comparator self-test | {name} | {'detected' if problems else 'no problem found'} | {'OK' if ok else 'WRONG'}")
sys.exit(1 if bad else 0)
