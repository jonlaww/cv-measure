#!/usr/bin/env python3
"""Benchmark of identical captures across the configurations available on this host.

For each configuration it reports, separately:
  cold start      wall time of a NEW process from start to the first finished
                  inspection (program start, imports, image loading, and for
                  JAX the compilation of the two tensor operations)
  warm latency    median time of repeated inspections in one running process
  transfer        size of the captures; and the transfer time, if the
                  accelerator is remote and you give --transfer-cmd
  error           largest dimensional error against the SYNTHETIC reference.
                  The error against an independent physical reference is
                  pending (fixtures/cad/physical_comparison.json).

  python3 tools/benchmark.py --label my-host [--repeats 5] [--transfer-cmd "gsutil -m cp {files} gs://bucket/tmp/"]

Writes benchmarks/<label>.json.
"""
import argparse
import datetime
import json
import os
import statistics
import subprocess
import sys
import time

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
FIX = os.path.join("fixtures", "cad", "inspection.json")

# Context only. Not comparable: other task (zero-shot detection and 6-DoF pose
# in clutter), other data, other hardware. Source: Kalra et al., 3PT, CVPR 2026, section 4.2.
PUBLISHED_CONTEXT = {
    "3PT on BOP-Industrial, NVIDIA H100, average per scene": 30.5,
    "3PT bin picking, known class, 50 instances": 11.5,
    "3PT bin picking, known class, 5 instances": 1.6,
}


def run(cmd):
    t0 = time.perf_counter()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    except OSError as e:
        return None, time.perf_counter() - t0, [f"{cmd[0]} not found ({e.strerror})"]
    wall = time.perf_counter() - t0
    if p.returncode != 0:
        return None, wall, p.stderr.strip().splitlines()[-1:] or ["failed"]
    return json.loads(p.stdout.strip().splitlines()[-1]), wall, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--cold-runs", type=int, default=3)
    ap.add_argument("--transfer-cmd", help="command that sends the captures to the remote accelerator; {files} = the image files")
    a = ap.parse_args()
    py = sys.executable
    configs = {
        "cpp-cpu": [os.path.join("build", "cad_inspect"), FIX],
        "python-numpy-cpu": [py, os.path.join("python", "cad_inspect.py"), FIX, "--accel", "none"],
        "python-jax": [py, os.path.join("python", "cad_inspect.py"), FIX, "--accel", "jax"],
        "python-torch": [py, os.path.join("python", "cad_inspect.py"), FIX, "--accel", "torch"],
    }
    fx = json.load(open(os.path.join(ROOT, FIX)))
    scene = fx["scene_order"][0]
    files = [os.path.join(ROOT, "fixtures", "cad", v["image"]) for v in fx["scenes"][scene]["views"]]
    payload = sum(os.path.getsize(f) for f in files)
    transfer_s = None
    if a.transfer_cmd:
        t0 = time.perf_counter()
        subprocess.run(a.transfer_cmd.format(files=" ".join(files)), shell=True, check=True)
        transfer_s = time.perf_counter() - t0
    out = {"label": a.label, "recorded_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "git_revision": subprocess.run("git rev-parse HEAD", shell=True, capture_output=True, text=True, cwd=ROOT).stdout.strip(),
           "captures": {"scene": scene, "views": len(files), "payload_bytes": payload},
           "cloud_transfer_s": transfer_s,
           "cloud_transfer_note": None if a.transfer_cmd else "not applicable: all configurations ran on this host",
           "physical_reference_error_mm": None,
           "physical_reference_note": "PENDING: no independent physical reference exists",
           "published_context_s": PUBLISHED_CONTEXT, "configurations": {}}
    ref_values = None
    for name, cmd in configs.items():
        cold = []
        d, err = None, None
        for _ in range(a.cold_runs):                    # each one is a new process
            d, wall, err = run(cmd + ["--bench", "0"])
            if d is None:
                break
            cold.append(wall)
        if d is None:
            out["configurations"][name] = {"status": "NOT AVAILABLE", "reason": err[0]}
            continue
        d, _, _ = run(cmd + ["--bench", str(a.repeats)])
        if ref_values is None:
            ref_values = d["values"]
        diff = max(abs(d["values"][k] - ref_values[k]) for k in ref_values)
        dev = d["backend"]
        where = "CPU" if dev.get("platform", "cpu") == "cpu" else f"{dev['platform']} ({dev.get('device_kind')})"
        out["configurations"][name] = {
            "status": "ok", "tensor_operations_ran_on": where, "backend": dev,
            "cold_start_s": statistics.median(cold), "cold_start_runs_s": cold,
            "first_inspection_in_process_s": d["first_run_s"],
            "warm_latency_s": statistics.median(d["warm_runs_s"]), "warm_runs_s": d["warm_runs_s"],
            "image_load_s": d["load_s"],
            "max_abs_error_vs_synthetic_reference_mm": d["max_abs_error_mm"],
            "max_abs_difference_from_first_configuration_mm": diff,
            "operations": d.get("ops", {})}
    os.makedirs(os.path.join(ROOT, "benchmarks"), exist_ok=True)
    path = os.path.join(ROOT, "benchmarks", f"{a.label}.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
        f.write("\n")
    print(f"captures: scene '{scene}', {len(files)} views, {payload / 1e6:.2f} MB")
    print("configuration | tensor operations on | cold start (s) | warm latency (s) | max error vs synthetic reference (mm)")
    for name, c in out["configurations"].items():
        if c["status"] != "ok":
            print(f"{name} | {c['status']}: {c['reason']}")
        else:
            print(f"{name} | {c['tensor_operations_ran_on']} | {c['cold_start_s']:.2f} | {c['warm_latency_s']:.2f} | "
                  f"{c['max_abs_error_vs_synthetic_reference_mm']:.4f}")
    print(f"cloud transfer: {'%.2f s' % transfer_s if transfer_s is not None else 'not applicable (all on this host)'}")
    print("error against an independent physical reference: PENDING")
    print("wrote", os.path.relpath(path, ROOT))


if __name__ == "__main__":
    main()
