#!/usr/bin/env python3
"""Records the actual hardware and dependency versions of this host:
CPU, memory, OS, compiler, Python, NumPy, OpenCV (Python and C++), Lean,
mathlib, JAX, and the accelerator that JAX finds (type, count, memory).

  python3 tools/record_environment.py --label my-host          writes env/records/my-host.json
  python3 tools/record_environment.py --label tpu-vm --tpu-type "<type from your cloud console>"

The accelerator fields come from the JAX runtime on THIS host. If the runtime
does not report something (some devices do not report memory), the field is
null: fill it with --tpu-type / --tpu-memory-gb from your cloud console, and
the record marks those values as entered by hand.
"""
import argparse
import datetime
import json
import os
import platform
import subprocess
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=30, cwd=ROOT).stdout.strip() or None
    except Exception:
        return None


def version(mod):
    try:
        return __import__(mod).__version__
    except Exception:
        return None


def accelerator():
    try:
        import jax
    except Exception:
        return {"jax_installed": False, "platform": None, "note": "JAX is not installed; the core pipeline does not need it"}
    devs = jax.devices()
    mem = None
    try:
        mem = devs[0].memory_stats()
    except Exception:
        mem = None
    return {"jax_installed": True, "platform": devs[0].platform, "device_kind": str(devs[0].device_kind),
            "device_count": len(devs), "memory_stats_from_runtime": mem,
            "is_accelerator": devs[0].platform != "cpu"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default=platform.node())
    ap.add_argument("--tpu-type", help="accelerator type from your cloud console, if the runtime does not report it")
    ap.add_argument("--tpu-memory-gb", type=float)
    ap.add_argument("--runtime", help="name and version of the TPU runtime or VM image")
    ap.add_argument("--no-write", action="store_true", help="print only")
    a = ap.parse_args()
    mem_kb = sh("grep MemTotal /proc/meminfo | awk '{print $2}'")
    rec = {
        "label": a.label,
        "recorded_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_revision": sh("git rev-parse HEAD"),
        "host": {"cpu_model": sh("grep -m1 'model name' /proc/cpuinfo | cut -d: -f2-"), "cpu_count": os.cpu_count(),
                 "memory_gb": round(int(mem_kb) / 1048576, 1) if mem_kb else None,
                 "os": sh(". /etc/os-release && echo \"$PRETTY_NAME\""), "kernel": platform.release(),
                 "machine": platform.machine()},
        "versions": {"python": platform.python_version(), "numpy": version("numpy"), "opencv_python": version("cv2"),
                     "gxx": sh("g++ --version | head -1"),
                     "opencv_cpp": sh("pkg-config --modversion opencv4") or sh("dpkg-query -W -f='${Version}' libopencv-core-dev"),
                     "lean": sh("cd lean && (lean --version || ~/.elan/bin/lean --version) 2>/dev/null | head -1"),
                     "mathlib_revision": sh("grep -B8 '\"name\": \"mathlib\"' lean/lake-manifest.json | grep '\"rev\"' | tr -d ' \",' | cut -d: -f2"),
                     "jax": version("jax"), "jaxlib": version("jaxlib")},
        "accelerator": accelerator(),
        "entered_by_hand": {"tpu_type": a.tpu_type, "tpu_memory_gb": a.tpu_memory_gb, "runtime": a.runtime},
    }
    print(json.dumps(rec, indent=1))
    if not a.no_write:
        out = os.path.join(ROOT, "env", "records", f"{a.label}.json")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "w") as f:
            json.dump(rec, f, indent=1)
            f.write("\n")
        print("wrote", os.path.normpath(out), file=sys.stderr)


if __name__ == "__main__":
    main()
