#!/usr/bin/env python3
"""Records the actual hardware and dependency versions of this host:
CPU, memory, OS, compiler, Python, NumPy, OpenCV (Python and C++), Lean,
mathlib, JAX, PyTorch / TorchTPU, and the accelerators they find (type, count, memory).

  python3 tools/record_environment.py --label my-host          writes env/records/my-host.json
  python3 tools/record_environment.py --label tpu-vm --tpu-type "<type from your cloud console>"

Each accelerator runtime (JAX, PyTorch) is probed in its own child process so
single-process TPU device locks (libtpu) are always released cleanly. If a
runtime does not report something (some devices do not report memory), the
field is null: fill it with --tpu-type / --tpu-memory-gb from your cloud
console, and the record marks those values as entered by hand.
"""
import argparse
import datetime
import importlib.metadata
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


def version(mod, dist=None):
    try:
        v = getattr(__import__(mod), "__version__", None)
        if v:
            return v
    except Exception:
        pass
    for name in ([dist] if dist else []) + [mod, mod.replace("_", "-")]:
        try:
            return importlib.metadata.version(name)
        except Exception:
            pass
    return None


def _probe_subproc(code):
    try:
        p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60, cwd=ROOT)
        if p.returncode == 0 and p.stdout.strip():
            return json.loads(p.stdout.strip().splitlines()[-1])
    except Exception:
        pass
    return None


def _probe_jax():
    return _probe_subproc(
        "import json\n"
        "try:\n"
        "    import jax\n"
        "except Exception:\n"
        "    print(json.dumps({'installed': False})); raise SystemExit(0)\n"
        "devs = jax.devices()\n"
        "try: mem = devs[0].memory_stats()\n"
        "except Exception: mem = None\n"
        "print(json.dumps({'installed': True, 'platform': devs[0].platform, "
        "'device_kind': str(devs[0].device_kind), 'device_count': len(devs), "
        "'memory_stats_from_runtime': mem, 'is_accelerator': devs[0].platform != 'cpu'}, default=str))\n"
    ) or {"installed": False}


def _probe_torch():
    return _probe_subproc(
        "import sys, json; sys.path.insert(0, 'python')\n"
        "try:\n"
        "    import torch, accel\n"
        "except Exception:\n"
        "    print(json.dumps({'installed': False})); raise SystemExit(0)\n"
        "d = accel.probe_torch_device()\n"
        "print(json.dumps({'installed': True, 'platform': d['platform'], "
        "'device_kind': d['device_kind'], 'device_count': d['device_count'], "
        "'memory_stats_from_runtime': d['memory'], 'is_accelerator': d['is_accelerator'], "
        "'torch_tpu_version': d['torch_tpu_version'], 'torch_xla_version': d['torch_xla_version']}, default=str))\n"
    ) or {"installed": False}


def accelerator():
    j = _probe_jax()
    t = _probe_torch()
    jax_ok, torch_ok = bool(j.get("installed")), bool(t.get("installed"))
    if not jax_ok and not torch_ok:
        return {
            "jax_installed": False, "torch_installed": False, "platform": None,
            "jax": j, "torch": t,
            "note": "Neither JAX nor PyTorch is installed; the core pipeline does not need them",
        }
    # Prefer a framework that found a real accelerator; otherwise keep JAX-first backward compatibility.
    primary_name, primary = (
        ("jax", j) if j.get("is_accelerator") else
        ("torch", t) if t.get("is_accelerator") else
        ("jax", j) if jax_ok else ("torch", t)
    )
    return {
        "jax_installed": jax_ok,
        "torch_installed": torch_ok,
        "active_framework": primary_name,
        "platform": primary.get("platform"),
        "device_kind": primary.get("device_kind"),
        "device_count": primary.get("device_count"),
        "memory_stats_from_runtime": primary.get("memory_stats_from_runtime"),
        "is_accelerator": bool(primary.get("is_accelerator")),
        "jax": j,
        "torch": t,
    }


def _host_info():
    cpu = sh("grep -m1 'model name' /proc/cpuinfo | cut -d: -f2-")
    mem_kb = sh("grep MemTotal /proc/meminfo | awk '{print $2}'")
    mem_gb = round(int(mem_kb) / 1048576, 1) if mem_kb and mem_kb.isdigit() else None
    os_name = sh(". /etc/os-release 2>/dev/null && echo \"$PRETTY_NAME\"")
    if platform.system() == "Darwin":
        cpu = cpu or sh("sysctl -n machdep.cpu.brand_string")
        if mem_gb is None:
            mem_b = sh("sysctl -n hw.memsize")
            mem_gb = round(int(mem_b) / (1024 ** 3), 1) if mem_b and mem_b.isdigit() else None
        if not os_name:
            pn, pv = sh("sw_vers -productName"), sh("sw_vers -productVersion")
            os_name = f"{pn} {pv}".strip() if pn else platform.platform()
    return {
        "cpu_model": cpu,
        "cpu_count": os.cpu_count(),
        "memory_gb": mem_gb,
        "os": os_name or platform.platform(),
        "kernel": platform.release(),
        "machine": platform.machine(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default=platform.node())
    ap.add_argument("--tpu-type", help="accelerator type from your cloud console, if the runtime does not report it")
    ap.add_argument("--tpu-memory-gb", type=float)
    ap.add_argument("--runtime", help="name and version of the TPU runtime or VM image")
    ap.add_argument("--no-write", action="store_true", help="print only")
    a = ap.parse_args()
    rec = {
        "label": a.label,
        "recorded_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_revision": sh("git rev-parse HEAD"),
        "host": _host_info(),
        "versions": {
            "python": platform.python_version(),
            "numpy": version("numpy"),
            "opencv_python": version("cv2", "opencv-python-headless"),
            "gxx": sh("g++ --version | head -1"),
            "opencv_cpp": sh("pkg-config --modversion opencv4 2>/dev/null") or sh("dpkg-query -W -f='${Version}' libopencv-core-dev 2>/dev/null"),
            "lean": sh("cd lean && (lean --version || ~/.elan/bin/lean --version) 2>/dev/null | head -1"),
            "mathlib_revision": sh("grep -B8 '\"name\": \"mathlib\"' lean/lake-manifest.json | grep '\"rev\"' | tr -d ' \",' | cut -d: -f2"),
            "jax": version("jax"),
            "jaxlib": version("jaxlib"),
            "libtpu": version("libtpu"),
            "torch": version("torch"),
            "torch_tpu": version("torch_tpu", "torch-tpu"),
            "torch_xla": version("torch_xla", "torch-xla"),
        },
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
