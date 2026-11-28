#!/usr/bin/env python3
"""Connects a real MCP client to the server of this repository, lists the
tools and calls each one. Exit code 1 if a result is not the expected result.

  python3 mcp_server/client_check.py                      starts the server itself (stdio)
  python3 mcp_server/client_check.py --url http://127.0.0.1:8765/mcp
                                                          uses a server that runs already (HTTP API),
                                                          for example through an SSH tunnel to a VM
  --backend jax          the CAD inspection uses JAX on the device that JAX finds
  --require-accelerator  fail if no operation ran on a TPU or GPU
  --quick                do not run the CAD inspection
"""
import argparse
import asyncio
import json
import os
import sys

from mcp import Client, StdioServerParameters

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXPECTED_TOOLS = {"revision", "environment", "run_numerical_checks", "run_cad_inspection", "measure"}
BAD = []


def check(name, ok, text):
    print(f"{name} | {text} | {'OK' if ok else 'WRONG'}")
    if not ok:
        BAD.append(name)


def data(result):
    """The tool answer as a dict."""
    if getattr(result, "structured_content", None):
        return result.structured_content
    return json.loads(result.content[0].text)


async def main(a):
    target = a.url or StdioServerParameters(command=sys.executable, args=[os.path.join(ROOT, "mcp_server", "server.py")])
    async with Client(target, read_timeout_seconds=900) as c:
        tools = {t.name for t in (await c.list_tools()).tools}
        check("tools", tools == EXPECTED_TOOLS, "found " + ", ".join(sorted(tools)))

        r = data(await c.call_tool("revision", {}))
        check("revision", bool(r["revision"]), f"{r['revision']} local changes: {r['local_changes']}")

        r = data(await c.call_tool("environment", {}))
        acc = r["accelerator"]
        j_acc, t_acc = acc.get("jax") or {}, acc.get("torch") or {}
        j_str = f"{j_acc.get('platform')} {j_acc.get('device_kind', '')} x{j_acc.get('device_count', 0)}" if j_acc.get("installed") else "not installed"
        t_str = f"{t_acc.get('platform')} {t_acc.get('device_kind', '')} x{t_acc.get('device_count', 0)}" if t_acc.get("installed") else "not installed"
        check("environment", True, f"python {r['python']}, numpy {r['numpy']}, opencv {r['opencv_python']}, "
              f"JAX: {j_str}, PyTorch: {t_str}")

        r = data(await c.call_tool("run_numerical_checks", {}))
        check("run_numerical_checks", r["pass"], f"{r['lines_that_match']} of {r['expected_lines']} lines match; {r['review_cases_summary']}")

        # the review cases: the value AND the decision status must arrive at the client
        r = data(await c.call_tool("measure", {"operation": "hole_to_segment_clearance",
                                               "inputs": {"center": [15, 3], "radius": 1, "a": [0, 0], "b": [10, 0]}}))
        check("measure.clearance_at_end_of_edge", r["status"] == "ACCEPT" and abs(r["value"] - 4.831) < 5e-4, f"{r['value']:.3f} {r['status']}")
        r = data(await c.call_tool("measure", {"operation": "fit_plane", "inputs": {"points": [[1, 2, 3]] * 8}}))
        check("measure.plane_of_one_position", r["status"] == "COLLECT_DIFFERENT_DATA" and r["value"] is None, f"{r['value']} {r['status']}: {r['reason']}")
        r = data(await c.call_tool("measure", {"operation": "region_area", "inputs": {
            "outer": [[0, 0], [10, 0], [10, 10], [0, 10]], "holes": [[[20, 20], [22, 20], [22, 22], [20, 22]]]}}))
        check("measure.hole_outside_outline", r["status"] == "REPEAT_CAPTURE" and r["value"] is None, f"{r['value']} {r['status']}: {r['reason']}")
        r = data(await c.call_tool("measure", {"operation": "fit_circle", "inputs": {}}))
        check("measure.missing_input", r["status"] == "COLLECT_DIFFERENT_DATA", f"{r['status']}: {r['reason'][:60]}")

        if not a.quick:
            r = data(await c.call_tool("run_cad_inspection", {"scene": "flat", "backend": a.backend,
                                                             "require_accelerator": a.require_accelerator}))
            if r.get("error"):
                check("run_cad_inspection", False, f"{r['error']} (exit code {r['exit_code']})")
            else:
                check("run_cad_inspection", r["pass"], f"{r['result_keys']} result keys, {r['accepted']} accepted, largest "
                      f"difference from expected {r['largest_difference_from_expected_mm']:.1e} mm; {r['timing']}")
                on = (r["operations"] or {}).get("on_accelerator") or []
                print("operations on an accelerator: " + (", ".join(on) if on else "none"))
    print("MCP CLIENT CHECK: " + ("PASS" if not BAD else "FAIL (" + ", ".join(BAD) + ")"))
    return 1 if BAD else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url")
    ap.add_argument("--backend", choices=["numpy", "jax", "torch"], default="numpy")
    ap.add_argument("--require-accelerator", action="store_true")
    ap.add_argument("--quick", action="store_true")
    sys.exit(asyncio.run(main(ap.parse_args())))
