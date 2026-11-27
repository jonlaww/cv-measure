"""accel.py - optional accelerator backend for the 3PT-inspired CAD-guided mode.

Two operations of cad_inspect.py are plain tensor operations, so they can run
on an accelerator through JAX (CPU, GPU or TPU, whichever JAX finds):

  coarse_pose_scoring   project the CAD edge samples for all rotation
                        hypotheses and read the distance transform (chamfer)
  edge_search           sample grey profiles along the edge normals of all
                        samples and find the gradient peak (render and compare)

All other steps stay on the CPU host: image decoding, blob detection, Canny,
distance transform, triangulation, CAD edge projection, the Gauss-Newton pose
solve, the plane refinement and the fits.

The same array code runs with NumPy (backend "numpy", float64, the reference)
or with JAX (backend "jax", float32, compiled). JAX is optional: without it
the core pipeline runs on NumPy.

This module also keeps a log of which operation ran where, and for how long.
"""
import time

import numpy as np

M_MAX = 80          # largest edge-search half-range is M_MAX / 2 pixels
PAD = 256           # CAD samples are padded to a multiple of this (fixed shapes: one compilation)

# ---------------------------------------------------------------------------
# operation log with exclusive times
# ---------------------------------------------------------------------------

LOG = {}            # op -> {"where": str, "calls": int, "seconds": float}
_stack = []


class op:
    """Context manager: adds the time spent in the block to LOG[name], without
    the time of the operations nested inside it."""

    def __init__(self, name, where="cpu host (NumPy / OpenCV)"):
        self.name, self.where = name, where

    def __enter__(self):
        now = time.perf_counter()
        if _stack:
            _stack[-1][1] += now - _stack[-1][2]
        _stack.append([self.name, 0.0, now])
        return self

    def __exit__(self, *exc):
        now = time.perf_counter()
        name, acc, start = _stack.pop()
        e = LOG.setdefault(name, {"where": self.where, "calls": 0, "seconds": 0.0})
        e["where"], e["calls"], e["seconds"] = self.where, e["calls"] + 1, e["seconds"] + acc + now - start
        if _stack:
            _stack[-1][2] = now
        return False


def reset_log():
    LOG.clear()

# ---------------------------------------------------------------------------
# the two tensor operations, written once for NumPy and JAX
# ---------------------------------------------------------------------------


def _coarse_scores(xp, rots, ts, pts, weight, proj, dts):
    """Mean truncated chamfer distance for each hypothesis.
    rots (H,3,3), ts (H,3), pts (N,3), weight (N,) 1 = real sample, 0 = padding,
    proj (V,3,4), dts (V,rows,cols). Returns (H,)."""
    xw = xp.einsum("hij,nj->hni", rots, pts) + ts[:, None, :]
    total = 0.0
    h, w = dts.shape[1], dts.shape[2]
    for v in range(proj.shape[0]):
        x = xp.einsum("ij,hnj->hni", proj[v, :, :3], xw) + proj[v, :, 3]
        px = xp.rint(x[..., 0] / x[..., 2]).astype(xp.int32)
        py = xp.rint(x[..., 1] / x[..., 2]).astype(xp.int32)
        ok = (px >= 0) & (px < w) & (py >= 0) & (py < h)
        d = xp.minimum(dts[v][xp.clip(py, 0, h - 1), xp.clip(px, 0, w - 1)], 20.0)
        d = xp.where(ok, d, 20.0)
        total = total + (d * weight).sum(axis=1) / weight.sum()
    return total / proj.shape[0]


def _edge_offsets(xp, gray, p, n, m, min_gradient):
    """Strongest edge on each line p + s n, |s| <= m / 2 pixels, with a parabola
    for the sub-pixel position. p, n: (N,2). m: half-range in half-pixel steps.
    Returns (found (N,), offset (N,)). Same rule as the scalar edge_search."""
    idx = xp.arange(2 * M_MAX + 3)
    s = (idx - M_MAX - 1) * 0.5
    active = xp.abs(idx - M_MAX - 1) <= m + 1
    x = p[:, 0:1] + s[None, :] * n[:, 0:1]
    y = p[:, 1:2] + s[None, :] * n[:, 1:2]
    h, w = gray.shape
    inside = (x >= 1) & (y >= 1) & (x <= w - 2) & (y <= h - 2)
    all_in = xp.all(inside | ~active[None, :], axis=1)
    xc, yc = xp.clip(x, 1, w - 2), xp.clip(y, 1, h - 2)
    x0, y0 = xp.floor(xc).astype(xp.int32), xp.floor(yc).astype(xp.int32)
    fx, fy = xc - x0, yc - y0
    v = ((1 - fx) * (1 - fy) * gray[y0, x0] + fx * (1 - fy) * gray[y0, x0 + 1]
         + (1 - fx) * fy * gray[y0 + 1, x0] + fx * fy * gray[y0 + 1, x0 + 1])
    g = xp.abs(v[:, 2:] - v[:, :-2])                       # g[j] is at s[j + 1]
    j = xp.arange(2 * M_MAX + 1)
    g_act = xp.abs(j - M_MAX) <= m
    g = xp.where(g_act[None, :], g, -1.0)
    k = xp.argmax(g, axis=1)
    gk = xp.take_along_axis(g, k[:, None], axis=1)[:, 0]
    gl = xp.take_along_axis(g, xp.clip(k - 1, 0, 2 * M_MAX)[:, None], axis=1)[:, 0]
    gr = xp.take_along_axis(g, xp.clip(k + 1, 0, 2 * M_MAX)[:, None], axis=1)[:, 0]
    den = gl - 2 * gk + gr
    interior = (k > M_MAX - m) & (k < M_MAX + m) & (den < 0)
    d = xp.where(interior, 0.5 * (gl - gr) / xp.where(den < 0, den, -1.0), 0.0)
    return all_in & (gk >= min_gradient), (k - M_MAX) * 0.5 + 0.5 * d

# ---------------------------------------------------------------------------
# backends
# ---------------------------------------------------------------------------


class NumpyBackend:
    name = "numpy"
    where = "cpu host (NumPy)"
    is_accelerator = False

    def describe(self):
        return {"backend": "numpy", "platform": "cpu", "device_kind": "cpu", "device_count": 1, "memory": None}

    def coarse_scores(self, rots, ts, pts, proj, dts):
        return _coarse_scores(np, rots, ts, pts, np.ones(len(pts)), proj, np.asarray(dts, np.float64))

    def edge_offsets(self, gray, p, n, half_range, min_gradient):
        found, off = _edge_offsets(np, gray, p, n, int(round(half_range * 2)), min_gradient)
        return found, off


class JaxBackend:
    name = "jax"

    def __init__(self):
        import jax
        import jax.numpy as jnp
        self.jax, self.jnp = jax, jnp
        dev = jax.devices()[0]
        self.platform, self.kind, self.count = dev.platform, str(dev.device_kind), len(jax.devices())
        self.is_accelerator = self.platform != "cpu"
        self.where = f"JAX on {self.platform} ({self.kind})"
        self._coarse = jax.jit(lambda r, t, p, w, pr, d: _coarse_scores(jnp, r, t, p, w, pr, d))
        self._edge = jax.jit(lambda g, p, n, m, mg: _edge_offsets(jnp, g, p, n, m, mg))
        self._cache = {}

    def describe(self):
        mem = None
        try:
            mem = self.jax.devices()[0].memory_stats()
        except Exception:                               # not all devices report memory
            mem = None
        return {"backend": "jax", "jax_version": self.jax.__version__, "platform": self.platform,
                "device_kind": self.kind, "device_count": self.count, "memory": mem}

    def _on_device(self, a):
        """Images and distance transforms go to the device once."""
        key = id(a)
        if key not in self._cache:
            self._cache[key] = (a, self.jnp.asarray(a, self.jnp.float32))    # keep `a` alive: the id stays unique
        return self._cache[key][1]

    @staticmethod
    def _pad(a, n):
        return np.concatenate([a, np.zeros((n - len(a),) + a.shape[1:], a.dtype)]) if len(a) < n else a

    def coarse_scores(self, rots, ts, pts, proj, dts):
        n = -(-len(pts) // PAD) * PAD
        w = np.zeros(n, np.float32)
        w[:len(pts)] = 1.0
        dts_dev = self._on_device(dts)
        f32 = lambda a: self.jnp.asarray(a, self.jnp.float32)
        out = self._coarse(f32(rots), f32(ts), f32(self._pad(np.asarray(pts), n)), f32(w), f32(proj), dts_dev)
        return np.asarray(out, np.float64)

    def edge_offsets(self, gray, p, n, half_range, min_gradient):
        k = -(-len(p) // PAD) * PAD
        pp = self._pad(np.asarray(p, np.float32), k)
        nn = self._pad(np.asarray(n, np.float32), k)
        pp[len(p):] = -1e6                              # padding is outside the image: never found
        found, off = self._edge(self._on_device(gray), pp, nn, np.int32(round(half_range * 2)), np.float32(min_gradient))
        return np.asarray(found)[:len(p)], np.asarray(off, np.float64)[:len(p)]


def get_backend(name):
    """name: "none" / "numpy" -> NumPy. "jax" -> JAX, or an ImportError if it is not installed."""
    if name in ("none", "numpy"):
        return NumpyBackend()
    if name == "jax":
        return JaxBackend()
    raise ValueError(f"unknown backend {name}")
