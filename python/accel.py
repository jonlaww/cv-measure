"""accel.py - optional accelerator backends for the 3PT-inspired CAD-guided mode.

Two operations of cad_inspect.py are plain tensor operations, so they can run
on an accelerator through JAX or PyTorch (CPU, GPU, MPS or TPU):

  coarse_pose_scoring   project the CAD edge samples for all rotation
                        hypotheses and read the distance transform (chamfer)
  edge_search           sample grey profiles along the edge normals of all
                        samples and find the gradient peak (render and compare)

All other steps stay on the CPU host: image decoding, blob detection, Canny,
distance transform, triangulation, CAD edge projection, the Gauss-Newton pose
solve, the plane refinement and the fits.

The same array logic runs with:
  - NumPy   (backend "numpy", float64, the reference)
  - JAX     (backend "jax",   float32, compiled with jax.jit)
  - PyTorch (backend "torch", float32, TorchTPU / CUDA / ROCm / MPS / XLA / CPU)
Both JAX and PyTorch are optional: without them the core pipeline runs on NumPy.

This module also keeps a log of which operation ran where, and for how long.
"""
import importlib.metadata
import os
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
# the two tensor operations (NumPy / JAX, and PyTorch)
# ---------------------------------------------------------------------------


def _coarse_scores(xp, rots, ts, pts, weight, proj, dts):
    """Mean truncated chamfer distance for each hypothesis.
    rots (H,3,3), ts (H,3), pts (N,3), weight (N,) 1 = real sample, 0 = padding,
    proj (V,3,4), dts (V,rows,cols). Returns (H,).
    3x3 products are written as explicit float32 sums so TPU/GPU matrix units
    do not round coordinates to bfloat16 or TF32."""
    xw = (rots[:, None, :, 0] * pts[None, :, 0:1]
          + rots[:, None, :, 1] * pts[None, :, 1:2]
          + rots[:, None, :, 2] * pts[None, :, 2:3] + ts[:, None, :])
    total = 0.0
    h, w = dts.shape[1], dts.shape[2]
    for v in range(proj.shape[0]):
        p3 = proj[v, :, :3]
        x = (p3[None, None, :, 0] * xw[:, :, 0:1]
             + p3[None, None, :, 1] * xw[:, :, 1:2]
             + p3[None, None, :, 2] * xw[:, :, 2:3] + proj[v, :, 3])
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


def _coarse_scores_torch(torch, rots, ts, pts, weight, proj, dts):
    """PyTorch equivalent of _coarse_scores (float32 on device)."""
    xw = (rots[:, None, :, 0] * pts[None, :, 0:1]
          + rots[:, None, :, 1] * pts[None, :, 1:2]
          + rots[:, None, :, 2] * pts[None, :, 2:3] + ts[:, None, :])
    total = torch.zeros(rots.shape[0], dtype=torch.float32, device=rots.device)
    h, w = dts.shape[1], dts.shape[2]
    wsum = weight.sum()
    c20 = torch.tensor(20.0, dtype=torch.float32, device=rots.device)
    for v in range(proj.shape[0]):
        p3 = proj[v, :, :3]
        x = (p3[None, None, :, 0] * xw[:, :, 0:1]
             + p3[None, None, :, 1] * xw[:, :, 1:2]
             + p3[None, None, :, 2] * xw[:, :, 2:3] + proj[v, :, 3])
        px = torch.round(x[..., 0] / x[..., 2]).to(torch.int64)
        py = torch.round(x[..., 1] / x[..., 2]).to(torch.int64)
        ok = (px >= 0) & (px < w) & (py >= 0) & (py < h)
        d = torch.clamp(dts[v][torch.clamp(py, 0, h - 1), torch.clamp(px, 0, w - 1)], max=20.0)
        d = torch.where(ok, d, c20)
        total = total + (d * weight).sum(dim=1) / wsum
    return total / proj.shape[0]


def _edge_offsets_torch(torch, gray, p, n, m, min_gradient):
    """PyTorch equivalent of _edge_offsets (float32 on device)."""
    dev = gray.device
    idx = torch.arange(2 * M_MAX + 3, device=dev, dtype=torch.int32)
    s = (idx - M_MAX - 1).to(torch.float32) * 0.5
    active = torch.abs(idx - M_MAX - 1) <= m + 1
    x = p[:, 0:1] + s[None, :] * n[:, 0:1]
    y = p[:, 1:2] + s[None, :] * n[:, 1:2]
    h, w = gray.shape
    inside = (x >= 1) & (y >= 1) & (x <= w - 2) & (y <= h - 2)
    all_in = torch.all(inside | ~active[None, :], dim=1)
    xc, yc = torch.clamp(x, 1.0, float(w - 2)), torch.clamp(y, 1.0, float(h - 2))
    x0f, y0f = torch.floor(xc), torch.floor(yc)
    fx, fy = xc - x0f, yc - y0f
    x0, y0 = x0f.to(torch.int64), y0f.to(torch.int64)
    v = ((1.0 - fx) * (1.0 - fy) * gray[y0, x0] + fx * (1.0 - fy) * gray[y0, x0 + 1]
         + (1.0 - fx) * fy * gray[y0 + 1, x0] + fx * fy * gray[y0 + 1, x0 + 1])
    g = torch.abs(v[:, 2:] - v[:, :-2])
    j = torch.arange(2 * M_MAX + 1, device=dev, dtype=torch.int32)
    g_act = torch.abs(j - M_MAX) <= m
    neg1 = torch.tensor(-1.0, dtype=torch.float32, device=dev)
    zero = torch.tensor(0.0, dtype=torch.float32, device=dev)
    g = torch.where(g_act[None, :], g, neg1)
    k = torch.argmax(g, dim=1)
    gk = torch.gather(g, 1, k[:, None])[:, 0]
    gl = torch.gather(g, 1, torch.clamp(k - 1, 0, 2 * M_MAX)[:, None])[:, 0]
    gr = torch.gather(g, 1, torch.clamp(k + 1, 0, 2 * M_MAX)[:, None])[:, 0]
    den = gl - 2.0 * gk + gr
    ki = k.to(torch.int32)
    interior = (ki > M_MAX - m) & (ki < M_MAX + m) & (den < 0)
    d = torch.where(interior, 0.5 * (gl - gr) / torch.where(den < 0, den, neg1), zero)
    return all_in & (gk >= min_gradient), (ki - M_MAX).to(torch.float32) * 0.5 + 0.5 * d

# ---------------------------------------------------------------------------
# backends
# ---------------------------------------------------------------------------


def _pkg_version(name):
    try:
        return importlib.metadata.version(name)
    except Exception:
        return None


def probe_torch_device():
    """Detect the active PyTorch device without calling private TorchTPU hooks.
    Supports TorchTPU (torch_tpu via torch.accelerator), legacy torch_xla,
    NVIDIA CUDA / AMD ROCm, Apple Metal (MPS), Intel XPU, and CPU.
    Override with CV_MEASURE_TORCH_DEVICE (e.g. 'cpu', 'tpu', 'cuda', 'mps')."""
    import torch
    try:
        import torch_tpu  # noqa: F401 - ensures PrivateUse1 'tpu' backend registration
    except Exception:
        pass
    forced = os.environ.get("CV_MEASURE_TORCH_DEVICE", "").strip()
    xla_mod = None
    if forced == "xla":
        import torch_xla
        xla_mod = torch_xla
        dev = torch_xla.device()
    elif forced:
        dev = torch.device(forced)
    elif hasattr(torch, "accelerator") and torch.accelerator.is_available():
        # Standard PyTorch 2.6+ / TorchTPU detection (avoids internal torch.tpu.is_available() hook)
        dev = torch.accelerator.current_accelerator()
    elif torch.cuda.is_available():
        dev = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        dev = torch.device("mps")
    else:
        dev = torch.device("cpu")
        try:
            import torch_xla
            xdev = torch_xla.device()
            hw = str(getattr(torch_xla._XLAC, "_xla_get_default_device", lambda: xdev)()).upper()
            if "TPU" in hw or "GPU" in hw or "CUDA" in hw or os.environ.get("PJRT_DEVICE", "").upper() == "TPU":
                dev, xla_mod = xdev, torch_xla
        except Exception:
            pass

    dtype = dev.type
    platform = dtype
    kind = dtype
    count = 1
    mem = None
    if dtype == "tpu":
        try:
            count = int(torch.accelerator.device_count())
        except Exception:
            count = 1
        try:
            props = torch.tpu.get_device_properties()
            kind = str(getattr(props, "name", None) or getattr(props, "version", None) or "Cloud TPU")
            hbm = getattr(props, "hbm_bytes_per_device", None)
            if hbm is not None:
                mem = {"hbm_bytes_per_device": int(hbm)}
        except Exception:
            kind = os.environ.get("TPU_ACCELERATOR_TYPE") or "Cloud TPU"
    elif dtype == "xla":
        hw = str(dev)
        if os.environ.get("PJRT_DEVICE", "").upper() == "TPU" or "TPU" in hw.upper():
            platform, kind = "tpu", os.environ.get("TPU_ACCELERATOR_TYPE") or "Cloud TPU (torch_xla)"
        else:
            platform, kind = "xla", f"XLA ({hw})"
        try:
            count = int(xla_mod.runtime.world_size()) if xla_mod else 1
        except Exception:
            count = 1
    elif dtype == "cuda":
        count = int(torch.cuda.device_count())
        hip = getattr(torch.version, "hip", None)
        try:
            name = torch.cuda.get_device_name(0)
            kind = f"{name} (ROCm {hip})" if hip else name
            mem = {"total_bytes": int(torch.cuda.get_device_properties(0).total_memory)}
        except Exception:
            kind = "AMD ROCm GPU" if hip else "NVIDIA CUDA GPU"
    elif dtype == "mps":
        kind = "Apple Metal (MPS)"
    elif dtype == "xpu":
        try:
            count = int(torch.xpu.device_count())
            kind = torch.xpu.get_device_name(0)
        except Exception:
            kind = "Intel XPU"
    else:
        platform, kind = "cpu", "cpu"

    return {
        "torch": torch,
        "xla_mod": xla_mod,
        "device": dev,
        "platform": platform,
        "device_kind": kind,
        "device_count": count,
        "memory": mem,
        "is_accelerator": platform != "cpu",
        "torch_version": torch.__version__,
        "torch_tpu_version": _pkg_version("torch-tpu") or _pkg_version("torch_tpu"),
        "torch_xla_version": _pkg_version("torch-xla") or _pkg_version("torch_xla"),
    }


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


class TorchBackend:
    name = "torch"

    def __init__(self):
        info = probe_torch_device()
        self.torch = info["torch"]
        self._xla = info["xla_mod"]
        self.device = info["device"]
        self.platform = info["platform"]
        self.kind = info["device_kind"]
        self.count = info["device_count"]
        self._mem = info["memory"]
        self._torch_tpu_version = info["torch_tpu_version"]
        self._torch_xla_version = info["torch_xla_version"]
        self.is_accelerator = info["is_accelerator"]
        self.where = f"PyTorch on {self.platform} ({self.kind})"
        self._cache = {}
        if hasattr(self.torch, "set_float32_matmul_precision"):
            self.torch.set_float32_matmul_precision("highest")
        self._coarse = lambda r, t, p, w, pr, d: _coarse_scores_torch(self.torch, r, t, p, w, pr, d)
        self._edge = lambda g, p, n, m, mg: _edge_offsets_torch(self.torch, g, p, n, m, mg)
        # Compile to XLA/StableHLO automatically on TPU, or when CV_MEASURE_TORCH_COMPILE=1
        want_compile = self.device.type in ("tpu", "xla") or os.environ.get("CV_MEASURE_TORCH_COMPILE") == "1"
        if want_compile and hasattr(self.torch, "compile"):
            try:
                backends = self.torch._dynamo.list_backends() if hasattr(self.torch, "_dynamo") else []
                cb = ("tpu" if self.device.type == "tpu" and "tpu" in backends else
                      "openxla" if self.device.type == "xla" and "openxla" in backends else None)
                kw = {"backend": cb} if cb else {}
                self._coarse = self.torch.compile(self._coarse, **kw)
                self._edge = self.torch.compile(self._edge, **kw)
            except Exception:
                pass

    def describe(self):
        d = {"backend": "torch", "torch_version": self.torch.__version__, "platform": self.platform,
             "device_kind": self.kind, "device_count": self.count, "memory": self._mem}
        if self._torch_tpu_version:
            d["torch_tpu_version"] = self._torch_tpu_version
        if self._torch_xla_version:
            d["torch_xla_version"] = self._torch_xla_version
        return d

    def _on_device(self, a):
        """Images and distance transforms go to the device once."""
        key = id(a)
        if key not in self._cache:
            arr = np.ascontiguousarray(a, dtype=np.float32)
            self._cache[key] = (a, self.torch.from_numpy(arr).to(self.device))
        return self._cache[key][1]

    @staticmethod
    def _pad(a, n):
        return np.concatenate([a, np.zeros((n - len(a),) + a.shape[1:], a.dtype)]) if len(a) < n else a

    def _f32(self, a):
        return self.torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(self.device)

    def _sync_xla(self):
        if self._xla is not None and hasattr(self._xla, "sync"):
            self._xla.sync()

    def coarse_scores(self, rots, ts, pts, proj, dts):
        n = -(-len(pts) // PAD) * PAD
        w = np.zeros(n, np.float32)
        w[:len(pts)] = 1.0
        dts_dev = self._on_device(dts)
        with self.torch.no_grad():
            out = self._coarse(self._f32(rots), self._f32(ts),
                               self._f32(self._pad(np.asarray(pts, np.float32), n)),
                               self._f32(w), self._f32(proj), dts_dev)
            self._sync_xla()
            return np.asarray(out.detach().cpu().numpy(), np.float64)

    def edge_offsets(self, gray, p, n, half_range, min_gradient):
        k = -(-len(p) // PAD) * PAD
        pp = self._pad(np.asarray(p, np.float32), k).copy()
        nn = self._pad(np.asarray(n, np.float32), k)
        pp[len(p):] = -1e6                              # padding is outside the image: never found
        with self.torch.no_grad():
            m_t = self.torch.tensor(int(round(half_range * 2)), dtype=self.torch.int32, device=self.device)
            mg_t = self.torch.tensor(float(min_gradient), dtype=self.torch.float32, device=self.device)
            found, off = self._edge(self._on_device(gray), self._f32(pp), self._f32(nn), m_t, mg_t)
            self._sync_xla()
            return (np.asarray(found.detach().cpu().numpy(), bool)[:len(p)],
                    np.asarray(off.detach().cpu().numpy(), np.float64)[:len(p)])


def get_backend(name):
    """name: "none" / "numpy" -> NumPy. "jax" -> JAX. "torch" -> PyTorch / TorchTPU.
    Raises ImportError if the requested accelerator package is not installed."""
    if name in ("none", "numpy"):
        return NumpyBackend()
    if name == "jax":
        return JaxBackend()
    if name == "torch":
        return TorchBackend()
    raise ValueError(f"unknown backend {name}")
