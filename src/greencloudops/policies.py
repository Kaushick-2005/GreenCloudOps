"""Allocation policies: Static, HPA, VPA, Prediction-only, (Pred+Headroom), Static-SPTS, CA-SPTS.

Information rule: every policy decides at minute t using demand observed up to t-1 only.
HPA/VPA act every minute (finer control than the 5-minute predictive policies, which favours them).
Pod start-up latency is not modelled for any policy.
"""
from __future__ import annotations

from collections import deque

import numpy as np

from .context import detect_context
from .scoring import select_allocation

POLICIES = ["static", "hpa", "vpa", "pred_only", "pred_headroom", "static_spts", "ca_spts"]
LABELS = {
    "static": "Static",
    "hpa": "HPA",
    "vpa": "VPA",
    "pred_only": "Prediction-only",
    "pred_headroom": "Pred+Headroom*",
    "static_spts": "Static-SPTS",
    "ca_spts": "GreenCloudOps (CA-SPTS)",
}


def _q(x, cfg):
    s = cfg["sim"]
    return np.round(np.clip(x, s["min_cores"], s["max_cores"]) / s["core_unit"]) * s["core_unit"]


def static_policy(n: int, level: float) -> np.ndarray:
    return np.full(n, level, float)


def hpa_policy(d: np.ndarray, start: int, n: int, cfg: dict) -> np.ndarray:
    h = cfg["baselines"]["hpa"]
    rc, tgt = h["replica_cores"], h["target_util"]
    r = int(np.clip(np.ceil(d[start - 1] / rc / tgt), h["min_replicas"], h["max_replicas"]))
    window: deque = deque(maxlen=h["scale_down_stabilization"])
    out = np.empty(n)
    for k in range(n):
        cap = r * rc
        ratio = (min(d[start + k - 1], cap) / cap) / tgt     # usage is capped by capacity (as with cgroup throttling)
        desired = r if abs(ratio - 1) <= 0.1 else int(np.ceil(r * ratio))
        desired = int(np.clip(desired, h["min_replicas"], h["max_replicas"]))
        window.append(desired)
        if desired > r:
            r = desired
        elif desired < r:
            r = min(r, max(window))
        out[k] = r * rc
    return _q(out, cfg)


def vpa_policy(d: np.ndarray, start: int, n: int, cfg: dict) -> np.ndarray:
    v = cfg["baselines"]["vpa"]
    out = np.empty(n)
    rec = 0.0
    for k in range(n):
        i = start + k
        if k % v["update_every"] == 0:
            rec = np.percentile(d[max(0, i - v["window"]) : i], v["percentile"]) * v["margin"]
        out[k] = rec
    return _q(out, cfg)


def predictive_policy(name, mu, lo, hi, ctx, ci, n_steps, cfg, **kw) -> np.ndarray:
    """`mu, lo, hi, ctx, ci` are given at decision points; result is expanded to per-minute."""
    H = cfg["sim"]["decision_interval"]
    if name == "pred_only":
        alloc = _q(mu, cfg)
    elif name == "pred_headroom":
        alloc = _q(mu * cfg["baselines"]["pred_headroom"], cfg)
    elif name == "static_spts":
        alloc, _ = select_allocation(mu, lo, hi, ctx, ci, cfg, mode="static")
    elif name == "ca_spts":
        alloc, _ = select_allocation(mu, lo, hi, ctx, ci, cfg, mode="context", **kw)
    else:
        raise ValueError(name)
    return np.repeat(alloc, H)[:n_steps]


def run_policy(name, bundle: dict, cfg: dict, static_level: float, **kw) -> np.ndarray:
    """bundle: d, ci (full arrays), mu/lo/hi/ctx_arr (full arrays), start (first evaluated minute), n (steps)."""
    start, n, H = bundle["start"], bundle["n"], cfg["sim"]["decision_interval"]
    if name == "static":
        return static_policy(n, static_level)
    if name == "hpa":
        return hpa_policy(bundle["d"], start, n, cfg)
    if name == "vpa":
        return vpa_policy(bundle["d"], start, n, cfg)
    idx = start + np.arange(0, n, H)
    ctx = detect_context(
        bundle["mu"][idx], bundle["recent"][idx], bundle["q_hi"][idx], bundle["q_lo"][idx], cfg
    )
    return predictive_policy(name, bundle["mu"][idx], bundle["lo"][idx], bundle["hi"][idx], ctx, bundle["ci"][idx], n, cfg, **kw)
