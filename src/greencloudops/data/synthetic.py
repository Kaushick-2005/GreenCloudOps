"""Synthetic Kubernetes-like CPU demand generator (1-minute resolution).

Profiles: diurnal, spiky, flashcrowd, trending. Demand is in CPU cores.
These are *simulation* workloads; use real traces (Alibaba / Prometheus) for paper claims.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import lfilter

PROFILES = ("diurnal", "spiky", "flashcrowd", "trending")
APPS = ("shop", "stream", "office", "food")   # weekly application workloads; minute 0 = Monday 00:00


def ci_curve(n: int, cfg: dict, rng: np.random.Generator | None = None, offset_min: int = 0) -> np.ndarray:
    """Synthetic grid carbon intensity (gCO2/kWh): cleaner around midday (solar), dirtier in the evening."""
    s = cfg["sim"]
    h = ((np.arange(n) + offset_min) / 60.0) % 24
    ci = s["carbon_base_g_per_kwh"] + s["carbon_amp_g_per_kwh"] * np.cos(2 * np.pi * (h - 19) / 24)
    if rng is not None:
        ci = ci + lfilter([1], [1, -0.98], rng.normal(0, 1.5, n))
    return np.maximum(ci, 50.0)


def _bump(h, mu, sigma, amp):
    d = np.abs(h - mu)
    d = np.minimum(d, 24 - d)
    return amp * np.exp(-0.5 * (d / sigma) ** 2)


# (base level, [(hour, width_h, amplitude)], weekday factors Mon..Sun, weekend-afternoon bump, (event name, multiplier, (min,max) minutes))
_APP_SPECS = {
    "shop": (0.12, [(9.5, 0.9, 1.0), (13.0, 1.0, 0.45), (20.5, 1.5, 0.85)], [0.95, 0.9, 0.9, 0.95, 1.1, 1.25, 1.2], 0.0, ("flash sale", 2.5, (45, 90))),
    "stream": (0.15, [(21.0, 2.0, 1.0), (14.0, 2.5, 0.25)], [0.85, 0.85, 0.9, 0.95, 1.15, 1.4, 1.35], 0.5, ("new-release premiere", 2.0, (90, 180))),
    "office": (0.05, [(10.5, 1.6, 1.0), (15.0, 1.8, 0.9)], [1.0, 1.0, 1.0, 1.0, 0.95, 0.15, 0.10], 0.0, ("batch / incident burst", 2.2, (20, 60))),
    "food": (0.08, [(12.8, 0.9, 0.8), (20.2, 1.2, 1.0)], [0.9, 0.9, 0.95, 1.0, 1.2, 1.3, 1.25], 0.0, ("rain / match-night rush", 2.3, (40, 90))),
}


def generate_app(app: str, days: float, seed: int, cfg: dict, events: bool = True) -> pd.DataFrame:
    """Weekly app workload at 1-minute resolution: daily peaks x day-of-week x noise x unexpected events.

    Columns: demand (CPU cores), mem (GiB), ci (gCO2/kWh). Minute 0 = Monday 00:00. Illustrative, not real company data.
    """
    base, peaks, dow_f, wk_aft, (_, mult, dur) = _APP_SPECS[app]
    spec = cfg["fleet"]["apps"][app]
    rng = np.random.default_rng(seed)
    n = int(days * 1440)
    t = np.arange(n)
    h = (t / 60.0) % 24
    dow = ((t // 1440) % 7).astype(int)
    curve = base + sum(_bump(h, mu, sg, a) for mu, sg, a in peaks)
    if wk_aft:
        curve = curve + (dow >= 5) * _bump(h, 15.0, 2.5, wk_aft)
    level = curve * np.asarray(dow_f)[dow]
    factor = np.ones(n)
    if events:
        for _ in range(max(1, rng.poisson(2.0 * days / 7.0))):
            start = int(rng.integers(6 * 60, n - 240)) if n > 480 else 0
            m = 1 + (mult - 1) * rng.uniform(0.6, 1.0)
            plateau = int(rng.integers(*dur))
            shape = np.concatenate([np.linspace(0, 1, 3), np.ones(plateau), np.linspace(1, 0, 10)])
            end = min(n, start + len(shape))
            factor[start:end] = np.maximum(factor[start:end], 1 + (m - 1) * shape[: end - start])
    noise = lfilter([1], [1, -0.9], rng.normal(0, 0.012, n))
    cpu = spec["peak_cores"] * level * (1 + noise) * factor
    load = np.clip(pd.Series(cpu / spec["peak_cores"]).ewm(span=30).mean().values, 0, 1.6)
    drift = lfilter([1], [1, -0.999], rng.normal(0, 0.004, n))
    mem = spec["peak_gib"] * (0.35 + 0.55 * load + drift)
    idx = pd.RangeIndex(n, name="minute")
    return pd.DataFrame({"demand": np.maximum(cpu, 0.05), "mem": np.maximum(mem, 0.3), "ci": ci_curve(n, cfg, rng)}, index=idx)


def generate_series(profile: str, days: int, seed: int, cfg: dict) -> pd.DataFrame:
    if profile in APPS:
        return generate_app(profile, days, seed, cfg)
    if profile not in PROFILES:
        raise ValueError(f"unknown profile {profile!r}; choose from {PROFILES + APPS}")
    s = cfg["sim"]
    rng = np.random.default_rng(seed)
    n = int(days * 1440)
    t = np.arange(n)
    h = (t / 60.0) % 24
    base = s["base_cores"]
    d = base * (1 + 0.45 * np.sin(2 * np.pi * (h - 9) / 24) + 0.12 * np.sin(4 * np.pi * (h - 3) / 24))
    d = d + lfilter([1], [1, -0.9], rng.normal(0, 0.05 * base, n))

    if profile == "spiky":
        for _ in range(rng.poisson(3 * days)):
            start = rng.integers(60, n - 30)
            amp = rng.uniform(1.5, 3.5) * base
            tau = rng.uniform(5, 20)
            k = t >= start
            d[k] += amp * np.exp(-(t[k] - start) / tau)
    elif profile == "flashcrowd":
        for day in range(int(days)):
            start = day * 1440 + int(rng.uniform(8, 22) * 60)
            amp = rng.uniform(1.5, 2.5) * base
            ramp, plateau, decay = 3, int(rng.integers(30, 60)), 5
            shape = np.concatenate([np.linspace(0, 1, ramp), np.ones(plateau), np.linspace(1, 0, decay)])
            end = min(n, start + len(shape))
            if start < n:
                d[start:end] += amp * shape[: end - start]
    elif profile == "trending":
        d = d * (1 + 0.30 * t / n)

    d = np.maximum(d, 0.05)
    return pd.DataFrame({"demand": d, "ci": ci_curve(n, cfg, rng)}, index=pd.RangeIndex(n, name="minute"))
