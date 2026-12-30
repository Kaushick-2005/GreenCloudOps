"""Context detection: classify the *predicted* cluster state into surge / peak / normal / idle."""
from __future__ import annotations

import numpy as np
import pandas as pd

CONTEXTS = ("surge", "peak", "normal", "idle")


def context_inputs(d: pd.Series, cfg: dict) -> pd.DataFrame:
    """Rolling reference statistics, computed from past data only."""
    c = cfg["caspts"]["context"]
    x = d.shift(1)
    recent = x.rolling(c["surge_window"], min_periods=5).mean()
    peak_h = x.rolling(cfg["sim"]["decision_interval"], min_periods=1).max()
    w = c["quantile_window"]
    mp = min(w, 120)
    return pd.DataFrame(
        {
            "recent_mean": recent,
            "q_hi": peak_h.rolling(w, min_periods=mp).quantile(c["peak_quantile"]),
            "q_lo": peak_h.rolling(w, min_periods=mp).quantile(c["idle_quantile"]),
        },
        index=d.index,
    )


def detect_context(mu, recent_mean, q_hi, q_lo, cfg: dict) -> np.ndarray:
    """Priority: surge > peak > idle > normal. Unknown reference stats fall back to 'normal'."""
    c = cfg["caspts"]["context"]
    mu, recent_mean, q_hi, q_lo = (np.asarray(a, float) for a in (mu, recent_mean, q_hi, q_lo))
    ctx = np.full(mu.shape, "normal", dtype=object)
    with np.errstate(invalid="ignore"):
        ctx[mu <= q_lo] = "idle"
        ctx[mu >= q_hi] = "peak"
        ctx[mu > c["surge_ratio"] * recent_mean] = "surge"
    return ctx


def explain_context(ctx: str, mu: float, recent_mean: float, q_hi: float, q_lo: float, cfg: dict) -> str:
    r = cfg["caspts"]["context"]["surge_ratio"]
    if ctx == "surge":
        return f"predicted peak {mu:.2f} cores is >{r:.1f}x the last-{cfg['caspts']['context']['surge_window']}-min mean ({recent_mean:.2f})"
    if ctx == "peak":
        return f"predicted peak {mu:.2f} is above the 24h {int(cfg['caspts']['context']['peak_quantile']*100)}th percentile ({q_hi:.2f})"
    if ctx == "idle":
        return f"predicted peak {mu:.2f} is below the 24h {int(cfg['caspts']['context']['idle_quantile']*100)}th percentile ({q_lo:.2f})"
    return "predicted peak is within the normal 24h range"
