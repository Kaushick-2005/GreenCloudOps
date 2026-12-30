"""'What is normal for this time?' — typical level and expected daily plan from the same weekday in previous weeks."""
from __future__ import annotations

import numpy as np
import pandas as pd

WEEK, DAY = 10080, 1440


def _refs(n_hist: int, horizon: int) -> list[int]:
    """Lags (minutes) used as references: same weekday in previous weeks, else the previous days (cold start)."""
    weeks = [k * WEEK for k in (1, 2, 3) if k * WEEK <= n_hist]
    if weeks:
        return weeks
    return [k * DAY for k in (1, 2, 3) if k * DAY <= n_hist]


def typical_level(d: np.ndarray, t: int, window: int = 5) -> float:
    """Typical peak over the last `window` minutes before t, from the same time in previous weeks (median)."""
    vals = []
    for L in _refs(t, 0):
        lo, hi = t - L - window, t - L
        if lo >= 0:
            vals.append(np.max(d[lo:hi]))
    return float(np.median(vals)) if vals else float("nan")


def expected_profile(d: np.ndarray, now: int, horizon: int = DAY, step: int = 60) -> pd.DataFrame:
    """Expected demand for the next `horizon` minutes (hourly means) from the same weekday in earlier weeks (min/max band)."""
    refs = _refs(now, horizon)
    rows = []
    for off in range(0, horizon, step):
        vals = []
        for L in refs:
            a, b = now + off - L, now + off + step - L
            if a >= 0 and b <= now:
                vals.append(float(np.mean(d[a:b])))
        if vals:
            rows.append({"minute": now + off + step // 2, "expected": float(np.mean(vals)), "low": float(np.min(vals)), "high": float(np.max(vals))})
    return pd.DataFrame(rows)


def pattern_check(d: np.ndarray, t: int, ratio_threshold: float = 1.5, window: int = 5) -> dict:
    """Compare what is happening now with what is normal for this time."""
    actual = float(np.max(d[max(0, t - window) : t]))
    typ = typical_level(d, t, window)
    ratio = actual / typ if typ and np.isfinite(typ) and typ > 0 else float("nan")
    return {"actual_recent_peak": actual, "typical_for_this_time": typ, "ratio": ratio,
            "unexpected": bool(np.isfinite(ratio) and ratio >= ratio_threshold),
            "unusually_quiet": bool(np.isfinite(ratio) and ratio <= 1 / ratio_threshold)}
