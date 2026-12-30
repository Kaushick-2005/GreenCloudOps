"""Loaders for real traces (Alibaba cluster trace extracts, Prometheus exports, any CSV)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .synthetic import ci_curve


def load_trace_csv(path: str, time_col: str, cpu_col: str, cfg: dict, scale_to_mean: float | None = None) -> pd.DataFrame:
    """Load a CSV into the standard {demand, ci} 1-minute frame.

    `time_col` may be epoch seconds or a datetime string; samples are averaged per minute and gaps interpolated.
    If `scale_to_mean` is given, demand is rescaled so its mean equals that many cores (useful for
    utilisation-percentage traces such as Alibaba machine/container CPU %).
    """
    df = pd.read_csv(path)
    t = df[time_col]
    ts = pd.to_datetime(t, unit="s") if np.issubdtype(t.dtype, np.number) else pd.to_datetime(t)
    s = pd.Series(df[cpu_col].astype(float).values, index=ts).sort_index()
    s = s.groupby(s.index.floor("min")).mean()
    s = s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="min")).interpolate(limit_direction="both")
    d = s.values
    if scale_to_mean:
        d = d * (scale_to_mean / max(d.mean(), 1e-9))
    n = len(d)
    out = pd.DataFrame({"demand": np.maximum(d, 0.05), "ci": ci_curve(n, cfg)}, index=pd.RangeIndex(n, name="minute"))
    return out
