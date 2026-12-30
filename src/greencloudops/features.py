"""Feature engineering. Features at minute t use ONLY demand observed up to minute t-1 (no leakage)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def build_features(d: pd.Series, cfg: dict) -> pd.DataFrame:
    p = cfg["prediction"]
    x = d.shift(1)
    f: dict[str, pd.Series | np.ndarray] = {}
    for lag in p["lags"]:
        f[f"lag_{lag}"] = d.shift(lag)
    for w in p["windows"]:
        r = x.rolling(w)
        f[f"mean_{w}"] = r.mean()
        f[f"std_{w}"] = r.std()
        f[f"max_{w}"] = r.max()
    f["diff_1"] = d.shift(1) - d.shift(2)
    f["diff_5"] = d.shift(1) - d.shift(6)
    hour = (np.asarray(d.index, dtype=float) / 60.0) % 24
    f["hod_sin"] = np.sin(2 * np.pi * hour / 24)
    f["hod_cos"] = np.cos(2 * np.pi * hour / 24)
    dow = (np.asarray(d.index, dtype=float) / 1440.0) % 7          # minute 0 = Monday 00:00
    f["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    f["dow_cos"] = np.cos(2 * np.pi * dow / 7)
    H = cfg["sim"]["decision_interval"]
    peak_h = d.rolling(H).max()
    for L in p.get("seasonal_lags", []):
        # peak of the SAME interval one day / one week earlier (window ends at t-L+H-1 <= t-1: no leakage); NaN until L minutes of history
        f[f"seas_peak_{L}"] = peak_h.shift(L - H + 1)
    return pd.DataFrame(f, index=d.index)


def core_columns(X: pd.DataFrame) -> list[str]:
    """Columns that must be present; seasonal columns may be NaN (cold start: XGBoost handles missing values)."""
    return [c for c in X.columns if not c.startswith("seas_")]


def core_ok(X: pd.DataFrame) -> pd.Series:
    return X[core_columns(X)].notna().all(axis=1)


def build_target(d: pd.Series, horizon: int) -> pd.Series:
    """Peak demand over the interval [t, t+horizon-1] (what an allocation must cover)."""
    return d[::-1].rolling(horizon).max()[::-1]


def make_xy(d: pd.Series, cfg: dict) -> tuple[pd.DataFrame, pd.Series]:
    X = build_features(d, cfg)
    y = build_target(d, cfg["sim"]["decision_interval"])
    ok = core_ok(X) & y.notna()
    return X[ok], y[ok]


def expected_features(cfg: dict) -> list[str]:
    """Feature names the current code produces (used to detect models trained by an older version)."""
    return list(build_features(pd.Series(np.zeros(60), index=pd.RangeIndex(60)), cfg).columns)
