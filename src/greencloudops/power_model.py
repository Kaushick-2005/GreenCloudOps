"""Calibrate the simulator's power model from measured data (Kepler watts vs CPU)."""
from __future__ import annotations

import numpy as np


def fit_power_model(alloc_cores, used_cores, watts) -> dict:
    """Least squares for  P = idle_w_per_core * allocated + dyn_w_per_core * used  (no intercept)."""
    A = np.column_stack([np.asarray(alloc_cores, float), np.asarray(used_cores, float)])
    coef, *_ = np.linalg.lstsq(A, np.asarray(watts, float), rcond=None)
    pred = A @ coef
    ss_res = float(np.sum((np.asarray(watts) - pred) ** 2))
    ss_tot = float(np.sum((np.asarray(watts) - np.mean(watts)) ** 2)) or 1.0
    return {"power_idle_w_per_core": float(coef[0]), "power_dyn_w_per_core": float(coef[1]), "r2": 1 - ss_res / ss_tot}
