"""Cluster simulator: per-minute metrics for an allocation series vs. a demand series."""
from __future__ import annotations

import numpy as np


def evaluate(alloc: np.ndarray, demand: np.ndarray, ci: np.ndarray, cfg: dict) -> dict[str, float]:
    s = cfg["sim"]
    a = np.asarray(alloc, float)
    d = np.asarray(demand, float)
    served = np.minimum(d, a)
    util = d / a
    energy_kwh_step = (a * s["power_idle_w_per_core"] + served * s["power_dyn_w_per_core"]) / 1000.0 / 60.0
    return {
        "sla_violation_pct": 100.0 * float(np.mean(util > s["sla_util"])),
        "saturation_pct": 100.0 * float(np.mean(d > a)),
        "reliability_pct": 100.0 * float(served.sum() / d.sum()),
        "mean_utilisation_pct": 100.0 * float(np.mean(served / a)),
        "waste_pct": 100.0 * float(np.maximum(a - d, 0).sum() / d.sum()),
        "energy_kwh": float(energy_kwh_step.sum()),
        "cost_usd": float((a * s["cost_per_core_hour"] / 60.0).sum()),
        "carbon_kg": float((energy_kwh_step * np.asarray(ci, float)).sum() / 1000.0),
        "mean_alloc_cores": float(a.mean()),
    }
