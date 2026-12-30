"""CA-SPTS: Context-Adaptive Sustainability-Performance Trade-off Score.

For every decision, a ladder of candidate allocations is scored on five components in [0, 1]
(higher is better), computed under the predictive distribution D ~ N(mu, sigma) of the next
interval's peak demand (sigma comes from the MAPIE interval):

  perf        = P(D <= sla_util * a)          probability the SLO (utilisation) is met
  util        = E[min(D, a)] / a              expected utilisation (resource efficiency)
  cost        = min-max inverted allocation    across candidates
  energy      = min-max inverted power model   across candidates
  reliability = P(D <= a)                      probability of no saturation / dropped work

Risk budget: only candidates with reliability >= 1 - eps(context) are eligible (eps: surge 1 %, peak 2 %,
normal 5 %, idle 10 %), so context decides how much risk is tolerable and the weights then trade efficiency
off *inside* the safe set. If no candidate is eligible, the most reliable one is chosen.

CA-SPTS(a | context) = sum_i w_i(context, carbon) * score_i(a); the arg-max eligible candidate is recommended.
Static-SPTS uses fixed uniform weights. See docs/CA-SPTS.md.
"""
from __future__ import annotations

import numpy as np
from scipy.special import ndtr
from scipy.stats import norm

COMPONENTS = ["perf", "util", "cost", "energy", "reliability"]


def sigma_from_interval(lo, hi, alpha: float) -> np.ndarray:
    z = norm.ppf(1 - alpha / 2)
    return np.maximum((np.asarray(hi, float) - np.asarray(lo, float)) / (2 * z), 1e-3)


def candidate_grid(mu: np.ndarray, cfg: dict) -> np.ndarray:
    c, s = cfg["caspts"]["candidates"], cfg["sim"]
    m = np.linspace(c["low"], c["high"], c["n"])
    cand = np.clip(np.asarray(mu, float)[:, None] * m[None, :], s["min_cores"], s["max_cores"])
    return np.round(cand / s["core_unit"]) * s["core_unit"]


def _inv_minmax(x: np.ndarray) -> np.ndarray:
    lo, hi = x.min(1, keepdims=True), x.max(1, keepdims=True)
    return (hi - x) / np.maximum(hi - lo, 1e-9)


def component_scores(mu, sigma, cand, cfg: dict) -> dict[str, np.ndarray]:
    s = cfg["sim"]
    m = np.maximum(np.asarray(mu, float), 0.0)[:, None]
    sg = np.asarray(sigma, float)[:, None]
    z = (cand - m) / sg
    short = sg * (norm.pdf(z) - z * (1 - ndtr(z)))          # E[(D - a)+]
    served = np.clip(m - short, 0.0, cand)                   # E[min(D, a)]
    power = cand * s["power_idle_w_per_core"] + served * s["power_dyn_w_per_core"]
    return {
        "perf": ndtr((s["sla_util"] * cand - m) / sg),
        "util": served / cand,
        "cost": _inv_minmax(cand),
        "energy": _inv_minmax(power),
        "reliability": ndtr(z),
    }


def weights_for(ctx, ci, cfg: dict, mode: str = "context", ablate=(), green: bool | None = None) -> np.ndarray:
    cw = cfg["caspts"]
    ctx = np.asarray(ctx, dtype=object)
    n = len(ctx)
    if mode == "static":
        W = np.tile(np.asarray(cw["static_weights"], float), (n, 1))
    elif mode == "context":
        W = np.zeros((n, len(COMPONENTS)))
        for name, w in cw["context_weights"].items():
            W[ctx == name] = np.asarray(w, float)
        W[W.sum(1) == 0] = np.asarray(cw["context_weights"]["normal"], float)
        g = cw["green"]
        if (g["enabled"] if green is None else green) and ci is not None:
            f = np.clip((np.asarray(ci, float) / g["ci_ref"]) ** g["gamma"], *g["clip"])
            W[:, COMPONENTS.index("energy")] *= f
    else:
        raise ValueError("mode must be 'static' or 'context'")
    for name in ablate:
        W[:, COMPONENTS.index(name)] = 0.0
    return W / W.sum(1, keepdims=True)


def risk_eps(ctx, cfg: dict, mode: str) -> np.ndarray:
    rb = cfg["caspts"]["risk_budget"]
    ctx = np.asarray(ctx, dtype=object)
    if mode == "static":
        return np.full(len(ctx), rb["static"], float)
    eps = np.full(len(ctx), rb["by_context"]["normal"], float)
    for name, e in rb["by_context"].items():
        eps[ctx == name] = e
    return eps


def select_allocation(mu, lo, hi, ctx, ci, cfg: dict, mode: str = "context", ablate=(), green=None, use_mapie=True,
                      risk_budget: bool | None = None):
    """Return (allocation per decision, details dict)."""
    mu = np.asarray(mu, float)
    sigma = sigma_from_interval(lo, hi, cfg["prediction"]["alpha"]) if use_mapie else np.maximum(0.10 * mu, 1e-3)
    cand = candidate_grid(mu, cfg)
    S = component_scores(mu, sigma, cand, cfg)
    W = weights_for(ctx, ci, cfg, mode, ablate, green)
    total = sum(W[:, i, None] * S[c] for i, c in enumerate(COMPONENTS))
    use_rb = cfg["caspts"]["risk_budget"]["enabled"] if risk_budget is None else risk_budget
    eps = risk_eps(ctx, cfg, mode)
    if use_rb:
        feasible = S["reliability"] >= (1 - eps)[:, None]
        masked = np.where(feasible, total, -np.inf)
        k = np.where(feasible.any(1), masked.argmax(1), S["reliability"].argmax(1))
    else:
        k = total.argmax(1)
    alloc = cand[np.arange(len(mu)), k]
    return alloc, {"cand": cand, "scores": S, "weights": W, "total": total, "k": k, "sigma": sigma, "eps": eps}
