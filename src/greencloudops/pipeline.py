"""End-to-end recommender used by the API, dashboard and controller.

Kubernetes metrics -> features -> XGBoost+MAPIE -> candidates -> context -> CA-SPTS -> recommendation -> SHAP + DiCE.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import load_config, path
from .context import context_inputs, detect_context, explain_context
from .explain import dice_whatif, shap_top
from .features import build_features, expected_features
from .predict import Predictor
from .scoring import COMPONENTS, select_allocation
from .seasonal import pattern_check

MIN_HISTORY = 61


class Recommender:
    def __init__(self, predictor: Predictor, cfg: dict):
        self.pred, self.cfg = predictor, cfg

    @classmethod
    def load(cls, model_path=None, cfg=None) -> Recommender:
        cfg = cfg or load_config()
        p = model_path or path("models", "predictor.joblib")
        pred = Predictor.load(p)
        if set(pred.features) != set(expected_features(cfg)):
            raise RuntimeError("The saved model was trained by an older version (different features). Run `make train` (or `make all`).")
        return cls(pred, cfg)

    def recommend(self, history, start_minute: int = 0, ci: float | None = None, mode: str = "context",
                  explain: bool = True, topk: int = 5, dice: bool = True) -> dict:
        h = np.asarray(history, float)
        if len(h) < MIN_HISTORY:
            raise ValueError(f"need at least {MIN_HISTORY} per-minute CPU samples, got {len(h)}")
        cfg = self.cfg
        d = pd.Series(np.append(h, np.nan), index=np.arange(start_minute, start_minute + len(h) + 1))
        X = build_features(d, cfg).iloc[[-1]]
        refs = context_inputs(d, cfg).iloc[-1]
        mu, lo, hi = self.pred.predict(X)
        ctx = detect_context(mu, [refs["recent_mean"]], [refs["q_hi"]], [refs["q_lo"]], cfg)
        ci_val = float(ci if ci is not None else cfg["caspts"]["green"]["ci_ref"])
        alloc, det = select_allocation(mu, lo, hi, ctx, [ci_val], cfg, mode=mode)
        k = int(det["k"][0])
        order = np.argsort(det["cand"][0])
        cands = [{"cores": float(det["cand"][0, j]), "score": float(det["total"][0, j]),
                  **{c: float(det["scores"][c][0, j]) for c in COMPONENTS}} for j in order]
        w = {c: float(det["weights"][0, i]) for i, c in enumerate(COMPONENTS)}
        top_w = sorted(w.items(), key=lambda kv: -kv[1])[:2]
        unit = cfg["sim"].get("unit_label", "cores")
        pat = pattern_check(h, len(h), cfg.get("fleet", {}).get("unexpected_ratio", 1.5))
        res = {
            "mode": mode, "context": str(ctx[0]), "unit": unit, "pattern": pat,
            "context_reason": explain_context(str(ctx[0]), float(mu[0]), float(refs["recent_mean"]), float(refs["q_hi"]), float(refs["q_lo"]), cfg),
            "predicted_peak_cores": float(mu[0]), "interval_90": [float(lo[0]), float(hi[0])],
            "carbon_intensity": ci_val, "weights": w, "recommended_cores": float(alloc[0]), "recommended_amount": float(alloc[0]),
            "recommended_score": float(det["total"][0, k]), "candidates": cands,
            "summary": (f"Allocate {alloc[0]:.1f} {unit} for the next interval: context '{ctx[0]}' emphasises "
                        f"{top_w[0][0]} ({top_w[0][1]:.0%}) and {top_w[1][0]} ({top_w[1][1]:.0%}); forecast peak {mu[0]:.2f} {unit} "
                        f"(90% interval {lo[0]:.2f}-{hi[0]:.2f})."),
        }
        if explain:
            res["shap"] = shap_top(self.pred, X, topk)
            if dice:
                res["dice_lower"] = dice_whatif(self.pred, X, (0.0, 0.75 * float(mu[0])))
                res["dice_higher"] = dice_whatif(self.pred, X, (1.3 * float(mu[0]), 2.0 * float(mu[0])))
        return res
