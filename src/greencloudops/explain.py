"""Explainability: SHAP feature attributions and DiCE counterfactual what-ifs for the XGBoost forecast."""
from __future__ import annotations

import numpy as np
import pandas as pd

VARY = ["lag_1", "lag_5", "mean_5", "mean_15", "max_5", "diff_5"]


def shap_top(pred, x_row: pd.DataFrame, k: int = 5) -> dict:
    """Top-k SHAP attributions for one forecast.

    Uses the `shap` library; if it cannot read this XGBoost version's model format (a known mismatch between some shap and
    xgboost releases) it falls back to XGBoost's built-in TreeSHAP (`pred_contribs`), which yields the same values.
    """
    X = x_row[pred.features]
    try:
        import shap

        ex = shap.TreeExplainer(pred.model)
        sv = np.asarray(ex.shap_values(X))[0]
        base = float(np.ravel(ex.expected_value)[0])
    except Exception:
        import xgboost as xgb

        contrib = pred.model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)[0]
        sv, base = contrib[:-1], float(contrib[-1])
    order = np.argsort(-np.abs(sv))[:k]
    return {
        "base_value": base,
        "top": [{"feature": pred.features[i], "value": float(X.iloc[0, i]), "shap": float(sv[i])} for i in order],
    }


def dice_whatif(pred, x_row: pd.DataFrame, target_range: tuple[float, float], n: int = 2, seed: int = 0) -> dict:
    """What would the recent workload have to look like for the forecast to land in `target_range`?

    Caveat: DiCE varies features independently; lags/rolling stats are correlated, so counterfactuals are
    *indicative what-ifs*, not causal interventions.
    """
    try:
        import dice_ml

        bg = pred.background.copy()
        bg["peak"] = pred.model.predict(bg[pred.features])
        data = dice_ml.Data(dataframe=bg, continuous_features=list(pred.features), outcome_name="peak")
        model = dice_ml.Model(model=pred.model, backend="sklearn", model_type="regressor")
        exp = dice_ml.Dice(data, model, method="random")
        q = x_row[pred.features].reset_index(drop=True)
        cf = exp.generate_counterfactuals(q, total_CFs=n, desired_range=list(target_range), features_to_vary=[f for f in VARY if f in pred.features],
                                          random_seed=seed, verbose=False)
        df = cf.cf_examples_list[0].final_cfs_df
        if df is None or len(df) == 0:
            return {"found": False, "target_range": target_range, "counterfactuals": []}
        out = []
        for _, r in df.iterrows():
            ch = {f: {"from": float(q.loc[0, f]), "to": float(r[f])} for f in pred.features if abs(float(r[f]) - float(q.loc[0, f])) > 1e-9}
            true_pred = float(pred.model.predict(pd.DataFrame([r[pred.features].astype(float)]))[0])  # re-score; DiCE rounds
            out.append({"predicted_peak": true_pred, "in_target_range": bool(target_range[0] <= true_pred <= target_range[1]), "changes": ch})
        return {"found": True, "target_range": target_range, "counterfactuals": out}
    except Exception as e:  # DiCE can fail to find CFs; never break the recommendation
        return {"found": False, "target_range": target_range, "counterfactuals": [], "note": f"{type(e).__name__}: {e}"}
