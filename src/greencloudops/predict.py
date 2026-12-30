"""XGBoost point forecaster + MAPIE split-conformal prediction intervals."""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from xgboost import XGBRegressor


class Predictor:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.alpha = cfg["prediction"]["alpha"]
        self.model = XGBRegressor(
            objective="reg:squarederror", random_state=cfg.get("seed", 42), n_jobs=2, **cfg["prediction"]["xgb"]
        )
        self.features: list[str] = []
        self.backend = "unfitted"
        self._mapie = None
        self._q = None
        self.background: pd.DataFrame | None = None

    def fit(self, X: pd.DataFrame, y: pd.Series, Xc: pd.DataFrame, yc: pd.Series) -> Predictor:
        self.features = list(X.columns)
        self.model.fit(X[self.features], y)
        try:  # MAPIE >= 1.0
            from mapie.regression import SplitConformalRegressor

            self._mapie = SplitConformalRegressor(
                estimator=self.model, confidence_level=1 - self.alpha, prefit=True
            )
            self._mapie.conformalize(Xc[self.features], yc)
            self.backend = "mapie-v1"
        except Exception:
            try:  # MAPIE 0.x
                from mapie.regression import MapieRegressor

                self._mapie = MapieRegressor(estimator=self.model, cv="prefit")
                self._mapie.fit(Xc[self.features], yc)
                self.backend = "mapie-v0"
            except Exception:  # manual split-conformal fallback (same guarantee)
                res = np.abs(yc.values - self.model.predict(Xc[self.features]))
                n = len(res)
                self._q = float(np.quantile(res, min(1.0, np.ceil((n + 1) * (1 - self.alpha)) / n)))
                self.backend = "manual-conformal"
        self.background = X[self.features].sample(min(2000, len(X)), random_state=0).reset_index(drop=True)
        return self

    def predict(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        Xf = X[self.features]
        if self.backend == "mapie-v1":
            mu, pis = self._mapie.predict_interval(Xf)
            lo, hi = pis[:, 0, 0], pis[:, 1, 0]
        elif self.backend == "mapie-v0":
            mu, pis = self._mapie.predict(Xf, alpha=self.alpha)
            lo, hi = pis[:, 0, 0], pis[:, 1, 0]
        else:
            mu = self.model.predict(Xf)
            lo, hi = mu - self._q, mu + self._q
        mu = np.maximum(np.asarray(mu, float), 0.0)
        return mu, np.maximum(np.asarray(lo, float), 0.0), np.maximum(np.asarray(hi, float), mu)

    def save(self, path) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path) -> Predictor:
        return joblib.load(path)
