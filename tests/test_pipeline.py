import numpy as np
import pytest
from fastapi.testclient import TestClient

from greencloudops import api, config
from greencloudops.actuator import apply_recommendation, build_patch
from greencloudops.data.synthetic import generate_series
from greencloudops.experiments import paired_stats, run_experiments, run_sweep
from greencloudops.pipeline import Recommender


def test_prediction_intervals_cover(trained, cfg):
    pred, _ = trained
    from greencloudops.experiments import get_splits, make_bundle

    _, _, df = get_splits(cfg)["eval"][0]
    b = make_bundle(df, pred, cfg)
    sl = slice(b["start"], b["start"] + b["n"])
    y, lo, hi = b["y"][sl], b["lo"][sl], b["hi"][sl]
    ok = ~np.isnan(y)
    assert np.all(hi[ok] >= lo[ok])
    assert 0.75 <= np.mean((y[ok] >= lo[ok]) & (y[ok] <= hi[ok])) <= 1.0


def test_experiments_and_stats(trained, cfg):
    pred, _ = trained
    res = run_experiments(cfg, pred, verbose=False)
    assert {"static", "hpa", "vpa", "pred_only", "static_spts", "ca_spts"} <= set(res["runs"]["policy"])
    st = paired_stats(res["runs"])
    assert {"p_holm", "cohen_dz"} <= set(st.columns) and st["p_holm"].between(0, 1).all()
    sw = run_sweep(cfg, pred, verbose=False, scales=(0.5, 1))
    assert len(sw) == 4


def test_recommender_explains(trained, cfg):
    pred, _ = trained
    df = generate_series("flashcrowd", 2, 5, cfg)
    r = Recommender(pred, cfg).recommend(df["demand"].values[:1500], 0, 350.0, explain=True, dice=False)
    assert r["recommended_cores"] > 0 and r["context"] in {"surge", "peak", "normal", "idle"}
    assert len(r["shap"]["top"]) == 5 and abs(sum(r["weights"].values()) - 1) < 1e-9
    assert r["interval_90"][0] <= r["predicted_peak_cores"] <= r["interval_90"][1]


def test_dice_counterfactuals(trained, cfg):
    pred, _ = trained
    df = generate_series("diurnal", 2, 9, cfg)
    r = Recommender(pred, cfg).recommend(df["demand"].values[:1500], 0, 400.0, explain=True, dice=True)
    assert "counterfactuals" in r["dice_lower"]     # may legitimately find none; must never raise


def test_short_history_rejected(trained, cfg):
    with pytest.raises(ValueError):
        Recommender(trained[0], cfg).recommend([1.0] * 10)


def test_api(trained, cfg, monkeypatch):
    _, wd = trained
    monkeypatch.setattr(config, "ROOT", wd)
    api.get_recommender.cache_clear()
    monkeypatch.setattr(api, "load_config", lambda: cfg)
    c = TestClient(api.app)
    assert c.get("/health").json()["status"] == "ok"
    h = generate_series("diurnal", 2, 2, cfg)["demand"].values[:1500].tolist()
    r = c.post("/recommend", json={"history": h, "explain": True})
    assert r.status_code == 200 and r.json()["recommended_cores"] > 0
    assert c.post("/recommend", json={"history": [1.0] * 5}).status_code == 422
    a = c.post("/apply", json={"namespace": "x", "deployment": "y", "container": "z", "total_cores": 2.0})
    assert a.json()["dry_run"] is True


def test_actuator_patch():
    p = build_patch("server", 4.0, replicas=2)
    res = p["spec"]["template"]["spec"]["containers"][0]["resources"]
    assert res["requests"]["cpu"] == "2000m"
    assert apply_recommendation("ns", "d", "c", 1.0)["applied"] is False
