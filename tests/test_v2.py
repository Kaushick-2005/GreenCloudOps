import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from greencloudops import api, config
from greencloudops.actuator import build_patch
from greencloudops.assistant import Assistant
from greencloudops.data.synthetic import APPS, generate_app
from greencloudops.features import build_features
from greencloudops.fleet import FleetManager
from greencloudops.humanize import clock_label, describe_feature, plain_shap
from greencloudops.seasonal import expected_profile, pattern_check, typical_level


@pytest.fixture()
def fleet(trained, cfg):
    return FleetManager.build(cfg)           # models come from the temp project root created by `trained`


def test_weekly_pattern_and_peaks(cfg):
    peaks = {a: int(generate_app(a, 14, 3, cfg, events=False)["demand"].groupby(lambda m: (m // 60) % 24).mean().idxmax()) for a in APPS}
    assert peaks["shop"] in (9, 10) and peaks["stream"] in (20, 21, 22) and peaks["office"] in (10, 11, 15) and peaks["food"] in (12, 13, 19, 20, 21)
    off = generate_app("office", 14, 3, cfg, events=False)["demand"]
    wd = off.groupby((off.index // 1440) % 7).mean()
    assert wd.iloc[5:].max() < 0.3 * wd.iloc[:5].min()        # weekends nearly idle


def test_seasonal_features_no_leakage(cfg):
    d = generate_app("shop", 12, 5, cfg)["demand"]
    t = 11000
    X1 = build_features(d, cfg).loc[t]
    d2 = d.copy()
    d2.iloc[t:] += 50
    pd.testing.assert_series_equal(X1, build_features(d2, cfg).loc[t])
    X = build_features(d, cfg)
    assert X["seas_peak_10080"].iloc[:10080].isna().all() and X["seas_peak_10080"].iloc[10081:].notna().all()


def test_typical_level_and_unexpected():
    wk = 10080
    d = np.tile(np.concatenate([np.full(600, 1.0), np.full(840, 5.0)]), 21)          # 3 weeks of a daily pattern
    base = d.copy()
    t = 2 * wk + 100
    assert abs(typical_level(base, t) - base[t - wk - 5 : t - wk].max()) < 1e-9
    spike = base.copy()
    spike[t - 5 : t] *= 4
    assert pattern_check(spike, t)["unexpected"] and not pattern_check(base, t)["unexpected"]
    e = expected_profile(base, t)
    assert len(e) == 24 and (e["low"] <= e["expected"]).all() and (e["expected"] <= e["high"]).all()


def test_humanize():
    assert describe_feature("lag_1") == "usage 1 min ago" and "last week" in describe_feature("seas_peak_10080")
    assert clock_label(1440 + 9 * 60 + 5) == "Tue 09:05"
    s = plain_shap({"top": [{"feature": "lag_1", "value": 2, "shap": -0.5}, {"feature": "hod_sin", "value": 0, "shap": 0.2}]}, "cores")
    assert "DOWN" in s[0] and "UP" in s[1]


def test_memory_patch():
    c = build_patch("srv", 4.0, 2, memory_gib=8.0)["spec"]["template"]["spec"]["containers"][0]["resources"]
    assert c["requests"]["memory"] == "4096Mi" and c["requests"]["cpu"] == "2000m"


def test_fleet_proposal_flow(fleet):
    fleet.tick()
    pend = fleet.pending()
    assert pend and all(p["status"] == "pending" for p in pend)
    p = pend[0]
    before = dict(fleet.current[p["app"]])
    fleet.approve(p["id"])
    assert fleet.current[p["app"]]["cpu"] == p["cpu"]["to"] and fleet.current[p["app"]] != before
    with pytest.raises(ValueError):
        fleet.approve(p["id"])                      # cannot approve twice
    q = fleet.pending()[0]
    fleet.reject(q["id"])
    assert q["status"] == "rejected" and any(x["kind"] == "rejected" for x in fleet.log)


def test_auto_scale_up_policy_only_applies_scale_ups(trained, cfg):
    import copy

    c = copy.deepcopy(cfg)
    c["approval"]["mode"] = "auto_scale_up"
    fm = FleetManager.build(c)
    fm.inject_surge("shop", 4.0)
    fm.tick()
    ups = [p for p in fm.proposals if p["status"] == "approved"]
    assert all(p["decided_by"].startswith("auto") and p["cpu"]["to"] >= p["cpu"]["from"] for p in ups)
    assert not any(p["status"] == "approved" and p["cpu"]["to"] < p["cpu"]["from"] and p["decided_by"].startswith("auto") for p in fm.proposals)


def test_surge_detected_as_unexpected(fleet):
    assert fleet.recommend("stream")["status"] != "unexpected"
    fleet.inject_surge("stream", 4.0)
    r = fleet.recommend("stream")
    assert r["status"] == "unexpected" and r["pattern"]["ratio"] > 1.5


def test_daily_plan_follows_weekly_shape(fleet):
    pl = fleet.daily_plan("shop")
    assert len(pl) == 24 and pl["planned"].max() > 1.5 * pl["planned"].min()


def test_day_report_comparison(fleet):
    rep = fleet.day_report("shop")
    assert set(rep["totals"]) == {"static", "greencloudops"} and rep["totals"]["static"]["energy_kwh"] > 0


def test_assistant_is_grounded_and_requires_approval(fleet):
    bot = Assistant(fleet)
    assert "Cluster at" in bot.ask("how is the cluster doing?")["answer"]
    r = bot.ask("scale up FoodRush to 12 cores")
    pid = r["actions"][0]["id"]
    assert fleet.current["food"]["cpu"] != 12.0                        # proposal only, nothing applied
    assert next(p for p in fleet.proposals if p["id"] == pid)["status"] == "pending"
    bot.ask(f"approve #{pid}")
    assert fleet.current["food"]["cpu"] == 12.0
    assert "busiest" in bot.ask("when will streamflix be busiest tomorrow?")["answer"]
    assert "less" in bot.ask("how much energy did we save?")["answer"] or "MORE" in bot.ask("how much energy did we save?")["answer"]
    assert "ShopKart" in bot.ask("why does shop need that?")["answer"]
    assert "2×" in bot.ask("what if shop traffic doubles?")["answer"]


def test_assistant_llm_rephrase_and_fallback(fleet, monkeypatch):
    import greencloudops.assistant as A

    bot = Assistant(fleet)
    monkeypatch.setenv("GCO_ASSISTANT_BACKEND", "ollama")

    class R:
        def raise_for_status(self): ...
        def json(self): return {"message": {"content": "REPHRASED"}}

    monkeypatch.setattr(A.requests, "post", lambda *a, **k: R())
    assert bot.ask("how is the cluster doing?")["answer"] == "REPHRASED"
    approve_like = bot.ask("show pending proposals")          # action/state answers are never sent to the LLM
    assert approve_like["answer"] != "REPHRASED"

    def boom(*a, **k):
        raise ConnectionError("down")

    monkeypatch.setattr(A.requests, "post", boom)
    out = bot.ask("how is the cluster doing?")
    assert "Cluster at" in out["answer"] and "unavailable" in out["backend"]


def test_fleet_api(trained, cfg, monkeypatch):
    _, wd = trained
    monkeypatch.setattr(config, "ROOT", wd)
    monkeypatch.setattr(api, "load_config", lambda: cfg)
    api.get_fleet.cache_clear()
    api.get_assistant.cache_clear()
    c = TestClient(api.app)
    j = c.get("/fleet").json()
    assert j["summary"]["apps"] == 4 and set(j["apps"]) == set(APPS)
    assert c.post("/fleet/clock", json={"advance_minutes": 60}).status_code == 200
    assert c.post("/fleet/surge", json={"app": "nope"}).status_code == 404
    pend = c.get("/proposals").json()
    assert pend
    pid = next(p["id"] for p in pend if p["status"] == "pending")
    assert c.post(f"/proposals/{pid}/approve").json()["status"] == "approved"
    assert c.post(f"/proposals/{pid}/approve").status_code == 409
    assert len(c.get("/fleet/shop/plan").json()) == 24
    assert "answer" in c.post("/assistant", json={"message": "status"}).json()
    api.get_fleet.cache_clear()
    api.get_assistant.cache_clear()


def test_shap_fallback_matches_library(trained, cfg, monkeypatch):
    """If the shap library cannot read the model, built-in TreeSHAP gives the same attributions."""
    import shap

    from greencloudops.explain import shap_top

    pred, _ = trained
    df = generate_app("shop", 9, 4, cfg)
    X = build_features(df["demand"], cfg).iloc[[9000]]
    a = shap_top(pred, X)

    def boom(*args, **kw):
        raise ValueError("could not convert string to float")

    monkeypatch.setattr(shap, "TreeExplainer", boom)
    b = shap_top(pred, X)
    assert [t["feature"] for t in a["top"]] == [t["feature"] for t in b["top"]]
    assert abs(a["top"][0]["shap"] - b["top"][0]["shap"]) < 1e-3
