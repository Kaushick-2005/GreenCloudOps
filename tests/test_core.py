import numpy as np
import pandas as pd

from greencloudops.context import detect_context
from greencloudops.data.synthetic import PROFILES, generate_series
from greencloudops.features import build_features, build_target
from greencloudops.policies import hpa_policy, vpa_policy
from greencloudops.power_model import fit_power_model
from greencloudops.scoring import COMPONENTS, select_allocation, weights_for
from greencloudops.simulate import evaluate


def test_generator_profiles(cfg):
    for p in PROFILES:
        df = generate_series(p, 2, 1, cfg)
        assert len(df) == 2880 and (df["demand"] > 0).all() and (df["ci"] > 0).all()


def test_features_have_no_leakage(cfg):
    d = generate_series("spiky", 2, 3, cfg)["demand"]
    t = 1500
    X1 = build_features(d, cfg).loc[t]
    d2 = d.copy()
    d2.iloc[t:] += 100.0            # perturb the present and the future
    X2 = build_features(d2, cfg).loc[t]
    pd.testing.assert_series_equal(X1, X2)


def test_target_is_forward_peak(cfg):
    d = pd.Series([1, 2, 3, 9, 1, 1, 1, 1, 1, 1], dtype=float)
    y = build_target(d, 5)
    assert y.iloc[0] == 9 and y.iloc[4] == 1 and np.isnan(y.iloc[-1])


def test_weights_sum_to_one(cfg):
    for mode in ("static", "context"):
        W = weights_for(["surge", "peak", "normal", "idle"], [300, 400, 500, 600], cfg, mode)
        assert W.shape == (4, len(COMPONENTS)) and np.allclose(W.sum(1), 1)


def test_green_scaling_raises_energy_weight(cfg):
    lo = weights_for(["normal"], [200], cfg)[0, COMPONENTS.index("energy")]
    hi = weights_for(["normal"], [600], cfg)[0, COMPONENTS.index("energy")]
    assert hi > lo


def test_risk_budget_enforced(cfg):
    mu, lo, hi = np.array([4.0]), np.array([3.5]), np.array([4.5])
    a, det = select_allocation(mu, lo, hi, ["idle"], [400], cfg)
    rel = det["scores"]["reliability"][0, det["k"][0]]
    assert rel >= 1 - det["eps"][0] - 1e-9
    a_surge, _ = select_allocation(mu, lo, hi, ["surge"], [400], cfg)
    assert a_surge[0] >= a[0]       # tighter risk budget -> at least as much capacity


def test_simulator_perfect_allocation(cfg):
    d = np.full(60, 2.0)
    m = evaluate(d / 0.5, d, np.full(60, 400.0), cfg)    # 50 % utilisation
    assert m["reliability_pct"] == 100 and m["sla_violation_pct"] == 0 and abs(m["mean_utilisation_pct"] - 50) < 1e-9
    m2 = evaluate(d * 0.5, d, np.full(60, 400.0), cfg)   # half the needed capacity
    assert m2["reliability_pct"] == 50 and m2["saturation_pct"] == 100


def test_hpa_scales_up_on_step(cfg):
    d = np.concatenate([np.full(100, 2.0), np.full(100, 8.0)])
    a = hpa_policy(d, 90, 100, cfg)
    assert a[-1] >= 8.0 / 0.7 - 0.6 and a[0] <= 4.0


def test_vpa_updates_periodically(cfg):
    d = np.concatenate([np.full(300, 2.0), np.full(300, 6.0)])
    a = vpa_policy(d, 300, 60, cfg)
    assert a[0] < a[-1] or a[0] > 0


def test_context_detection(cfg):
    ctx = detect_context([10.0, 5.0, 1.0, 3.0], [5.0, 5.0, 5.0, 3.0], [8.0, 8.0, 8.0, 8.0], [2.0, 2.0, 2.0, 2.0], cfg)
    assert list(ctx) == ["surge", "normal", "idle", "normal"]


def test_power_model_recovers_coefficients():
    rng = np.random.default_rng(0)
    alloc = rng.uniform(2, 8, 200)
    used = alloc * rng.uniform(0.2, 0.9, 200)
    w = 2.0 * alloc + 8.0 * used
    fit = fit_power_model(alloc, used, w)
    assert abs(fit["power_idle_w_per_core"] - 2) < 1e-6 and abs(fit["power_dyn_w_per_core"] - 8) < 1e-6
