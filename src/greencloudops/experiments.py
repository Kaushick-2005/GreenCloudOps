"""Training, experiments (baselines + ablation), statistics."""
from __future__ import annotations

import copy
import json
import time

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from .config import outdir, path
from .context import context_inputs, detect_context
from .data.loaders import load_trace_csv
from .data.synthetic import generate_series
from .features import build_features, build_target, core_ok, make_xy
from .policies import LABELS, POLICIES, run_policy
from .predict import Predictor
from .simulate import evaluate

LOWER_BETTER = {
    "sla_violation_pct": True, "saturation_pct": True, "reliability_pct": False, "mean_utilisation_pct": False,
    "waste_pct": True, "energy_kwh": True, "cost_usd": True, "carbon_kg": True, "mean_alloc_cores": True,
}


# ----------------------------------------------------------------------------- data splits
def get_splits(cfg: dict, trace: dict | None = None) -> dict:
    """Return {'train': [(name, df)], 'calib': [...], 'eval': [(profile, seed, df)]}.

    Synthetic mode: pooled profiles with disjoint seed ranges. Trace mode (`trace=dict(csv,time_col,cpu_col)`):
    chronological 60/20/20 split of one real trace; evaluation windows are non-overlapping slices.
    """
    s = cfg["sim"]
    win = int((s["warmup_days"] + s["test_days"]) * 1440)
    if trace:
        df = load_trace_csv(trace["csv"], trace["time_col"], trace["cpu_col"], cfg, trace.get("scale_to_mean", s["base_cores"]))
        n = len(df)
        a, b = int(0.6 * n), int(0.8 * n)
        ev = df.iloc[b:].reset_index(drop=True)
        wins = [("trace", i, ev.iloc[i * win : (i + 1) * win].reset_index(drop=True)) for i in range(len(ev) // win)]
        if not wins:
            raise ValueError(f"trace too short: need >= {int(win / 0.2)} minutes in total ({win} for the eval split)")
        return {
            "train": [("trace", df.iloc[:a].reset_index(drop=True))],
            "calib": [("trace", df.iloc[a:b].reset_index(drop=True))],
            "eval": wins[: s["eval_seeds"]],
        }
    train = [(p, generate_series(p, s["train_days"], 1000 + 17 * i + j, cfg)) for i, p in enumerate(s["profiles"]) for j in range(s["train_seeds"])]
    calib = [(p, generate_series(p, s.get("calib_days", 10), 2000 + 17 * i + j, cfg)) for i, p in enumerate(s["profiles"]) for j in range(s["calib_seeds"])]
    ev = [
        (p, k, generate_series(p, s["warmup_days"] + s["test_days"], s.get("eval_seed_base", 5000) + 101 * i + k, cfg))
        for i, p in enumerate(s["profiles"]) for k in range(s["eval_seeds"])
    ]
    return {"train": train, "calib": calib, "eval": ev}


def _pool(items, cfg, col="demand"):
    Xs, ys = zip(*[make_xy(df[col], cfg) for _, df in items])
    return pd.concat(Xs, ignore_index=True), pd.concat(ys, ignore_index=True)


def _quantize(x: float, sim: dict) -> float:
    return round(float(np.clip(np.round(x / sim["core_unit"]) * sim["core_unit"], sim["min_cores"], sim["max_cores"])), 2)


def static_levels(items, cfg, col="demand") -> dict:
    """Static allocation per workload = p-th percentile of that workload's training demand (peak provisioning)."""
    out: dict[str, list] = {}
    for name, df in items:
        out.setdefault(name, []).append(df[col].values)
    pct = cfg["baselines"]["static_percentile"]
    return {k: _quantize(np.percentile(np.concatenate(v), pct), cfg["sim"]) for k, v in out.items()}


# ----------------------------------------------------------------------------- training
def train(cfg: dict, trace: dict | None = None, save: bool = True, verbose: bool = True) -> tuple[Predictor, dict]:
    """Train the CPU forecaster (and, for the weekly apps, the memory forecaster). Returns the CPU predictor."""
    from .config import res_cfg

    t0 = time.time()
    sp = get_splits(cfg, trace)
    X, y = _pool(sp["train"], cfg)
    Xc, yc = _pool(sp["calib"], cfg)
    pred = Predictor(cfg).fit(X, y, Xc, yc)
    pred.static_levels = static_levels(sp["train"], cfg)
    meta = {"n_train": int(len(X)), "n_calib": int(len(Xc)), "mapie_backend": pred.backend, "static_levels_cpu": pred.static_levels,
            "features": pred.features}
    if all("mem" in df for _, df in sp["train"]):
        mcfg = res_cfg(cfg, "memory")
        Xm, ym = _pool(sp["train"], mcfg, "mem")
        Xmc, ymc = _pool(sp["calib"], mcfg, "mem")
        mpred = Predictor(mcfg).fit(Xm, ym, Xmc, ymc)
        mpred.static_levels = static_levels(sp["train"], mcfg, "mem")
        meta["static_levels_memory"] = mpred.static_levels
        if save:
            mpred.save(path("models", "predictor_memory.joblib"))
    meta["seconds"] = round(time.time() - t0, 1)
    if save:
        pred.save(path("models", "predictor.joblib"))
        with open(path("models", "train_meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
    if verbose:
        print(f"[train] {meta['n_train']} rows, MAPIE backend={pred.backend}, static(cpu)={pred.static_levels}, {meta['seconds']}s")
    return pred, meta


# ----------------------------------------------------------------------------- bundles
def make_bundle(df: pd.DataFrame, pred: Predictor, cfg: dict) -> dict:
    s = cfg["sim"]
    d = df["demand"]
    X = build_features(d, cfg)
    ok = core_ok(X).values
    mu, lo, hi = (np.full(len(d), np.nan) for _ in range(3))
    mu[ok], lo[ok], hi[ok] = pred.predict(X[ok])
    ci = context_inputs(d, cfg)
    start = int(s["warmup_days"] * 1440)
    return {
        "d": d.values, "ci": df["ci"].values, "mu": mu, "lo": lo, "hi": hi,
        "recent": ci["recent_mean"].values, "q_hi": ci["q_hi"].values, "q_lo": ci["q_lo"].values,
        "start": start, "n": len(d) - start, "X": X, "y": build_target(d, s["decision_interval"]).values,
    }


def _metrics(alloc, b, cfg):
    sl = slice(b["start"], b["start"] + b["n"])
    return evaluate(alloc, b["d"][sl], b["ci"][sl], cfg)


ABLATIONS = {
    "CA-SPTS (full)": {},
    "w/o context (=Static-SPTS)": {"policy": "static_spts"},
    "w/o risk budget (weights only)": {"risk_budget": False},
    "w/o carbon scaling": {"green": False},
    "w/o MAPIE (fixed 10% sigma)": {"use_mapie": False},
    "w/o energy term": {"ablate": ("energy",)},
    "w/o reliability term": {"ablate": ("reliability",)},
    "w/o cost term": {"ablate": ("cost",)},
}


def run_experiments(cfg: dict, pred: Predictor, trace: dict | None = None, verbose: bool = True) -> dict[str, pd.DataFrame]:
    outdir("results")
    sp = get_splits(cfg, trace)
    levels = getattr(pred, "static_levels", None) or static_levels(sp["train"], cfg)
    rows, abl_rows, pred_rows, example = [], [], [], None
    for prof, seed, df in sp["eval"]:
        b = make_bundle(df, pred, cfg)
        static_level = levels.get(prof, next(iter(levels.values())))
        sl = slice(b["start"], b["start"] + b["n"])
        allocs = {p: run_policy(p, b, cfg, static_level) for p in POLICIES}
        for p, a in allocs.items():
            rows.append({"profile": prof, "seed": seed, "policy": p, **_metrics(a, b, cfg)})
        for name, kw in ABLATIONS.items():
            kw = dict(kw)
            pol = kw.pop("policy", "ca_spts")
            a = run_policy(pol, b, cfg, static_level, **kw) if pol == "ca_spts" else allocs[pol]
            abl_rows.append({"profile": prof, "seed": seed, "variant": name, **_metrics(a, b, cfg)})
        # prediction quality on the evaluated window
        y, mu, lo, hi = b["y"][sl], b["mu"][sl], b["lo"][sl], b["hi"][sl]
        ok = ~np.isnan(y)
        y, mu, lo, hi = y[ok], mu[ok], lo[ok], hi[ok]
        pers = b["X"]["lag_1"].values[sl][ok]
        max5 = b["X"]["max_5"].values[sl][ok]
        wk = b["X"]["seas_peak_10080"].values[sl][ok]
        models = [("XGBoost", mu), ("Persistence (last value)", pers), ("Max of last 5 min", max5)]
        if np.isfinite(wk).all():
            models.append(("Same time last week (seasonal naive)", wk))
        for mname, yhat in models:
            pred_rows.append({"profile": prof, "seed": seed, "model": mname, "MAE": np.mean(np.abs(y - yhat)),
                              "RMSE": np.sqrt(np.mean((y - yhat) ** 2)),
                              "under_pred_pct": 100 * np.mean(yhat < y)})
        pred_rows.append({"profile": prof, "seed": seed, "model": "MAPIE interval", "PICP_pct": 100 * np.mean((y >= lo) & (y <= hi)),
                          "mean_width": np.mean(hi - lo)})
        if example is None or (prof == "spiky" and seed == 0):
            ctx = detect_context(b["mu"][b["start"]::cfg["sim"]["decision_interval"]], b["recent"][b["start"]::cfg["sim"]["decision_interval"]],
                                 b["q_hi"][b["start"]::cfg["sim"]["decision_interval"]], b["q_lo"][b["start"]::cfg["sim"]["decision_interval"]], cfg)
            example = pd.DataFrame({"demand": b["d"][sl], **{p: a for p, a in allocs.items()}})
            example["context"] = np.repeat(ctx, cfg["sim"]["decision_interval"])[: b["n"]]
            example.attrs["name"] = f"{prof}-{seed}"
    runs = pd.DataFrame(rows)
    abl = pd.DataFrame(abl_rows)
    pm = pd.DataFrame(pred_rows)
    runs.to_csv(path("results", "runs.csv"), index=False)
    abl.to_csv(path("results", "ablation_runs.csv"), index=False)
    pm.to_csv(path("results", "prediction_runs.csv"), index=False)
    if example is not None:
        example.to_csv(path("results", "example_trace.csv"), index=False)
    res = {"runs": runs, "ablation_runs": abl, "prediction_runs": pm}
    res.update(summarise(runs, abl, pm))
    res["stats"] = paired_stats(runs)
    res["stats"].to_csv(path("results", "stats.csv"), index=False)
    if verbose:
        print(f"[experiment] {len(sp['eval'])} series x {len(POLICIES)} policies -> results/")
    return res


def run_sweep(cfg: dict, pred: Predictor, trace: dict | None = None, scales=(0.1, 0.25, 0.5, 1, 2, 4, 8), verbose: bool = True) -> pd.DataFrame:
    """Matched-SLA comparison: scale every risk budget by lambda and trace the SLA-vs-cost/energy frontier of
    CA-SPTS and Static-SPTS. A policy that is better at the *same* SLA level lies on a lower frontier."""
    sp = get_splits(cfg, trace)
    levels = getattr(pred, "static_levels", None) or static_levels(sp["train"], cfg)
    bundles = [(prof, seed, make_bundle(df, pred, cfg)) for prof, seed, df in sp["eval"]]
    rows = []
    for lam in scales:
        c = copy.deepcopy(cfg)
        rb = c["caspts"]["risk_budget"]
        rb["by_context"] = {k: min(v * lam, 0.5) for k, v in rb["by_context"].items()}
        rb["static"] = min(rb["static"] * lam, 0.5)
        for prof, seed, b in bundles:
            for pol in ("static_spts", "ca_spts"):
                lvl = levels.get(prof, next(iter(levels.values())))
                rows.append({"scale": lam, "policy": pol, "profile": prof, "seed": seed, **_metrics(run_policy(pol, b, c, lvl), b, c)})
    df = pd.DataFrame(rows)
    df.to_csv(path("results", "sweep_runs.csv"), index=False)
    summ = df.groupby(["scale", "policy"]).mean(numeric_only=True).reset_index().drop(columns=["seed"], errors="ignore")
    summ.to_csv(path("results", "sweep.csv"), index=False)
    if verbose:
        print(f"[sweep] {len(scales)} risk-budget scales x 2 policies -> results/sweep.csv")
    return summ


# ----------------------------------------------------------------------------- statistics
def summarise(runs, abl, pm) -> dict[str, pd.DataFrame]:
    metrics = list(LOWER_BETTER)

    def ms(df, by):
        g = df.groupby(by)[metrics]
        m, sd = g.mean(), g.std()
        out = m.copy()
        for c in metrics:
            out[c] = m[c].map("{:.2f}".format) + " ± " + sd[c].fillna(0).map("{:.2f}".format)
        return m.reset_index(), out.reset_index()

    summary_num, summary_txt = ms(runs, "policy")
    summary_num["policy"] = pd.Categorical(summary_num["policy"], POLICIES)
    summary_num = summary_num.sort_values("policy")
    summary_txt["policy"] = pd.Categorical(summary_txt["policy"], POLICIES)
    summary_txt = summary_txt.sort_values("policy")
    by_prof_num, by_prof_txt = ms(runs, ["profile", "policy"])
    abl_num, abl_txt = ms(abl, "variant")
    summary_num.to_csv(path("results", "summary.csv"), index=False)
    summary_txt.to_csv(path("results", "summary_pm.csv"), index=False)
    by_prof_num.to_csv(path("results", "summary_by_profile.csv"), index=False)
    abl_num.to_csv(path("results", "ablation.csv"), index=False)
    pmm = pm.groupby("model").mean(numeric_only=True).reset_index().drop(columns=["seed"], errors="ignore")
    pmm.to_csv(path("results", "prediction_metrics.csv"), index=False)
    return {"summary": summary_num, "summary_pm": summary_txt, "by_profile": by_prof_num, "ablation": abl_num,
            "ablation_pm": abl_txt, "prediction": pmm}


def holm(p: np.ndarray) -> np.ndarray:
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def paired_stats(runs: pd.DataFrame, ref: str = "ca_spts", n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Paired Wilcoxon signed-rank (CA-SPTS vs each baseline) over (profile, seed) runs, Holm-corrected per metric."""
    rng = np.random.default_rng(seed)
    rows = []
    for metric, lower_better in LOWER_BETTER.items():
        piv = runs.pivot_table(index=["profile", "seed"], columns="policy", values=metric)
        pvals, tmp = [], []
        for other in [p for p in POLICIES if p != ref]:
            diff = (piv[ref] - piv[other]).values
            try:
                p = wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0
            except ValueError:
                p = 1.0
            boots = rng.choice(diff, (n_boot, len(diff))).mean(1)
            lo, hi = np.percentile(boots, [2.5, 97.5])
            dz = diff.mean() / (diff.std(ddof=1) + 1e-12) if len(diff) > 1 else np.nan
            better = (diff.mean() < 0) if lower_better else (diff.mean() > 0)
            tmp.append({"metric": metric, "vs": other, "n": len(diff), "mean_diff(CA-SPTS - other)": diff.mean(),
                        "ci95_lo": lo, "ci95_hi": hi, "cohen_dz": dz, "p_raw": p, "ca_spts_better": bool(better) and diff.mean() != 0})
            pvals.append(p)
        adj = holm(np.array(pvals))
        for r, a in zip(tmp, adj):
            r["p_holm"] = a
            r["significant@0.05"] = bool(a < 0.05)
            rows.append(r)
    return pd.DataFrame(rows)


def dominates(a: pd.Series, b: pd.Series, cols=("sla_violation_pct", "energy_kwh", "cost_usd")) -> bool:
    return all(a[c] <= b[c] for c in cols) and any(a[c] < b[c] for c in cols)


__all__ = ["train", "run_experiments", "get_splits", "LABELS"]
