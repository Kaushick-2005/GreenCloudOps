"""Figures and an auto-generated Markdown report from results/*.csv (no numbers are hard-coded)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .config import outdir, path
from .policies import LABELS, POLICIES


def _lab(p):
    return LABELS.get(p, p)


def make_figures(res: dict) -> list[str]:
    fig_dir = outdir("results", "figures")
    runs, summ = res["runs"], res["summary"].copy()
    summ["label"] = summ["policy"].astype(str).map(_lab)
    sd = runs.groupby("policy").std(numeric_only=True).reindex(summ["policy"].astype(str)).reset_index()
    files = []

    fig, ax = plt.subplots(1, 4, figsize=(17, 3.8))
    for a, (col, title) in zip(ax, [("sla_violation_pct", "SLA violation (% minutes)"), ("energy_kwh", "Energy (kWh)"),
                                    ("cost_usd", "Cost (USD)"), ("reliability_pct", "Reliability (% work served)")]):
        a.bar(summ["label"], summ[col], yerr=sd[col].values, color=["#7aa6c2"] * 6 + ["#2e8b57"], capsize=3)
        a.set_title(title, fontsize=10)
        a.tick_params(axis="x", rotation=60, labelsize=8)
    fig.tight_layout()
    f = str(fig_dir / "fig1_policy_comparison.png")
    fig.savefig(f, dpi=150)
    plt.close(fig)
    files.append(f)

    fig, ax = plt.subplots(figsize=(6, 4.5))
    for _, r in summ.iterrows():
        ax.scatter(r["energy_kwh"], r["sla_violation_pct"], s=70, color="#2e8b57" if r["policy"] == "ca_spts" else "#4c72b0")
        ax.annotate(r["label"], (r["energy_kwh"], r["sla_violation_pct"]), fontsize=7, xytext=(4, 4), textcoords="offset points")
    ax.set_xlabel("Energy (kWh, lower better)")
    ax.set_ylabel("SLA violation % (lower better)")
    ax.set_title("Energy vs SLA trade-off (mean over runs)")
    fig.tight_layout()
    f = str(fig_dir / "fig2_pareto.png")
    fig.savefig(f, dpi=150)
    plt.close(fig)
    files.append(f)

    try:
        ex = pd.read_csv(path("results", "example_trace.csv")).iloc[:720]
        fig, ax = plt.subplots(figsize=(11, 4))
        ax.plot(ex["demand"], color="k", lw=1, label="demand")
        for p, c in (("hpa", "#dd8452"), ("pred_headroom", "#8172b3"), ("ca_spts", "#2e8b57")):
            ax.plot(ex[p], color=c, lw=1.2, label=_lab(p))
        ax.set_xlabel("minute")
        ax.set_ylabel("cores")
        ax.legend(fontsize=8)
        ax.set_title("Example trace: demand vs allocation")
        fig.tight_layout()
        f = str(fig_dir / "fig3_example_timeline.png")
        fig.savefig(f, dpi=150)
        plt.close(fig)
        files.append(f)

        fig, ax = plt.subplots(figsize=(4.5, 3.5))
        ex["context"].value_counts().reindex(["surge", "peak", "normal", "idle"]).fillna(0).plot.bar(ax=ax, color="#55a868")
        ax.set_title("Context distribution (example run)")
        fig.tight_layout()
        f = str(fig_dir / "fig4_context_distribution.png")
        fig.savefig(f, dpi=150)
        plt.close(fig)
        files.append(f)
    except FileNotFoundError:
        pass

    abl = res["ablation"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for a, col in zip(ax, ["sla_violation_pct", "energy_kwh"]):
        a.barh(abl["variant"], abl[col], color="#c44e52")
        a.set_title(col)
    fig.tight_layout()
    f = str(fig_dir / "fig5_ablation.png")
    fig.savefig(f, dpi=150)
    plt.close(fig)
    files.append(f)
    try:
        sw = pd.read_csv(path("results", "sweep.csv"))
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for a, col, xl in zip(ax, ["cost_usd", "energy_kwh"], ["Cost (USD)", "Energy (kWh)"]):
            for pol, c in (("static_spts", "#4c72b0"), ("ca_spts", "#2e8b57")):
                d = sw[sw["policy"] == pol].sort_values("scale")
                a.plot(d[col], d["sla_violation_pct"], "o-", color=c, label=_lab(pol))
            a.set_xlabel(xl)
            a.set_ylabel("SLA violation % (lower better)")
            a.set_title("Matched-SLA frontier (risk-budget sweep)")
            a.legend(fontsize=8)
        fig.tight_layout()
        f = str(fig_dir / "fig6_matched_sla_frontier.png")
        fig.savefig(f, dpi=150)
        plt.close(fig)
        files.append(f)
    except FileNotFoundError:
        pass
    return files


def write_report(res: dict, mode: str) -> str:
    keep = ["policy", "sla_violation_pct", "saturation_pct", "reliability_pct", "mean_utilisation_pct", "waste_pct", "energy_kwh", "cost_usd", "carbon_kg"]
    s = res["summary_pm"][keep].copy()
    s["policy"] = s["policy"].astype(str).map(_lab)
    st = res["stats"]
    st = st[st["metric"].isin(["sla_violation_pct", "energy_kwh", "cost_usd", "reliability_pct"])].copy()
    for c in ("mean_diff(CA-SPTS - other)", "ci95_lo", "ci95_hi", "cohen_dz"):
        st[c] = st[c].round(3)
    st["p_holm"] = st["p_holm"].map("{:.4f}".format)
    ab = res["ablation_pm"][["variant", "sla_violation_pct", "reliability_pct", "energy_kwh", "cost_usd", "carbon_kg"]]
    try:
        sw = pd.read_csv(path("results", "sweep.csv"))[["scale", "policy", "sla_violation_pct", "reliability_pct", "energy_kwh", "cost_usd"]].round(3)
        sweep_txt = ("## Matched-SLA sweep (all risk budgets scaled by `scale`)\nCompare policies at equal SLA violation, not at one operating point "
                     "(`fig6_matched_sla_frontier.png`).\n\n" + sw.to_markdown(index=False) + "\n")
    except FileNotFoundError:
        sweep_txt = ""
    n_runs = res["runs"][["profile", "seed"]].drop_duplicates().shape[0]
    txt = f"""# GreenCloudOps results ({mode})

> Auto-generated by `python -m greencloudops.cli report`. **{mode}** results: values come from the cluster
> *simulator* in `src/greencloudops/simulate.py` with the assumptions in `config/config.yaml`.
> They demonstrate the pipeline; claims in a paper must come from live-cluster runs (docs/RUNBOOK_K8S.md).
> `*` Pred+Headroom is an extra, stronger baseline (fixed 1/SLO headroom on the forecast).

Runs: {n_runs} workload series x {len(POLICIES)} policies. Mean ± std over runs.

## Policy comparison
{s.to_markdown(index=False)}

## Prediction quality
{res['prediction'].round(3).to_markdown(index=False)}

## Paired statistics (CA-SPTS vs each policy, Wilcoxon signed-rank, Holm-corrected)
{st[['metric','vs','mean_diff(CA-SPTS - other)','ci95_lo','ci95_hi','cohen_dz','p_holm','significant@0.05','ca_spts_better']].to_markdown(index=False)}

## Ablation (CA-SPTS variants)
{ab.to_markdown(index=False)}

{sweep_txt}
Figures: `results/figures/`.
"""
    with open(path("results", "report.md"), "w", encoding="utf-8") as f:
        f.write(txt)
    return txt
