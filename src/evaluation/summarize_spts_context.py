from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
METRICS = ROOT / "results" / "metrics"
FIGURES = ROOT / "results" / "figures"

static_path = METRICS / "static_spts_results.csv"
ca_path = METRICS / "ca_spts_controlled_results.csv"

for path in (static_path, ca_path):
    if not path.exists():
        raise FileNotFoundError(f"Required experiment result missing: {path}")

static = pd.read_csv(static_path)
ca = pd.read_csv(ca_path)


def selected_rows(df, prefix):
    selected = df[
        df["Selected"].astype(str).str.lower().eq("true")
    ].copy()

    if selected["Timestamp"].duplicated().any():
        raise ValueError(f"{prefix}: multiple selected candidates per timestamp")

    return selected[
        ["Timestamp", "Context", "Candidate", "Recommended_CPU_m"]
    ].rename(columns={
        "Context": f"{prefix}_context",
        "Candidate": f"{prefix}_candidate",
        "Recommended_CPU_m": f"{prefix}_cpu_m",
    })


s = selected_rows(static, "static")
c = selected_rows(ca, "ca")

comparison = s.merge(
    c, on="Timestamp", how="outer", validate="one_to_one", indicator=True
)

if not comparison["_merge"].eq("both").all():
    raise ValueError("Static-SPTS and CA-SPTS timestamps do not match.")

if not (comparison["static_context"] == comparison["ca_context"]).all():
    raise ValueError("Context labels differ between methods.")

comparison["decision_changed"] = (
    comparison["static_candidate"] != comparison["ca_candidate"]
)
comparison["cpu_changed"] = (
    comparison["static_cpu_m"] != comparison["ca_cpu_m"]
)

summary = comparison.groupby("static_context").agg(
    observations=("Timestamp", "size"),
    decision_changes=("decision_changed", "sum"),
    cpu_changes=("cpu_changed", "sum"),
    static_mean_cpu_m=("static_cpu_m", "mean"),
    ca_mean_cpu_m=("ca_cpu_m", "mean"),
).reset_index()

summary = summary.rename(columns={"static_context": "context"})
summary["decision_change_pct"] = (
    100 * summary["decision_changes"] / summary["observations"]
)
summary["mean_cpu_difference_m"] = (
    summary["ca_mean_cpu_m"] - summary["static_mean_cpu_m"]
)

order = ["normal", "traffic_spike", "low_utilization", "high_sla_risk"]
summary["_order"] = summary["context"].map(
    {name: i for i, name in enumerate(order)}
)
summary = summary.sort_values("_order").drop(columns="_order")

out_csv = METRICS / "spts_context_comparison.csv"
summary.to_csv(out_csv, index=False, float_format="%.4f")

fig, ax = plt.subplots(figsize=(8, 4.8))
bars = ax.bar(
    summary["context"],
    summary["decision_change_pct"],
)
ax.set_title("CA-SPTS Decision Changes by Cluster Context")
ax.set_xlabel("Detected cluster context")
ax.set_ylabel("Recommendations changed (%)")
ax.set_ylim(0, max(10, summary["decision_change_pct"].max() * 1.25))
ax.tick_params(axis="x", rotation=20)
ax.grid(axis="y", linestyle="--", alpha=0.35)
ax.set_axisbelow(True)

for bar, row in zip(bars, summary.itertuples()):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 1,
        f"{row.decision_change_pct:.1f}%\n(n={row.observations})",
        ha="center",
        va="bottom",
        fontsize=9,
    )

fig.tight_layout()
out_fig = FIGURES / "spts_context_decision_changes.png"
fig.savefig(out_fig, dpi=300, bbox_inches="tight")
plt.close(fig)

print("\nContext-level comparison:")
print(summary.round(3).to_string(index=False))
print(f"\nCSV saved: {out_csv.relative_to(ROOT)}")
print(f"Figure saved: {out_fig.relative_to(ROOT)}")
print("\nInterpretation boundary:")
print(
    "These results measure changes in selected recommendations, "
    "not measured energy savings or SLA improvements."
)
