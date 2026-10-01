
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# Output directory
OUTPUT_DIR = Path("results/figures")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# IEEE-style figure settings
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 10,
    "axes.titlesize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


# =====================================================
# FIGURE 1 (Paper Fig. 2):
# CA-SPTS vs Static-SPTS decision changes by context
# =====================================================

contexts = [
    "Normal workload",
    "Traffic spike",
    "Low utilization",
    "High SLA risk",
]

observations = np.array([118, 54, 45, 3])
changed_decisions = np.array([0, 25, 7, 2])

change_rates = changed_decisions / observations * 100

fig, ax = plt.subplots(figsize=(7.2, 4.2))

bars = ax.bar(
    contexts,
    change_rates,
    width=0.62,
    edgecolor="black",
    linewidth=0.6,
)

ax.set_ylabel("Changed decisions (%)")
ax.set_xlabel("Workload context")
ax.set_title("CA-SPTS Decision Changes Relative to Static-SPTS")
ax.set_ylim(0, 80)
ax.grid(axis="y", linestyle="--", alpha=0.4)
ax.set_axisbelow(True)

ax.bar_label(
    bars,
    labels=[f"{rate:.2f}%\n({changed}/{total})"
            for rate, changed, total
            in zip(change_rates, changed_decisions, observations)],
    padding=4,
    fontsize=8,
)

plt.xticks(rotation=12, ha="right")
fig.tight_layout()

fig.savefig(OUTPUT_DIR / "fig2_caspts_decision_changes.png")
fig.savefig(OUTPUT_DIR / "fig2_caspts_decision_changes.pdf")
plt.close(fig)


# =====================================================
# FIGURE 2 (Paper Fig. 3):
# Leading features by mean absolute SHAP value
# =====================================================

features = [
    "total_cpu_m",
    "Throughput_RPS",
    "cpu_rolling_mean_3",
    "throughput_rolling_mean_3",
]

mean_abs_shap = [7.30, 5.14, 3.84, 3.68]

# Sort from smallest to largest for a horizontal bar chart
order = np.argsort(mean_abs_shap)
sorted_features = [features[i] for i in order]
sorted_shap = [mean_abs_shap[i] for i in order]

fig, ax = plt.subplots(figsize=(7.2, 4.2))

bars = ax.barh(
    sorted_features,
    sorted_shap,
    edgecolor="black",
    linewidth=0.6,
)

ax.set_xlabel("Mean absolute SHAP value")
ax.set_ylabel("Input feature")
ax.set_title("Leading Features in XGBoost CPU Prediction")
ax.grid(axis="x", linestyle="--", alpha=0.4)
ax.set_axisbelow(True)

ax.bar_label(
    bars,
    fmt="%.2f",
    padding=4,
    fontsize=9,
)

ax.set_xlim(0, max(mean_abs_shap) * 1.22)
fig.tight_layout()

fig.savefig(OUTPUT_DIR / "fig3_shap_feature_importance.png")
fig.savefig(OUTPUT_DIR / "fig3_shap_feature_importance.pdf")
plt.close(fig)

print("Both figures generated successfully.")
print(f"Output directory: {OUTPUT_DIR.resolve()}")
