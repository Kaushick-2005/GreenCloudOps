
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# --------------------------------------------------
# GreenCloudOps: Revised prediction evaluation plots
# --------------------------------------------------

OUTPUT_DIR = Path("results/figures")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Consistent typography for conference-paper figures
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 10,
    "axes.titlesize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

# Revised aggregate evaluation results
overall = pd.DataFrame({
    "Model": [
        "Persistence",
        "Expanding-window XGBoost",
        "Recent-window XGBoost",
    ],
    "MAE (mCPU)": [8.851, 16.999, 15.303],
    "RMSE (mCPU)": [14.595, 24.419, 22.924],
})

# Revised phase-wise MAE results
phase_data = {
    "Phase": [
        "Normal",
        "Traffic spike",
        "Low utilization",
        "Recovery",
    ],
    "Persistence": [17.083, 11.192, 7.096, 6.365],
    "Expanding-window XGBoost": [
        11.261, 23.667, 19.049, 9.606
    ],
    "Recent-window XGBoost": [
        11.261, 22.105, 19.342, 5.394
    ],
}

phase_df = pd.DataFrame(phase_data)

# Percentage change in MAE relative to persistence.
# Negative values mean lower MAE than persistence.
relative_change = pd.DataFrame({
    "Phase": phase_df["Phase"],
    "Expanding-window XGBoost": [
        -34.083, 111.456, 168.443, 50.915
    ],
    "Recent-window XGBoost": [
        -34.083, 97.499, 172.575, -15.257
    ],
})


def save_figure(fig, filename):
    """Save each figure as high-resolution PNG and vector PDF."""
    fig.savefig(OUTPUT_DIR / f"{filename}.png", dpi=300)
    fig.savefig(OUTPUT_DIR / f"{filename}.pdf")
    plt.close(fig)
    print(f"Saved: {filename}.png and {filename}.pdf")


# ==================================================
# FIGURE 1: Overall MAE and RMSE comparison
# ==================================================

fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))

metrics = [
    ("MAE (mCPU)", "Mean Absolute Error"),
    ("RMSE (mCPU)", "Root Mean Squared Error"),
]

for ax, (column, title) in zip(axes, metrics):
    values = overall[column].to_numpy()
    bars = ax.bar(overall["Model"], values)

    ax.set_title(title)
    ax.set_ylabel("Error (mCPU)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", rotation=20)

    for bar, value in zip(bars, values):
        ax.annotate(
            f"{value:.3f}",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            fontsize=8,
        )

fig.suptitle(
    "Overall CPU Prediction Error: GreenCloudOps",
    fontsize=12,
)
fig.tight_layout()
save_figure(fig, "fig1_overall_prediction_error")


# ==================================================
# FIGURE 2: Phase-wise MAE comparison
# ==================================================

fig, ax = plt.subplots(figsize=(9, 4.5))

x = np.arange(len(phase_df))
width = 0.25

models = [
    "Persistence",
    "Expanding-window XGBoost",
    "Recent-window XGBoost",
]

for i, model in enumerate(models):
    offset = (i - 1) * width
    bars = ax.bar(
        x + offset,
        phase_df[model],
        width,
        label=model,
    )

    ax.bar_label(
        bars,
        fmt="%.1f",
        padding=2,
        fontsize=7,
    )

ax.set_title("Phase-wise CPU Prediction MAE")
ax.set_ylabel("MAE (mCPU)")
ax.set_xlabel("Workload phase")
ax.set_xticks(x)
ax.set_xticklabels(phase_df["Phase"])
ax.grid(axis="y", linestyle="--", alpha=0.4)
ax.set_axisbelow(True)
ax.legend(loc="upper left", frameon=True)

fig.tight_layout()
save_figure(fig, "fig2_phasewise_mae")


# ==================================================
# FIGURE 3: Relative MAE change vs persistence
# ==================================================

fig, ax = plt.subplots(figsize=(8.5, 4.5))

x = np.arange(len(relative_change))
width = 0.32

for i, model in enumerate([
    "Expanding-window XGBoost",
    "Recent-window XGBoost",
]):
    offset = (i - 0.5) * width
    values = relative_change[model].to_numpy()

    bars = ax.bar(
        x + offset,
        values,
        width,
        label=model,
    )

    ax.bar_label(
        bars,
        fmt="%.1f%%",
        padding=3,
        fontsize=8,
    )

ax.axhline(0, linewidth=1)
ax.set_title("Relative MAE Change Compared with Persistence")
ax.set_ylabel("MAE change (%)")
ax.set_xlabel("Workload phase")
ax.set_xticks(x)
ax.set_xticklabels(relative_change["Phase"])
ax.grid(axis="y", linestyle="--", alpha=0.4)
ax.set_axisbelow(True)
ax.legend(loc="upper left")

fig.tight_layout()
save_figure(fig, "fig3_relative_mae_change")


# ==================================================
# Export plotted values for reproducibility
# ==================================================

overall.to_csv(
    OUTPUT_DIR / "overall_prediction_results.csv",
    index=False,
)

phase_df.to_csv(
    OUTPUT_DIR / "phasewise_prediction_results.csv",
    index=False,
)

relative_change.to_csv(
    OUTPUT_DIR / "relative_mae_change.csv",
    index=False,
)

print("\nAll revised prediction graphs generated.")
print(f"Output directory: {OUTPUT_DIR.resolve()}")
