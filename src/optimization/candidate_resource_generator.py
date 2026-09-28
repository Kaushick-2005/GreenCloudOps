"""
GreenCloudOps
Candidate Resource Allocation Generator

Purpose:
    Generate feasible Kubernetes CPU resource-allocation candidates
    from XGBoost + MAPIE CPU predictions.

Candidates:
    1. Conservative
    2. Balanced
    3. Aggressive

Important:
    This module ONLY generates candidates.
    CA-SPTS is responsible for selecting the optimal candidate.

Input:
    results/metrics/mapie_cpu_predictions.csv

Output:
    results/metrics/candidate_resource_allocations.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# Project paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    PROJECT_ROOT
    / "results"
    / "metrics"
    / "mapie_cpu_predictions.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "metrics"
)

OUTPUT_PATH = (
    OUTPUT_DIR
    / "candidate_resource_allocations.csv"
)


# ============================================================
# Candidate configuration
# ============================================================

# Multipliers applied to predicted CPU demand.
#
# Conservative:
#     More CPU capacity to reduce performance/SLA risk.
#
# Balanced:
#     Moderate CPU allocation.
#
# Aggressive:
#     Lower CPU allocation to improve resource efficiency.
#
# These are initial experimental parameters, NOT claimed optimal
# values. They can later be evaluated through sensitivity analysis.

CANDIDATE_MULTIPLIERS = {
    "conservative": 1.30,
    "balanced": 1.15,
    "aggressive": 1.00,
}


# ============================================================
# Kubernetes CPU constraints
# ============================================================

# Minimum CPU request considered by this prototype.
#
# Kubernetes CPU is represented in millicores:
#
#     1000 m = 1 CPU core
#
MIN_CPU_M = 10.0

# Maximum CPU allocation available to the application.
#
# This is a prototype constraint and should eventually be replaced
# by the measured allocatable CPU capacity of the Kubernetes node.
MAX_CPU_M = 2000.0

# CPU request rounding granularity.
#
# Example:
#     137.4 m -> 140 m
#
CPU_GRANULARITY_M = 10.0


# ============================================================
# Helper functions
# ============================================================

def round_cpu(cpu_m):
    """
    Round CPU allocation upward to the configured granularity.

    Rounding upward avoids allocating less CPU than the calculated
    candidate requirement.
    """

    return (
        np.ceil(cpu_m / CPU_GRANULARITY_M)
        * CPU_GRANULARITY_M
    )


def enforce_cpu_bounds(cpu_m):
    """
    Enforce minimum and maximum CPU allocation constraints.
    """

    cpu_m = max(
        MIN_CPU_M,
        cpu_m
    )

    cpu_m = min(
        MAX_CPU_M,
        cpu_m
    )

    return cpu_m


def calculate_headroom(
    allocated_cpu_m,
    predicted_cpu_m
):
    """
    Calculate CPU headroom relative to predicted demand.

    Positive value:
        allocation exceeds prediction.

    Zero:
        allocation approximately equals prediction.

    Negative value:
        allocation is below prediction.
    """

    if predicted_cpu_m <= 0:
        return 0.0

    return (
        (
            allocated_cpu_m
            - predicted_cpu_m
        )
        / predicted_cpu_m
    ) * 100.0


def load_predictions():
    """
    Load XGBoost + MAPIE prediction results.
    """

    if not INPUT_PATH.exists():

        raise FileNotFoundError(
            "\nPrediction file not found:\n"
            f"{INPUT_PATH}\n\n"
            "Run the MAPIE experiment first:\n"
            "python src/prediction/train_mapie_experiment.py"
        )

    df = pd.read_csv(INPUT_PATH)

    required_columns = [
        "Timestamp",
        "Actual_CPU_m",
        "Predicted_CPU_m",
        "Lower_Bound_CPU_m",
        "Upper_Bound_CPU_m",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:

        raise ValueError(
            "Missing required columns in MAPIE output:\n"
            + "\n".join(missing_columns)
        )

    df["Timestamp"] = pd.to_datetime(
        df["Timestamp"],
        errors="coerce"
    )

    df = df.dropna(
        subset=[
            "Timestamp",
            "Predicted_CPU_m",
            "Lower_Bound_CPU_m",
            "Upper_Bound_CPU_m",
        ]
    ).reset_index(drop=True)

    return df


# ============================================================
# Candidate generation
# ============================================================

def generate_candidates(prediction_row):
    """
    Generate conservative, balanced, and aggressive candidates
    for one prediction observation.
    """

    timestamp = prediction_row["Timestamp"]

    actual_cpu_m = prediction_row["Actual_CPU_m"]

    predicted_cpu_m = prediction_row["Predicted_CPU_m"]

    lower_cpu_m = prediction_row["Lower_Bound_CPU_m"]

    upper_cpu_m = prediction_row["Upper_Bound_CPU_m"]

    candidates = []

    for candidate_name, multiplier in (
        CANDIDATE_MULTIPLIERS.items()
    ):

        # ----------------------------------------------------
        # Base allocation
        # ----------------------------------------------------

        raw_allocation_m = (
            predicted_cpu_m
            * multiplier
        )

        # ----------------------------------------------------
        # Round upward to Kubernetes CPU granularity
        # ----------------------------------------------------

        rounded_allocation_m = round_cpu(
            raw_allocation_m
        )

        # ----------------------------------------------------
        # Enforce resource constraints
        # ----------------------------------------------------

        allocated_cpu_m = enforce_cpu_bounds(
            rounded_allocation_m
        )

        # ----------------------------------------------------
        # Feasibility
        # ----------------------------------------------------

        feasible = (
            allocated_cpu_m >= MIN_CPU_M
            and
            allocated_cpu_m <= MAX_CPU_M
        )

        # ----------------------------------------------------
        # Headroom
        # ----------------------------------------------------

        headroom_pct = calculate_headroom(
            allocated_cpu_m,
            predicted_cpu_m
        )

        # ----------------------------------------------------
        # Prediction uncertainty
        # ----------------------------------------------------

        interval_width_m = (
            upper_cpu_m
            - lower_cpu_m
        )

        if predicted_cpu_m > 0:

            uncertainty_ratio = (
                interval_width_m
                / predicted_cpu_m
            )

        else:

            uncertainty_ratio = 0.0

        # ----------------------------------------------------
        # Store candidate
        # ----------------------------------------------------

        candidates.append(
            {
                "Timestamp": timestamp,

                "Candidate": candidate_name,

                "Predicted_CPU_m": predicted_cpu_m,

                "Actual_CPU_m": actual_cpu_m,

                "Prediction_Lower_Bound_m": lower_cpu_m,

                "Prediction_Upper_Bound_m": upper_cpu_m,

                "Prediction_Interval_Width_m":
                    interval_width_m,

                "Uncertainty_Ratio":
                    uncertainty_ratio,

                "Multiplier":
                    multiplier,

                "Raw_Allocation_m":
                    raw_allocation_m,

                "CPU_Request_m":
                    allocated_cpu_m,

                "Headroom_pct":
                    headroom_pct,

                "Min_CPU_m":
                    MIN_CPU_M,

                "Max_CPU_m":
                    MAX_CPU_M,

                "Feasible":
                    feasible,
            }
        )

    return candidates


# ============================================================
# Main
# ============================================================

def main():

    print("=" * 70)
    print("GreenCloudOps Candidate Resource Allocation Generator")
    print("=" * 70)

    print()
    print(f"Input:  {INPUT_PATH}")
    print(f"Output: {OUTPUT_PATH}")
    print()

    # --------------------------------------------------------
    # Load MAPIE predictions
    # --------------------------------------------------------

    df = load_predictions()

    print(
        f"Prediction observations loaded: {len(df)}"
    )

    print()

    # --------------------------------------------------------
    # Generate candidates
    # --------------------------------------------------------

    all_candidates = []

    for _, row in df.iterrows():

        candidates = generate_candidates(row)

        all_candidates.extend(
            candidates
        )

    candidates_df = pd.DataFrame(
        all_candidates
    )

    # --------------------------------------------------------
    # Validate
    # --------------------------------------------------------

    if candidates_df.empty:

        raise RuntimeError(
            "No resource allocation candidates were generated."
        )

    invalid_candidates = candidates_df[
        ~candidates_df["Feasible"]
    ]

    if not invalid_candidates.empty:

        raise RuntimeError(
            "Infeasible candidates detected:\n"
            f"{invalid_candidates}"
        )

    # --------------------------------------------------------
    # Sort output
    # --------------------------------------------------------

    candidates_df = candidates_df.sort_values(
        [
            "Timestamp",
            "Candidate",
        ]
    ).reset_index(drop=True)

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    candidates_df.to_csv(
        OUTPUT_PATH,
        index=False
    )

    # ========================================================
    # Summary
    # ========================================================

    print()
    print("=" * 70)
    print("CANDIDATE GENERATION RESULTS")
    print("=" * 70)

    print(
        f"Prediction observations: "
        f"{len(df)}"
    )

    print(
        f"Candidates generated: "
        f"{len(candidates_df)}"
    )

    print(
        f"Candidates per observation: "
        f"{len(candidates_df) // len(df)}"
    )

    print()

    print("Candidate allocation summary:")

    summary = (
        candidates_df
        .groupby("Candidate")["CPU_Request_m"]
        .agg(
            [
                "count",
                "mean",
                "min",
                "max",
            ]
        )
        .round(2)
    )

    print(summary)

    print()

    print("Headroom summary (%):")

    headroom_summary = (
        candidates_df
        .groupby("Candidate")["Headroom_pct"]
        .mean()
        .round(2)
    )

    print(headroom_summary)

    print()

    print("Feasibility:")

    print(
        candidates_df["Feasible"]
        .value_counts()
        .to_string()
    )

    print()

    print(
        f"Results saved to:\n"
        f"  {OUTPUT_PATH}"
    )

    print("=" * 70)


# ============================================================
# Entry point
# ============================================================

if __name__ == "__main__":
    main()
