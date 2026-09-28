"""
GreenCloudOps - Static-SPTS Baseline

Static-SPTS uses the SAME candidate generation and objective definitions
as CA-SPTS, but uses ONE fixed weight vector for every context.

Purpose:
    Isolate the contribution of context adaptation.

Comparison:

    Static-SPTS
        fixed weights
            ↓
        same candidates/objectives

    CA-SPTS
        context-dependent weights
            ↓
        same candidates/objectives

IMPORTANT:
- This is a baseline, not a proposed replacement for CA-SPTS.
- Energy remains neutral because the current WSL2 Kepler setup uses
  a synthetic/fake meter.
- Reliability is currently a headroom-based prototype proxy.
- Fixed weights are experimental baseline parameters.
"""

from pathlib import Path

import numpy as np
import pandas as pd


# =====================================================================
# PROJECT PATHS
# =====================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

FEATURE_FILE = (
    PROJECT_ROOT
    / "datasets"
    / "features"
    / "online_boutique_experiment_features.csv"
)

CONTEXT_FILE = (
    PROJECT_ROOT
    / "results"
    / "metrics"
    / "context_detection_results.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "results"
    / "metrics"
    / "static_spts_results.csv"
)


# =====================================================================
# STATIC WEIGHTS
# =====================================================================
#
# IMPORTANT:
# The same weights are applied to EVERY observation regardless of
# detected context.
#
# These match the NORMAL CA-SPTS weights so that the comparison isolates
# context adaptation rather than simply changing the overall preference.
# =====================================================================

STATIC_WEIGHTS = {
    "performance": 0.30,
    "energy": 0.20,
    "cost": 0.20,
    "reliability": 0.30,
}


# =====================================================================
# CANDIDATE CONFIGURATION
# =====================================================================

CANDIDATES = {
    "aggressive": 1.00,
    "balanced": 1.15,
    "conservative": 1.30,
}

CPU_GRANULARITY_M = 10.0
MIN_CPU_M = 10.0
MAX_CPU_M = 2000.0


# =====================================================================
# VALIDATE WEIGHTS
# =====================================================================

def validate_weights():

    total = sum(
        STATIC_WEIGHTS.values()
    )

    if not np.isclose(
        total,
        1.0,
        atol=1e-9,
    ):
        raise ValueError(
            f"Static-SPTS weights sum to "
            f"{total:.4f}; expected 1.0."
        )

    if any(
        value < 0
        for value in STATIC_WEIGHTS.values()
    ):
        raise ValueError(
            "Static-SPTS contains a negative weight."
        )

    print(
        f"  Performance  = {STATIC_WEIGHTS['performance']:.2f}"
    )

    print(
        f"  Energy       = {STATIC_WEIGHTS['energy']:.2f}"
    )

    print(
        f"  Cost         = {STATIC_WEIGHTS['cost']:.2f}"
    )

    print(
        f"  Reliability  = {STATIC_WEIGHTS['reliability']:.2f}"
    )

    print(
        f"  Total        = {total:.2f}"
    )

    print(
        "Static-SPTS weight validation passed."
    )


# =====================================================================
# ROUND CPU
# =====================================================================

def round_cpu(value):

    rounded = (
        np.ceil(
            value / CPU_GRANULARITY_M
        )
        * CPU_GRANULARITY_M
    )

    rounded = max(
        MIN_CPU_M,
        rounded,
    )

    rounded = min(
        MAX_CPU_M,
        rounded,
    )

    return float(rounded)


# =====================================================================
# NORMALIZATION
# =====================================================================

def normalize(
    values,
    higher_is_better=True,
):

    values = np.asarray(
        values,
        dtype=float,
    )

    minimum = np.min(values)
    maximum = np.max(values)

    if np.isclose(
        minimum,
        maximum,
    ):
        return np.ones_like(values) * 0.5

    score = (
        (values - minimum)
        / (maximum - minimum)
    )

    if not higher_is_better:
        score = 1.0 - score

    return score


# =====================================================================
# BUILD CANDIDATES
# =====================================================================

def build_candidates(row):

    observed_cpu = float(
        row["total_cpu_m"]
    )

    candidate_rows = []

    for candidate_name, multiplier in CANDIDATES.items():

        allocation = round_cpu(
            observed_cpu * multiplier
        )

        headroom = (
            (
                allocation
                - observed_cpu
            )
            / max(
                observed_cpu,
                1.0,
            )
        ) * 100.0

        candidate_rows.append(
            {
                "Candidate": candidate_name,
                "Multiplier": multiplier,
                "Observed_CPU_m": observed_cpu,
                "Recommended_CPU_m": allocation,
                "Headroom_pct": headroom,
            }
        )

    return pd.DataFrame(
        candidate_rows
    )


# =====================================================================
# OBJECTIVE SCORES
# =====================================================================

def calculate_objective_scores(
    candidate_group,
):

    allocations = (
        candidate_group[
            "Recommended_CPU_m"
        ]
        .astype(float)
        .to_numpy()
    )

    # Lower allocation = lower resource cost.
    cost_score = normalize(
        allocations,
        higher_is_better=False,
    )

    # Physical energy unavailable in current WSL2 environment.
    energy_score = np.ones(
        len(candidate_group)
    ) * 0.5

    # More headroom = stronger prototype performance score.
    performance_score = normalize(
        candidate_group[
            "Headroom_pct"
        ],
        higher_is_better=True,
    )

    # More headroom = stronger prototype reliability score.
    reliability_score = normalize(
        candidate_group[
            "Headroom_pct"
        ],
        higher_is_better=True,
    )

    return (
        performance_score,
        energy_score,
        cost_score,
        reliability_score,
    )


# =====================================================================
# STATIC-SPTS CALCULATION
# =====================================================================

def calculate_static_spts(
    candidate_group,
    detected_context,
):

    (
        performance,
        energy,
        cost,
        reliability,
    ) = calculate_objective_scores(
        candidate_group
    )

    score = (
        STATIC_WEIGHTS["performance"]
        * performance
        +
        STATIC_WEIGHTS["energy"]
        * energy
        +
        STATIC_WEIGHTS["cost"]
        * cost
        +
        STATIC_WEIGHTS["reliability"]
        * reliability
    )

    result = candidate_group.copy()

    result["Context"] = detected_context

    result["Weight_Performance"] = (
        STATIC_WEIGHTS["performance"]
    )

    result["Weight_Energy"] = (
        STATIC_WEIGHTS["energy"]
    )

    result["Weight_Cost"] = (
        STATIC_WEIGHTS["cost"]
    )

    result["Weight_Reliability"] = (
        STATIC_WEIGHTS["reliability"]
    )

    result["Performance_Score"] = performance
    result["Energy_Score"] = energy
    result["Cost_Score"] = cost
    result["Reliability_Score"] = reliability

    result["Static_SPTS_Score"] = score

    result["Selected"] = False

    best_index = (
        result[
            "Static_SPTS_Score"
        ]
        .idxmax()
    )

    result.loc[
        best_index,
        "Selected",
    ] = True

    return result


# =====================================================================
# MAIN
# =====================================================================

def main():

    print("=" * 70)
    print("GreenCloudOps Static-SPTS Baseline")
    print("=" * 70)

    print(
        "\nStatic-SPTS uses fixed weights for every context."
    )

    print(
        "CA-SPTS context-dependent weights are NOT used here."
    )

    # ---------------------------------------------------------------
    # Validate
    # ---------------------------------------------------------------

    print(
        "\nValidating Static-SPTS weights..."
    )

    validate_weights()

    # ---------------------------------------------------------------
    # Files
    # ---------------------------------------------------------------

    if not FEATURE_FILE.exists():

        raise FileNotFoundError(
            f"\nFeature file not found:\n"
            f"{FEATURE_FILE}"
        )

    if not CONTEXT_FILE.exists():

        raise FileNotFoundError(
            f"\nContext file not found:\n"
            f"{CONTEXT_FILE}"
        )

    # ---------------------------------------------------------------
    # Load
    # ---------------------------------------------------------------

    features = pd.read_csv(
        FEATURE_FILE
    )

    contexts = pd.read_csv(
        CONTEXT_FILE
    )

    print(
        f"\nFeature observations: "
        f"{len(features)}"
    )

    print(
        f"Context observations: "
        f"{len(contexts)}"
    )

    # ---------------------------------------------------------------
    # Validate columns
    # ---------------------------------------------------------------

    if "Timestamp" not in features.columns:

        raise ValueError(
            "Feature file has no Timestamp column."
        )

    if "total_cpu_m" not in features.columns:

        raise ValueError(
            "Feature file has no total_cpu_m column."
        )

    if "Timestamp" not in contexts.columns:

        raise ValueError(
            "Context file has no Timestamp column."
        )

    if "Detected_Context" not in contexts.columns:

        raise ValueError(
            "Context file has no Detected_Context column."
        )

    # ---------------------------------------------------------------
    # Parse timestamps
    # ---------------------------------------------------------------

    features["Timestamp"] = pd.to_datetime(
        features["Timestamp"]
    )

    contexts["Timestamp"] = pd.to_datetime(
        contexts["Timestamp"]
    )

    features = (
        features
        .sort_values("Timestamp")
        .reset_index(drop=True)
    )

    contexts = (
        contexts
        .sort_values("Timestamp")
        .reset_index(drop=True)
    )

    # ---------------------------------------------------------------
    # Merge context detection
    # ---------------------------------------------------------------

    merged = pd.merge_asof(
        features,
        contexts[
            [
                "Timestamp",
                "Detected_Context",
                "Detection_Reason",
                "Uncertainty_Ratio",
            ]
        ],
        on="Timestamp",
        direction="nearest",
        tolerance=pd.Timedelta(
            seconds=5
        ),
    )

    merged["Context"] = (
        merged["Detected_Context"]
        .fillna("normal")
        .astype(str)
        .str.lower()
        .str.strip()
    )

    # Recovery is grouped with normal for this initial experiment.
    merged["Context"] = (
        merged["Context"]
        .replace(
            {
                "recovery": "normal"
            }
        )
    )

    matched = (
        merged["Detected_Context"]
        .notna()
        .sum()
    )

    print(
        "\nContext matching:"
    )

    print(
        f"  Matched: "
        f"{matched}/{len(merged)}"
    )

    # ---------------------------------------------------------------
    # Evaluate every observation
    # ---------------------------------------------------------------

    all_results = []

    for _, row in merged.iterrows():

        candidates = build_candidates(
            row
        )

        candidates["Timestamp"] = (
            row["Timestamp"]
        )

        candidates["Experimental_Phase"] = (
            row.get(
                "Experimental_Phase",
                np.nan,
            )
        )

        candidates["Throughput_RPS"] = (
            row.get(
                "Throughput_RPS",
                np.nan,
            )
        )

        candidates["Latency_ms"] = (
            row.get(
                "Latency_ms",
                np.nan,
            )
        )

        candidates["Failure_Rate_pct"] = (
            row.get(
                "Failure_Rate_pct",
                np.nan,
            )
        )

        candidates["Detection_Reason"] = (
            row.get(
                "Detection_Reason",
                "",
            )
        )

        candidates["Uncertainty_Ratio"] = (
            row.get(
                "Uncertainty_Ratio",
                np.nan,
            )
        )

        scored = calculate_static_spts(
            candidates,
            row["Context"],
        )

        all_results.append(
            scored
        )

    if not all_results:

        raise RuntimeError(
            "No Static-SPTS observations generated."
        )

    results = pd.concat(
        all_results,
        ignore_index=True,
    )

    # ---------------------------------------------------------------
    # Candidate rank
    # ---------------------------------------------------------------

    results["Candidate_Rank"] = (
        results
        .groupby("Timestamp")[
            "Static_SPTS_Score"
        ]
        .rank(
            ascending=False,
            method="first",
        )
        .astype(int)
    )

    # ---------------------------------------------------------------
    # Save
    # ---------------------------------------------------------------

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    results.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    # ---------------------------------------------------------------
    # Selected
    # ---------------------------------------------------------------

    selected = results[
        results["Selected"] == True
    ].copy()

    # ---------------------------------------------------------------
    # Results
    # ---------------------------------------------------------------

    print("\n" + "=" * 70)
    print("STATIC-SPTS RESULTS")
    print("=" * 70)

    print(
        f"\nTotal observations: "
        f"{len(merged)}"
    )

    print(
        f"Candidate evaluations: "
        f"{len(results)}"
    )

    print(
        f"Selected recommendations: "
        f"{len(selected)}"
    )

    print(
        "\nSelected context distribution:"
    )

    print(
        selected["Context"]
        .value_counts()
        .to_string()
    )

    print(
        "\nSelected candidate distribution:"
    )

    print(
        selected["Candidate"]
        .value_counts()
        .to_string()
    )

    print(
        "\nContext vs selected candidate:"
    )

    context_candidate = pd.crosstab(
        selected["Context"],
        selected["Candidate"],
    )

    print(
        context_candidate.to_string()
    )

    print(
        "\nMean selected CPU allocation by context:"
    )

    allocation_summary = (
        selected
        .groupby("Context")[
            "Recommended_CPU_m"
        ]
        .agg(
            [
                "count",
                "mean",
                "median",
                "min",
                "max",
            ]
        )
    )

    print(
        allocation_summary.to_string()
    )

    print(
        "\nMean Static-SPTS score by context:"
    )

    score_summary = (
        selected
        .groupby("Context")[
            "Static_SPTS_Score"
        ]
        .mean()
    )

    print(
        score_summary.to_string()
    )

    print(
        "\nExample recommendations:"
    )

    display_columns = [
        "Timestamp",
        "Context",
        "Candidate",
        "Observed_CPU_m",
        "Recommended_CPU_m",
        "Headroom_pct",
        "Performance_Score",
        "Energy_Score",
        "Cost_Score",
        "Reliability_Score",
        "Static_SPTS_Score",
    ]

    print(
        selected[
            display_columns
        ]
        .head(15)
        .to_string(index=False)
    )

    print(
        "\nResults saved to:"
    )

    print(
        f"  {OUTPUT_FILE}"
    )

    print(
        "\nStatic-SPTS baseline completed."
    )


if __name__ == "__main__":
    main()
