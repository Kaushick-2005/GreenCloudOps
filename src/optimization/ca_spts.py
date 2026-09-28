"""
GreenCloudOps - Context-Adaptive Sustainability Performance Trade-off Score

Decision-layer evaluation of CA-SPTS using the full controlled
Online Boutique experiment.

CA-SPTS(c,k) =
    wp(k) * Mp(c)
  + we(k) * Me(c)
  + wc(k) * Mc(c)
  + wr(k) * Mr(c)

This script evaluates the CA-SPTS decision mechanism across the
controlled experiment contexts:

    normal
    traffic_spike
    low_utilization
    recovery -> mapped to normal for decision-layer evaluation

IMPORTANT:
- Experimental_Phase is NOT used to detect the context.
- Detected_Context comes from the independent context detector.
- The controlled experiment's observed CPU demand is used here only
  to construct decision-layer candidate allocations.
- This is NOT the final prediction evaluation.
- Energy is currently a neutral objective because the WSL2 Kepler
  environment uses a synthetic/fake meter.
- Reliability is represented by allocation headroom as a prototype
  decision-layer proxy.
- Initial weights are experimental parameters, not claimed optimal.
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
    / "ca_spts_controlled_results.csv"
)


# =====================================================================
# CA-SPTS CONTEXT WEIGHTS
# =====================================================================
#
# These are initial experimental configurations.
#
# They must NOT be described as mathematically optimal weights.
# Their purpose is to test whether changing optimization priorities
# according to context changes the selected resource allocation.
#
# Every context sums to 1.0.
# =====================================================================

CONTEXT_WEIGHTS = {

    "normal": {
        "performance": 0.30,
        "energy": 0.20,
        "cost": 0.20,
        "reliability": 0.30,
    },

    "traffic_spike": {
        "performance": 0.40,
        "energy": 0.10,
        "cost": 0.10,
        "reliability": 0.40,
    },

    "low_utilization": {
        "performance": 0.15,
        "energy": 0.30,
        "cost": 0.35,
        "reliability": 0.20,
    },

    "high_sla_risk": {
        "performance": 0.35,
        "energy": 0.05,
        "cost": 0.05,
        "reliability": 0.55,
    },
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

    print("\nValidating CA-SPTS weights...")

    for context, weights in CONTEXT_WEIGHTS.items():

        total = sum(weights.values())

        if not np.isclose(total, 1.0, atol=1e-9):
            raise ValueError(
                f"Weights for '{context}' sum to "
                f"{total:.4f}; expected 1.0."
            )

        if any(value < 0 for value in weights.values()):
            raise ValueError(
                f"Negative CA-SPTS weight found for '{context}'."
            )

        print(
            f"  {context:<18} "
            f"P={weights['performance']:.2f} "
            f"E={weights['energy']:.2f} "
            f"C={weights['cost']:.2f} "
            f"R={weights['reliability']:.2f} "
            f"Total={total:.2f}"
        )

    print("Weight validation passed.")


# =====================================================================
# ROUND CPU ALLOCATION
# =====================================================================

def round_cpu(value):

    rounded = (
        np.ceil(value / CPU_GRANULARITY_M)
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

def normalize(values, higher_is_better=True):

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
            (allocation - observed_cpu)
            / max(observed_cpu, 1.0)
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

def calculate_objective_scores(candidate_group):

    allocations = (
        candidate_group[
            "Recommended_CPU_m"
        ]
        .astype(float)
        .to_numpy()
    )

    # ---------------------------------------------------------------
    # Resource cost
    # ---------------------------------------------------------------
    #
    # Lower CPU allocation = lower resource cost.
    #
    cost_score = normalize(
        allocations,
        higher_is_better=False,
    )

    # ---------------------------------------------------------------
    # Energy
    # ---------------------------------------------------------------
    #
    # Physical energy measurement is unavailable because the current
    # Kepler setup uses the synthetic/fake meter under WSL2.
    #
    # Therefore DO NOT use fake power values as physical energy.
    #
    energy_score = np.ones(
        len(candidate_group)
    ) * 0.5

    # ---------------------------------------------------------------
    # Performance
    # ---------------------------------------------------------------
    #
    # Larger resource headroom provides more capacity for workload
    # pressure and therefore receives a higher prototype performance
    # score.
    #
    performance_score = normalize(
        candidate_group[
            "Headroom_pct"
        ],
        higher_is_better=True,
    )

    # ---------------------------------------------------------------
    # Reliability
    # ---------------------------------------------------------------
    #
    # Larger headroom reduces the likelihood that a small workload
    # increase immediately exhausts the allocation.
    #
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
# CA-SPTS
# =====================================================================

def calculate_ca_spts(
    candidate_group,
    context,
):

    if context not in CONTEXT_WEIGHTS:

        print(
            f"Warning: unknown context '{context}'. "
            "Using normal weights."
        )

        context = "normal"

    weights = CONTEXT_WEIGHTS[
        context
    ]

    (
        performance,
        energy,
        cost,
        reliability,
    ) = calculate_objective_scores(
        candidate_group
    )

    score = (
        weights["performance"]
        * performance
        +
        weights["energy"]
        * energy
        +
        weights["cost"]
        * cost
        +
        weights["reliability"]
        * reliability
    )

    result = candidate_group.copy()

    result["Context"] = context

    result["Weight_Performance"] = (
        weights["performance"]
    )

    result["Weight_Energy"] = (
        weights["energy"]
    )

    result["Weight_Cost"] = (
        weights["cost"]
    )

    result["Weight_Reliability"] = (
        weights["reliability"]
    )

    result["Performance_Score"] = (
        performance
    )

    result["Energy_Score"] = (
        energy
    )

    result["Cost_Score"] = (
        cost
    )

    result["Reliability_Score"] = (
        reliability
    )

    result["CA_SPTS_Score"] = score

    result["Selected"] = False

    best_index = (
        result["CA_SPTS_Score"]
        .idxmax()
    )

    result.loc[
        best_index,
        "Selected"
    ] = True

    return result


# =====================================================================
# MAIN
# =====================================================================

def main():

    print("=" * 70)
    print("GreenCloudOps CA-SPTS Controlled Decision Evaluation")
    print("=" * 70)

    validate_weights()

    # ---------------------------------------------------------------
    # Check files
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
    # Load datasets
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
    # Required columns
    # ---------------------------------------------------------------

    required_features = [
        "Timestamp",
        "total_cpu_m",
    ]

    for column in required_features:

        if column not in features.columns:

            raise ValueError(
                f"Missing feature column: {column}"
            )

    if "Timestamp" not in contexts.columns:

        raise ValueError(
            "Context file does not contain Timestamp."
        )

    if "Detected_Context" not in contexts.columns:

        raise ValueError(
            "Context file does not contain Detected_Context."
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
    #
    # The detector has already produced context independently.
    #
    # We use nearest timestamp matching only.
    #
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

    # ---------------------------------------------------------------
    # Context handling
    # ---------------------------------------------------------------

    merged["Context"] = (
        merged["Detected_Context"]
        .fillna("normal")
        .astype(str)
        .str.lower()
        .str.strip()
    )

    # Recovery is treated as normal for this initial experiment.
    #
    # It is NOT a new CA-SPTS context.
    #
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

    print(
        "\nDetected context distribution:"
    )

    print(
        merged["Context"]
        .value_counts()
        .to_string()
    )

    # ---------------------------------------------------------------
    # Build CA-SPTS candidates
    # ---------------------------------------------------------------

    all_results = []

    for _, row in merged.iterrows():

        candidate_group = build_candidates(
            row
        )

        # Add observation metadata
        candidate_group["Timestamp"] = (
            row["Timestamp"]
        )

        candidate_group["Experimental_Phase"] = (
            row.get(
                "Experimental_Phase",
                np.nan,
            )
        )

        candidate_group["Throughput_RPS"] = (
            row.get(
                "Throughput_RPS",
                np.nan,
            )
        )

        candidate_group["Latency_ms"] = (
            row.get(
                "Latency_ms",
                np.nan,
            )
        )

        candidate_group["Failure_Rate_pct"] = (
            row.get(
                "Failure_Rate_pct",
                np.nan,
            )
        )

        candidate_group["Detection_Reason"] = (
            row.get(
                "Detection_Reason",
                "",
            )
        )

        candidate_group["Uncertainty_Ratio"] = (
            row.get(
                "Uncertainty_Ratio",
                np.nan,
            )
        )

        context = row["Context"]

        scored = calculate_ca_spts(
            candidate_group,
            context,
        )

        all_results.append(
            scored
        )

    # ---------------------------------------------------------------
    # Combine
    # ---------------------------------------------------------------

    if not all_results:

        raise RuntimeError(
            "No CA-SPTS observations were generated."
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
            "CA_SPTS_Score"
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
    # Selected recommendations
    # ---------------------------------------------------------------

    selected = results[
        results["Selected"] == True
    ].copy()

    # ---------------------------------------------------------------
    # Summary
    # ---------------------------------------------------------------

    print("\n" + "=" * 70)
    print("CA-SPTS RESULTS")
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

    # ---------------------------------------------------------------
    # Context × candidate matrix
    # ---------------------------------------------------------------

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

    # ---------------------------------------------------------------
    # Mean allocation by context
    # ---------------------------------------------------------------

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

    # ---------------------------------------------------------------
    # Mean score by context
    # ---------------------------------------------------------------

    print(
        "\nMean CA-SPTS score by context:"
    )

    score_summary = (
        selected
        .groupby("Context")[
            "CA_SPTS_Score"
        ]
        .mean()
    )

    print(
        score_summary.to_string()
    )

    # ---------------------------------------------------------------
    # Example recommendations
    # ---------------------------------------------------------------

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
        "CA_SPTS_Score",
    ]

    print(
        selected[
            display_columns
        ]
        .head(15)
        .to_string(index=False)
    )

    # ---------------------------------------------------------------
    # Output
    # ---------------------------------------------------------------

    print(
        "\nResults saved to:"
    )

    print(
        f"  {OUTPUT_FILE}"
    )

    print(
        "\nCA-SPTS controlled decision evaluation completed."
    )


# =====================================================================
# ENTRY POINT
# =====================================================================

if __name__ == "__main__":
    main()
