"""
GreenCloudOps - Context-Adaptive Sustainability Performance Trade-off Score

Decision-layer evaluation of CA-SPTS using the controlled
Online Boutique experiment.

CA-SPTS(c,k) =
    wp(k) * Mp(c)
  + we(k) * Me(c)
  + wc(k) * Mc(c)
  + wr(k) * Mr(c)

Contexts:
    normal
    traffic_spike
    low_utilization
    high_sla_risk

IMPORTANT:
- Experimental_Phase is NOT used to detect context.
- Detected_Context comes from the independent context detector.
- Candidate allocations are generated from observed CPU demand.
- Performance and reliability are workload-aware decision-layer
  proxies, not measured candidate-specific outcomes.
- Latency is not used as a candidate objective because the current
  experiment does not provide candidate-specific latency measurements.
- Energy is neutral because the current WSL2 Kepler environment uses
  a synthetic/fake meter.
- Initial weights are experimental parameters and are not claimed optimal.
"""

from pathlib import Path

import numpy as np
import pandas as pd


# =====================================================================
# PATHS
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
# CANDIDATE RESOURCE ALLOCATIONS
# =====================================================================

CANDIDATES = {

    # Minimum additional resource allocation.
    "aggressive": 1.00,

    # Moderate resource headroom.
    "balanced": 1.15,

    # Higher resource headroom.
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

        if not np.isclose(
            total,
            1.0,
            atol=1e-9,
        ):
            raise ValueError(
                f"Weights for context '{context}' "
                f"must sum to 1.0, got {total}"
            )

        if any(
            value < 0
            for value in weights.values()
        ):
            raise ValueError(
                f"Negative weight detected "
                f"for context '{context}'."
            )

        print(
            f"  {context}: "
            f"P={weights['performance']:.2f}, "
            f"E={weights['energy']:.2f}, "
            f"C={weights['cost']:.2f}, "
            f"R={weights['reliability']:.2f}, "
            f"sum={total:.2f}"
        )

    print("Weight validation passed.")


# =====================================================================
# CPU ROUNDING
# =====================================================================

def round_cpu(value):

    rounded = np.ceil(
        value / CPU_GRANULARITY_M
    ) * CPU_GRANULARITY_M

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
        return (
            np.ones_like(values)
            * 0.5
        )

    score = (
        values - minimum
    ) / (
        maximum - minimum
    )

    if not higher_is_better:

        score = 1.0 - score

    return score


# =====================================================================
# CANDIDATE GENERATION
# =====================================================================

def build_candidates(row):

    observed_cpu = float(
        row["total_cpu_m"]
    )

    throughput = float(
        row["Throughput_RPS"]
    )

    failure_rate = float(
        row["Failure_Rate_pct"]
    )

    candidate_rows = []

    for (
        candidate_name,
        multiplier,
    ) in CANDIDATES.items():

        allocation = round_cpu(
            observed_cpu
            * multiplier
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

                "Observed_Throughput_RPS":
                    throughput,

                "Observed_Failure_Rate_pct":
                    failure_rate,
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

    # ---------------------------------------------------------------
    # Candidate resource allocation
    # ---------------------------------------------------------------

    allocations = (
        candidate_group[
            "Recommended_CPU_m"
        ]
        .astype(float)
        .to_numpy()
    )

    # ---------------------------------------------------------------
    # Observed workload state
    # ---------------------------------------------------------------

    observed_cpu = (
        candidate_group[
            "Observed_CPU_m"
        ]
        .astype(float)
        .to_numpy()
    )

    throughput = float(
        candidate_group[
            "Observed_Throughput_RPS"
        ].iloc[0]
    )

    failure_rate = float(
        candidate_group[
            "Observed_Failure_Rate_pct"
        ].iloc[0]
    )

    headroom = (
        candidate_group[
            "Headroom_pct"
        ]
        .astype(float)
        .to_numpy()
    )

    # ---------------------------------------------------------------
    # Workload pressure
    # ---------------------------------------------------------------
    #
    # The controlled experiment ranges approximately from
    # 1 RPS to 8.8 RPS for the useful workload observations.
    #
    # This produces a bounded workload-pressure indicator.
    #
    # It is NOT a measured performance value.
    #

    pressure = np.clip(
        (
            throughput - 1.0
        )
        / (
            8.8 - 1.0
        ),
        0.0,
        1.0,
    )

    # ---------------------------------------------------------------
    # Target resource headroom
    # ---------------------------------------------------------------
    #
    # Higher workload pressure requires greater resource headroom.
    #
    # 10%  -> low workload pressure
    # 30%  -> high workload pressure
    #

    target_headroom = (
        10.0
        + 20.0 * pressure
    )

    # ---------------------------------------------------------------
    # Performance adequacy
    # ---------------------------------------------------------------
    #
    # Candidate performance is represented by how close its resource
    # headroom is to the workload-dependent target.
    #
    # This avoids automatically treating "more CPU = better".
    #
    # This is a decision-layer proxy, NOT measured latency.
    #

    performance_sigma = 15.0

    performance_score = np.exp(
        -0.5
        * (
            (
                headroom
                - target_headroom
            )
            / performance_sigma
        ) ** 2
    )

    performance_score = np.clip(
        performance_score,
        0.0,
        1.0,
    )

    # ---------------------------------------------------------------
    # Resource cost
    # ---------------------------------------------------------------
    #
    # Lower CPU allocation corresponds to lower resource cost.
    #

    cost_score = normalize(
        allocations,
        higher_is_better=False,
    )

    # ---------------------------------------------------------------
    # Energy
    # ---------------------------------------------------------------
    #
    # Physical energy measurement is currently unavailable because
    # Kepler is running with a synthetic/fake meter under WSL2.
    #
    # Therefore energy remains neutral.
    #
    # IMPORTANT:
    # This must NOT be interpreted as measured energy efficiency.
    #

    energy_score = (
        np.ones(
            len(candidate_group)
        )
        * 0.5
    )

    # ---------------------------------------------------------------
    # Reliability
    # ---------------------------------------------------------------
    #
    # Reliability combines:
    #
    #   1. candidate resource headroom
    #   2. observed failure rate
    #
    # Higher observed failure rate increases the required safety
    # margin.
    #
    # This is a decision-layer reliability proxy.
    #

    observed_failure = np.clip(
        failure_rate / 5.0,
        0.0,
        1.0,
    )

    reliability_target = (
        target_headroom
        + 20.0
        * observed_failure
    )

    reliability_sigma = 20.0

    reliability_score = (
        1.0
        - np.exp(
            -headroom
            / np.maximum(
                reliability_target,
                1.0,
            )
        )
    )

    reliability_score = np.clip(
        reliability_score,
        0.0,
        1.0,
    )

    return (
        performance_score,
        energy_score,
        cost_score,
        reliability_score,
    )


# =====================================================================
# CA-SPTS CALCULATION
# =====================================================================

def calculate_ca_spts(
    candidate_group,
    context,
):

    if context not in CONTEXT_WEIGHTS:

        print(
            f"Warning: unknown context "
            f"'{context}'. "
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

    # ---------------------------------------------------------------
    # CA-SPTS
    # ---------------------------------------------------------------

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

    # ---------------------------------------------------------------
    # Context
    # ---------------------------------------------------------------

    result["Context"] = context

    # ---------------------------------------------------------------
    # Context weights
    # ---------------------------------------------------------------

    result[
        "Weight_Performance"
    ] = weights["performance"]

    result[
        "Weight_Energy"
    ] = weights["energy"]

    result[
        "Weight_Cost"
    ] = weights["cost"]

    result[
        "Weight_Reliability"
    ] = weights["reliability"]

    # ---------------------------------------------------------------
    # Objective scores
    # ---------------------------------------------------------------

    result[
        "Performance_Score"
    ] = performance

    result[
        "Energy_Score"
    ] = energy

    result[
        "Cost_Score"
    ] = cost

    result[
        "Reliability_Score"
    ] = reliability

    # ---------------------------------------------------------------
    # Final CA-SPTS score
    # ---------------------------------------------------------------

    result[
        "CA_SPTS_Score"
    ] = score

    result[
        "Selected"
    ] = False

    # ---------------------------------------------------------------
    # Select highest-scoring candidate
    # ---------------------------------------------------------------

    best_index = (
        result[
            "CA_SPTS_Score"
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

    print(
        "GreenCloudOps CA-SPTS "
        "Controlled Decision Evaluation"
    )

    print("=" * 70)

    # ---------------------------------------------------------------
    # Validate weights
    # ---------------------------------------------------------------

    validate_weights()

    # ---------------------------------------------------------------
    # Check input files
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
    # Required feature columns
    # ---------------------------------------------------------------

    required_features = [
        "Timestamp",
        "total_cpu_m",
        "Throughput_RPS",
        "Failure_Rate_pct",
    ]

    for column in required_features:

        if column not in features.columns:

            raise ValueError(
                f"Missing feature column: "
                f"{column}"
            )

    # ---------------------------------------------------------------
    # Required context columns
    # ---------------------------------------------------------------

    if (
        "Timestamp"
        not in contexts.columns
    ):

        raise ValueError(
            "Context file does not contain "
            "Timestamp."
        )

    if (
        "Detected_Context"
        not in contexts.columns
    ):

        raise ValueError(
            "Context file does not contain "
            "Detected_Context."
        )

    # ---------------------------------------------------------------
    # Parse timestamps
    # ---------------------------------------------------------------

    features[
        "Timestamp"
    ] = pd.to_datetime(
        features["Timestamp"]
    )

    contexts[
        "Timestamp"
    ] = pd.to_datetime(
        contexts["Timestamp"]
    )

    # ---------------------------------------------------------------
    # Sort by timestamp
    # ---------------------------------------------------------------

    features = features.sort_values(
        "Timestamp"
    ).reset_index(
        drop=True
    )

    contexts = contexts.sort_values(
        "Timestamp"
    ).reset_index(
        drop=True
    )

    # ---------------------------------------------------------------
    # Merge detected context with features
    # ---------------------------------------------------------------

    merged = pd.merge_asof(
        features,
        contexts[
            [
                "Timestamp",
                "Detected_Context",
            ]
        ],
        on="Timestamp",
        direction="nearest",
        tolerance=pd.Timedelta(
            seconds=5
        ),
    )

    # ---------------------------------------------------------------
    # Validate context matching
    # ---------------------------------------------------------------

    matched_contexts = (
        merged[
            "Detected_Context"
        ]
        .notna()
        .sum()
    )

    print(
        f"\nMatched context observations: "
        f"{matched_contexts}/"
        f"{len(merged)}"
    )

    if matched_contexts == 0:

        raise ValueError(
            "No feature observations could "
            "be matched with detected contexts."
        )

    # ---------------------------------------------------------------
    # Generate CA-SPTS decisions
    # ---------------------------------------------------------------

    all_results = []

    recommendation_count = 0

    for _, row in merged.iterrows():

        context = row[
            "Detected_Context"
        ]

        if pd.isna(context):

            continue

        candidates = build_candidates(
            row
        )

        scored = calculate_ca_spts(
            candidates,
            str(context),
        )

        scored[
            "Timestamp"
        ] = row[
            "Timestamp"
        ]

        scored[
            "Experimental_Phase"
        ] = row.get(
            "Phase",
            "unknown",
        )

        all_results.append(
            scored
        )

        recommendation_count += 1

    # ---------------------------------------------------------------
    # Check results
    # ---------------------------------------------------------------

    if not all_results:

        raise RuntimeError(
            "No CA-SPTS results were generated."
        )

    results = pd.concat(
        all_results,
        ignore_index=True,
    )

    # ---------------------------------------------------------------
    # Sort output
    # ---------------------------------------------------------------

    results = results.sort_values(
        [
            "Timestamp",
            "CA_SPTS_Score",
        ],
        ascending=[
            True,
            False,
        ],
    ).reset_index(
        drop=True
    )

    # ---------------------------------------------------------------
    # Save results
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
    # Summary
    # ---------------------------------------------------------------

    selected = results[
        results["Selected"]
        == True
    ].copy()

    print(
        f"\nCandidate evaluations: "
        f"{len(results)}"
    )

    print(
        f"Recommendations: "
        f"{len(selected)}"
    )

    print(
        "\nSelected candidate distribution:"
    )

    print(
        selected[
            "Candidate"
        ]
        .value_counts()
        .sort_index()
        .to_string()
    )

    print(
        "\nContext distribution:"
    )

    print(
        selected[
            "Context"
        ]
        .value_counts()
        .sort_index()
        .to_string()
    )

    print(
        "\nMean selected CPU allocation "
        "by context:"
    )

    print(
        selected.groupby(
            "Context"
        )[
            "Recommended_CPU_m"
        ]
        .mean()
        .round(2)
        .to_string()
    )

    print(
        "\nMean CA-SPTS score "
        "by context:"
    )

    print(
        selected.groupby(
            "Context"
        )[
            "CA_SPTS_Score"
        ]
        .mean()
        .round(4)
        .to_string()
    )

    print(
        "\nMean objective scores:"
    )

    objective_columns = [
        "Performance_Score",
        "Energy_Score",
        "Cost_Score",
        "Reliability_Score",
    ]

    print(
        selected[
            objective_columns
        ]
        .mean()
        .round(4)
        .to_string()
    )

    print(
        f"\nResults saved to:"
        f"\n{OUTPUT_FILE}"
    )

    print(
        "\nCA-SPTS evaluation completed."
    )

    print("=" * 70)


# =====================================================================
# ENTRY POINT
# =====================================================================

if __name__ == "__main__":

    main()
