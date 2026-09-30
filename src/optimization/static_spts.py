"""
GreenCloudOps - Static-SPTS Baseline

Static-SPTS uses the SAME candidate generation and objective
definitions as CA-SPTS, but applies ONE fixed weight vector
to every context.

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
- Performance and reliability are decision-layer proxies.
- They are NOT measured candidate-specific latency/SLA outcomes.
- Energy remains neutral because the current WSL2 Kepler setup
  uses a synthetic/fake meter.
- Static-SPTS uses the same objective implementation as CA-SPTS.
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

STATIC_WEIGHTS = {
    "performance": 0.30,
    "energy": 0.20,
    "cost": 0.20,
    "reliability": 0.30,
}


# =====================================================================
# CANDIDATES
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

    print("\nValidating Static-SPTS weights...")

    print(
        f"  Performance  = "
        f"{STATIC_WEIGHTS['performance']:.2f}"
    )

    print(
        f"  Energy       = "
        f"{STATIC_WEIGHTS['energy']:.2f}"
    )

    print(
        f"  Cost         = "
        f"{STATIC_WEIGHTS['cost']:.2f}"
    )

    print(
        f"  Reliability  = "
        f"{STATIC_WEIGHTS['reliability']:.2f}"
    )

    print(
        f"  Total        = "
        f"{total:.2f}"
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
            value
            / CPU_GRANULARITY_M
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
# BUILD CANDIDATES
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
                "Candidate":
                    candidate_name,

                "Multiplier":
                    multiplier,

                "Observed_CPU_m":
                    observed_cpu,

                "Recommended_CPU_m":
                    allocation,

                "Headroom_pct":
                    headroom,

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
    # Candidate allocations
    # ---------------------------------------------------------------

    allocations = (
        candidate_group[
            "Recommended_CPU_m"
        ]
        .astype(float)
        .to_numpy()
    )

    # ---------------------------------------------------------------
    # Observed workload
    # ---------------------------------------------------------------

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
    # Controlled experiment workload range:
    #
    # approximately 1 RPS -> low pressure
    # approximately 8.8 RPS -> high pressure
    #
    # This is an observed workload-pressure indicator.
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
    # Workload-dependent target headroom
    # ---------------------------------------------------------------

    target_headroom = (
        10.0
        + 20.0 * pressure
    )

    # ---------------------------------------------------------------
    # Performance adequacy
    # ---------------------------------------------------------------
    #
    # Candidate performance is represented by how close candidate
    # headroom is to the workload-dependent target.
    #
    # This is a decision-layer proxy.
    # It is NOT measured latency.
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

    cost_score = normalize(
        allocations,
        higher_is_better=False,
    )

    # ---------------------------------------------------------------
    # Energy
    # ---------------------------------------------------------------
    #
    # Physical energy measurement is unavailable because the current
    # WSL2 Kepler configuration uses a synthetic/fake meter.
    #
    # Therefore energy remains neutral.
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
    # Reliability combines candidate headroom with observed failure
    # rate.
    #
    # Higher observed failure rate increases required safety margin.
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

    # ---------------------------------------------------------------
    # Static-SPTS score
    # ---------------------------------------------------------------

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

    # ---------------------------------------------------------------
    # Context
    # ---------------------------------------------------------------

    result[
        "Context"
    ] = detected_context

    # ---------------------------------------------------------------
    # Fixed weights
    # ---------------------------------------------------------------

    result[
        "Weight_Performance"
    ] = STATIC_WEIGHTS[
        "performance"
    ]

    result[
        "Weight_Energy"
    ] = STATIC_WEIGHTS[
        "energy"
    ]

    result[
        "Weight_Cost"
    ] = STATIC_WEIGHTS[
        "cost"
    ]

    result[
        "Weight_Reliability"
    ] = STATIC_WEIGHTS[
        "reliability"
    ]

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
    # Static-SPTS score
    # ---------------------------------------------------------------

    result[
        "Static_SPTS_Score"
    ] = score

    result[
        "Selected"
    ] = False

    # ---------------------------------------------------------------
    # Select best candidate
    # ---------------------------------------------------------------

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

    print(
        "GreenCloudOps Static-SPTS "
        "Controlled Baseline Evaluation"
    )

    print("=" * 70)

    # ---------------------------------------------------------------
    # Validate
    # ---------------------------------------------------------------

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
    # Load data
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
    # Sort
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
    # Merge context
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
            "No observations could be "
            "matched with detected contexts."
        )

    # ---------------------------------------------------------------
    # Generate decisions
    # ---------------------------------------------------------------

    all_results = []

    for _, row in merged.iterrows():

        context = row[
            "Detected_Context"
        ]

        if pd.isna(context):

            continue

        candidates = build_candidates(
            row
        )

        scored = calculate_static_spts(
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

    # ---------------------------------------------------------------
    # Validate results
    # ---------------------------------------------------------------

    if not all_results:

        raise RuntimeError(
            "No Static-SPTS results "
            "were generated."
        )

    results = pd.concat(
        all_results,
        ignore_index=True,
    )

    # ---------------------------------------------------------------
    # Sort
    # ---------------------------------------------------------------

    results = results.sort_values(
        [
            "Timestamp",
            "Static_SPTS_Score",
        ],
        ascending=[
            True,
            False,
        ],
    ).reset_index(
        drop=True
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
        "\nMean Static-SPTS score "
        "by context:"
    )

    print(
        selected.groupby(
            "Context"
        )[
            "Static_SPTS_Score"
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
        "\nStatic-SPTS evaluation completed."
    )

    print("=" * 70)


# =====================================================================
# ENTRY POINT
# =====================================================================

if __name__ == "__main__":

    main()
