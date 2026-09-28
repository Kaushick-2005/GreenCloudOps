"""
GreenCloudOps
Context Detection Module

Purpose:
    Detect Kubernetes workload context using observable operational
    metrics and optional MAPIE prediction uncertainty.

Target contexts:
    1. normal
    2. traffic_spike
    3. low_utilization
    4. high_sla_risk

Important:
    Experimental_Phase is NEVER used as an input to detection.
    It is used only for validation.

Validation dataset:
    datasets/features/online_boutique_experiment_features.csv

Optional MAPIE uncertainty:
    results/metrics/mapie_cpu_predictions.csv

Output:
    results/metrics/context_detection_results.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# Paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

FEATURES_PATH = (
    PROJECT_ROOT
    / "datasets"
    / "features"
    / "online_boutique_experiment_features.csv"
)

MAPIE_PATH = (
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
    / "context_detection_results.csv"
)


# ============================================================
# Initial experimental thresholds
# ============================================================
#
# These values are configurable experimental parameters.
# They are NOT claimed to be globally optimal.
#
# They will later be evaluated using sensitivity analysis.
# ============================================================


# Traffic spike
TRAFFIC_SPIKE_THROUGHPUT_RPS = 5.0
TRAFFIC_SPIKE_CPU_M = 100.0


# Low utilization
LOW_UTILIZATION_CPU_M = 60.0
LOW_UTILIZATION_THROUGHPUT_RPS = 1.5


# High SLA risk
HIGH_SLA_FAILURE_RATE_PCT = 1.0
HIGH_CPU_RISK_M = 150.0
HIGH_UNCERTAINTY_RATIO = 0.75


# ============================================================
# Utility functions
# ============================================================

def safe_numeric(value, default=0.0):

    try:

        value = float(value)

        if np.isnan(value):
            return default

        return value

    except (TypeError, ValueError):

        return default


def calculate_uncertainty_ratio(
    predicted_cpu_m,
    lower_cpu_m,
    upper_cpu_m,
):
    """
    Calculate normalized MAPIE prediction uncertainty.

    uncertainty_ratio =
        (upper - lower) / predicted
    """

    predicted_cpu_m = safe_numeric(
        predicted_cpu_m
    )

    lower_cpu_m = safe_numeric(
        lower_cpu_m
    )

    upper_cpu_m = safe_numeric(
        upper_cpu_m
    )

    interval_width = max(
        0.0,
        upper_cpu_m - lower_cpu_m
    )

    denominator = max(
        abs(predicted_cpu_m),
        1.0
    )

    return interval_width / denominator


# ============================================================
# Context detector
# ============================================================

def detect_context(
    total_cpu_m,
    throughput_rps,
    failure_rate_pct,
    predicted_cpu_m=None,
    lower_cpu_m=None,
    upper_cpu_m=None,
):
    """
    Detect operational context.

    Detection priority:

        high_sla_risk
            ↓
        traffic_spike
            ↓
        low_utilization
            ↓
        normal

    MAPIE uncertainty is optional.

    This allows the detector to operate on historical
    observations where prediction intervals are unavailable.
    """

    total_cpu_m = safe_numeric(
        total_cpu_m
    )

    throughput_rps = safe_numeric(
        throughput_rps
    )

    failure_rate_pct = safe_numeric(
        failure_rate_pct
    )

    # --------------------------------------------------------
    # MAPIE uncertainty
    # --------------------------------------------------------

    uncertainty_ratio = np.nan

    if (
        predicted_cpu_m is not None
        and
        lower_cpu_m is not None
        and
        upper_cpu_m is not None
        and
        not pd.isna(predicted_cpu_m)
        and
        not pd.isna(lower_cpu_m)
        and
        not pd.isna(upper_cpu_m)
    ):

        uncertainty_ratio = calculate_uncertainty_ratio(
            predicted_cpu_m,
            lower_cpu_m,
            upper_cpu_m,
        )

    # --------------------------------------------------------
    # High SLA risk
    # --------------------------------------------------------

    failure_risk = (
        failure_rate_pct
        >= HIGH_SLA_FAILURE_RATE_PCT
    )

    uncertainty_risk = (
        not np.isnan(uncertainty_ratio)
        and
        uncertainty_ratio
        >= HIGH_UNCERTAINTY_RATIO
    )

    cpu_risk = (
        total_cpu_m
        >= HIGH_CPU_RISK_M
    )

    if failure_risk:

        return (
            "high_sla_risk",
            "elevated_failure_rate",
            uncertainty_ratio,
        )

    if (
        uncertainty_risk
        and
        cpu_risk
    ):

        return (
            "high_sla_risk",
            "high_cpu_and_prediction_uncertainty",
            uncertainty_ratio,
        )

    # --------------------------------------------------------
    # Traffic spike
    # --------------------------------------------------------

    if (
        throughput_rps
        >= TRAFFIC_SPIKE_THROUGHPUT_RPS
    ):

        return (
            "traffic_spike",
            "high_throughput",
            uncertainty_ratio,
        )

    if (
        total_cpu_m
        >= TRAFFIC_SPIKE_CPU_M
        and
        throughput_rps
        >= 3.0
    ):

        return (
            "traffic_spike",
            "high_cpu_and_throughput",
            uncertainty_ratio,
        )

    # --------------------------------------------------------
    # Low utilization
    # --------------------------------------------------------

    if (
        total_cpu_m
        <= LOW_UTILIZATION_CPU_M
        and
        throughput_rps
        <= LOW_UTILIZATION_THROUGHPUT_RPS
    ):

        return (
            "low_utilization",
            "low_cpu_and_throughput",
            uncertainty_ratio,
        )

    # --------------------------------------------------------
    # Normal
    # --------------------------------------------------------

    return (
        "normal",
        "no_high_risk_or_extreme_condition",
        uncertainty_ratio,
    )


# ============================================================
# Load feature dataset
# ============================================================

def load_features():

    if not FEATURES_PATH.exists():

        raise FileNotFoundError(
            f"Feature dataset not found:\n"
            f"{FEATURES_PATH}"
        )

    df = pd.read_csv(
        FEATURES_PATH
    )

    required_columns = [
        "Timestamp",
        "total_cpu_m",
        "Throughput_RPS",
        "Failure_Rate_pct",
        "Phase",
    ]

    missing = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing:

        raise ValueError(
            "Missing required columns:\n"
            + "\n".join(missing)
        )

    df["Timestamp"] = pd.to_datetime(
        df["Timestamp"],
        errors="coerce"
    )

    df = df.dropna(
        subset=[
            "Timestamp",
            "total_cpu_m",
            "Throughput_RPS",
            "Failure_Rate_pct",
        ]
    )

    df = df.sort_values(
        "Timestamp"
    ).reset_index(drop=True)

    return df


# ============================================================
# Load MAPIE predictions
# ============================================================

def load_mapie():

    if not MAPIE_PATH.exists():

        print(
            "MAPIE prediction file not found."
        )

        print(
            "Context detection will continue "
            "without MAPIE uncertainty."
        )

        return pd.DataFrame()

    df = pd.read_csv(
        MAPIE_PATH
    )

    required_columns = [
        "Timestamp",
        "Predicted_CPU_m",
        "Lower_Bound_CPU_m",
        "Upper_Bound_CPU_m",
    ]

    missing = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing:

        print(
            "MAPIE file is missing required columns."
        )

        return pd.DataFrame()

    df["Timestamp"] = pd.to_datetime(
        df["Timestamp"],
        errors="coerce"
    )

    return df[
        [
            "Timestamp",
            "Predicted_CPU_m",
            "Lower_Bound_CPU_m",
            "Upper_Bound_CPU_m",
        ]
    ].copy()


# ============================================================
# Validation label mapping
# ============================================================

def map_validation_context(phase):

    """
    Map controlled experiment phases to the four operational
    contexts used by GreenCloudOps.

    Recovery is evaluated according to its observed operating
    characteristics rather than being treated as a fifth context.

    This mapping is ONLY for validation.
    """

    if phase == "traffic_spike":

        return "traffic_spike"

    if phase == "low_utilization":

        return "low_utilization"

    if phase == "normal":

        return "normal"

    if phase == "recovery":

        # Recovery operated around the normal workload level.
        #
        # Therefore it is grouped with normal for validation.
        return "normal"

    return "unknown"


# ============================================================
# Main
# ============================================================

def main():

    print("=" * 70)
    print("GreenCloudOps Context Detection")
    print("=" * 70)

    print()

    # --------------------------------------------------------
    # Load all controlled experiment observations
    # --------------------------------------------------------

    features = load_features()

    print(
        f"Experiment observations: "
        f"{len(features)}"
    )

    print()

    # --------------------------------------------------------
    # Load optional MAPIE predictions
    # --------------------------------------------------------

    mapie = load_mapie()

    print(
        f"MAPIE observations available: "
        f"{len(mapie)}"
    )

    print()

    # --------------------------------------------------------
    # Match MAPIE to all experiment observations
    # --------------------------------------------------------
    #
    # merge_asof keeps ALL feature observations.
    #
    # Therefore the detector is validated over all four
    # experimental conditions.
    # --------------------------------------------------------

    if not mapie.empty:

        mapie = mapie.sort_values(
            "Timestamp"
        )

        features = features.sort_values(
            "Timestamp"
        )

        merged = pd.merge_asof(
            features,
            mapie,
            on="Timestamp",
            direction="nearest",
            tolerance=pd.Timedelta(
                seconds=5
            ),
        )

    else:

        merged = features.copy()

        merged[
            "Predicted_CPU_m"
        ] = np.nan

        merged[
            "Lower_Bound_CPU_m"
        ] = np.nan

        merged[
            "Upper_Bound_CPU_m"
        ] = np.nan

    # --------------------------------------------------------
    # Run detection
    # --------------------------------------------------------

    results = []

    for _, row in merged.iterrows():

        (
            detected_context,
            detection_reason,
            uncertainty_ratio,
        ) = detect_context(

            total_cpu_m=row[
                "total_cpu_m"
            ],

            throughput_rps=row[
                "Throughput_RPS"
            ],

            failure_rate_pct=row[
                "Failure_Rate_pct"
            ],

            predicted_cpu_m=row[
                "Predicted_CPU_m"
            ],

            lower_cpu_m=row[
                "Lower_Bound_CPU_m"
            ],

            upper_cpu_m=row[
                "Upper_Bound_CPU_m"
            ],
        )

        validation_context = (
            map_validation_context(
                row["Phase"]
            )
        )

        results.append(
            {
                "Timestamp":
                    row["Timestamp"],

                "Detected_Context":
                    detected_context,

                "Detection_Reason":
                    detection_reason,

                "Total_CPU_m":
                    row["total_cpu_m"],

                "Throughput_RPS":
                    row["Throughput_RPS"],

                "Failure_Rate_pct":
                    row["Failure_Rate_pct"],

                "Predicted_CPU_m":
                    row["Predicted_CPU_m"],

                "Lower_Bound_CPU_m":
                    row["Lower_Bound_CPU_m"],

                "Upper_Bound_CPU_m":
                    row["Upper_Bound_CPU_m"],

                "Uncertainty_Ratio":
                    uncertainty_ratio,

                "Experimental_Phase":
                    row["Phase"],

                "Validation_Context":
                    validation_context,
            }
        )

    results = pd.DataFrame(
        results
    )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    results.to_csv(
        OUTPUT_PATH,
        index=False
    )

    # ========================================================
    # Results
    # ========================================================

    print("=" * 70)
    print("CONTEXT DETECTION RESULTS")
    print("=" * 70)

    print()

    print("Detected context distribution:")

    print(
        results[
            "Detected_Context"
        ]
        .value_counts()
        .to_string()
    )

    print()

    print("Validation context distribution:")

    print(
        results[
            "Validation_Context"
        ]
        .value_counts()
        .to_string()
    )

    print()

    # --------------------------------------------------------
    # Confusion matrix
    # --------------------------------------------------------

    print(
        "Detected context vs validation context:"
    )

    confusion = pd.crosstab(
        results[
            "Validation_Context"
        ],

        results[
            "Detected_Context"
        ],

        margins=True,
    )

    print(confusion)

    print()

    # --------------------------------------------------------
    # Overall agreement
    # --------------------------------------------------------

    valid = (
        results[
            "Validation_Context"
        ]
        != "unknown"
    )

    correct = (
        results.loc[valid, "Detected_Context"]
        ==
        results.loc[valid, "Validation_Context"]
    )

    if len(correct) > 0:

        accuracy = correct.mean()

        print(
            "Overall context agreement: "
            f"{accuracy * 100:.2f}%"
        )

    print()

    # --------------------------------------------------------
    # Per-context agreement
    # --------------------------------------------------------

    print(
        "Per-context agreement:"
    )

    for context in [
        "normal",
        "traffic_spike",
        "low_utilization",
        "high_sla_risk",
    ]:

        subset = results[
            results[
                "Validation_Context"
            ]
            == context
        ]

        if len(subset) == 0:

            print(
                f"  {context}: "
                "no observations"
            )

            continue

        context_accuracy = (
            subset[
                "Detected_Context"
            ]
            == context
        ).mean()

        print(
            f"  {context}: "
            f"{context_accuracy * 100:.2f}% "
            f"({len(subset)} observations)"
        )

    print()

    # --------------------------------------------------------
    # MAPIE availability
    # --------------------------------------------------------

    mapie_available = (
        results[
            "Predicted_CPU_m"
        ]
        .notna()
    ).sum()

    print(
        f"Observations with MAPIE uncertainty: "
        f"{mapie_available}/{len(results)}"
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
