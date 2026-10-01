import os
import pandas as pd


# =========================================================
# Configuration
# =========================================================

INPUT_FILE = (
    "datasets/raw/"
    "online_boutique_controlled_experiment_20260928_143720.csv"
)

OUTPUT_FILE = (
    "datasets/features/"
    "online_boutique_experiment_features.csv"
)


# =========================================================
# Main feature engineering
# =========================================================

def build_features():

    print("=" * 70)
    print("GreenCloudOps Experiment Feature Engineering")
    print("=" * 70)

    # -----------------------------------------------------
    # Load raw experiment data
    # -----------------------------------------------------

    df = pd.read_csv(INPUT_FILE)

    print(f"\nInput shape: {df.shape}")

    # -----------------------------------------------------
    # Parse timestamp
    # -----------------------------------------------------

    df["Timestamp"] = pd.to_datetime(
        df["Timestamp"]
    )

    df = df.sort_values(
        "Timestamp"
    ).reset_index(drop=True)

    # -----------------------------------------------------
    # Aggregate pod-level metrics
    # into timestamp-level cluster features
    # -----------------------------------------------------

    cluster = (
        df.groupby("Timestamp")
        .agg(
            total_cpu_m=("CPU_m", "sum"),
            avg_cpu_m=("CPU_m", "mean"),
            max_cpu_m=("CPU_m", "max"),

            total_memory_mi=("Memory_Mi", "sum"),
            avg_memory_mi=("Memory_Mi", "mean"),
            max_memory_mi=("Memory_Mi", "max"),

            active_pods=("Pod", "nunique"),

            power_w=("Power_W", "sum"),
        )
        .reset_index()
    )

    # -----------------------------------------------------
    # Workload-level metrics
    #
    # These values are repeated for every pod at a given
    # timestamp, so take the first valid value.
    # -----------------------------------------------------

    workload = (
        df.groupby("Timestamp")
        .agg(
            Phase=("Phase", "first"),
            Configured_Users=(
                "Configured_Users",
                "first",
            ),
            Configured_Rate=(
                "Configured_Rate",
                "first",
            ),
            Throughput_RPS=(
                "Throughput_RPS",
                "first",
            ),
            Latency_ms=(
                "Latency_ms",
                "first",
            ),
            Failure_Rate_pct=(
                "Failure_Rate_pct",
                "first",
            ),
            Total_Requests=(
                "Total_Requests",
                "first",
            ),
            Total_Failures=(
                "Total_Failures",
                "first",
            ),
        )
        .reset_index()
    )

    # -----------------------------------------------------
    # Merge cluster + workload features
    # -----------------------------------------------------

    features = cluster.merge(
        workload,
        on="Timestamp",
        how="left",
    )

    features = features.sort_values(
        "Timestamp"
    ).reset_index(drop=True)

    # -----------------------------------------------------
    # Time features
    # -----------------------------------------------------

    features["hour"] = (
        features["Timestamp"].dt.hour
    )

    features["minute"] = (
        features["Timestamp"].dt.minute
    )

    features["second"] = (
        features["Timestamp"].dt.second
    )

    # -----------------------------------------------------

    # Temporal features
    #
    # Calculate within each phase only. Differences require
    # adjacent valid observations; rolling windows require
    # all three observations to be valid.
    # -----------------------------------------------------

    phase_group = features.groupby("Phase", sort=False)

    difference_sources = {
        "cpu_change_m": "total_cpu_m",
        "memory_change_mi": "total_memory_mi",
        "throughput_change_rps": "Throughput_RPS",
        "latency_change_ms": "Latency_ms",
        "power_change_w": "power_w",
    }

    for output_column, source_column in difference_sources.items():
        previous = phase_group[source_column].shift(1)
        current = features[source_column]

        valid_pair = (
            current.notna()
            & previous.notna()
        )

        features[output_column] = (
            current - previous
        ).where(valid_pair)

    # -----------------------------------------------------
    # Rolling features: three consecutive observations
    # within the same phase, with no missing source values.
    # -----------------------------------------------------

    rolling_sources = {
        "cpu_rolling_mean_3": "total_cpu_m",
        "cpu_rolling_std_3": "total_cpu_m",
        "throughput_rolling_mean_3": "Throughput_RPS",
        "latency_rolling_mean_3": "Latency_ms",
    }

    for output_column, source_column in rolling_sources.items():
        rolling_values = phase_group[source_column].rolling(
            window=3,
            min_periods=3,
        )

        if output_column.endswith("_std_3"):
            calculated = rolling_values.std()
        else:
            calculated = rolling_values.mean()

        # Rolling group results have a MultiIndex. Align by
        # the original row index before assigning to features.
        calculated = calculated.reset_index(
            level=0,
            drop=True,
        ).sort_index()

        features[output_column] = calculated.reindex(
            features.index
        )

    # -----------------------------------------------------
    # Keep only rows with valid workload metrics
    # -----------------------------------------------------

    # -----------------------------------------------------
    # Preserve every timestamp
    #
    # Keep observations with missing workload measurements.
    # Model preparation will handle missing input features
    # without removing timestamps before target alignment.
    # -----------------------------------------------------

    print("\nMissing values before saving:")
    print(
        features.isna().sum()[lambda s: s > 0].to_string()
    )

    print(
        f"\nPreserving all {len(features)} timestamp-level "
        "observations."
    )
    # -----------------------------------------------------
    # Save
    # -----------------------------------------------------

    os.makedirs(
        os.path.dirname(OUTPUT_FILE),
        exist_ok=True,
    )

    features.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    # -----------------------------------------------------
    # Summary
    # -----------------------------------------------------

    print("\nFEATURE DATASET")
    print("-" * 70)

    print(
        f"Shape: {features.shape}"
    )

    print(
        f"Output: {OUTPUT_FILE}"
    )

    print("\nColumns:")

    for column in features.columns:
        print(f"  - {column}")

    print("\nRows by phase:")

    print(
        features.groupby("Phase")
        .size()
        .to_string()
    )

    print("\nMissing values:")

    print(
        features.isna().sum()
        .to_string()
    )

    print("\nPhase-level summary:")

    print(
        features.groupby("Phase")[
            [
                "total_cpu_m",
                "avg_cpu_m",
                "max_cpu_m",
                "total_memory_mi",
                "Throughput_RPS",
                "Latency_ms",
                "Failure_Rate_pct",
            ]
        ]
        .mean()
        .round(3)
        .to_string()
    )

    print("\n" + "=" * 70)
    print("FEATURE ENGINEERING COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    build_features()
