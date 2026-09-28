import os
import pandas as pd


INPUT_FILE = (
    "datasets/features/"
    "online_boutique_experiment_features.csv"
)

OUTPUT_FILE = (
    "datasets/features/"
    "online_boutique_cpu_prediction_dataset.csv"
)


# Features available at time t.
# Do NOT include Phase, configured workload values,
# latency, cumulative counters, or synthetic power.
FEATURE_COLUMNS = [
    "total_cpu_m",
    "avg_cpu_m",
    "max_cpu_m",
    "total_memory_mi",
    "avg_memory_mi",
    "max_memory_mi",
    "active_pods",
    "Throughput_RPS",
    "cpu_change_m",
    "memory_change_mi",
    "throughput_change_rps",
    "cpu_rolling_mean_3",
    "cpu_rolling_std_3",
    "throughput_rolling_mean_3",
]


def main():

    print("=" * 70)
    print("GreenCloudOps Model Dataset Preparation")
    print("=" * 70)

    # --------------------------------------------------
    # Load feature dataset
    # --------------------------------------------------

    df = pd.read_csv(INPUT_FILE)

    print(f"\nInput shape: {df.shape}")

    # --------------------------------------------------
    # Parse and sort chronologically
    # --------------------------------------------------

    df["Timestamp"] = pd.to_datetime(df["Timestamp"])

    df = df.sort_values(
        "Timestamp"
    ).reset_index(drop=True)

    # --------------------------------------------------
    # Create next-step CPU target
    # --------------------------------------------------

    df["target_cpu_next"] = (
        df["total_cpu_m"].shift(-1)
    )

    # --------------------------------------------------
    # Keep only required columns
    # --------------------------------------------------

    model_df = df[
        ["Timestamp"] + FEATURE_COLUMNS + ["target_cpu_next"]
    ].copy()

    # --------------------------------------------------
    # Remove rows with unavailable model values
    # --------------------------------------------------

    before = len(model_df)

    model_df = model_df.dropna(
        subset=FEATURE_COLUMNS + ["target_cpu_next"]
    ).reset_index(drop=True)

    removed = before - len(model_df)

    print(
        f"\nRemoved {removed} rows "
        "with unavailable model features/target."
    )

    # --------------------------------------------------
    # Save
    # --------------------------------------------------

    os.makedirs(
        os.path.dirname(OUTPUT_FILE),
        exist_ok=True,
    )

    model_df.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    # --------------------------------------------------
    # Report
    # --------------------------------------------------

    print("\nMODEL DATASET")
    print("-" * 70)

    print(
        f"Shape: {model_df.shape}"
    )

    print(
        f"Output: {OUTPUT_FILE}"
    )

    print("\nFeatures:")

    for feature in FEATURE_COLUMNS:
        print(f"  - {feature}")

    print("\nTarget:")
    print("  - target_cpu_next")

    print("\nMissing values:")

    print(
        model_df.isna()
        .sum()
        .to_string()
    )

    print("\nTime range:")

    print(
        "Start:",
        model_df["Timestamp"].min()
    )

    print(
        "End:  ",
        model_df["Timestamp"].max()
    )

    print("\nFirst 5 rows:")

    print(
        model_df.head().to_string(
            index=False
        )
    )

    print("\nLast 5 rows:")

    print(
        model_df.tail().to_string(
            index=False
        )
    )

    print("\n" + "=" * 70)
    print("MODEL DATASET CREATED SUCCESSFULLY")
    print("=" * 70)


if __name__ == "__main__":
    main()
