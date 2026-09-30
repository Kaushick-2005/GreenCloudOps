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

# Prediction inputs available at time t.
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

# The experiment samples approximately every 10.5 seconds.
# Reject targets across gaps and experiment-phase boundaries.
MAX_TARGET_GAP_SECONDS = 15.0


def main():
    print("=" * 70)
    print("GreenCloudOps Model Dataset Preparation")
    print("=" * 70)

    df = pd.read_csv(INPUT_FILE)
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    df = df.sort_values("Timestamp").reset_index(drop=True)

    print(f"\nInput shape: {df.shape}")

    # Create target alignment BEFORE dropping any rows.
    df["Next_timestamp"] = df["Timestamp"].shift(-1)
    df["Next_phase"] = df["Phase"].shift(-1)
    df["target_cpu_next"] = df["total_cpu_m"].shift(-1)

    df["target_gap_seconds"] = (
        df["Next_timestamp"] - df["Timestamp"]
    ).dt.total_seconds()

    # Only predict the immediate next observation within
    # the same experimental phase and expected sampling gap.
    valid_alignment = (
        df["Next_timestamp"].notna()
        & df["target_cpu_next"].notna()
        & df["Phase"].eq(df["Next_phase"])
        & df["target_gap_seconds"].le(
            MAX_TARGET_GAP_SECONDS
        )
        & df["target_gap_seconds"].gt(0)
    )

    aligned = df.loc[valid_alignment].copy()

    print(
        "\nRows excluded because the next observation was "
        "missing, too far away, or in another phase:",
        int((~valid_alignment).sum()),
    )

    model_df = aligned[
        ["Timestamp"] + FEATURE_COLUMNS + ["target_cpu_next"]
    ].copy()

    before = len(model_df)

    # Drop incomplete INPUT features only after target alignment.
    model_df = model_df.dropna(
        subset=FEATURE_COLUMNS + ["target_cpu_next"]
    ).reset_index(drop=True)

    print("Rows removed for missing model features:", before - len(model_df))

    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    model_df.to_csv(OUTPUT_FILE, index=False)

    print("\nMODEL DATASET")
    print("-" * 70)
    print("Shape:", model_df.shape)
    print("Output:", OUTPUT_FILE)

    print("\nMissing values:")
    print(model_df.isna().sum().to_string())

    print("\nTime range:")
    print("Start:", model_df["Timestamp"].min())
    print("End:  ", model_df["Timestamp"].max())

    print("\nFirst 10 rows:")
    print(
        model_df.head(10).to_string(index=False)
    )

    print("\n" + "=" * 70)
    print("MODEL DATASET CREATED")
    print("=" * 70)


if __name__ == "__main__":
    main()