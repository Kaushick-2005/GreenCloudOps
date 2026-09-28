import pandas as pd
import os

INPUT_FILE = "datasets/processed/online_boutique_timeseries_processed.csv"
OUTPUT_FILE = "datasets/features/cluster_features.csv"


def main():
    print("Loading processed dataset...")

    df = pd.read_csv(INPUT_FILE)
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])

    # Aggregate pod-level metrics into cluster-level metrics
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
        )
        .reset_index()
        .sort_values("Timestamp")
    )

    # Temporal features
    cluster["hour"] = cluster["Timestamp"].dt.hour
    cluster["minute"] = cluster["Timestamp"].dt.minute
    cluster["second"] = cluster["Timestamp"].dt.second

    # Time difference between observations
    cluster["time_delta_seconds"] = (
        cluster["Timestamp"]
        .diff()
        .dt.total_seconds()
    )

    # CPU change
    cluster["cpu_change_m"] = (
        cluster["total_cpu_m"].diff()
    )

    # Memory change
    cluster["memory_change_mi"] = (
        cluster["total_memory_mi"].diff()
    )

    # Rolling workload features
    cluster["cpu_rolling_mean_3"] = (
        cluster["total_cpu_m"]
        .rolling(window=3, min_periods=1)
        .mean()
    )

    cluster["cpu_rolling_std_3"] = (
        cluster["total_cpu_m"]
        .rolling(window=3, min_periods=1)
        .std()
        .fillna(0)
    )

    cluster["memory_rolling_mean_3"] = (
        cluster["total_memory_mi"]
        .rolling(window=3, min_periods=1)
        .mean()
    )

    # Prediction target:
    # next observation's total CPU utilization
    cluster["target_cpu_next"] = (
        cluster["total_cpu_m"].shift(-1)
    )

    # Remove rows that cannot be used for prediction
    cluster = cluster.dropna(
        subset=["target_cpu_next"]
    )

    os.makedirs("datasets/features", exist_ok=True)

    cluster.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\nFeature engineering complete")
    print("=" * 60)
    print(f"Rows        : {len(cluster)}")
    print(f"Features    : {len(cluster.columns)}")
    print(f"Output      : {OUTPUT_FILE}")
    print("=" * 60)

    print("\nColumns:")
    print(cluster.columns.tolist())

    print("\nSample:")
    print(cluster.head())


if __name__ == "__main__":
    main()
