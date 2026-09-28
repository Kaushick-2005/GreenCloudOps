import pandas as pd
import sys


def preprocess_energy(input_file, output_file):
    print(f"Reading: {input_file}")

    df = pd.read_csv(input_file)

    # Convert timestamp
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])

    # Ensure numeric power
    df["Power_W"] = pd.to_numeric(df["Power_W"], errors="coerce")

    # Keep only application namespace
    df = df[df["Namespace"] == "default"].copy()

    # Sort chronologically
    df = df.sort_values(["Timestamp", "Pod"]).reset_index(drop=True)

    # Remove invalid records
    df = df.dropna(
        subset=["Timestamp", "Pod", "Namespace", "Power_W"]
    )

    # Aggregate total application power per timestamp
    cluster_energy = (
        df.groupby("Timestamp", as_index=False)
        .agg(
            total_power_w=("Power_W", "sum"),
            avg_power_w=("Power_W", "mean"),
            max_power_w=("Power_W", "max"),
            active_pods=("Pod", "nunique"),
        )
    )

    cluster_energy["power_change_w"] = (
        cluster_energy["total_power_w"].diff()
    )

    cluster_energy["power_rolling_mean_3"] = (
        cluster_energy["total_power_w"]
        .rolling(3)
        .mean()
    )

    cluster_energy["power_rolling_std_3"] = (
        cluster_energy["total_power_w"]
        .rolling(3)
        .std()
    )

    cluster_energy.to_csv(output_file, index=False)

    print("\nPreprocessing completed.")
    print(f"Rows: {len(cluster_energy)}")
    print(f"Columns: {len(cluster_energy.columns)}")
    print(f"Output: {output_file}")
    print("\nColumns:")
    print(cluster_energy.columns.tolist())


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(
            "Usage: python preprocess_energy.py "
            "<input_csv> <output_csv>"
        )
        sys.exit(1)

    preprocess_energy(sys.argv[1], sys.argv[2])
