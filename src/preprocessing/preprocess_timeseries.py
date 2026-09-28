import pandas as pd
import os

INPUT_FILE = "datasets/raw/online_boutique_timeseries_20260928_110740.csv"
OUTPUT_FILE = "datasets/processed/online_boutique_timeseries_processed.csv"


def cpu_to_millicores(value):
    value = str(value).strip()

    if value.endswith("m"):
        return float(value[:-1])

    return float(value) * 1000


def memory_to_mib(value):
    value = str(value).strip()

    if value.endswith("Mi"):
        return float(value[:-2])

    if value.endswith("Gi"):
        return float(value[:-2]) * 1024

    if value.endswith("Ki"):
        return float(value[:-2]) / 1024

    return float(value) / (1024 ** 2)


def main():

    print("Loading dataset...")
    df = pd.read_csv(INPUT_FILE)

    # Timestamp
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])

    # Kubernetes resource conversion
    df["CPU_m"] = df["CPU"].apply(cpu_to_millicores)
    df["Memory_Mi"] = df["Memory"].apply(memory_to_mib)

    # Remove original Kubernetes-formatted values
    df = df.drop(columns=["CPU", "Memory"])

    # Sort for temporal processing
    df = df.sort_values(["Pod", "Timestamp"])

    # Save
    os.makedirs("datasets/processed", exist_ok=True)

    df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\nProcessing complete")
    print("=" * 60)
    print(f"Rows      : {len(df)}")
    print(f"Pods      : {df['Pod'].nunique()}")
    print(f"Start     : {df['Timestamp'].min()}")
    print(f"End       : {df['Timestamp'].max()}")
    print(f"Output    : {OUTPUT_FILE}")
    print("=" * 60)

    print("\nProcessed data:")
    print(df.head(12))


if __name__ == "__main__":
    main()
