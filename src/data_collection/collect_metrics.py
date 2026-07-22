import subprocess
import pandas as pd
from datetime import datetime


def get_pod_metrics():
    command = ["kubectl", "top", "pods", "--no-headers"]

    result = subprocess.run(command, capture_output=True, text=True)

    rows = []

    for line in result.stdout.strip().split("\n"):
        if line:
            parts = line.split()

            pod = parts[0]
            cpu = parts[1]
            memory = parts[2]

            rows.append({
                "Timestamp": datetime.now(),
                "Pod": pod,
                "CPU": cpu,
                "Memory": memory
            })

    return pd.DataFrame(rows)


if __name__ == "__main__":

    df = get_pod_metrics()

    print(df)

    filename = f"datasets/raw/pod_metrics_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"

    df.to_csv(filename, index=False)

    print(f"\nSaved to {filename}")