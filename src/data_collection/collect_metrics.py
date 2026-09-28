import subprocess
import pandas as pd
import time
import os
from datetime import datetime


INTERVAL_SECONDS = 10
DURATION_MINUTES = 30
OUTPUT_DIR = "datasets/raw"


def get_pod_metrics():
    command = ["kubectl", "top", "pods", "--no-headers"]

    result = subprocess.run(
        command,
        capture_output=True,
        text=True
    )

    if result.returncode != 0:
        print("kubectl top failed:", result.stderr.strip())
        return []

    rows = []
    timestamp = datetime.now().isoformat()

    for line in result.stdout.strip().split("\n"):
        if not line:
            continue

        parts = line.split()

        if len(parts) < 3:
            continue

        pod = parts[0]
        cpu = parts[1]
        memory = parts[2]

        rows.append({
            "Timestamp": timestamp,
            "Pod": pod,
            "CPU": cpu,
            "Memory": memory
        })

    return rows


def collect_metrics():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    all_rows = []

    total_samples = int(
        (DURATION_MINUTES * 60) / INTERVAL_SECONDS
    )

    print("=" * 60)
    print("GreenCloudOps Continuous Metric Collector")
    print("=" * 60)
    print(f"Interval : {INTERVAL_SECONDS} seconds")
    print(f"Duration : {DURATION_MINUTES} minutes")
    print(f"Samples  : {total_samples}")
    print("=" * 60)

    for sample in range(1, total_samples + 1):

        rows = get_pod_metrics()

        if rows:
            all_rows.extend(rows)

            print(
                f"[{sample:03d}/{total_samples}] "
                f"{datetime.now().strftime('%H:%M:%S')} "
                f"- collected {len(rows)} pods"
            )
        else:
            print(
                f"[{sample:03d}/{total_samples}] "
                "No metrics collected"
            )

        if sample < total_samples:
            time.sleep(INTERVAL_SECONDS)

    df = pd.DataFrame(all_rows)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    filename = os.path.join(
        OUTPUT_DIR,
        f"online_boutique_timeseries_{timestamp}.csv"
    )

    df.to_csv(filename, index=False)

    print("\n" + "=" * 60)
    print("Collection complete")
    print("=" * 60)
    print(f"Rows collected : {len(df)}")
    print(f"Pods observed  : {df['Pod'].nunique()}")
    print(f"Output file    : {filename}")
    print("=" * 60)


if __name__ == "__main__":
    collect_metrics()
