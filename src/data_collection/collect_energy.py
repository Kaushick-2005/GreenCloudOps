import csv
import os
import time
from datetime import datetime

import requests

PROMETHEUS_URL = "http://localhost:9090"

QUERY = """
sum by (pod_name, pod_namespace) (
  kepler_pod_cpu_watts{
    zone="package",
    pod_namespace="default"
  }
)
"""

DURATION_SECONDS = 30 * 60
INTERVAL_SECONDS = 10

OUTPUT_DIR = "datasets/raw"


def query_prometheus():
    response = requests.get(
        f"{PROMETHEUS_URL}/api/v1/query",
        params={"query": QUERY},
        timeout=10,
    )
    response.raise_for_status()

    data = response.json()

    if data["status"] != "success":
        raise RuntimeError("Prometheus query failed")

    return data["data"]["result"]


def collect():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = os.path.join(
        OUTPUT_DIR,
        f"online_boutique_energy_{timestamp}.csv"
    )

    start_time = time.time()
    samples = 0
    rows = []

    print("Starting Kepler energy collection...")
    print(f"Duration: {DURATION_SECONDS // 60} minutes")
    print(f"Interval: {INTERVAL_SECONDS} seconds")
    print(f"Output: {output_file}")

    while time.time() - start_time < DURATION_SECONDS:

        try:
            results = query_prometheus()
            collection_time = datetime.now().isoformat()

            for result in results:
                metric = result["metric"]
                value = float(result["value"][1])

                rows.append({
                    "Timestamp": collection_time,
                    "Pod": metric.get("pod_name", ""),
                    "Namespace": metric.get("pod_namespace", ""),
                    "Power_W": value,
                })

            samples += 1

            print(
                f"Sample {samples}: "
                f"{len(results)} pods collected"
            )

        except Exception as e:
            print(f"Collection error: {e}")

        time.sleep(INTERVAL_SECONDS)

    with open(output_file, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "Timestamp",
                "Pod",
                "Namespace",
                "Power_W",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    print("\nCollection completed.")
    print(f"Samples: {samples}")
    print(f"Rows: {len(rows)}")
    print(f"Saved to: {output_file}")


if __name__ == "__main__":
    collect()
