import subprocess
import time
import re
import csv
from datetime import datetime
from pathlib import Path


DURATION_SECONDS = 30
INTERVAL_SECONDS = 10

OUTPUT_DIR = Path("datasets/raw")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def get_loadgenerator_stats():
    """Read the latest cumulative loadgenerator statistics."""

    cmd = [
        "kubectl",
        "logs",
        "-n",
        "default",
        "deployment/loadgenerator",
        "--tail=50",
    ]

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=30,
    )

    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip())

    aggregated_lines = [
        line
        for line in result.stdout.splitlines()
        if "Aggregated" in line
    ]

    if not aggregated_lines:
        return None

    # Use the most recent Aggregated line.
    aggregated = aggregated_lines[-1]

    # Example:
    #
    # Aggregated 1019 0(0.00%) | 50 17 1243 27 | 2.00 0.00

    request_match = re.search(
        r"Aggregated\s+(\d+)\s+(\d+)\(([\d.]+)%\)",
        aggregated,
    )

    latency_match = re.search(
        r"\|\s*"
        r"([\d.]+)\s+"
        r"([\d.]+)\s+"
        r"([\d.]+)\s+"
        r"([\d.]+)"
        r"\s*\|",
        aggregated,
    )

    if not request_match or not latency_match:
        return None

    total_requests = int(request_match.group(1))
    total_failures = int(request_match.group(2))
    failure_rate_pct = float(request_match.group(3))

    avg_latency_ms = float(latency_match.group(1))

    return {
        "total_requests": total_requests,
        "total_failures": total_failures,
        "failure_rate_pct": failure_rate_pct,
        "avg_latency_ms": avg_latency_ms,
    }


def main():

    print("Starting workload/SLA collection")
    print(f"Duration: {DURATION_SECONDS} seconds")
    print(f"Interval: {INTERVAL_SECONDS} seconds")
    print()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    output_file = (
        OUTPUT_DIR
        / f"online_boutique_workload_{timestamp}.csv"
    )

    rows = []

    samples = DURATION_SECONDS // INTERVAL_SECONDS

    previous_requests = None
    previous_failures = None
    previous_time = None

    for i in range(samples):

        current_time = datetime.now()

        try:

            stats = get_loadgenerator_stats()

            if stats is None:

                print(
                    f"[{i + 1}/{samples}] "
                    "No aggregated statistics found."
                )

            else:

                interval_rps = None
                interval_failure_rate = None

                if previous_requests is not None:

                    elapsed_seconds = (
                        current_time - previous_time
                    ).total_seconds()

                    request_delta = (
                        stats["total_requests"]
                        - previous_requests
                    )

                    failure_delta = (
                        stats["total_failures"]
                        - previous_failures
                    )

                    if elapsed_seconds > 0:

                        interval_rps = (
                            request_delta
                            / elapsed_seconds
                        )

                        if request_delta > 0:
                            interval_failure_rate = (
                                failure_delta
                                / request_delta
                                * 100
                            )
                        else:
                            interval_failure_rate = 0.0

                rows.append(
                    {
                        "Timestamp": current_time.isoformat(),
                        "Total_Requests": stats["total_requests"],
                        "Total_Failures": stats["total_failures"],
                        "Interval_Throughput_RPS": (
                            interval_rps
                            if interval_rps is not None
                            else ""
                        ),
                        "Reported_Avg_Latency_ms": (
                            stats["avg_latency_ms"]
                        ),
                        "Interval_Failure_Rate_pct": (
                            interval_failure_rate
                            if interval_failure_rate is not None
                            else ""
                        ),
                        "Cumulative_Failure_Rate_pct": (
                            stats["failure_rate_pct"]
                        ),
                    }
                )

                if interval_rps is None:

                    print(
                        f"[{i + 1}/{samples}] "
                        f"Total requests="
                        f"{stats['total_requests']} | "
                        f"Avg latency="
                        f"{stats['avg_latency_ms']:.2f} ms"
                    )

                else:

                    print(
                        f"[{i + 1}/{samples}] "
                        f"Throughput="
                        f"{interval_rps:.2f} rps | "
                        f"Avg latency="
                        f"{stats['avg_latency_ms']:.2f} ms | "
                        f"Failures="
                        f"{interval_failure_rate:.2f}%"
                    )

                previous_requests = stats["total_requests"]
                previous_failures = stats["total_failures"]
                previous_time = current_time

        except Exception as exc:

            print(
                f"[{i + 1}/{samples}] "
                f"Collection failed: {exc}"
            )

        if i < samples - 1:
            time.sleep(INTERVAL_SECONDS)

    if not rows:

        print("No workload measurements collected.")
        return

    fieldnames = [
        "Timestamp",
        "Total_Requests",
        "Total_Failures",
        "Interval_Throughput_RPS",
        "Reported_Avg_Latency_ms",
        "Interval_Failure_Rate_pct",
        "Cumulative_Failure_Rate_pct",
    ]

    with open(output_file, "w", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(rows)

    print()
    print("Collection complete.")
    print(f"Samples collected: {len(rows)}")
    print(f"Output: {output_file}")


if __name__ == "__main__":
    main()
