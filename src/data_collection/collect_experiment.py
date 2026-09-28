import csv
import os
import re
import subprocess
import time
from datetime import datetime

import requests


# =========================================================
# Configuration
# =========================================================

PROMETHEUS_URL = "http://localhost:9090"

DURATION_SECONDS = 40 * 60
INTERVAL_SECONDS = 10

OUTPUT_DIR = "datasets/raw"

POWER_QUERY = """
sum by (pod_name) (
    kepler_pod_cpu_watts{
        zone="package",
        pod_namespace="default"
    }
)
"""


# =========================================================
# Controlled experiment phases
# =========================================================

PHASES = [
    {
        "name": "normal",
        "start": 0,
        "end": 10 * 60,
        "users": "10",
        "rate": "1",
    },
    {
        "name": "traffic_spike",
        "start": 10 * 60,
        "end": 20 * 60,
        "users": "30",
        "rate": "3",
    },
    {
        "name": "low_utilization",
        "start": 20 * 60,
        "end": 30 * 60,
        "users": "5",
        "rate": "0.5",
    },
    {
        "name": "recovery",
        "start": 30 * 60,
        "end": 40 * 60,
        "users": "10",
        "rate": "1",
    },
]


# =========================================================
# Determine current phase
# =========================================================

def get_phase(elapsed_seconds):

    for phase in PHASES:

        if phase["start"] <= elapsed_seconds < phase["end"]:
            return phase

    return PHASES[-1]


# =========================================================
# Change workload
# =========================================================

def set_workload(users, rate):

    command = [
        "kubectl",
        "set",
        "env",
        "deployment/loadgenerator",
        "-n",
        "default",
        f"USERS={users}",
        f"RATE={rate}",
    ]

    subprocess.run(
        command,
        capture_output=True,
        text=True,
        check=True,
    )

    rollout_command = [
        "kubectl",
        "rollout",
        "status",
        "deployment/loadgenerator",
        "-n",
        "default",
        "--timeout=120s",
    ]

    subprocess.run(
        rollout_command,
        capture_output=True,
        text=True,
        check=True,
    )


# =========================================================
# CPU + memory
# =========================================================

def collect_kubectl_top():

    command = [
        "kubectl",
        "top",
        "pods",
        "-n",
        "default",
        "--no-headers",
    ]

    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        check=True,
    )

    metrics = {}

    for line in result.stdout.strip().splitlines():

        parts = line.split()

        if len(parts) < 3:
            continue

        pod = parts[0]
        cpu = parts[1]
        memory = parts[2]

        if not cpu.endswith("m"):
            continue

        if not memory.endswith("Mi"):
            continue

        metrics[pod] = {
            "CPU_m": float(cpu[:-1]),
            "Memory_Mi": float(memory[:-2]),
        }

    return metrics


# =========================================================
# Kepler power
# =========================================================

def query_power():

    response = requests.get(
        f"{PROMETHEUS_URL}/api/v1/query",
        params={"query": POWER_QUERY},
        timeout=10,
    )

    response.raise_for_status()

    data = response.json()

    if data["status"] != "success":
        raise RuntimeError(
            "Prometheus query failed"
        )

    power = {}

    for result in data["data"]["result"]:

        pod = result["metric"].get("pod_name")

        if pod:
            power[pod] = float(
                result["value"][1]
            )

    return power


# =========================================================
# Loadgenerator workload/SLA metrics
# =========================================================

def collect_workload_metrics(
    previous_requests,
    previous_failures,
):
    """
    Parse the actual Online Boutique loadgenerator
    Aggregated line.

    Example:

    Aggregated 2774 0(0.00%) | 158 8 10125 25 | 2.40 0.00

    Fields:

    cumulative requests
    cumulative failures
    reported average latency
    reported min latency
    reported max latency
    reported median latency
    reported req/s
    reported failures/s
    """

    command = [
        "kubectl",
        "logs",
        "-n",
        "default",
        "deployment/loadgenerator",
        "--tail=100",
    ]

    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        check=True,
    )

    lines = result.stdout.splitlines()

    aggregate_lines = [
        line
        for line in lines
        if "Aggregated" in line
    ]

    if not aggregate_lines:

        metrics = {
            "Total_Requests": None,
            "Total_Failures": None,
            "Throughput_RPS": None,
            "Latency_ms": None,
            "Failure_Rate_pct": None,
        }

        return (
            metrics,
            previous_requests,
            previous_failures,
        )

    line = aggregate_lines[-1].strip()

    # -----------------------------------------------------
    # Parse:
    #
    # Aggregated 2774 0(0.00%) | 158 8 10125 25 | 2.40 0.00
    # -----------------------------------------------------

    pattern = (
        r"Aggregated\s+"
        r"(\d+)\s+"
        r"(\d+)\([0-9.]+%\)"
        r"\s*\|\s*"
        r"([0-9.]+)\s+"
        r"([0-9.]+)\s+"
        r"([0-9.]+)\s+"
        r"([0-9.]+)"
        r"\s*\|\s*"
        r"([0-9.]+)\s+"
        r"([0-9.]+)"
    )

    match = re.search(
        pattern,
        line,
        re.IGNORECASE,
    )

    if not match:

        print(
            "Warning: Could not parse Aggregated line:"
        )

        print(line)

        metrics = {
            "Total_Requests": None,
            "Total_Failures": None,
            "Throughput_RPS": None,
            "Latency_ms": None,
            "Failure_Rate_pct": None,
        }

        return (
            metrics,
            previous_requests,
            previous_failures,
        )

    total_requests = int(
        match.group(1)
    )

    total_failures = int(
        match.group(2)
    )

    latency_ms = float(
        match.group(3)
    )

    # These are parsed for validation even though
    # they are not currently stored in the CSV.
    minimum_latency = float(
        match.group(4)
    )

    maximum_latency = float(
        match.group(5)
    )

    median_latency = float(
        match.group(6)
    )

    reported_rps = float(
        match.group(7)
    )

    reported_failures_per_second = float(
        match.group(8)
    )

    # Prevent unused-variable warnings and retain
    # semantic clarity.
    _ = (
        minimum_latency,
        maximum_latency,
        median_latency,
        reported_rps,
        reported_failures_per_second,
    )

    # -----------------------------------------------------
    # Calculate interval throughput
    # -----------------------------------------------------

    if previous_requests is None:

        throughput = None

    else:

        request_delta = (
            total_requests
            - previous_requests
        )

        if request_delta >= 0:

            throughput = (
                request_delta
                / INTERVAL_SECONDS
            )

        else:

            throughput = None

    # -----------------------------------------------------
    # Calculate interval failure rate
    # -----------------------------------------------------

    if (
        previous_requests is None
        or previous_failures is None
    ):

        failure_rate = None

    else:

        request_delta = (
            total_requests
            - previous_requests
        )

        failure_delta = (
            total_failures
            - previous_failures
        )

        if request_delta > 0:

            failure_rate = (
                failure_delta
                / request_delta
            ) * 100.0

        else:

            failure_rate = 0.0

    metrics = {
        "Total_Requests": total_requests,
        "Total_Failures": total_failures,
        "Throughput_RPS": throughput,
        "Latency_ms": latency_ms,
        "Failure_Rate_pct": failure_rate,
    }

    return (
        metrics,
        total_requests,
        total_failures,
    )


# =========================================================
# Main controlled experiment
# =========================================================

def collect():

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True,
    )

    start_label = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    output_file = os.path.join(
        OUTPUT_DIR,
        f"online_boutique_controlled_experiment_"
        f"{start_label}.csv",
    )

    print("=" * 70)
    print("GreenCloudOps Controlled Experiment")
    print("=" * 70)

    print()
    print("Experimental phases:")
    print("  0-10 min  : NORMAL")
    print(" 10-20 min  : TRAFFIC SPIKE")
    print(" 20-30 min  : LOW UTILIZATION")
    print(" 30-40 min  : RECOVERY")
    print()

    print(
        f"Sampling interval: "
        f"{INTERVAL_SECONDS} seconds"
    )

    print(
        f"Total duration: "
        f"{DURATION_SECONDS // 60} minutes"
    )

    print(
        f"Output: {output_file}"
    )

    print()

    rows = []

    sample_count = 0
    failed_samples = 0

    previous_phase = None

    previous_requests = None
    previous_failures = None

    start_time = time.time()

    while True:

        elapsed = time.time() - start_time

        if elapsed >= DURATION_SECONDS:
            break

        phase = get_phase(elapsed)

        # -------------------------------------------------
        # Change workload at phase transition
        # -------------------------------------------------

        if phase["name"] != previous_phase:

            print()
            print("=" * 70)

            print(
                f"ENTERING PHASE: "
                f"{phase['name'].upper()}"
            )

            print(
                f"USERS={phase['users']} "
                f"RATE={phase['rate']}"
            )

            print("=" * 70)

            try:

                set_workload(
                    phase["users"],
                    phase["rate"],
                )

                previous_phase = phase["name"]

                print(
                    "Loadgenerator updated successfully."
                )

                # Allow the new workload to stabilize.
                time.sleep(10)

                # Reset workload counters after each
                # deployment rollout because the new
                # loadgenerator pod may have a new log.
                previous_requests = None
                previous_failures = None

            except Exception as exc:

                print(
                    f"Workload update failed: {exc}"
                )

                failed_samples += 1

                time.sleep(
                    INTERVAL_SECONDS
                )

                continue

        collection_time = datetime.now().isoformat()

        try:

            kubectl_metrics = (
                collect_kubectl_top()
            )

            power_metrics = query_power()

            (
                workload_metrics,
                previous_requests,
                previous_failures,
            ) = collect_workload_metrics(
                previous_requests,
                previous_failures,
            )

            pods = sorted(
                set(kubectl_metrics.keys())
                & set(power_metrics.keys())
            )

            for pod in pods:

                rows.append(
                    {
                        "Timestamp": collection_time,
                        "Phase": phase["name"],
                        "Configured_Users": int(
                            phase["users"]
                        ),
                        "Configured_Rate": float(
                            phase["rate"]
                        ),
                        "Pod": pod,
                        "CPU_m": kubectl_metrics[pod][
                            "CPU_m"
                        ],
                        "Memory_Mi": kubectl_metrics[pod][
                            "Memory_Mi"
                        ],
                        "Power_W": power_metrics[pod],
                        "Total_Requests": (
                            workload_metrics[
                                "Total_Requests"
                            ]
                        ),
                        "Total_Failures": (
                            workload_metrics[
                                "Total_Failures"
                            ]
                        ),
                        "Throughput_RPS": (
                            workload_metrics[
                                "Throughput_RPS"
                            ]
                        ),
                        "Latency_ms": (
                            workload_metrics[
                                "Latency_ms"
                            ]
                        ),
                        "Failure_Rate_pct": (
                            workload_metrics[
                                "Failure_Rate_pct"
                            ]
                        ),
                    }
                )

            sample_count += 1

            print(
                f"[Sample {sample_count}] "
                f"Phase={phase['name']} | "
                f"Pods={len(pods)} | "
                f"Throughput="
                f"{workload_metrics['Throughput_RPS']} RPS | "
                f"Latency="
                f"{workload_metrics['Latency_ms']} ms | "
                f"Failure="
                f"{workload_metrics['Failure_Rate_pct']}%"
            )

        except Exception as exc:

            failed_samples += 1

            print(
                f"Collection error: {exc}"
            )

        time.sleep(
            INTERVAL_SECONDS
        )

    # =====================================================
    # Save CSV
    # =====================================================

    fieldnames = [
        "Timestamp",
        "Phase",
        "Configured_Users",
        "Configured_Rate",
        "Pod",
        "CPU_m",
        "Memory_Mi",
        "Power_W",
        "Total_Requests",
        "Total_Failures",
        "Throughput_RPS",
        "Latency_ms",
        "Failure_Rate_pct",
    ]

    with open(
        output_file,
        "w",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(rows)

    print()
    print("=" * 70)
    print("CONTROLLED EXPERIMENT COMPLETED")
    print("=" * 70)

    print(
        f"Samples collected : {sample_count}"
    )

    print(
        f"Failed samples    : {failed_samples}"
    )

    print(
        f"Rows collected    : {len(rows)}"
    )

    print(
        f"Output file       : {output_file}"
    )

    print("=" * 70)


if __name__ == "__main__":
    collect()
