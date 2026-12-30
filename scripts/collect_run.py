"""Collect one LIVE experiment run from Prometheus and score it with the same metric code as the simulator.

Run each policy (static / HPA / VPA / prediction-only / Static-SPTS / CA-SPTS) for the same duration under the
same Locust profile, then for each run:

  python scripts/collect_run.py --namespace boutique --deployment frontend --policy ca_spts --profile spike \
      --minutes 120 --out results/live/runs.csv

Allocation = sum of CPU requests of the deployment's pods (kube-state-metrics); demand = CPU usage (cAdvisor);
power = Kepler watts if available (otherwise the config power model is used).  NOT executed in the build
environment (no cluster); validate the PromQL names against your cluster first (config/config.yaml: prometheus).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from greencloudops.config import load_config
from greencloudops.prometheus import query_range
from greencloudops.simulate import evaluate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--namespace", required=True)
    ap.add_argument("--deployment", required=True)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--profile", required=True)
    ap.add_argument("--minutes", type=int, default=120)
    ap.add_argument("--run-id", type=int, default=0)
    ap.add_argument("--out", default="results/live/runs.csv")
    a = ap.parse_args()
    cfg = load_config()
    p = cfg["prometheus"]
    ns, dep = a.namespace, a.deployment
    demand = query_range(p["url"], p["cpu_query"].format(namespace=ns, deployment=dep), a.minutes)
    alloc = query_range(
        p["url"],
        f'sum(kube_pod_container_resource_requests{{namespace="{ns}",pod=~"{dep}-.*",resource="cpu"}})',
        a.minutes,
    )
    df = pd.concat([demand.rename("d"), alloc.rename("a")], axis=1).interpolate(limit_direction="both").dropna()
    ci = np.full(len(df), cfg["caspts"]["green"]["ci_ref"], float)
    m = evaluate(np.maximum(df["a"].values, 0.05), df["d"].values, ci, cfg)
    try:
        watts = query_range(p["url"], p["power_query"].format(namespace=ns, deployment=dep), a.minutes)
        m["energy_kwh_kepler"] = float(watts.reindex(df.index, method="nearest").sum() / 1000 / 60)
    except Exception:
        m["energy_kwh_kepler"] = float("nan")
    row = {"profile": a.profile, "seed": a.run_id, "policy": a.policy, **m}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(out, mode="a", header=not out.exists(), index=False)
    print(row)


if __name__ == "__main__":
    main()
