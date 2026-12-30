"""Minimal Prometheus client (CPU demand from cAdvisor, power from Kepler)."""
from __future__ import annotations

import time

import pandas as pd
import requests


def query_range(url: str, query: str, minutes: int = 1440, step: int = 60, timeout: int = 30) -> pd.Series:
    end = time.time()
    r = requests.get(f"{url.rstrip('/')}/api/v1/query_range", timeout=timeout,
                     params={"query": query, "start": end - minutes * 60, "end": end, "step": step})
    r.raise_for_status()
    res = r.json()["data"]["result"]
    if not res:
        raise RuntimeError(f"no data for query: {query}")
    vals = res[0]["values"]
    return pd.Series([float(v) for _, v in vals], index=pd.to_datetime([t for t, _ in vals], unit="s"))


def fetch_workload(cfg: dict, namespace: str, deployment: str, minutes: int = 1440) -> pd.DataFrame:
    p = cfg["prometheus"]
    cpu = query_range(p["url"], p["cpu_query"].format(namespace=namespace, deployment=deployment), minutes)
    out = pd.DataFrame({"cpu_cores": cpu})
    try:
        out["power_w"] = query_range(p["url"], p["power_query"].format(namespace=namespace, deployment=deployment), minutes)
    except Exception:
        out["power_w"] = float("nan")   # Kepler not available
    return out.interpolate(limit_direction="both")
