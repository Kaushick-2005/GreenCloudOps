"""Closed-loop controller: Prometheus -> recommend -> (manual approval file | auto apply)."""
from __future__ import annotations

import json
import time

from .actuator import apply_recommendation
from .config import load_config, path
from .pipeline import Recommender
from .prometheus import fetch_workload


def step(rec: Recommender, cfg: dict, namespace: str, deployment: str, container: str, replicas: int, auto: bool, dry_run: bool) -> dict:
    w = fetch_workload(cfg, namespace, deployment, minutes=1440)
    out = rec.recommend(w["cpu_cores"].tolist(), explain=True, dice=False)
    out["timestamp"] = time.time()
    if auto:
        out["actuation"] = apply_recommendation(namespace, deployment, container, out["recommended_cores"], replicas, dry_run)
    else:  # manual approval: dashboard reads this file and applies on click
        with open(path("results", "pending_recommendation.json"), "w") as f:
            json.dump({"namespace": namespace, "deployment": deployment, "container": container, "replicas": replicas, **out}, f, indent=2)
    return out


def run(namespace: str, deployment: str, container: str, replicas: int = 1, auto: bool = False, dry_run: bool = True,
        interval_s: int = 300, once: bool = False) -> None:
    cfg = load_config()
    rec = Recommender.load(cfg=cfg)
    while True:
        out = step(rec, cfg, namespace, deployment, container, replicas, auto, dry_run)
        print(f"[controller] {out['summary']}")
        if once:
            return
        time.sleep(interval_s)
