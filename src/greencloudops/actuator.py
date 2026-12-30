"""Apply a recommendation to a Deployment (dry-run by default; manual approval gate lives in the dashboard)."""
from __future__ import annotations


def build_patch(container: str, total_cores: float, replicas: int = 1, headroom_limit: float = 1.0, memory_gib: float | None = None) -> dict:
    per_pod = max(total_cores / max(replicas, 1), 0.05)
    req = f"{int(round(per_pod * 1000))}m"
    lim = f"{int(round(per_pod * headroom_limit * 1000))}m"
    requests, limits = {"cpu": req}, {"cpu": lim}
    if memory_gib is not None:
        mem = f"{int(round(memory_gib / max(replicas, 1) * 1024))}Mi"
        requests["memory"], limits["memory"] = mem, mem
    return {"spec": {"template": {"spec": {"containers": [{"name": container, "resources": {"requests": requests, "limits": limits}}]}}}}


def apply_recommendation(namespace: str, deployment: str, container: str, total_cores: float, replicas: int = 1,
                         dry_run: bool = True, memory_gib: float | None = None) -> dict:
    patch = build_patch(container, total_cores, replicas, memory_gib=memory_gib)
    if dry_run:
        return {"applied": False, "dry_run": True, "namespace": namespace, "deployment": deployment, "patch": patch}
    from kubernetes import client, config

    try:
        config.load_incluster_config()
    except Exception:
        config.load_kube_config()
    client.AppsV1Api().patch_namespaced_deployment(deployment, namespace, patch)
    return {"applied": True, "dry_run": False, "namespace": namespace, "deployment": deployment, "patch": patch}
