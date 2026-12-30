"""Configuration loading and path helpers."""
from __future__ import annotations

import copy
import os
from pathlib import Path

import yaml

ROOT = Path(os.environ.get("GCO_HOME", Path(__file__).resolve().parents[2]))


def load_config(path: str | os.PathLike | None = None) -> dict:
    p = Path(path or os.environ.get("GCO_CONFIG", ROOT / "config" / "config.yaml"))
    with open(p, encoding="utf-8") as f:
        return yaml.safe_load(f)


def quick_config(cfg: dict) -> dict:
    """Small, fast variant used by CI smoke tests and `--quick` runs."""
    c = copy.deepcopy(cfg)
    c["sim"].update(train_days=10, train_seeds=1, calib_days=9, calib_seeds=1, eval_seeds=2, test_days=1)
    c["prediction"]["xgb"].update(n_estimators=60, max_depth=4)
    return c


def path(*parts: str) -> Path:
    """Project-relative file path; parent directory is created."""
    p = ROOT.joinpath(*parts)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def outdir(*parts: str) -> Path:
    """Project-relative directory; created if missing."""
    p = ROOT.joinpath(*parts)
    p.mkdir(parents=True, exist_ok=True)
    return p


def res_cfg(cfg: dict, resource: str) -> dict:
    """Config view for one resource ('cpu' | 'memory'): resource parameters override cfg['sim']."""
    c = copy.deepcopy(cfg)
    c["sim"].update({k: v for k, v in cfg["resources"][resource].items() if k != "unit_label"})
    c["sim"]["unit_label"] = cfg["resources"][resource]["unit_label"]
    return c
