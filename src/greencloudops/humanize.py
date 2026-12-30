"""Plain-English wording for administrators (no feature names, no jargon)."""
from __future__ import annotations

import re

DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

CONTEXT_INFO = {
    "surge": ("🟠", "Rapid rise", "traffic is climbing fast, so a larger safety margin is kept (only 1% risk of running short)"),
    "peak": ("🔴", "Busy period", "this is one of the busiest moments of the last 24 hours, so extra capacity is kept (2% risk allowed)"),
    "normal": ("🟢", "Normal", "usage is in its usual range (5% risk of running short allowed)"),
    "idle": ("🔵", "Quiet period", "usage is low, so capacity can be trimmed to save energy and money (10% risk allowed)"),
}

_FEATURES = {
    "lag": lambda m: f"usage {m} min ago",
    "mean": lambda m: f"average usage over the last {m} min",
    "max": lambda m: f"highest usage in the last {m} min",
    "std": lambda m: f"how jumpy usage was in the last {m} min",
}


def describe_feature(name: str) -> str:
    if name in ("hod_sin", "hod_cos"):
        return "the time of day"
    if name in ("dow_sin", "dow_cos"):
        return "the day of the week"
    if name == "seas_peak_1440":
        return "what usage was at this time yesterday"
    if name == "seas_peak_10080":
        return "what usage was at this time last week"
    if name.startswith("diff_"):
        return f"how fast usage is changing (last {name.split('_')[1]} min)"
    m = re.match(r"(lag|mean|max|std)_(\d+)$", name)
    if m:
        return _FEATURES[m.group(1)](m.group(2))
    return name


def clock_label(minute: float) -> str:
    """Minute index (0 = Monday 00:00) -> 'Tue 09:40'."""
    m = int(minute)
    return f"{DAYS[(m // 1440) % 7]} {(m % 1440) // 60:02d}:{m % 60:02d}"


def plain_shap(shap: dict, unit: str, k: int = 4) -> list[str]:
    """SHAP top features -> sentences. Values are relative to the model's average forecast."""
    out = []
    merged: dict[str, float] = {}
    for t in shap["top"]:
        merged[describe_feature(t["feature"])] = merged.get(describe_feature(t["feature"]), 0.0) + t["shap"]
    for label, v in sorted(merged.items(), key=lambda kv: -abs(kv[1]))[:k]:
        if abs(v) < 0.01:
            continue
        out.append(f"{label.capitalize()} {'pushes the forecast UP' if v > 0 else 'pulls the forecast DOWN'} by about {abs(v):.2f} {unit}.")
    return out


def plain_dice(dice: dict, unit: str, direction: str) -> list[str]:
    if not dice or not dice.get("found") or not dice.get("counterfactuals"):
        return ["No simple what-if scenario was found."]
    out = []
    for cf in dice["counterfactuals"][:2]:
        ch = "; ".join(f"{describe_feature(f)} was {v['to']:.1f} instead of {v['from']:.1f}" for f, v in cf["changes"].items())
        out.append(f"If {ch}, the forecast would be {cf['predicted_peak']:.1f} {unit} ({direction}).")
    return out


def action_text(action: str, current: float, rec: float, unit: str) -> str:
    if action == "scale_up":
        return f"Add capacity: {current:.1f} → {rec:.1f} {unit}"
    if action == "scale_down":
        return f"Release capacity: {current:.1f} → {rec:.1f} {unit}"
    return f"Keep as is ({current:.1f} {unit})"
