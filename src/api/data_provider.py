from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

RESULTS = PROJECT_ROOT / "results" / "metrics"
SHAP_DIR = PROJECT_ROOT / "models" / "shap"
DICE_DIR = PROJECT_ROOT / "models" / "dice"


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Required data file not found: {path}")

    return pd.read_csv(path)


def _clean_value(value: Any) -> Any:
    if pd.isna(value):
        return None

    if hasattr(value, "item"):
        return value.item()

    return value


def _record(row: pd.Series) -> dict[str, Any]:
    return {
        str(k): _clean_value(v)
        for k, v in row.to_dict().items()
    }


def get_context_data() -> dict[str, Any]:
    df = _read_csv(
        RESULTS / "context_detection_results.csv"
    )

    contexts = (
        df["Detected_Context"]
        .value_counts()
        .sort_index()
        .to_dict()
    )

    return {
        "total_observations": len(df),
        "contexts": {
            str(k): int(v)
            for k, v in contexts.items()
        },
        "latest": _record(df.iloc[-1]),
    }


def get_recommendation_data() -> dict[str, Any]:
    df = _read_csv(
        RESULTS / "ca_spts_controlled_results.csv"
    )

    # The file contains every candidate evaluation.
    # Only Selected=True represents the final CA-SPTS
    # recommendation for each observation.
    selected = df[df["Selected"] == True].copy()

    if selected.empty:
        raise ValueError(
            "No selected CA-SPTS recommendations found."
        )

    candidate_distribution = (
        selected["Candidate"]
        .value_counts()
        .sort_index()
        .to_dict()
    )

    return {
        "total_recommendations": len(selected),
        "latest": _record(selected.iloc[-1]),
        "candidate_distribution": {
            str(k): int(v)
            for k, v in candidate_distribution.items()
        },
        "mean_selected_cpu_m": float(
            selected["Recommended_CPU_m"].mean()
        ),
        "mean_ca_spts_score": float(
            selected["CA_SPTS_Score"].mean()
        ),
    }


def get_comparison_data() -> dict[str, Any]:
    df = _read_csv(
        RESULTS / "spts_comparison.csv"
    )

    if df.empty:
        raise ValueError(
            "No SPTS comparison observations found."
        )

    same_candidate = int(
        df["Same_Candidate"].sum()
    )

    different_candidate = len(df) - same_candidate

    static_cpu = df["Static_Recommended_CPU_m"]
    ca_cpu = df["CA_Recommended_CPU_m"]

    return {
        "matched_observations": len(df),
        "same_candidate": same_candidate,
        "different_candidate": different_candidate,
        "change_rate_pct": float(
            different_candidate / len(df) * 100
        ),
        "mean_static_cpu_m": float(
            static_cpu.mean()
        ),
        "mean_ca_cpu_m": float(
            ca_cpu.mean()
        ),
        "mean_cpu_difference_m": float(
            (ca_cpu - static_cpu).mean()
        ),
    }


def get_prediction_data() -> dict[str, Any]:
    df = _read_csv(
        RESULTS / "mapie_cpu_predictions.csv"
    )

    if df.empty:
        raise ValueError(
            "No MAPIE prediction observations found."
        )

    return {
        "total_predictions": len(df),
        "latest": _record(df.iloc[-1]),
    }


def get_shap_data() -> list[dict[str, Any]]:
    df = _read_csv(
        SHAP_DIR / "global_feature_importance.csv"
    )

    return [
        _record(row)
        for _, row in df.iterrows()
    ]


def get_dice_data() -> list[dict[str, Any]]:
    df = _read_csv(
        DICE_DIR / "counterfactual_explanation.csv"
    )

    return [
        _record(row)
        for _, row in df.iterrows()
    ]


def get_cluster_data() -> dict[str, Any]:
    recommendation = get_recommendation_data()
    context = get_context_data()

    latest_recommendation = recommendation["latest"]
    latest_context = context["latest"]

    return {
        "data_mode": "experiment",
        "current_context": latest_context.get(
            "Detected_Context"
        ),
        "recommended_cpu_m": latest_recommendation.get(
            "Recommended_CPU_m"
        ),
        "ca_spts_score": latest_recommendation.get(
            "CA_SPTS_Score"
        ),
        "observed_cpu_m": latest_recommendation.get(
            "Observed_CPU_m"
        ),
        "observed_throughput_rps": latest_recommendation.get(
            "Observed_Throughput_RPS"
        ),
        "observed_failure_rate_pct": latest_recommendation.get(
            "Observed_Failure_Rate_pct"
        ),
    }
