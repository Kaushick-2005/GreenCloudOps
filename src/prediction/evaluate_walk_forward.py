
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

DATASET = (
    ROOT
    / "datasets/features/"
    / "online_boutique_cpu_prediction_dataset.csv"
)

PHASE_DATASET = (
    ROOT
    / "datasets/features/"
    / "online_boutique_experiment_features.csv"
)

OUTPUT_DIR = ROOT / "results/metrics"

PREDICTIONS_FILE = OUTPUT_DIR / "walk_forward_predictions.csv"
SUMMARY_FILE = OUTPUT_DIR / "walk_forward_summary.csv"
FOLD_METRICS_FILE = OUTPUT_DIR / "walk_forward_fold_metrics.csv"

# Use an early chronological segment to initialize training.
# All remaining observations are evaluated in chronological order.
INITIAL_TRAIN_SIZE = 40
TEST_WINDOW_SIZE = 10

FEATURES = [
    "total_cpu_m",
    "avg_cpu_m",
    "max_cpu_m",
    "total_memory_mi",
    "avg_memory_mi",
    "max_memory_mi",
    "active_pods",
    "Throughput_RPS",
    "cpu_change_m",
    "memory_change_mi",
    "throughput_change_rps",
    "cpu_rolling_mean_3",
    "cpu_rolling_std_3",
    "throughput_rolling_mean_3",
]

TARGET = "target_cpu_next"


# ------------------------------------------------------------
# Metrics
# ------------------------------------------------------------

def calculate_metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    valid = np.isfinite(actual) & np.isfinite(predicted)
    actual = actual[valid]
    predicted = predicted[valid]

    if len(actual) == 0:
        raise ValueError("No valid observations available for metrics.")

    mae = mean_absolute_error(actual, predicted)
    rmse = float(np.sqrt(mean_squared_error(actual, predicted)))

    # R2 is undefined for fewer than two observations.
    r2 = (
        float(r2_score(actual, predicted))
        if len(actual) >= 2
        else np.nan
    )

    return {
        "n": len(actual),
        "mae": float(mae),
        "rmse": rmse,
        "r2": r2,
    }


def summarize_predictions(group):
    actual = group["actual_cpu_m"].to_numpy()
    xgb_pred = group["xgboost_prediction_m"].to_numpy()
    persistence_pred = group["persistence_prediction_m"].to_numpy()

    xgb_metrics = calculate_metrics(actual, xgb_pred)
    persistence_metrics = calculate_metrics(actual, persistence_pred)

    baseline_mae = persistence_metrics["mae"]

    # Negative means XGBoost has lower MAE than persistence.
    relative_mae_change = (
        (xgb_metrics["mae"] - baseline_mae) / baseline_mae * 100
        if baseline_mae > 0
        else np.nan
    )

    return {
        "samples": len(group),
        "xgboost_mae_m": xgb_metrics["mae"],
        "persistence_mae_m": persistence_metrics["mae"],
        "xgboost_rmse_m": xgb_metrics["rmse"],
        "persistence_rmse_m": persistence_metrics["rmse"],
        "xgboost_r2": xgb_metrics["r2"],
        "persistence_r2": persistence_metrics["r2"],
        "xgboost_bias_m": float(np.mean(xgb_pred - actual)),
        "persistence_bias_m": float(np.mean(persistence_pred - actual)),
        "relative_mae_change_pct": relative_mae_change,
    }


# ------------------------------------------------------------
# Data loading and validation
# ------------------------------------------------------------

def load_dataset():
    if not DATASET.exists():
        raise FileNotFoundError(f"Dataset not found: {DATASET}")

    if not PHASE_DATASET.exists():
        raise FileNotFoundError(
            f"Phase dataset not found: {PHASE_DATASET}"
        )

    df = pd.read_csv(DATASET, parse_dates=["Timestamp"])
    phases = pd.read_csv(
        PHASE_DATASET,
        parse_dates=["Timestamp"],
    )[["Timestamp", "Phase"]]

    required = ["Timestamp", TARGET] + FEATURES
    missing = [column for column in required if column not in df.columns]

    if missing:
        raise ValueError(f"Missing required dataset columns: {missing}")

    if df["Timestamp"].duplicated().any():
        raise ValueError("Duplicate timestamps in prediction dataset.")

    if phases["Timestamp"].duplicated().any():
        raise ValueError("Duplicate timestamps in phase dataset.")

    df = df.merge(
        phases,
        on="Timestamp",
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    unmatched = int((df["_merge"] != "both").sum())
    df = df.drop(columns="_merge")

    if unmatched:
        raise ValueError(
            f"{unmatched} observations have no matching workload phase."
        )

    if df["Phase"].isna().any():
        raise ValueError("Missing workload phase labels.")

    df = df.sort_values("Timestamp").reset_index(drop=True)

    numeric_columns = FEATURES + [TARGET]
    df[numeric_columns] = df[numeric_columns].apply(
        pd.to_numeric,
        errors="coerce",
    )

    if df[numeric_columns].isna().any().any():
        raise ValueError(
            "Missing or non-numeric values found in model features/target. "
            "Investigate preprocessing rather than silently dropping rows."
        )

    if not np.isfinite(df[numeric_columns].to_numpy(dtype=float)).all():
        raise ValueError("Infinite feature or target values detected.")

    if len(df) <= INITIAL_TRAIN_SIZE:
        raise ValueError(
            f"Need more than {INITIAL_TRAIN_SIZE} observations; "
            f"found {len(df)}."
        )

    return df


# ------------------------------------------------------------
# Expanding-window walk-forward evaluation
# ------------------------------------------------------------

def main():
    df = load_dataset()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_predictions = []
    fold_rows = []

    fold_number = 0
    test_start = INITIAL_TRAIN_SIZE

    print("\nGREENCloudOps - WALK-FORWARD EVALUATION")
    print("=" * 82)
    print(f"Dataset observations : {len(df)}")
    print(f"Initial training size: {INITIAL_TRAIN_SIZE}")
    print(f"Test window size     : {TEST_WINDOW_SIZE}")
    print("Training strategy    : Expanding chronological window")
    print("Baseline             : Persistence (current CPU)")
    print("Shuffling            : Disabled")
    print("=" * 82)

    while test_start < len(df):
        fold_number += 1
        test_end = min(test_start + TEST_WINDOW_SIZE, len(df))

        train = df.iloc[:test_start].copy()
        test = df.iloc[test_start:test_end].copy()

        model = XGBRegressor(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            random_state=42,
            n_jobs=4,
        )

        model.fit(train[FEATURES], train[TARGET])

        xgb_predictions = model.predict(test[FEATURES])
        persistence_predictions = test["total_cpu_m"].to_numpy()
        actual = test[TARGET].to_numpy()

        fold_predictions = pd.DataFrame({
            "fold": fold_number,
            "Timestamp": test["Timestamp"].to_numpy(),
            "Phase": test["Phase"].to_numpy(),
            "actual_cpu_m": actual,
            "current_cpu_m": test["total_cpu_m"].to_numpy(),
            "xgboost_prediction_m": xgb_predictions,
            "persistence_prediction_m": persistence_predictions,
        })

        fold_predictions["xgboost_error_m"] = (
            fold_predictions["xgboost_prediction_m"]
            - fold_predictions["actual_cpu_m"]
        )
        fold_predictions["persistence_error_m"] = (
            fold_predictions["persistence_prediction_m"]
            - fold_predictions["actual_cpu_m"]
        )
        fold_predictions["xgboost_absolute_error_m"] = (
            fold_predictions["xgboost_error_m"].abs()
        )
        fold_predictions["persistence_absolute_error_m"] = (
            fold_predictions["persistence_error_m"].abs()
        )

        all_predictions.append(fold_predictions)

        xgb_metrics = calculate_metrics(actual, xgb_predictions)
        persistence_metrics = calculate_metrics(
            actual,
            persistence_predictions,
        )

        fold_rows.append({
            "fold": fold_number,
            "train_samples": len(train),
            "test_samples": len(test),
            "train_start": train["Timestamp"].min(),
            "train_end": train["Timestamp"].max(),
            "test_start": test["Timestamp"].min(),
            "test_end": test["Timestamp"].max(),
            "phases_in_test": "|".join(
                test["Phase"].drop_duplicates().astype(str)
            ),
            "xgboost_mae_m": xgb_metrics["mae"],
            "persistence_mae_m": persistence_metrics["mae"],
            "xgboost_rmse_m": xgb_metrics["rmse"],
            "persistence_rmse_m": persistence_metrics["rmse"],
            "xgboost_r2": xgb_metrics["r2"],
            "persistence_r2": persistence_metrics["r2"],
        })

        print(
            f"Fold {fold_number:02d} | "
            f"train={len(train):3d} | test={len(test):2d} | "
            f"phases={','.join(test['Phase'].unique())}"
        )
        print(
            f"    XGBoost     MAE={xgb_metrics['mae']:.3f}, "
            f"RMSE={xgb_metrics['rmse']:.3f}"
        )
        print(
            f"    Persistence MAE={persistence_metrics['mae']:.3f}, "
            f"RMSE={persistence_metrics['rmse']:.3f}"
        )

        # The next training window includes all observations available
        # before the next test window.
        test_start = test_end

    predictions = pd.concat(all_predictions, ignore_index=True)
    fold_metrics = pd.DataFrame(fold_rows)

    # Overall metrics over all out-of-sample walk-forward predictions.
    summary_rows = [{
        "evaluation_scope": "overall",
        "phase": "ALL",
        **summarize_predictions(predictions),
    }]

    # Phase-wise metrics aggregate only chronological out-of-sample rows.
    for phase, group in predictions.groupby("Phase", sort=False):
        summary_rows.append({
            "evaluation_scope": "phase",
            "phase": phase,
            **summarize_predictions(group),
        })

    summary = pd.DataFrame(summary_rows)

    predictions.to_csv(PREDICTIONS_FILE, index=False)
    fold_metrics.to_csv(FOLD_METRICS_FILE, index=False)
    summary.to_csv(SUMMARY_FILE, index=False)

    print("\n" + "=" * 82)
    print("AGGREGATED WALK-FORWARD RESULTS")
    print("=" * 82)

    display_columns = [
        "evaluation_scope",
        "phase",
        "samples",
        "xgboost_mae_m",
        "persistence_mae_m",
        "xgboost_rmse_m",
        "persistence_rmse_m",
        "xgboost_r2",
        "relative_mae_change_pct",
    ]

    print(
        summary[display_columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.3f}",
        )
    )

    print("\nSaved files:")
    print(f"Predictions : {PREDICTIONS_FILE}")
    print(f"Summary     : {SUMMARY_FILE}")
    print(f"Fold metrics: {FOLD_METRICS_FILE}")

    print("\nInterpretation:")
    print("Negative relative_mae_change_pct means XGBoost improved on persistence.")
    print("Positive relative_mae_change_pct means persistence had lower MAE.")
    print("These results are out-of-sample predictions, not measured resource savings.")


if __name__ == "__main__":
    main()
