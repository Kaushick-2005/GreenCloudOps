
"""
GreenCloudOps
MAPIE Calibration Strategy Comparison

Compares:
A. Existing chronological split: 64% train, 16% calibration, 20% test.
B. Larger calibration split: 56% train, 24% calibration, 20% test.
C. Persistence-model intervals using the same splits.

The final chronological test period is unchanged across A, B, and C.
All interval bounds use an explicitly calculated finite-sample
absolute-residual conformal quantile.

This is a diagnostic comparison, not a claim of guaranteed coverage
under temporal dependence or distribution shift.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_PATH = (
    PROJECT_ROOT
    / "datasets"
    / "features"
    / "online_boutique_cpu_prediction_dataset.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "results" / "metrics"
OUTPUT_PATH = OUTPUT_DIR / "mapie_calibration_comparison.csv"

FEATURE_COLUMNS = [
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

TARGET_COLUMN = "target_cpu_next"
CONFIDENCE_LEVEL = 0.90


def create_model():
    return XGBRegressor(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=4,
        objective="reg:squarederror",
    )


def conformal_quantile(residuals, confidence_level):
    """
    Split-conformal 'higher order statistic' quantile.

    k = ceil((n + 1) * confidence_level)

    If k > n, the finite-sample quantile is infinite. This implementation
    reports that fact rather than silently clipping the quantile.
    """
    residuals = np.asarray(residuals, dtype=float)
    residuals = residuals[np.isfinite(residuals)]

    n = len(residuals)
    if n == 0:
        raise ValueError("No finite calibration residuals.")

    k = int(np.ceil((n + 1) * confidence_level))

    if k > n:
        return np.inf

    return float(np.sort(residuals)[k - 1])


def evaluate_interval(y_true, predictions, q):
    y_true = np.asarray(y_true, dtype=float)
    predictions = np.asarray(predictions, dtype=float)

    if np.isinf(q):
        lower = np.full(len(predictions), -np.inf)
        upper = np.full(len(predictions), np.inf)
    else:
        lower = predictions - q
        upper = predictions + q

    covered = (y_true >= lower) & (y_true <= upper)

    return {
        "MAE_m": mean_absolute_error(y_true, predictions),
        "RMSE_m": float(
            np.sqrt(mean_squared_error(y_true, predictions))
        ),
        "Empirical_Coverage": float(np.mean(covered)),
        "Mean_Interval_Width_m": float(np.mean(upper - lower)),
        "Conformal_Quantile_m": q,
    }


def main():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(DATASET_PATH)

    df = pd.read_csv(DATASET_PATH)
    df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")
    df = df.sort_values("Timestamp").reset_index(drop=True)

    required = FEATURE_COLUMNS + [TARGET_COLUMN, "Timestamp"]
    df = df.dropna(subset=required).reset_index(drop=True)

    if len(df) < 30:
        raise ValueError(f"Not enough complete observations: {len(df)}")

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN].to_numpy(dtype=float)
    timestamps = df["Timestamp"]

    n = len(df)
    test_start = int(n * 0.80)

    # Keep the exact same final chronological test set for both strategies.
    X_test = X.iloc[test_start:]
    y_test = y[test_start:]
    test_timestamps = timestamps.iloc[test_start:]

    split_definitions = [
        ("A_existing_64_16_20", 0.64),
        ("B_larger_calibration_56_24_20", 0.56),
    ]

    rows = []

    print("=" * 72)
    print("GreenCloudOps MAPIE Calibration Comparison")
    print("=" * 72)
    print(f"MAPIE-compatible explicit conformal quantile")
    print(f"Dataset observations: {n}")
    print(f"Test observations:    {len(X_test)}")
    print(f"Test period:          {test_timestamps.iloc[0]} to {test_timestamps.iloc[-1]}")
    print()

    for strategy, train_fraction in split_definitions:
        train_end = int(n * train_fraction)

        X_train = X.iloc[:train_end]
        y_train = y[:train_end]

        X_cal = X.iloc[train_end:test_start]
        y_cal = y[train_end:test_start]

        print("-" * 72)
        print(strategy)
        print(f"Training samples:    {len(X_train)}")
        print(f"Calibration samples: {len(X_cal)}")
        print(f"Testing samples:     {len(X_test)}")
        print(f"Training period:     {timestamps.iloc[0]} to {timestamps.iloc[train_end - 1]}")
        print(f"Calibration period:  {timestamps.iloc[train_end]} to {timestamps.iloc[test_start - 1]}")

        for model_name in ["XGBoost", "Persistence"]:
            if model_name == "XGBoost":
                model = create_model()
                model.fit(X_train, y_train)

                calibration_predictions = model.predict(X_cal)
                test_predictions = model.predict(X_test)
            else:
                # The persistence forecast for the next target is the
                # current total CPU in each input row.
                calibration_predictions = X_cal["total_cpu_m"].to_numpy()
                test_predictions = X_test["total_cpu_m"].to_numpy()

            calibration_residuals = np.abs(
                y_cal - calibration_predictions
            )

            q = conformal_quantile(
                calibration_residuals,
                CONFIDENCE_LEVEL,
            )

            metrics = evaluate_interval(y_test, test_predictions, q)

            row = {
                "Strategy": strategy,
                "Model": model_name,
                "Confidence_Level": CONFIDENCE_LEVEL,
                "Train_Samples": len(X_train),
                "Calibration_Samples": len(X_cal),
                "Test_Samples": len(X_test),
                "Train_End_Timestamp": str(timestamps.iloc[train_end - 1]),
                "Calibration_Start_Timestamp": str(timestamps.iloc[train_end]),
                "Calibration_End_Timestamp": str(timestamps.iloc[test_start - 1]),
                "Test_Start_Timestamp": str(test_timestamps.iloc[0]),
                "Test_End_Timestamp": str(test_timestamps.iloc[-1]),
                **metrics,
            }
            rows.append(row)

            print(f"\n{model_name}")
            for key, value in metrics.items():
                print(f"{key:28s}: {value:.4f}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame(rows)
    results.to_csv(OUTPUT_PATH, index=False)

    print()
    print("=" * 72)
    print("COMPARISON SUMMARY")
    print("=" * 72)
    print(
        results[
            [
                "Strategy",
                "Model",
                "Train_Samples",
                "Calibration_Samples",
                "MAE_m",
                "RMSE_m",
                "Empirical_Coverage",
                "Mean_Interval_Width_m",
                "Conformal_Quantile_m",
            ]
        ].round(4).to_string(index=False)
    )
    print(f"\nSaved to: {OUTPUT_PATH}")
    print(
        "\nCaution: empirical test coverage is descriptive. "
        "Chronological dependence and distribution shift mean it must "
        "not be interpreted as a guaranteed future coverage rate."
    )


if __name__ == "__main__":
    main()
