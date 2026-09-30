"""
GreenCloudOps
XGBoost + MAPIE Prediction Interval Experiment

Purpose:
    Train an XGBoost workload predictor and use MAPIE conformal
    prediction to generate uncertainty intervals.

Dataset:
    datasets/features/online_boutique_cpu_prediction_dataset.csv

Output:
    results/metrics/mapie_cpu_predictions.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from xgboost import XGBRegressor

from mapie.regression import SplitConformalRegressor


# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_PATH = (
    PROJECT_ROOT
    / "datasets"
    / "features"
    / "online_boutique_cpu_prediction_dataset.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "results" / "metrics"

OUTPUT_PATH = OUTPUT_DIR / "mapie_cpu_predictions.csv"


# ============================================================
# Feature configuration
# ============================================================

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


# ============================================================
# Helper functions
# ============================================================

def load_dataset():
    """Load and validate the model dataset."""

    print(f"Dataset loaded: {DATASET_PATH}")

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found:\n{DATASET_PATH}"
        )

    df = pd.read_csv(DATASET_PATH)

    print(f"Dataset shape: {df.shape}")

    required_columns = (
        FEATURE_COLUMNS
        + [TARGET_COLUMN, "Timestamp"]
    )

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            "Missing required columns:\n"
            + "\n".join(missing_columns)
        )

    # Parse timestamp
    df["Timestamp"] = pd.to_datetime(
        df["Timestamp"],
        errors="coerce"
    )

    # Sort chronologically
    df = df.sort_values("Timestamp").reset_index(drop=True)

    # Remove invalid rows
    df = df.dropna(
        subset=FEATURE_COLUMNS
        + [TARGET_COLUMN, "Timestamp"]
    ).reset_index(drop=True)

    print(f"Final dataset shape: {df.shape}")

    return df


def create_xgboost_model():
    """Create the XGBoost regression model."""

    model = XGBRegressor(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=4,
        objective="reg:squarederror",
    )

    return model


def extract_prediction_intervals(predictions, intervals):
    """
    Normalize MAPIE prediction and prediction-interval outputs.

    MAPIE 1.5.0 may return:

        predictions -> (n,)

        intervals -> (n, 2, 1)

    We convert the interval output to:

        intervals -> (n, 2)

    and return:

        predictions -> (n,)
        lower       -> (n,)
        upper       -> (n,)
    """

    predictions = np.asarray(predictions)
    intervals = np.asarray(intervals)

    print(
        f"Raw MAPIE prediction shape: "
        f"{predictions.shape}"
    )

    print(
        f"Raw MAPIE interval shape: "
        f"{intervals.shape}"
    )

    # --------------------------------------------------------
    # Normalize predictions
    # --------------------------------------------------------

    predictions = np.squeeze(predictions)

    if predictions.ndim != 1:
        raise ValueError(
            "Unexpected MAPIE prediction shape after "
            f"squeeze: {predictions.shape}"
        )

    # --------------------------------------------------------
    # Normalize prediction intervals
    # --------------------------------------------------------

    # MAPIE 1.5.0 commonly returns:
    #
    # (samples, 2, 1)
    #
    # Convert:
    #
    # (samples, 2, 1)
    #
    # to:
    #
    # (samples, 2)

    if intervals.ndim == 3 and intervals.shape[2] == 1:

        intervals = intervals[:, :, 0]

    elif intervals.ndim == 3 and intervals.shape[1] == 1:

        intervals = intervals[:, 0, :]

    elif intervals.ndim == 2:

        # Already in expected form
        pass

    else:

        raise ValueError(
            "Unexpected MAPIE interval shape: "
            f"{intervals.shape}"
        )

    # --------------------------------------------------------
    # Validate interval dimensions
    # --------------------------------------------------------

    if intervals.shape[0] != len(predictions):

        raise ValueError(
            "Prediction/interval length mismatch: "
            f"predictions={len(predictions)}, "
            f"intervals={intervals.shape[0]}"
        )

    if intervals.shape[1] != 2:

        raise ValueError(
            "Expected two interval bounds "
            "(lower and upper), got shape: "
            f"{intervals.shape}"
        )

    # --------------------------------------------------------
    # Extract lower and upper bounds
    # --------------------------------------------------------

    lower = intervals[:, 0]
    upper = intervals[:, 1]

    return predictions, lower, upper


# ============================================================
# Main experiment
# ============================================================

def main():

    print("=" * 70)
    print("GreenCloudOps XGBoost + MAPIE Experiment")
    print("=" * 70)

    # --------------------------------------------------------
    # Load dataset
    # --------------------------------------------------------

    df = load_dataset()

    # --------------------------------------------------------
    # Prepare X and y
    # --------------------------------------------------------

    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()

    timestamps = df["Timestamp"].copy()

    # --------------------------------------------------------
    # Chronological 80/20 split
    # --------------------------------------------------------

    n_samples = len(df)

    train_full_size = int(n_samples * 0.80)

    test_size = n_samples - train_full_size

    X_train_full = X.iloc[:train_full_size]
    y_train_full = y.iloc[:train_full_size]

    X_test = X.iloc[train_full_size:]
    y_test = y.iloc[train_full_size:]

    timestamps_test = timestamps.iloc[train_full_size:]

    # --------------------------------------------------------
    # Split training portion into:
    #
    # 80% actual training
    # 20% MAPIE calibration
    # --------------------------------------------------------

    train_size = int(len(X_train_full) * 0.80)

    X_train = X_train_full.iloc[:train_size]
    y_train = y_train_full.iloc[:train_size]

    X_calibration = X_train_full.iloc[train_size:]
    y_calibration = y_train_full.iloc[train_size:]

    print()
    print(
        f"Training samples:    {len(X_train)}"
    )

    print(
        f"Calibration samples: {len(X_calibration)}"
    )

    print(
        f"Testing samples:     {len(X_test)}"
    )

    print()

    # --------------------------------------------------------
    # Print periods
    # --------------------------------------------------------

    print("Training period:")

    print(
        f"  {timestamps.iloc[0]} "
        f"→ "
        f"{timestamps.iloc[train_size - 1]}"
    )

    print("Calibration period:")

    print(
        f"  {timestamps.iloc[train_size]} "
        f"→ "
        f"{timestamps.iloc[train_full_size - 1]}"
    )

    print("Testing period:")

    print(
        f"  {timestamps.iloc[train_full_size]} "
        f"→ "
        f"{timestamps.iloc[-1]}"
    )

    print()

    # ========================================================
    # Train XGBoost
    # ========================================================

    print("Training XGBoost...")

    model = create_xgboost_model()

    model.fit(
        X_train,
        y_train
    )

    # ========================================================
    # Create MAPIE conformal model
    # ========================================================

    print("Calibrating MAPIE...")

    mapie = SplitConformalRegressor(
        estimator=model,
        confidence_level=0.90,
        conformity_score="absolute",
        prefit=True,
    )

    # --------------------------------------------------------
    # MAPIE calibration
    # --------------------------------------------------------

    mapie.conformalize(
        X_calibration,
        y_calibration
    )

    # ========================================================
    # Generate predictions and intervals
    # ========================================================

    print("Generating prediction intervals...")

    predictions, intervals = mapie.predict_interval(
        X_test
    )

    # --------------------------------------------------------
    # Fix MAPIE 1.5.0 interval shape
    # --------------------------------------------------------

    (
        predictions,
        lower_bounds,
        upper_bounds,
    ) = extract_prediction_intervals(
        predictions,
        intervals
    )

    print(
        f"Normalized prediction shape: "
        f"{predictions.shape}"
    )

    print(
        f"Lower-bound shape: "
        f"{lower_bounds.shape}"
    )

    print(
        f"Upper-bound shape: "
        f"{upper_bounds.shape}"
    )

    # ========================================================
    # Evaluation
    # ========================================================

    actual_values = y_test.to_numpy()

    mae = mean_absolute_error(
        actual_values,
        predictions
    )
        # Persistence baseline: next CPU demand = current CPU demand
    persistence_predictions = (
        X_test["total_cpu_m"].to_numpy()
    )

    persistence_mae = mean_absolute_error(
        actual_values,
        persistence_predictions
    )

    persistence_rmse = np.sqrt(
        mean_squared_error(
            actual_values,
            persistence_predictions
        )
    )

    rmse = np.sqrt(
        mean_squared_error(
            actual_values,
            predictions
        )
    )

    r2 = r2_score(
        actual_values,
        predictions
    )

    # --------------------------------------------------------
    # Empirical prediction interval coverage
    # --------------------------------------------------------

    covered = (
        (actual_values >= lower_bounds)
        &
        (actual_values <= upper_bounds)
    )

    coverage = np.mean(covered)

    # --------------------------------------------------------
    # Mean prediction interval width
    # --------------------------------------------------------

    interval_width = (
        upper_bounds - lower_bounds
    )

    mean_interval_width = np.mean(
        interval_width
    )

    # ========================================================
    # Save prediction results
    # ========================================================

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    result = pd.DataFrame(
        {
            "Timestamp": timestamps_test.to_numpy(),

            "Actual_CPU_m": actual_values,

            "Predicted_CPU_m": predictions,

            "Lower_Bound_CPU_m": lower_bounds,

            "Upper_Bound_CPU_m": upper_bounds,

            "Interval_Width_CPU_m": interval_width,

            "Covered_90pct_Interval": covered,
        }
    )

    result.to_csv(
        OUTPUT_PATH,
        index=False
    )

    # ========================================================
    # Print results
    # ========================================================

    print()
    print("=" * 70)
    print("MAPIE RESULTS")
    print("=" * 70)

    print(
        f"MAE:                       {mae:.4f} m"
    )

    print(
        f"RMSE:                      {rmse:.4f} m"
    )

    print(
        f"R²:                        {r2:.4f}"
    )

    print()
    print("Persistence Baseline (same test observations)")
    print(
        f"MAE:                       {persistence_mae:.4f} m"
    )
    print(
        f"RMSE:                      {persistence_rmse:.4f} m"
    )

    print(
        f"Empirical 90% coverage:    {coverage:.4f}"
    )

    print(
        f"Empirical coverage (%):    {coverage * 100:.2f}%"
    )

    print(
        f"Mean interval width:       "
        f"{mean_interval_width:.4f} m"
    )

    print()

    print(
        f"Prediction results saved to:"
    )

    print(
        f"  {OUTPUT_PATH}"
    )

    print("=" * 70)


# ============================================================
# Entry point
# ============================================================

if __name__ == "__main__":
    main()
