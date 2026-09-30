
import os
import pandas as pd
import numpy as np

from xgboost import XGBRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


# ======================================================
# FILE PATHS
# ======================================================

INPUT_FILE = (
    "datasets/features/"
    "online_boutique_cpu_prediction_dataset.csv"
)

MODEL_FILE = (
    "models/trained/"
    "experiment_xgboost_cpu_predictor.json"
)

PREDICTION_FILE = (
    "results/metrics/"
    "experiment_xgboost_predictions.csv"
)

TEST_SIZE = 0.20


# ======================================================
# FEATURES AND TARGET
# ======================================================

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

TARGET = "target_cpu_next"


# ======================================================
# METRIC HELPER
# ======================================================

def calculate_metrics(actual, predicted):
    """Calculate regression metrics for a prediction series."""

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    r2 = r2_score(actual, predicted)

    return mae, rmse, r2


# ======================================================
# MAIN
# ======================================================

def main():

    print("=" * 70)
    print("GreenCloudOps Experiment XGBoost Training")
    print("=" * 70)

    # --------------------------------------------------
    # 1. Load and validate dataset
    # --------------------------------------------------

    df = pd.read_csv(INPUT_FILE)

    required_columns = (
        ["Timestamp", TARGET] + FEATURE_COLUMNS
    )

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    df["Timestamp"] = pd.to_datetime(
        df["Timestamp"]
    )

    df = (
        df.sort_values("Timestamp")
        .reset_index(drop=True)
    )

    if df.empty:
        raise ValueError("The input dataset is empty.")

    if df[required_columns].isnull().any().any():
        missing_counts = (
            df[required_columns]
            .isnull()
            .sum()
        )

        missing_counts = missing_counts[
            missing_counts > 0
        ]

        raise ValueError(
            "Missing values found in model columns:\n"
            f"{missing_counts.to_string()}"
        )

    if not np.isfinite(
        df[FEATURE_COLUMNS + [TARGET]].to_numpy(
            dtype=float
        )
    ).all():
        raise ValueError(
            "Non-finite values found in features or target."
        )

    print(f"\nDataset shape: {df.shape}")
    print(
        "Time interval: predict CPU usage at the next "
        "valid observation."
    )

    # --------------------------------------------------
    # 2. Chronological train/test split
    # --------------------------------------------------

    split_index = int(
        len(df) * (1 - TEST_SIZE)
    )

    if split_index <= 0 or split_index >= len(df):
        raise ValueError(
            "Insufficient samples for the requested "
            "train/test split."
        )

    X = df[FEATURE_COLUMNS]
    y = df[TARGET]

    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]

    y_train = y.iloc[:split_index]
    y_test = y.iloc[split_index:]

    test_timestamps = df["Timestamp"].iloc[
        split_index:
    ]

    # Persistence baseline:
    # predict next CPU usage as current CPU usage.
    persistence_predictions = (
        df["total_cpu_m"]
        .iloc[split_index:]
        .to_numpy()
    )

    print("\nChronological split:")
    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples:  {len(X_test)}")

    print(
        "\nTraining period:"
        f"\n  Start: {df['Timestamp'].iloc[0]}"
        f"\n  End:   "
        f"{df['Timestamp'].iloc[split_index - 1]}"
    )

    print(
        "\nTesting period:"
        f"\n  Start: {df['Timestamp'].iloc[split_index]}"
        f"\n  End:   {df['Timestamp'].iloc[-1]}"
    )

    # --------------------------------------------------
    # 3. Train XGBoost model
    # --------------------------------------------------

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

    print("\nTraining XGBoost...")

    model.fit(
        X_train,
        y_train,
    )

    # --------------------------------------------------
    # 4. Generate predictions
    # --------------------------------------------------

    predictions = model.predict(X_test)

    # --------------------------------------------------
    # 5. Evaluate XGBoost
    # --------------------------------------------------

    xgb_mae, xgb_rmse, xgb_r2 = calculate_metrics(
        y_test,
        predictions,
    )

    # --------------------------------------------------
    # 6. Evaluate persistence baseline
    # --------------------------------------------------

    persistence_mae, persistence_rmse, persistence_r2 = (
        calculate_metrics(
            y_test,
            persistence_predictions,
        )
    )

    # --------------------------------------------------
    # 7. Save trained model
    # --------------------------------------------------

    os.makedirs(
        os.path.dirname(MODEL_FILE),
        exist_ok=True,
    )

    model.save_model(MODEL_FILE)

    # --------------------------------------------------
    # 8. Save predictions from the same test set
    # --------------------------------------------------

    prediction_df = pd.DataFrame(
        {
            "Timestamp": test_timestamps.to_numpy(),
            "Actual_CPU_m": y_test.to_numpy(),
            "Persistence_Predicted_CPU_m": (
                persistence_predictions
            ),
            "Predicted_CPU_m": predictions,
            "Absolute_Error_m": np.abs(
                y_test.to_numpy() - predictions
            ),
            "Persistence_Absolute_Error_m": np.abs(
                y_test.to_numpy()
                - persistence_predictions
            ),
        }
    )

    os.makedirs(
        os.path.dirname(PREDICTION_FILE),
        exist_ok=True,
    )

    prediction_df.to_csv(
        PREDICTION_FILE,
        index=False,
    )

    # --------------------------------------------------
    # 9. Feature importance
    # --------------------------------------------------

    importance = pd.DataFrame(
        {
            "Feature": FEATURE_COLUMNS,
            "Importance": model.feature_importances_,
        }
    ).sort_values(
        "Importance",
        ascending=False,
    )

    # --------------------------------------------------
    # 10. Display results
    # --------------------------------------------------

    print("\n" + "=" * 70)
    print("XGBOOST RESULTS")
    print("=" * 70)

    print(f"\nMAE :  {xgb_mae:.4f} m")
    print(f"RMSE:  {xgb_rmse:.4f} m")
    print(f"R²  :  {xgb_r2:.4f}")

    print("\n" + "=" * 70)
    print("PERSISTENCE BASELINE RESULTS")
    print("=" * 70)

    print(f"\nMAE :  {persistence_mae:.4f} m")
    print(f"RMSE:  {persistence_rmse:.4f} m")
    print(f"R²  :  {persistence_r2:.4f}")

    print("\n" + "=" * 70)
    print("COMPARISON")
    print("=" * 70)

    print(
        "\nMAE difference (Persistence - XGBoost): "
        f"{persistence_mae - xgb_mae:.4f} m"
    )

    print(
        "RMSE difference (Persistence - XGBoost): "
        f"{persistence_rmse - xgb_rmse:.4f} m"
    )

    if xgb_mae < persistence_mae:
        print(
            "\nXGBoost achieved lower MAE than "
            "the persistence baseline."
        )
    elif xgb_mae > persistence_mae:
        print(
            "\nPersistence achieved lower MAE than "
            "XGBoost. The predictive model needs "
            "further investigation."
        )
    else:
        print(
            "\nXGBoost and persistence have equal MAE."
        )

    print("\nFeature importance:")

    print(
        importance.to_string(index=False)
    )

    print("\nSaved model:")
    print(MODEL_FILE)

    print("\nSaved predictions:")
    print(PREDICTION_FILE)

    print("\n" + "=" * 70)
    print("XGBOOST TRAINING COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()