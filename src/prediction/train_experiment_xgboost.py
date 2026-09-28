import os
import pandas as pd
import numpy as np

from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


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


def main():

    print("=" * 70)
    print("GreenCloudOps Experiment XGBoost Training")
    print("=" * 70)

    # --------------------------------------------------
    # Load dataset
    # --------------------------------------------------

    df = pd.read_csv(INPUT_FILE)

    df["Timestamp"] = pd.to_datetime(
        df["Timestamp"]
    )

    df = df.sort_values(
        "Timestamp"
    ).reset_index(drop=True)

    print(f"\nDataset shape: {df.shape}")

    # --------------------------------------------------
    # Prepare X and y
    # --------------------------------------------------

    X = df[FEATURE_COLUMNS]
    y = df[TARGET]

    # --------------------------------------------------
    # Chronological train/test split
    # --------------------------------------------------

    split_index = int(
        len(df) * (1 - TEST_SIZE)
    )

    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]

    y_train = y.iloc[:split_index]
    y_test = y.iloc[split_index:]

    test_timestamps = df["Timestamp"].iloc[
        split_index:
    ]

    print("\nChronological split:")
    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples:  {len(X_test)}")

    print(
        f"\nTraining period:"
        f"\n  {df['Timestamp'].iloc[0]}"
        f"\n  {df['Timestamp'].iloc[split_index - 1]}"
    )

    print(
        f"\nTesting period:"
        f"\n  {df['Timestamp'].iloc[split_index]}"
        f"\n  {df['Timestamp'].iloc[-1]}"
    )

    # --------------------------------------------------
    # XGBoost model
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
    # Prediction
    # --------------------------------------------------

    predictions = model.predict(X_test)

    # --------------------------------------------------
    # Metrics
    # --------------------------------------------------

    mae = mean_absolute_error(
        y_test,
        predictions,
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_test,
            predictions,
        )
    )

    r2 = r2_score(
        y_test,
        predictions,
    )

    # --------------------------------------------------
    # Save model
    # --------------------------------------------------

    os.makedirs(
        os.path.dirname(MODEL_FILE),
        exist_ok=True,
    )

    model.save_model(
        MODEL_FILE
    )

    # --------------------------------------------------
    # Save predictions
    # --------------------------------------------------

    os.makedirs(
        os.path.dirname(PREDICTION_FILE),
        exist_ok=True,
    )

    prediction_df = pd.DataFrame(
        {
            "Timestamp": test_timestamps.values,
            "Actual_CPU_m": y_test.values,
            "Predicted_CPU_m": predictions,
            "Absolute_Error_m": np.abs(
                y_test.values - predictions
            ),
        }
    )

    prediction_df.to_csv(
        PREDICTION_FILE,
        index=False,
    )

    # --------------------------------------------------
    # Feature importance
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

    print("\n" + "=" * 70)
    print("XGBOOST RESULTS")
    print("=" * 70)

    print(
        f"\nMAE :  {mae:.4f} m"
    )

    print(
        f"RMSE:  {rmse:.4f} m"
    )

    print(
        f"R²  :  {r2:.4f}"
    )

    print("\nFeature importance:")

    print(
        importance.to_string(
            index=False
        )
    )

    print("\nModel:")
    print(MODEL_FILE)

    print("\nPredictions:")
    print(PREDICTION_FILE)

    print("\n" + "=" * 70)
    print("XGBOOST TRAINING COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()
