import os
import numpy as np
import pandas as pd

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

OUTPUT_FILE = (
    "results/metrics/"
    "prediction_baseline_comparison.csv"
)

TEST_SIZE = 0.20


def calculate_metrics(actual, predicted):

    mae = mean_absolute_error(
        actual,
        predicted
    )

    rmse = np.sqrt(
        mean_squared_error(
            actual,
            predicted
        )
    )

    r2 = r2_score(
        actual,
        predicted
    )

    return mae, rmse, r2


def main():

    print("=" * 70)
    print("GreenCloudOps Prediction Baseline Evaluation")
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

    # --------------------------------------------------
    # Chronological split
    # --------------------------------------------------

    split_index = int(
        len(df) * (1 - TEST_SIZE)
    )

    train = df.iloc[:split_index].copy()
    test = df.iloc[split_index:].copy()

    y_train = train["target_cpu_next"]
    y_test = test["target_cpu_next"]

    print(
        f"\nTraining observations: {len(train)}"
    )

    print(
        f"Testing observations:  {len(test)}"
    )

    # --------------------------------------------------
    # Baseline 1: Persistence
    #
    # Predict next CPU using current CPU.
    # --------------------------------------------------

    persistence_predictions = (
        test["total_cpu_m"].values
    )

    # --------------------------------------------------
    # Baseline 2: Historical mean
    #
    # Mean target from training data only.
    # --------------------------------------------------

    historical_mean = (
        y_train.mean()
    )

    mean_predictions = np.full(
        len(test),
        historical_mean
    )

    # --------------------------------------------------
    # XGBoost predictions
    #
    # Load the already-trained model.
    # --------------------------------------------------

    xgb_model = XGBRegressor()

    xgb_model.load_model(
        MODEL_FILE
    )

    feature_columns = [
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

    xgb_predictions = xgb_model.predict(
        test[feature_columns]
    )

    # --------------------------------------------------
    # Calculate metrics
    # --------------------------------------------------

    results = []

    for name, predictions in [
        (
            "Persistence",
            persistence_predictions
        ),
        (
            "Historical_Mean",
            mean_predictions
        ),
        (
            "XGBoost",
            xgb_predictions
        ),
    ]:

        mae, rmse, r2 = calculate_metrics(
            y_test,
            predictions
        )

        results.append(
            {
                "Model": name,
                "MAE_m": mae,
                "RMSE_m": rmse,
                "R2": r2,
            }
        )

    results_df = pd.DataFrame(
        results
    )

    # --------------------------------------------------
    # Save
    # --------------------------------------------------

    os.makedirs(
        os.path.dirname(OUTPUT_FILE),
        exist_ok=True
    )

    results_df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    # --------------------------------------------------
    # Display
    # --------------------------------------------------

    print("\nPrediction baseline comparison:")
    print("-" * 70)

    print(
        results_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\nHistorical training mean:")
    print(
        f"{historical_mean:.4f} m"
    )

    print("\nSaved:")
    print(OUTPUT_FILE)

    print("\n" + "=" * 70)
    print("BASELINE EVALUATION COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()
