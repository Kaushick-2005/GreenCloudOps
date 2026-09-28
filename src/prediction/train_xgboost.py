import pandas as pd
import numpy as np
import os

from xgboost import XGBRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


INPUT_FILE = "datasets/features/cluster_features.csv"
MODEL_DIR = "models/trained"


def main():

    print("Loading feature dataset...")

    df = pd.read_csv(INPUT_FILE)

    # Features used for the first prediction experiment
    feature_columns = [
        "total_cpu_m",
        "avg_cpu_m",
        "max_cpu_m",
        "total_memory_mi",
        "avg_memory_mi",
        "max_memory_mi",
        "active_pods",
        "cpu_change_m",
        "memory_change_mi",
        "cpu_rolling_mean_3",
        "cpu_rolling_std_3",
        "memory_rolling_mean_3",
    ]

    target_column = "target_cpu_next"

    # Remove rows containing missing feature values
    model_df = df.dropna(
        subset=feature_columns + [target_column]
    ).copy()

    X = model_df[feature_columns]
    y = model_df[target_column]

    # IMPORTANT:
    # Time-series split.
    # Do NOT randomly shuffle the observations.
    split_index = int(len(model_df) * 0.8)

    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]

    y_train = y.iloc[:split_index]
    y_test = y.iloc[split_index:]

    print("\nDataset:")
    print(f"Total samples : {len(model_df)}")
    print(f"Training      : {len(X_train)}")
    print(f"Testing       : {len(X_test)}")

    print("\nTraining XGBoost...")

    model = XGBRegressor(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        random_state=42
    )

    model.fit(
        X_train,
        y_train
    )

    # Prediction
    predictions = model.predict(X_test)

    # Evaluation
    mae = mean_absolute_error(
        y_test,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_test,
            predictions
        )
    )

    r2 = r2_score(
        y_test,
        predictions
    )

    print("\n" + "=" * 60)
    print("XGBoost Prediction Results")
    print("=" * 60)

    print(f"MAE  : {mae:.4f} millicores")
    print(f"RMSE : {rmse:.4f} millicores")
    print(f"R²   : {r2:.4f}")

    # Save model
    os.makedirs(MODEL_DIR, exist_ok=True)

    model_path = os.path.join(
        MODEL_DIR,
        "xgboost_cpu_predictor.json"
    )

    model.save_model(model_path)

    print("\nModel saved:")
    print(model_path)

    # Save predictions for later analysis
    results = pd.DataFrame({
        "actual_cpu_m": y_test.values,
        "predicted_cpu_m": predictions
    })

    results_path = (
        "results/metrics/"
        "xgboost_predictions.csv"
    )

    os.makedirs(
        "results/metrics",
        exist_ok=True
    )

    results.to_csv(
        results_path,
        index=False
    )

    print("Predictions saved:")
    print(results_path)

    print("\nSample predictions:")

    print(
        results.head(10)
    )


if __name__ == "__main__":
    main()
