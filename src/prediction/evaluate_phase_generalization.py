import pandas as pd
import numpy as np

from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


DATASET = (
    "datasets/features/"
    "online_boutique_cpu_prediction_dataset.csv"
)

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


def main():
    df = pd.read_csv(DATASET, parse_dates=["Timestamp"])

    phases = pd.read_csv(
        "datasets/features/online_boutique_experiment_features.csv",
        parse_dates=["Timestamp"],
    )[["Timestamp", "Phase"]]

    df = df.merge(
        phases,
        on="Timestamp",
        how="left",
        validate="one_to_one",
    ).sort_values("Timestamp").reset_index(drop=True)

    print("\nPHASE-WISE CHRONOLOGICAL EVALUATION")
    print("=" * 78)

    for phase, group in df.groupby("Phase", sort=False):
        group = group.sort_values("Timestamp").reset_index(drop=True)

        if len(group) < 10:
            print(f"\nSkipping {phase}: insufficient samples.")
            continue

        split = int(len(group) * 0.80)

        train = group.iloc[:split]
        test = group.iloc[split:]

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

        xgb_pred = model.predict(test[FEATURES])
        persistence_pred = test["total_cpu_m"].to_numpy()
        actual = test[TARGET].to_numpy()

        xgb_mae = mean_absolute_error(actual, xgb_pred)
        persistence_mae = mean_absolute_error(
            actual, persistence_pred
        )

        xgb_rmse = np.sqrt(
            mean_squared_error(actual, xgb_pred)
        )
        persistence_rmse = np.sqrt(
            mean_squared_error(actual, persistence_pred)
        )

        print(f"\nPhase: {phase}")
        print(f"Samples: train={len(train)}, test={len(test)}")
        print(f"Test period: {test['Timestamp'].min()} to "
              f"{test['Timestamp'].max()}")
        print(f"XGBoost      MAE={xgb_mae:.3f}, RMSE={xgb_rmse:.3f}")
        print(
            f"Persistence  MAE={persistence_mae:.3f}, "
            f"RMSE={persistence_rmse:.3f}"
        )


if __name__ == "__main__":
    main()
