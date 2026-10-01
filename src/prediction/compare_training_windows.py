
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


ROOT = Path(__file__).resolve().parents[2]

DATASET = ROOT / "datasets/features/online_boutique_cpu_prediction_dataset.csv"
PHASES_FILE = ROOT / "datasets/features/online_boutique_experiment_features.csv"
OUTPUT_DIR = ROOT / "results/metrics"

PREDICTIONS_FILE = OUTPUT_DIR / "training_window_predictions.csv"
SUMMARY_FILE = OUTPUT_DIR / "training_window_summary.csv"
FOLDS_FILE = OUTPUT_DIR / "training_window_fold_metrics.csv"

INITIAL_TRAIN_SIZE = 40
TEST_WINDOW_SIZE = 10
RECENT_WINDOW_SIZE = 60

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


def make_model():
    return XGBRegressor(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=4,
    )


def metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    return {
        "mae_m": mean_absolute_error(actual, predicted),
        "rmse_m": np.sqrt(mean_squared_error(actual, predicted)),
        "r2": r2_score(actual, predicted) if len(actual) > 1 else np.nan,
        "bias_m": np.mean(predicted - actual),
    }


def main():
    df = pd.read_csv(DATASET, parse_dates=["Timestamp"])
    phases = pd.read_csv(
        PHASES_FILE, parse_dates=["Timestamp"]
    )[["Timestamp", "Phase"]]

    if df["Timestamp"].duplicated().any():
        raise ValueError("Duplicate timestamps in prediction dataset.")
    if phases["Timestamp"].duplicated().any():
        raise ValueError("Duplicate timestamps in phase dataset.")

    df = df.merge(
        phases, on="Timestamp", how="left",
        validate="one_to_one", indicator=True
    )
    if (df["_merge"] != "both").any() or df["Phase"].isna().any():
        raise ValueError("Missing or unmatched phase labels.")
    df = df.drop(columns="_merge").sort_values("Timestamp").reset_index(drop=True)

    required = FEATURES + [TARGET, "total_cpu_m"]
    if df[required].isna().any().any():
        raise ValueError("Missing feature/target values; inspect preprocessing.")
    if not np.isfinite(df[required].to_numpy(dtype=float)).all():
        raise ValueError("Non-finite feature/target values detected.")
    if len(df) <= INITIAL_TRAIN_SIZE:
        raise ValueError("Dataset is too small for the configured initial window.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    prediction_rows = []
    fold_rows = []

    fold = 0
    test_start = INITIAL_TRAIN_SIZE

    print("\nTRAINING-WINDOW COMPARISON")
    print("=" * 78)
    print(f"Observations: {len(df)}")
    print(f"Initial training: {INITIAL_TRAIN_SIZE}")
    print(f"Test window: {TEST_WINDOW_SIZE}")
    print(f"Recent training window: {RECENT_WINDOW_SIZE}")
    print("Models: persistence, expanding XGBoost, recent-window XGBoost")
    print("=" * 78)

    while test_start < len(df):
        fold += 1
        test_end = min(test_start + TEST_WINDOW_SIZE, len(df))

        expanding_train = df.iloc[:test_start]
        recent_train = expanding_train.tail(RECENT_WINDOW_SIZE)
        test = df.iloc[test_start:test_end]

        expanding_model = make_model()
        expanding_model.fit(
            expanding_train[FEATURES], expanding_train[TARGET]
        )
        expanding_pred = expanding_model.predict(test[FEATURES])

        recent_model = make_model()
        recent_model.fit(recent_train[FEATURES], recent_train[TARGET])
        recent_pred = recent_model.predict(test[FEATURES])

        actual = test[TARGET].to_numpy()
        persistence_pred = test["total_cpu_m"].to_numpy()

        for i, (_, row) in enumerate(test.iterrows()):
            prediction_rows.append({
                "fold": fold,
                "Timestamp": row["Timestamp"],
                "Phase": row["Phase"],
                "actual_cpu_m": actual[i],
                "current_cpu_m": row["total_cpu_m"],
                "persistence_prediction_m": persistence_pred[i],
                "expanding_xgb_prediction_m": expanding_pred[i],
                "recent_xgb_prediction_m": recent_pred[i],
                "expanding_train_samples": len(expanding_train),
                "recent_train_samples": len(recent_train),
            })

        fold_result = {
            "fold": fold,
            "train_expanding": len(expanding_train),
            "train_recent": len(recent_train),
            "test_samples": len(test),
            "test_start": test["Timestamp"].min(),
            "test_end": test["Timestamp"].max(),
            "phases": "|".join(test["Phase"].drop_duplicates().astype(str)),
        }

        for name, pred in [
            ("persistence", persistence_pred),
            ("expanding_xgb", expanding_pred),
            ("recent_xgb", recent_pred),
        ]:
            for metric_name, value in metrics(actual, pred).items():
                fold_result[f"{name}_{metric_name}"] = value

        fold_rows.append(fold_result)

        print(
            f"Fold {fold:02d} | train expanding={len(expanding_train):3d}, "
            f"recent={len(recent_train):2d}, test={len(test):2d} | "
            f"phases={','.join(test['Phase'].unique())}"
        )

        test_start = test_end

    predictions = pd.DataFrame(prediction_rows)
    folds = pd.DataFrame(fold_rows)

    # Aggregate all out-of-sample predictions, then summarize by phase.
    summary_rows = []
    groups = [("overall", "ALL", predictions)]
    groups += [
        ("phase", phase, group)
        for phase, group in predictions.groupby("Phase", sort=False)
    ]

    model_columns = {
        "persistence": "persistence_prediction_m",
        "expanding_xgb": "expanding_xgb_prediction_m",
        "recent_xgb": "recent_xgb_prediction_m",
    }

    for scope, phase, group in groups:
        row = {
            "evaluation_scope": scope,
            "phase": phase,
            "samples": len(group),
        }
        actual = group["actual_cpu_m"].to_numpy()

        for name, column in model_columns.items():
            result = metrics(actual, group[column].to_numpy())
            for metric_name, value in result.items():
                row[f"{name}_{metric_name}"] = value

        baseline_mae = row["persistence_mae_m"]
        for name in ["expanding_xgb", "recent_xgb"]:
            model_mae = row[f"{name}_mae_m"]
            row[f"{name}_relative_mae_change_pct"] = (
                (model_mae - baseline_mae) / baseline_mae * 100
                if baseline_mae > 0 else np.nan
            )

        summary_rows.append(row)

    summary = pd.DataFrame(summary_rows)

    predictions.to_csv(PREDICTIONS_FILE, index=False)
    folds.to_csv(FOLDS_FILE, index=False)
    summary.to_csv(SUMMARY_FILE, index=False)

    columns = [
        "evaluation_scope", "phase", "samples",
        "persistence_mae_m",
        "expanding_xgb_mae_m",
        "recent_xgb_mae_m",
        "persistence_rmse_m",
        "expanding_xgb_rmse_m",
        "recent_xgb_rmse_m",
        "expanding_xgb_relative_mae_change_pct",
        "recent_xgb_relative_mae_change_pct",
    ]

    print("\nAGGREGATED RESULTS")
    print("=" * 110)
    print(summary[columns].to_string(
        index=False, float_format=lambda x: f"{x:.3f}"
    ))

    print("\nSaved:")
    print(PREDICTIONS_FILE)
    print(SUMMARY_FILE)
    print(FOLDS_FILE)
    print("\nNegative relative MAE change means the model beats persistence.")


if __name__ == "__main__":
    main()
