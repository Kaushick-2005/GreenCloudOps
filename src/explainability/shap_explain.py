import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
from xgboost import XGBRegressor


INPUT_FILE = (
    "datasets/features/"
    "online_boutique_cpu_prediction_dataset.csv"
)

MODEL_FILE = (
    "models/trained/"
    "experiment_xgboost_cpu_predictor.json"
)

GLOBAL_OUTPUT = (
    "models/shap/"
    "global_feature_importance.csv"
)

LOCAL_OUTPUT = (
    "models/shap/"
    "local_explanations.csv"
)

SUMMARY_PLOT = (
    "results/figures/"
    "shap_feature_importance.png"
)

LOCAL_PLOT = (
    "results/figures/"
    "shap_local_explanation.png"
)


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
TEST_SIZE = 0.20


def main():

    print("=" * 70)
    print("GreenCloudOps - SHAP Explainability")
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
    # Reproduce the same chronological test split
    # used during XGBoost training
    # --------------------------------------------------

    split_index = int(
        len(df) * (1 - TEST_SIZE)
    )

    X = df[FEATURE_COLUMNS]

    X_test = X.iloc[split_index:].copy()

    timestamps = df["Timestamp"].iloc[
        split_index:
    ].reset_index(drop=True)

    print(f"\nDataset samples: {len(df)}")
    print(f"Test samples:    {len(X_test)}")
    print(f"Features:        {len(FEATURE_COLUMNS)}")

    # --------------------------------------------------
    # Load trained XGBoost model
    # --------------------------------------------------

    model = XGBRegressor()

    model.load_model(
        MODEL_FILE
    )

    print(f"\nModel loaded:")
    print(MODEL_FILE)

    # --------------------------------------------------
    # SHAP TreeExplainer
    # --------------------------------------------------

    print("\nCalculating SHAP values...")

    explainer = shap.TreeExplainer(
        model
    )

    shap_values = explainer.shap_values(
        X_test
    )

    shap_values = np.asarray(
        shap_values
    )

    print(
        f"SHAP matrix shape: {shap_values.shape}"
    )

    # --------------------------------------------------
    # Global feature importance
    # Mean absolute SHAP value
    # --------------------------------------------------

    mean_abs_shap = np.abs(
        shap_values
    ).mean(axis=0)

    global_importance = pd.DataFrame(
        {
            "Feature": FEATURE_COLUMNS,
            "Mean_Absolute_SHAP": mean_abs_shap,
        }
    ).sort_values(
        "Mean_Absolute_SHAP",
        ascending=False,
    )

    os.makedirs(
        os.path.dirname(GLOBAL_OUTPUT),
        exist_ok=True,
    )

    global_importance.to_csv(
        GLOBAL_OUTPUT,
        index=False,
    )

    # --------------------------------------------------
    # Local explanations
    # --------------------------------------------------

    predictions = model.predict(
        X_test
    )

    local_rows = []

    for i in range(len(X_test)):

        for feature_index, feature in enumerate(
            FEATURE_COLUMNS
        ):

            local_rows.append(
                {
                    "Timestamp": timestamps.iloc[i],
                    "Feature": feature,
                    "Feature_Value": X_test.iloc[
                        i, feature_index
                    ],
                    "SHAP_Value": shap_values[
                        i, feature_index
                    ],
                    "Absolute_SHAP_Value": abs(
                        shap_values[
                            i, feature_index
                        ]
                    ),
                    "Predicted_CPU_m": predictions[i],
                }
            )

    local_df = pd.DataFrame(
        local_rows
    )

    local_df.to_csv(
        LOCAL_OUTPUT,
        index=False,
    )

    # --------------------------------------------------
    # Global SHAP bar plot
    # --------------------------------------------------

    os.makedirs(
        os.path.dirname(SUMMARY_PLOT),
        exist_ok=True,
    )

    plt.figure(
        figsize=(10, 7)
    )

    shap.summary_plot(
        shap_values,
        X_test,
        plot_type="bar",
        show=False,
    )

    plt.title(
        "SHAP Feature Importance - XGBoost CPU Prediction"
    )

    plt.tight_layout()

    plt.savefig(
        SUMMARY_PLOT,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    # --------------------------------------------------
    # Local explanation for the first test observation
    # --------------------------------------------------

    plt.figure(
        figsize=(10, 7)
    )

    shap.plots._waterfall.waterfall_legacy(
        explainer.expected_value,
        shap_values[0],
        X_test.iloc[0],
        feature_names=FEATURE_COLUMNS,
        show=False,
    )

    plt.title(
        "SHAP Local Explanation - First Test Observation"
    )

    plt.tight_layout()

    plt.savefig(
        LOCAL_PLOT,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    # --------------------------------------------------
    # Display results
    # --------------------------------------------------

    print("\n" + "=" * 70)
    print("GLOBAL SHAP IMPORTANCE")
    print("=" * 70)

    print(
        global_importance.to_string(
            index=False
        )
    )

    print("\nSaved artifacts:")

    print(
        f"  {GLOBAL_OUTPUT}"
    )

    print(
        f"  {LOCAL_OUTPUT}"
    )

    print(
        f"  {SUMMARY_PLOT}"
    )

    print(
        f"  {LOCAL_PLOT}"
    )

    print("\n" + "=" * 70)
    print("SHAP EXPLAINABILITY COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()
