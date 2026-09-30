import os
import pandas as pd
import numpy as np
import dice_ml
from dice_ml import Dice


INPUT_FILE = (
    "datasets/features/"
    "online_boutique_cpu_prediction_dataset.csv"
)

MODEL_FILE = (
    "models/trained/"
    "experiment_xgboost_cpu_predictor.json"
)

OUTPUT_FILE = (
    "models/dice/"
    "counterfactual_explanation.csv"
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
    print("GreenCloudOps - DiCE Counterfactual Explainability")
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
    # Reproduce chronological split
    # --------------------------------------------------

    split_index = int(
        len(df) * (1 - TEST_SIZE)
    )

    X = df[FEATURE_COLUMNS]
    X_train = X.iloc[:split_index].copy()
    X_test = X.iloc[split_index:].copy()

    print(f"\nDataset samples: {len(df)}")
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")

    # --------------------------------------------------
    # Load XGBoost model
    # --------------------------------------------------

    from xgboost import XGBRegressor

    model = XGBRegressor()

    model.load_model(
        MODEL_FILE
    )

    print(f"\nModel loaded:")
    print(MODEL_FILE)

    # --------------------------------------------------
    # Prepare DiCE data
    # --------------------------------------------------

    dice_train = X_train.copy()

    # DiCE requires the target column in the data interface.
    dice_train[TARGET] = model.predict(
        X_train
    )

    continuous_features = FEATURE_COLUMNS

    data_interface = dice_ml.Data(
        dataframe=dice_train,
        continuous_features=continuous_features,
        outcome_name=TARGET,
    )

    # --------------------------------------------------
    # Wrap XGBoost regression model
    # --------------------------------------------------

    model_interface = dice_ml.Model(
        model=model,
        backend="sklearn",
        model_type="regressor",
    )

    # --------------------------------------------------
    # Create DiCE explainer
    # --------------------------------------------------

    exp = Dice(
        data_interface,
        model_interface,
        method="random",
    )

    # --------------------------------------------------
    # Select a representative test observation
    # --------------------------------------------------

    test_instance = X_test.iloc[
        [0]
    ].copy()

    current_prediction = float(
        model.predict(
            test_instance
        )[0]
    )

    # --------------------------------------------------
    # Define realistic target
    #
    # Ask DiCE for a lower predicted CPU demand
    # while remaining within observed data ranges.
    # --------------------------------------------------

    target_prediction = max(
        current_prediction - 10.0,
        float(
            X_train["total_cpu_m"].quantile(0.25)
        ),
    )

    print("\nOriginal prediction:")
    print(
        f"  {current_prediction:.2f} m"
    )

    print(
        "Requested counterfactual prediction:"
    )
    print(
        f"  <= {target_prediction:.2f} m"
    )

    # --------------------------------------------------
    # Feature ranges
    # --------------------------------------------------

    permitted_range = {}

    for feature in FEATURE_COLUMNS:

        lower = float(
            X_train[feature].min()
        )

        upper = float(
            X_train[feature].max()
        )

        permitted_range[feature] = [
            lower,
            upper,
        ]

    # --------------------------------------------------
    # Generate counterfactuals
    # --------------------------------------------------

    print("\nGenerating counterfactuals...")

    try:

        counterfactuals = exp.generate_counterfactuals(
            test_instance,
            total_CFs=3,
            desired_range=[
                float(
                    X_train[TARGET]
                    .min()
                )
                if TARGET in X_train.columns
                else target_prediction - 20,
                target_prediction,
            ],
            permitted_range=permitted_range,
            features_to_vary=FEATURE_COLUMNS,
        )

    except Exception as exc:

        print(
            "\nDiCE generation failed with "
            "desired_range."
        )

        print(
            f"Reason: {exc}"
        )

        print(
            "\nRetrying with a target "
            "range based on model predictions..."
        )

        predicted_train = model.predict(
            X_train
        )

        lower_target = float(
            np.percentile(
                predicted_train,
                20,
            )
        )

        upper_target = min(
            target_prediction,
            float(
                np.percentile(
                    predicted_train,
                    40,
                )
            ),
        )

        counterfactuals = exp.generate_counterfactuals(
            test_instance,
            total_CFs=3,
            desired_range=[
                lower_target,
                upper_target,
            ],
            permitted_range=permitted_range,
            features_to_vary=FEATURE_COLUMNS,
        )

    # --------------------------------------------------
    # Extract generated counterfactuals
    # --------------------------------------------------

    cf_df = counterfactuals.cf_examples_list[
        0
    ].final_cfs_df

    if cf_df is None or cf_df.empty:

        raise RuntimeError(
            "DiCE did not generate any "
            "counterfactual examples."
        )

    cf_df = cf_df.copy()

    # --------------------------------------------------
    # Add original values and predictions
    # --------------------------------------------------

    original_row = test_instance.iloc[
        0
    ]

    original_prediction = current_prediction

    output_rows = []

    for index, row in cf_df.iterrows():

        counterfactual_input = pd.DataFrame(
            [row[FEATURE_COLUMNS].values],
            columns=FEATURE_COLUMNS,
        )

        counterfactual_prediction = float(
            model.predict(
                counterfactual_input
            )[0]
        )

        for feature in FEATURE_COLUMNS:

            output_rows.append(
                {
                    "Counterfactual": index + 1,
                    "Feature": feature,
                    "Original_Value": float(
                        original_row[feature]
                    ),
                    "Counterfactual_Value": float(
                        row[feature]
                    ),
                    "Change": float(
                        row[feature]
                        - original_row[feature]
                    ),
                    "Original_Predicted_CPU_m":
                        original_prediction,
                    "Counterfactual_Predicted_CPU_m":
                        counterfactual_prediction,
                }
            )

    output_df = pd.DataFrame(
        output_rows
    )

    os.makedirs(
        os.path.dirname(OUTPUT_FILE),
        exist_ok=True,
    )

    output_df.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    # --------------------------------------------------
    # Display results
    # --------------------------------------------------

    print("\n" + "=" * 70)
    print("DICE COUNTERFACTUAL RESULTS")
    print("=" * 70)

    print(
        f"\nOriginal prediction:"
        f" {original_prediction:.2f} m"
    )

    print(
        f"Counterfactual examples:"
        f" {cf_df.shape[0]}"
    )

    print("\nCounterfactual predictions:")

    for index, row in cf_df.iterrows():

        counterfactual_input = pd.DataFrame(
            [row[FEATURE_COLUMNS].values],
            columns=FEATURE_COLUMNS,
        )

        prediction = float(
            model.predict(
                counterfactual_input
            )[0]
        )

        print(
            f"  CF {index + 1}: "
            f"{prediction:.2f} m"
        )

    print("\nSaved:")
    print(
        f"  {OUTPUT_FILE}"
    )

    print("\n" + "=" * 70)
    print("DICE EXPLAINABILITY COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()
