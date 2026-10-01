
import os
import numpy as np
import pandas as pd
import dice_ml
from dice_ml import Dice
from xgboost import XGBRegressor


# ============================================================
# GreenCloudOps - DiCE Counterfactual Explainability
# Dependency-aware, fixed-history candidate validation
# ============================================================

INPUT_FILE = (
    "datasets/features/"
    "online_boutique_cpu_prediction_dataset.csv"
)
EXPERIMENT_FEATURES_FILE = (
    "datasets/features/"
    "online_boutique_experiment_features.csv"
)
MODEL_FILE = (
    "models/trained/"
    "experiment_xgboost_cpu_predictor.json"
)
OUTPUT_FILE = "models/dice/counterfactual_explanation.csv"
SUMMARY_FILE = "models/dice/counterfactual_summary.csv"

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

BASE_FEATURES = [
    "total_cpu_m",
    "avg_cpu_m",
    "max_cpu_m",
    "total_memory_mi",
    "avg_memory_mi",
    "max_memory_mi",
    "active_pods",
    "Throughput_RPS",
]

DERIVED_TEMPORAL_FEATURES = [
    "cpu_change_m",
    "memory_change_mi",
    "throughput_change_rps",
    "cpu_rolling_mean_3",
    "cpu_rolling_std_3",
    "throughput_rolling_mean_3",
]

# These are model-input search features, not Kubernetes
# resource requests, limits, or deployable interventions.
SEARCH_FEATURES = [
    "total_cpu_m",
    "max_cpu_m",
    "total_memory_mi",
    "Throughput_RPS",
]

TARGET = "target_cpu_next"

TEST_SIZE = 0.20
RANDOM_SEED = 42

TOTAL_COUNTERFACTUALS = 3
CANDIDATE_SEARCH_MULTIPLIER = 5
MIN_CANDIDATE_SEARCH = 15

CPU_AGGREGATION_RTOL = 0.05
CPU_AGGREGATION_ATOL_M = 1.0
MEMORY_AGGREGATION_RTOL = 0.05
MEMORY_AGGREGATION_ATOL_MI = 1.0

TEMPORAL_RTOL = 1e-5
TEMPORAL_ATOL = 1e-4
DUPLICATE_DECIMAL_PLACES = 3

# Empirical CPU-ratio plausibility:
# max_cpu_m / total_cpu_m must not exceed the maximum
# observed ratio in the chronological training partition.
#
# This is a conservative screening rule, not proof of joint
# distributional plausibility or operational feasibility.
CPU_RATIO_EPSILON = 1e-12

COUNTERFACTUAL_INTERPRETATION = (
    "Model-based hypothetical input; arithmetic and implemented "
    "empirical CPU-ratio checks passed; not a validated Kubernetes "
    "resource intervention or measured saving"
)


# ============================================================
# 1. Input validation
# ============================================================

def validate_input_data(df):
    """Validate schema, timestamps, and numeric values."""

    required = ["Timestamp", TARGET, *FEATURE_COLUMNS]
    missing = sorted(set(required) - set(df.columns))

    if missing:
        raise ValueError(
            f"Input dataset is missing columns: {missing}"
        )

    if df.empty:
        raise ValueError("Input dataset is empty.")

    df = df.copy()
    df["Timestamp"] = pd.to_datetime(
        df["Timestamp"], errors="raise"
    )

    if df["Timestamp"].isna().any():
        raise ValueError("Missing input timestamps.")

    df = df.sort_values("Timestamp").reset_index(drop=True)

    if df["Timestamp"].duplicated().any():
        raise ValueError("Duplicate input timestamps found.")

    numeric = [*FEATURE_COLUMNS, TARGET]

    for column in numeric:
        original = df[column]
        converted = pd.to_numeric(original, errors="coerce")
        malformed = original.notna() & converted.isna()

        if malformed.any():
            raise ValueError(
                f"Malformed numeric values in {column}."
            )

        df[column] = converted

    if not np.isfinite(
        df[numeric].to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "Input features or target contain missing "
            "or non-finite numeric values."
        )

    pods = df["active_pods"].to_numpy(dtype=float)

    if (pods <= 0).any():
        raise ValueError("active_pods must be positive.")

    if not np.allclose(
        pods, np.round(pods), atol=1e-6, rtol=0
    ):
        raise ValueError("active_pods must contain integer counts.")

    return df


def load_experiment_history(path):
    """Load measurements without imputing missing throughput."""

    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Experiment feature history not found: {path}"
        )

    history = pd.read_csv(path)

    required = [
        "Timestamp",
        "Phase",
        "total_cpu_m",
        "total_memory_mi",
        "Throughput_RPS",
    ]
    missing = sorted(set(required) - set(history.columns))

    if missing:
        raise ValueError(
            f"Experiment history is missing columns: {missing}"
        )

    if history.empty:
        raise ValueError("Experiment history is empty.")

    history = history.copy()
    history["Timestamp"] = pd.to_datetime(
        history["Timestamp"], errors="raise"
    )

    if history["Timestamp"].isna().any():
        raise ValueError("Experiment history has missing timestamps.")

    if history["Timestamp"].duplicated().any():
        raise ValueError("Experiment history has duplicate timestamps.")

    if history["Phase"].isna().any():
        raise ValueError("Experiment history has missing phase labels.")

    history["Phase"] = history["Phase"].astype(str).str.strip()

    if history["Phase"].eq("").any():
        raise ValueError("Experiment history has empty phase labels.")

    history = history.sort_values("Timestamp").reset_index(drop=True)

    numeric_columns = [
        "total_cpu_m",
        "total_memory_mi",
        "Throughput_RPS",
    ]

    for column in numeric_columns:
        original = history[column]
        converted = pd.to_numeric(original, errors="coerce")
        malformed = original.notna() & converted.isna()

        if malformed.any():
            raise ValueError(
                f"Malformed numeric values in {column}:\n"
                f"{history.loc[malformed, ['Timestamp', 'Phase', column]].to_string(index=False)}"
            )

        history[column] = converted

    required_measurements = history[
        ["total_cpu_m", "total_memory_mi"]
    ].to_numpy(dtype=float)

    if not np.isfinite(required_measurements).all():
        raise ValueError(
            "Experiment history has missing or non-finite CPU/memory."
        )

    throughput = history["Throughput_RPS"].to_numpy(dtype=float)

    if np.isinf(throughput).any():
        raise ValueError("Experiment history has infinite throughput.")

    # Only the first observation of each phase may lack throughput.
    phase_start = ~history["Phase"].duplicated()
    missing_throughput = history["Throughput_RPS"].isna()
    unexpected_missing = missing_throughput & ~phase_start

    if unexpected_missing.any():
        raise ValueError(
            "Missing throughput outside phase starts:\n"
            f"{history.loc[unexpected_missing, ['Timestamp', 'Phase', 'Throughput_RPS']].to_string(index=False)}"
        )

    return history.reset_index(drop=True)


# ============================================================
# 2. Canonical features and consistency validation
# ============================================================

def canonicalize_base_features(base):
    """
    Reconstruct dependent averages from totals and fixed pod count.

    Verify these aggregate definitions against the collector.
    """

    if not isinstance(base, pd.DataFrame):
        raise TypeError("base must be a pandas DataFrame.")

    missing = sorted(set(BASE_FEATURES) - set(base.columns))

    if missing:
        raise ValueError(
            f"Candidate base features are missing: {missing}"
        )

    result = base[BASE_FEATURES].copy().reset_index(drop=True)

    for column in BASE_FEATURES:
        result[column] = pd.to_numeric(
            result[column], errors="raise"
        )

    if not np.isfinite(result.to_numpy(dtype=float)).all():
        raise ValueError("Candidate base features must be finite.")

    pods = result["active_pods"].to_numpy(dtype=float)

    if (pods <= 0).any():
        raise ValueError("active_pods must be positive.")

    if not np.allclose(
        pods, np.round(pods), atol=1e-6, rtol=0
    ):
        raise ValueError("active_pods must be integer-valued.")

    nonnegative_features = [
        "total_cpu_m",
        "avg_cpu_m",
        "max_cpu_m",
        "total_memory_mi",
        "avg_memory_mi",
        "max_memory_mi",
        "Throughput_RPS",
    ]

    if (result[nonnegative_features] < 0).any().any():
        raise ValueError(
            "CPU, memory, and throughput cannot be negative."
        )

    result["avg_cpu_m"] = (
        result["total_cpu_m"] / result["active_pods"]
    )
    result["avg_memory_mi"] = (
        result["total_memory_mi"] / result["active_pods"]
    )

    return result[BASE_FEATURES]


def validate_counterfactual(row):
    """Validate aggregate identities and maximum-value constraints."""

    total_cpu = float(row["total_cpu_m"])
    average_cpu = float(row["avg_cpu_m"])
    maximum_cpu = float(row["max_cpu_m"])
    pods = float(row["active_pods"])

    total_memory = float(row["total_memory_mi"])
    average_memory = float(row["avg_memory_mi"])
    maximum_memory = float(row["max_memory_mi"])

    pod_count_valid = bool(
        np.isfinite(pods)
        and pods > 0
        and np.isclose(
            pods, round(pods), atol=1e-6, rtol=0
        )
    )

    expected_cpu_average = (
        total_cpu / pods if pod_count_valid else np.nan
    )
    expected_memory_average = (
        total_memory / pods if pod_count_valid else np.nan
    )

    cpu_values_finite = np.isfinite(
        [total_cpu, average_cpu, maximum_cpu]
    ).all()

    memory_values_finite = np.isfinite(
        [total_memory, average_memory, maximum_memory]
    ).all()

    cpu_consistent = bool(
        pod_count_valid
        and cpu_values_finite
        and total_cpu >= 0
        and average_cpu >= 0
        and maximum_cpu >= 0
        and maximum_cpu <= total_cpu + 1e-6
        and average_cpu <= maximum_cpu + 1e-6
        and np.isclose(
            average_cpu,
            expected_cpu_average,
            rtol=CPU_AGGREGATION_RTOL,
            atol=CPU_AGGREGATION_ATOL_M,
        )
    )

    memory_consistent = bool(
        pod_count_valid
        and memory_values_finite
        and total_memory >= 0
        and average_memory >= 0
        and maximum_memory >= 0
        and maximum_memory <= total_memory + 1e-6
        and average_memory <= maximum_memory + 1e-6
        and np.isclose(
            average_memory,
            expected_memory_average,
            rtol=MEMORY_AGGREGATION_RTOL,
            atol=MEMORY_AGGREGATION_ATOL_MI,
        )
    )

    return {
        "Pod_Count_Valid": pod_count_valid,
        "CPU_Aggregation_Consistent": cpu_consistent,
        "Memory_Aggregation_Consistent": memory_consistent,
        "Aggregate_Plausibility_Pass": bool(
            pod_count_valid and cpu_consistent and memory_consistent
        ),
        "Expected_Avg_CPU_m": expected_cpu_average,
        "Expected_Avg_Memory_Mi": expected_memory_average,
    }


def check_feature_ranges(row, permitted_range):
    """Check every base feature against training-only ranges."""

    violations = []

    for feature in BASE_FEATURES:
        value = float(row[feature])
        lower, upper = permitted_range[feature]

        if (
            not np.isfinite(value)
            or value < lower - 1e-6
            or value > upper + 1e-6
        ):
            violations.append(feature)

    return {
        "Training_Feature_Ranges_Pass": not violations,
        "Training_Range_Violations": ";".join(violations),
    }


def calculate_cpu_ratio_threshold(training_base):
    """
    Calculate the maximum observed max_cpu_m / total_cpu_m ratio
    from the chronological training partition only.

    Zero-total-CPU rows are excluded because their ratio is undefined.
    """

    total = pd.to_numeric(
        training_base["total_cpu_m"], errors="coerce"
    ).to_numpy(dtype=float)

    maximum = pd.to_numeric(
        training_base["max_cpu_m"], errors="coerce"
    ).to_numpy(dtype=float)

    valid = (
        np.isfinite(total)
        & np.isfinite(maximum)
        & (total > CPU_RATIO_EPSILON)
        & (maximum >= 0)
    )

    if not valid.any():
        raise ValueError(
            "Cannot calculate empirical CPU-ratio threshold: "
            "no valid positive-total-CPU training rows."
        )

    ratios = maximum[valid] / total[valid]

    if not np.isfinite(ratios).all():
        raise ValueError("Training CPU ratios are non-finite.")

    threshold = float(np.max(ratios))

    return threshold, int(valid.sum())


def check_empirical_cpu_ratio(row, threshold):
    """
    Reject candidates whose max_cpu_m / total_cpu_m ratio exceeds
    the training-only maximum, allowing a small numeric tolerance.

    This is a screening heuristic, not a complete joint-plausibility
    test and not proof of operational feasibility.
    """

    total = float(row["total_cpu_m"])
    maximum = float(row["max_cpu_m"])

    valid = bool(
        np.isfinite([total, maximum]).all()
        and total > CPU_RATIO_EPSILON
        and maximum >= 0
    )

    ratio = maximum / total if valid else np.nan

    passed = bool(
        valid
        and ratio <= threshold + 1e-9
    )

    return {
        "CPU_Max_to_Total_Ratio": ratio,
        "Training_Max_CPU_to_Total_Ratio_Threshold": threshold,
        "Empirical_CPU_Ratio_Plausibility_Pass": passed,
    }


# ============================================================
# 3. Fixed-history temporal reconstruction
# ============================================================

def calculate_temporal_features(base, previous_two):
    """Reconstruct temporal features from two fixed observations."""

    if previous_two is None or len(previous_two) != 2:
        raise ValueError(
            "Exactly two preceding observations are required."
        )

    base = canonicalize_base_features(base)
    history = previous_two.sort_values("Timestamp")

    source_columns = [
        "total_cpu_m",
        "total_memory_mi",
        "Throughput_RPS",
    ]
    historical_values = history[source_columns].to_numpy(dtype=float)

    if not np.isfinite(historical_values).all():
        raise ValueError(
            "Historical CPU, memory and throughput must be finite."
        )

    cpu_previous = historical_values[:, 0]
    memory_previous = historical_values[:, 1]
    throughput_previous = historical_values[:, 2]

    cpu_current = base["total_cpu_m"].to_numpy(dtype=float)
    memory_current = base["total_memory_mi"].to_numpy(dtype=float)
    throughput_current = base["Throughput_RPS"].to_numpy(dtype=float)

    cpu_window = np.column_stack([
        np.full(len(base), cpu_previous[0]),
        np.full(len(base), cpu_previous[1]),
        cpu_current,
    ])
    throughput_window = np.column_stack([
        np.full(len(base), throughput_previous[0]),
        np.full(len(base), throughput_previous[1]),
        throughput_current,
    ])

    result = base.copy()
    result["cpu_change_m"] = cpu_current - cpu_previous[1]
    result["memory_change_mi"] = (
        memory_current - memory_previous[1]
    )
    result["throughput_change_rps"] = (
        throughput_current - throughput_previous[1]
    )
    result["cpu_rolling_mean_3"] = np.mean(cpu_window, axis=1)
    result["cpu_rolling_std_3"] = np.std(
        cpu_window, axis=1, ddof=1
    )
    result["throughput_rolling_mean_3"] = np.mean(
        throughput_window, axis=1
    )

    return result[FEATURE_COLUMNS]


def validate_temporal_features(row, previous_two):
    """Compare temporal features against fixed-history reconstruction."""

    if previous_two is None or len(previous_two) != 2:
        return {
            "Temporal_Feature_Consistency_Pass": False,
            "Temporal_Feature_Check_Status": "INSUFFICIENT_HISTORY",
            "Temporal_Feature_Violations": (
                "Two prior observations unavailable"
            ),
        }

    base = pd.DataFrame([{
        feature: float(row[feature])
        for feature in BASE_FEATURES
    }])

    expected = calculate_temporal_features(
        base, previous_two
    ).iloc[0]

    violations = []

    for feature in DERIVED_TEMPORAL_FEATURES:
        actual = float(row[feature])

        if not np.isclose(
            actual,
            float(expected[feature]),
            rtol=TEMPORAL_RTOL,
            atol=TEMPORAL_ATOL,
        ):
            violations.append(feature)

    result = {
        "Temporal_Feature_Consistency_Pass": not violations,
        "Temporal_Feature_Check_Status": "CHECKED_FIXED_HISTORY",
        "Temporal_Feature_Violations": ";".join(violations),
    }

    result.update({
        f"Expected_{feature}": float(expected[feature])
        for feature in DERIVED_TEMPORAL_FEATURES
    })

    return result


# ============================================================
# 4. Fixed-history XGBoost adapter
# ============================================================

class FixedHistoryXGBAdapter:
    """Normalize base features and reconstruct temporal inputs."""

    def __init__(self, model, previous_two):
        self.model = model
        self.previous_two = previous_two.copy()

        if len(self.previous_two) != 2:
            raise ValueError(
                "Exactly two historical observations are required."
            )

    def transform(self, X):
        if isinstance(X, pd.DataFrame):
            missing = sorted(set(BASE_FEATURES) - set(X.columns))

            if missing:
                raise ValueError(
                    f"Candidate input is missing features: {missing}"
                )

            base = X[BASE_FEATURES].copy()
        else:
            values = np.asarray(X, dtype=float)

            if values.ndim == 1:
                values = values.reshape(1, -1)

            if values.shape[1] != len(BASE_FEATURES):
                raise ValueError(
                    f"Expected {len(BASE_FEATURES)} base features; "
                    f"received {values.shape[1]}."
                )

            base = pd.DataFrame(values, columns=BASE_FEATURES)

        base = canonicalize_base_features(base)

        return calculate_temporal_features(
            base, self.previous_two
        )

    def predict(self, X):
        features = self.transform(X)
        predictions = np.asarray(
            self.model.predict(features), dtype=float
        ).reshape(-1)

        if not np.isfinite(predictions).all():
            raise ValueError("Model returned non-finite predictions.")

        return predictions


# ============================================================
# 5. Candidate uniqueness
# ============================================================

def candidate_signature(row):
    """Create a rounded signature for deduplication."""

    return tuple(
        round(float(row[feature]), DUPLICATE_DECIMAL_PLACES)
        for feature in SEARCH_FEATURES
    )


# ============================================================
# 6. Main workflow
# ============================================================

def main():
    print("=" * 72)
    print("GreenCloudOps - DiCE Counterfactual Explainability")
    print("=" * 72)

    np.random.seed(RANDOM_SEED)

    for path in [INPUT_FILE, MODEL_FILE]:
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Required file not found: {path}")

    df = validate_input_data(pd.read_csv(INPUT_FILE))
    history_df = load_experiment_history(EXPERIMENT_FEATURES_FILE)

    print(f"\nDataset samples: {len(df)}")
    print(f"Input dataset: {INPUT_FILE}")
    print(f"Experiment history samples: {len(history_df)}")

    # Chronological train/test split.
    split_index = int(len(df) * (1 - TEST_SIZE))

    if split_index <= 0 or split_index >= len(df):
        raise ValueError(
            "Insufficient data for chronological train/test split."
        )

    X = df[FEATURE_COLUMNS]
    X_train = X.iloc[:split_index].copy()
    X_test = X.iloc[split_index:].copy()

    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")

    # Empirical CPU-ratio threshold uses training data only.
    ratio_threshold, ratio_training_rows = (
        calculate_cpu_ratio_threshold(X_train[BASE_FEATURES])
    )

    print("\nEmpirical CPU-ratio plausibility rule:")
    print(f"  Training rows used: {ratio_training_rows}")
    print(f"  Maximum training max/total CPU ratio: {ratio_threshold:.6f}")
    print("  Test observations are not used to set this threshold.")

    model = XGBRegressor()
    model.load_model(MODEL_FILE)

    print("\nModel loaded:")
    print(f"  {MODEL_FILE}")

    # Explain the first chronological test observation.
    test_instance = X_test.iloc[[0]].copy()
    test_timestamp = pd.Timestamp(
        df.iloc[split_index]["Timestamp"]
    )

    timestamp_matches = history_df[
        history_df["Timestamp"].eq(test_timestamp)
    ]

    if len(timestamp_matches) != 1:
        raise ValueError(
            "Expected exactly one experiment-history row for "
            f"{test_timestamp}; found {len(timestamp_matches)}."
        )

    test_phase = timestamp_matches.iloc[0]["Phase"]

    phase_history = history_df[
        history_df["Phase"].eq(test_phase)
        & history_df["Timestamp"].lt(test_timestamp)
    ].sort_values("Timestamp")

    previous_two = phase_history.tail(2).copy()

    if len(previous_two) != 2:
        raise ValueError(
            f"Fewer than two preceding observations for phase "
            f"{test_phase!r}."
        )

    adapter = FixedHistoryXGBAdapter(model, previous_two)

    # Verify the original row's temporal features.
    reconstructed_original = adapter.transform(
        test_instance[BASE_FEATURES]
    )

    original_temporal = test_instance[
        DERIVED_TEMPORAL_FEATURES
    ].to_numpy(dtype=float)

    reconstructed_temporal = reconstructed_original[
        DERIVED_TEMPORAL_FEATURES
    ].to_numpy(dtype=float)

    if not np.allclose(
        original_temporal,
        reconstructed_temporal,
        rtol=TEMPORAL_RTOL,
        atol=TEMPORAL_ATOL,
    ):
        differences = {}

        for feature in DERIVED_TEMPORAL_FEATURES:
            actual = float(test_instance.iloc[0][feature])
            expected = float(reconstructed_original.iloc[0][feature])

            if not np.isclose(
                actual, expected,
                rtol=TEMPORAL_RTOL,
                atol=TEMPORAL_ATOL,
            ):
                differences[feature] = {
                    "dataset_value": actual,
                    "fixed_history_value": expected,
                }

        raise ValueError(
            "Original temporal features do not match fixed-history "
            f"reconstruction: {differences}"
        )

    print("\nFixed-history temporal validation:")
    print(f"  Timestamp: {test_timestamp}")
    print(f"  Phase: {test_phase}")
    print(f"  Previous observations: {len(previous_two)}")
    print("  Original temporal features: consistent")

    original_row = test_instance.iloc[0]

    current_prediction = float(
        adapter.predict(test_instance[BASE_FEATURES])[0]
    )

    # Preserve the existing search-target logic.
    search_reference_predictions = adapter.predict(
        X_train[BASE_FEATURES]
    )

    training_prediction_floor = float(
        np.percentile(search_reference_predictions, 20)
    )

    target_prediction = max(
        current_prediction - 10.0,
        training_prediction_floor,
    )

    if target_prediction >= current_prediction:
        target_prediction = current_prediction - 1.0

    predicted_lower = float(
        np.percentile(search_reference_predictions, 5)
    )

    predicted_upper = min(
        target_prediction,
        float(np.percentile(search_reference_predictions, 40)),
    )

    if predicted_upper <= predicted_lower:
        predicted_lower = target_prediction - 20.0
        predicted_upper = target_prediction

    if predicted_upper >= current_prediction:
        predicted_upper = current_prediction - 1.0

    if predicted_lower >= predicted_upper:
        predicted_lower = predicted_upper - 20.0

    print("\nOriginal predicted next-step CPU:")
    print(f"  {current_prediction:.2f} m")
    print("\nRequested counterfactual prediction:")
    print(f"  <= {target_prediction:.2f} m")
    print(
        "\nSearch prediction interval: "
        f"[{predicted_lower:.2f}, {predicted_upper:.2f}] m"
    )

    # Feature ranges learned from training rows only.
    permitted_range = {}

    for feature in BASE_FEATURES:
        lower = float(X_train[feature].min())
        upper = float(X_train[feature].max())

        if not np.isfinite([lower, upper]).all() or lower > upper:
            raise ValueError(f"Invalid training range for {feature}.")

        permitted_range[feature] = [lower, upper]

    dice_train = X_train[BASE_FEATURES].copy()
    dice_train[TARGET] = search_reference_predictions

    data_interface = dice_ml.Data(
        dataframe=dice_train,
        continuous_features=BASE_FEATURES,
        outcome_name=TARGET,
    )

    model_interface = dice_ml.Model(
        model=adapter,
        backend="sklearn",
        model_type="regressor",
    )

    exp = Dice(
        data_interface,
        model_interface,
        method="random",
    )

    search_count = max(
        TOTAL_COUNTERFACTUALS * CANDIDATE_SEARCH_MULTIPLIER,
        MIN_CANDIDATE_SEARCH,
    )

    print("\nGenerating counterfactuals...")
    print(f"  Requested final candidates: {TOTAL_COUNTERFACTUALS}")
    print(f"  Search candidate count: {search_count}")
    print(f"  Search features: {SEARCH_FEATURES}")
    print("  Average CPU/memory: reconstructed from aggregates")
    print("  Active pods and constant max memory: held fixed")
    print("  Temporal features: reconstructed from fixed history")

    counterfactuals = exp.generate_counterfactuals(
        test_instance[BASE_FEATURES],
        total_CFs=search_count,
        desired_range=[predicted_lower, predicted_upper],
        permitted_range=permitted_range,
        features_to_vary=SEARCH_FEATURES,
    )

    cf_df = counterfactuals.cf_examples_list[0].final_cfs_df

    if cf_df is None or cf_df.empty:
        raise RuntimeError(
            "DiCE generated no candidates. Inspect the target interval, "
            "feature ranges, and candidate distribution."
        )

    missing_cf_features = sorted(
        set(BASE_FEATURES) - set(cf_df.columns)
    )

    if missing_cf_features:
        raise ValueError(
            "Generated candidates are missing features: "
            f"{missing_cf_features}"
        )

    # --------------------------------------------------------
    # Re-evaluate, validate and deduplicate candidates
    # --------------------------------------------------------

    accepted = []
    seen_signatures = set()

    rejected_aggregate = 0
    rejected_cpu_ratio = 0
    rejected_range = 0
    rejected_temporal = 0
    rejected_target = 0
    rejected_duplicate = 0

    for _, raw_row in cf_df.iterrows():
        raw_base = pd.DataFrame([{
            feature: float(raw_row[feature])
            for feature in BASE_FEATURES
        }])

        candidate_base = canonicalize_base_features(raw_base)

        # max_memory_mi is constant in the source data and held fixed.
        candidate_base["max_memory_mi"] = float(
            test_instance.iloc[0]["max_memory_mi"]
        )

        candidate_full = adapter.transform(candidate_base)
        full_row = candidate_full.iloc[0]

        prediction = float(adapter.predict(candidate_base)[0])

        meets_target = bool(
            predicted_lower - 1e-6
            <= prediction
            <= predicted_upper + 1e-6
        )

        plausibility = validate_counterfactual(full_row)

        cpu_ratio_check = check_empirical_cpu_ratio(
            full_row, ratio_threshold
        )

        range_check = check_feature_ranges(
            full_row, permitted_range
        )

        temporal_check = validate_temporal_features(
            full_row, previous_two
        )

        # Rejection reasons are counted in this order.
        if not plausibility["Aggregate_Plausibility_Pass"]:
            rejected_aggregate += 1
            continue

        if not cpu_ratio_check["Empirical_CPU_Ratio_Plausibility_Pass"]:
            rejected_cpu_ratio += 1
            continue

        if not range_check["Training_Feature_Ranges_Pass"]:
            rejected_range += 1
            continue

        if not temporal_check["Temporal_Feature_Consistency_Pass"]:
            rejected_temporal += 1
            continue

        if not meets_target:
            rejected_target += 1
            continue

        signature = candidate_signature(full_row)

        if signature in seen_signatures:
            rejected_duplicate += 1
            continue

        seen_signatures.add(signature)

        accepted.append({
            "base": candidate_base.iloc[0].copy(),
            "full": full_row.copy(),
            "prediction": prediction,
            "meets_target": meets_target,
            "plausibility": plausibility,
            "cpu_ratio_check": cpu_ratio_check,
            "range_check": range_check,
            "temporal_check": temporal_check,
        })

        if len(accepted) >= TOTAL_COUNTERFACTUALS:
            break

    print("\nCandidate filtering:")
    print(f"  DiCE candidates returned: {len(cf_df)}")
    print(f"  Rejected: aggregate consistency: {rejected_aggregate}")
    print(f"  Rejected: empirical CPU ratio: {rejected_cpu_ratio}")
    print(f"  Rejected: training ranges: {rejected_range}")
    print(f"  Rejected: temporal consistency: {rejected_temporal}")
    print(f"  Rejected: prediction target: {rejected_target}")
    print(f"  Rejected: duplicate candidates: {rejected_duplicate}")
    print(f"  Accepted unique candidates: {len(accepted)}")

    if not accepted:
        raise RuntimeError(
            "No candidate passed all validation checks. Existing output "
            "files have not been overwritten. Inspect rejection counts "
            "and reconsider the search space if necessary."
        )

    # --------------------------------------------------------
    # Build output records
    # --------------------------------------------------------

    output_rows = []
    summary_rows = []

    for cf_number, candidate in enumerate(accepted, start=1):
        full_row = candidate["full"]
        prediction = candidate["prediction"]
        reduction = current_prediction - prediction

        shared_results = {
            "Timestamp": test_timestamp,
            "Phase": test_phase,
            "Original_Predicted_CPU_m": current_prediction,
            "Counterfactual_Predicted_CPU_m": prediction,
            "Predicted_CPU_Reduction_m": reduction,
            "Meets_Requested_Prediction_Range": candidate["meets_target"],
            **candidate["plausibility"],
            **candidate["cpu_ratio_check"],
            **candidate["range_check"],
            **candidate["temporal_check"],
            "Interpretation": COUNTERFACTUAL_INTERPRETATION,
        }

        summary_rows.append({
            "Counterfactual": cf_number,
            **shared_results,
        })

        for feature in FEATURE_COLUMNS:
            original_value = float(original_row[feature])
            counterfactual_value = float(full_row[feature])

            output_rows.append({
                "Counterfactual": cf_number,
                "Feature": feature,
                "Original_Value": original_value,
                "Counterfactual_Value": counterfactual_value,
                "Change": counterfactual_value - original_value,
                **shared_results,
            })

    # --------------------------------------------------------
    # Save output files
    # --------------------------------------------------------

    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    os.makedirs(os.path.dirname(SUMMARY_FILE), exist_ok=True)

    output_df = pd.DataFrame(output_rows)
    summary_df = pd.DataFrame(summary_rows)

    output_df.to_csv(OUTPUT_FILE, index=False)
    summary_df.to_csv(SUMMARY_FILE, index=False)

    # --------------------------------------------------------
    # Display results
    # --------------------------------------------------------

    print("\n" + "=" * 72)
    print("DICE COUNTERFACTUAL RESULTS")
    print("=" * 72)

    print(f"\nOriginal prediction: {current_prediction:.2f} m")
    print(f"Unique valid counterfactuals: {len(accepted)}")

    print("\nFixed-history context:")
    print(f"  Timestamp: {test_timestamp}")
    print(f"  Phase: {test_phase}")
    print(f"  Previous observations: {len(previous_two)}")

    print("\nValidation summary:")

    for _, result in summary_df.iterrows():
        print(
            f"  CF {int(result['Counterfactual'])}: "
            f"prediction={result['Counterfactual_Predicted_CPU_m']:.2f} m, "
            f"reduction={result['Predicted_CPU_Reduction_m']:.2f} m, "
            f"target_met={result['Meets_Requested_Prediction_Range']}, "
            f"cpu_consistent={result['CPU_Aggregation_Consistent']}, "
            f"memory_consistent={result['Memory_Aggregation_Consistent']}, "
            f"cpu_ratio={result['CPU_Max_to_Total_Ratio']:.4f}, "
            f"ratio_threshold={result['Training_Max_CPU_to_Total_Ratio_Threshold']:.4f}, "
            f"ratio_pass={result['Empirical_CPU_Ratio_Plausibility_Pass']}, "
            f"base_ranges_pass={result['Training_Feature_Ranges_Pass']}, "
            f"temporal_pass={result['Temporal_Feature_Consistency_Pass']}"
        )

    print("\nSaved detailed explanations:")
    print(f"  {OUTPUT_FILE}")

    print("\nSaved counterfactual summary:")
    print(f"  {SUMMARY_FILE}")

    print(
        "\nScientific interpretation:"
        "\n  - Counterfactuals are model-based hypothetical inputs, not causal effects."
        "\n  - Average CPU and memory are derived from totals and pod count."
        "\n  - Temporal features are reconstructed from fixed history."
        "\n  - The CPU-ratio threshold is learned from training rows only."
        "\n  - The ratio filter is a screening heuristic, not a complete joint-plausibility test."
        "\n  - Training ranges and arithmetic checks do not establish operational feasibility."
        "\n  - A measured CPU aggregate is not a Kubernetes resource request."
        "\n  - Predicted CPU differences are not measured savings."
        "\n  - Energy, cost, latency, and reliability require independent evaluation."
        "\n  - Validate collector definitions before treating aggregate identities "
        "as physical constraints."
    )

    print("\n" + "=" * 72)
    print("DICE EXPLAINABILITY COMPLETED")
    print("=" * 72)


if __name__ == "__main__":
    main()