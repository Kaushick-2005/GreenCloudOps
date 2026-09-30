import pytest

from src.context_detection.detect_context import (
    calculate_uncertainty_ratio,
    detect_context,
    safe_numeric,
)


def test_safe_numeric_accepts_numeric_string():
    assert safe_numeric("12.5") == pytest.approx(12.5)


def test_safe_numeric_uses_default_for_invalid_input():
    assert safe_numeric("invalid", default=-1.0) == -1.0


def test_safe_numeric_uses_default_for_nan():
    assert safe_numeric(float("nan"), default=0.0) == 0.0


def test_uncertainty_ratio():
    ratio = calculate_uncertainty_ratio(
        predicted_cpu_m=100,
        lower_cpu_m=80,
        upper_cpu_m=120,
    )
    assert ratio == pytest.approx(0.4)


def test_uncertainty_ratio_handles_zero_prediction():
    ratio = calculate_uncertainty_ratio(
        predicted_cpu_m=0,
        lower_cpu_m=10,
        upper_cpu_m=30,
    )
    assert ratio == pytest.approx(20.0)


def test_detects_high_sla_risk_from_failure_rate():
    context, reason, uncertainty = detect_context(
        total_cpu_m=80,
        throughput_rps=2,
        failure_rate_pct=1.2,
    )
    assert context == "high_sla_risk"
    assert reason == "elevated_failure_rate"
    assert uncertainty != uncertainty  # NaN when unavailable


def test_detects_traffic_spike():
    context, reason, _ = detect_context(
        total_cpu_m=120,
        throughput_rps=6,
        failure_rate_pct=0,
    )
    assert context == "traffic_spike"
    assert reason == "high_throughput"


def test_detects_low_utilization():
    context, reason, _ = detect_context(
        total_cpu_m=40,
        throughput_rps=1,
        failure_rate_pct=0,
    )
    assert context == "low_utilization"
    assert reason == "low_cpu_and_throughput"


def test_detects_normal_context():
    context, reason, _ = detect_context(
        total_cpu_m=80,
        throughput_rps=2,
        failure_rate_pct=0,
    )
    assert context == "normal"
    assert reason == "no_high_risk_or_extreme_condition"


def test_failure_risk_has_priority_over_traffic_spike():
    context, reason, _ = detect_context(
        total_cpu_m=200,
        throughput_rps=8,
        failure_rate_pct=2,
    )
    assert context == "high_sla_risk"
    assert reason == "elevated_failure_rate"


def test_uncertainty_and_high_cpu_can_trigger_sla_risk():
    context, reason, ratio = detect_context(
        total_cpu_m=200,
        throughput_rps=2,
        failure_rate_pct=0,
        predicted_cpu_m=100,
        lower_cpu_m=40,
        upper_cpu_m=140,
    )
    assert context == "high_sla_risk"
    assert reason == "high_cpu_and_prediction_uncertainty"
    assert ratio == pytest.approx(1.0)
