import pytest

from src.optimization.candidate_resource_generator import (
    MIN_CPU_M,
    MAX_CPU_M,
    CPU_GRANULARITY_M,
    round_cpu,
    enforce_cpu_bounds,
    calculate_headroom,
    generate_candidates,
)


def test_round_cpu_rounds_up_to_granularity():
    assert round_cpu(137.4) == pytest.approx(140.0)
    assert round_cpu(140.0) == pytest.approx(140.0)
    assert round_cpu(140.1) == pytest.approx(150.0)


def test_enforce_cpu_bounds():
    assert enforce_cpu_bounds(5.0) == MIN_CPU_M
    assert enforce_cpu_bounds(2500.0) == MAX_CPU_M
    assert enforce_cpu_bounds(100.0) == pytest.approx(100.0)


def test_calculate_headroom():
    assert calculate_headroom(150.0, 100.0) == pytest.approx(50.0)
    assert calculate_headroom(100.0, 100.0) == pytest.approx(0.0)
    assert calculate_headroom(50.0, 100.0) == pytest.approx(-50.0)


def test_calculate_headroom_returns_zero_for_nonpositive_prediction():
    assert calculate_headroom(100.0, 0.0) == 0.0
    assert calculate_headroom(100.0, -10.0) == 0.0


def test_generate_candidates_returns_three_candidates():
    row = {
        "Timestamp": "2026-09-30 10:00:00",
        "Actual_CPU_m": 100.0,
        "Predicted_CPU_m": 100.0,
        "Lower_Bound_CPU_m": 70.0,
        "Upper_Bound_CPU_m": 130.0,
    }

    candidates = generate_candidates(row)

    assert len(candidates) == 3
    assert {item["Candidate"] for item in candidates} == {
        "aggressive",
        "balanced",
        "conservative",
    }


def test_generated_candidates_respect_cpu_bounds_and_granularity():
    row = {
        "Timestamp": "2026-09-30 10:00:00",
        "Actual_CPU_m": 100.0,
        "Predicted_CPU_m": 137.4,
        "Lower_Bound_CPU_m": 100.0,
        "Upper_Bound_CPU_m": 180.0,
    }

    candidates = generate_candidates(row)

    for candidate in candidates:
        cpu = candidate["CPU_Request_m"]

        assert MIN_CPU_M <= cpu <= MAX_CPU_M
        assert cpu % CPU_GRANULARITY_M == pytest.approx(0.0)
        assert bool(candidate["Feasible"]) is True


def test_candidate_allocations_follow_multiplier_order():
    row = {
        "Timestamp": "2026-09-30 10:00:00",
        "Actual_CPU_m": 100.0,
        "Predicted_CPU_m": 100.0,
        "Lower_Bound_CPU_m": 70.0,
        "Upper_Bound_CPU_m": 130.0,
    }

    candidates = {
        item["Candidate"]: item
        for item in generate_candidates(row)
    }

    assert (
        candidates["aggressive"]["CPU_Request_m"]
        <= candidates["balanced"]["CPU_Request_m"]
        <= candidates["conservative"]["CPU_Request_m"]
    )


def test_zero_prediction_does_not_create_invalid_allocation():
    row = {
        "Timestamp": "2026-09-30 10:00:00",
        "Actual_CPU_m": 0.0,
        "Predicted_CPU_m": 0.0,
        "Lower_Bound_CPU_m": 0.0,
        "Upper_Bound_CPU_m": 0.0,
    }

    candidates = generate_candidates(row)

    for candidate in candidates:
        assert candidate["CPU_Request_m"] == MIN_CPU_M
        assert candidate["Headroom_pct"] == 0.0
        assert candidate["Uncertainty_Ratio"] == 0.0
