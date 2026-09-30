import numpy as np
import pandas as pd
import pytest

from src.optimization.ca_spts import (
    validate_weights,
    round_cpu,
    normalize,
    build_candidates,
    calculate_objective_scores,
    calculate_ca_spts,
)


def sample_row():
    return {
        "Timestamp": "2026-09-30 10:00:00",
        "total_cpu_m": 100.0,
        "Throughput_RPS": 6.0,
        "Failure_Rate_pct": 0.0,
    }


def test_context_weights_are_valid():
    # The function should validate the configured context weights.
    validate_weights()


def test_round_cpu_respects_granularity_and_bounds():
    assert round_cpu(137.0) == pytest.approx(140.0)
    assert round_cpu(140.0) == pytest.approx(140.0)
    assert round_cpu(5.0) >= 10.0
    assert round_cpu(2500.0) <= 2000.0


def test_normalize_returns_values_between_zero_and_one():
    values = pd.Series([10.0, 20.0, 30.0])

    normalized = normalize(values)

    assert np.all(normalized >= 0.0)
    assert np.all(normalized <= 1.0)
    assert normalized[0] == pytest.approx(0.0)
    assert normalized[-1] == pytest.approx(1.0)


def test_normalize_handles_equal_values():
    values = pd.Series([5.0, 5.0, 5.0])

    normalized = normalize(values)

    assert np.all(np.isfinite(normalized))
    assert np.all((normalized >= 0.0) & (normalized <= 1.0))


def test_build_candidates_returns_three_candidates():
    candidates = build_candidates(sample_row())

    assert len(candidates) == 3
    assert set(candidates["Candidate"]) == {
        "aggressive",
        "balanced",
        "conservative",
    }


def test_build_candidates_respect_cpu_bounds():
    candidates = build_candidates(sample_row())

    assert (candidates["Recommended_CPU_m"] >= 10.0).all()
    assert (candidates["Recommended_CPU_m"] <= 2000.0).all()
    assert (
        candidates["Recommended_CPU_m"] % 10.0 == 0.0
    ).all()


def test_objective_scores_are_bounded():
    candidates = build_candidates(sample_row())
    scored = calculate_objective_scores(candidates)

    performance, energy, cost, reliability = scored

    for scores in (performance, energy, cost, reliability):
        assert len(scores) == len(candidates)
        assert np.all(np.isfinite(scores))
        assert np.all(scores >= 0.0)
        assert np.all(scores <= 1.0)

    # The current implementation uses a neutral energy proxy.
    assert np.allclose(energy, 0.5)


@pytest.mark.parametrize(
    "context",
    [
        "normal",
        "traffic_spike",
        "low_utilization",
        "high_sla_risk",
    ],
)
def test_ca_spts_selects_exactly_one_candidate(context):
    candidates = build_candidates(sample_row())

    result = calculate_ca_spts(candidates, context)

    assert len(result) == 3
    assert result["Selected"].sum() == 1
    assert result["CA_SPTS_Score"].notna().all()
    assert np.isfinite(result["CA_SPTS_Score"]).all()
    assert (
        result["CA_SPTS_Score"].between(0.0, 1.0)
    ).all()


def test_ca_spts_selects_highest_scoring_candidate():
    candidates = build_candidates(sample_row())

    result = calculate_ca_spts(candidates, "traffic_spike")

    selected = result.loc[result["Selected"]].iloc[0]
    highest_score = result["CA_SPTS_Score"].max()

    assert selected["CA_SPTS_Score"] == pytest.approx(
        highest_score
    )


def test_unknown_context_uses_safe_fallback():
    candidates = build_candidates(sample_row())

    result = calculate_ca_spts(candidates, "unknown_context")

    assert len(result) == 3
    assert result["Selected"].sum() == 1
    assert result["CA_SPTS_Score"].notna().all()
