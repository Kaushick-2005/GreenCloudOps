from typing import Any
from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str
    service: str
    data_mode: str


class ContextResponse(BaseModel):
    total_observations: int
    contexts: dict[str, int]
    latest: dict[str, Any]


class RecommendationResponse(BaseModel):
    total_recommendations: int
    latest: dict[str, Any]
    candidate_distribution: dict[str, int]
    mean_selected_cpu_m: float
    mean_ca_spts_score: float


class ComparisonResponse(BaseModel):
    matched_observations: int
    same_candidate: int
    different_candidate: int
    change_rate_pct: float
    mean_static_cpu_m: float
    mean_ca_cpu_m: float
    mean_cpu_difference_m: float


class PredictionResponse(BaseModel):
    total_predictions: int
    latest: dict[str, Any]


class ExplainabilityResponse(BaseModel):
    data: list[dict[str, Any]]
