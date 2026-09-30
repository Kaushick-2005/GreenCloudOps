from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from src.api.data_provider import (
    get_cluster_data,
    get_comparison_data,
    get_context_data,
    get_dice_data,
    get_prediction_data,
    get_recommendation_data,
    get_shap_data,
)
from src.api.schemas import (
    ComparisonResponse,
    ContextResponse,
    ExplainabilityResponse,
    HealthResponse,
    PredictionResponse,
    RecommendationResponse,
)


# ============================================================
# GreenCloudOps FastAPI Application
# ============================================================

app = FastAPI(
    title="GreenCloudOps API",
    description=(
        "API for the GreenCloudOps explainable "
        "Kubernetes sustainability optimization framework."
    ),
    version="1.0.0",
)


# ============================================================
# Project Paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DASHBOARD_DIR = PROJECT_ROOT / "dashboard"


# ============================================================
# Dashboard Static Files
# ============================================================

app.mount(
    "/dashboard",
    StaticFiles(
        directory=DASHBOARD_DIR,
        html=True,
    ),
    name="dashboard",
)


# ============================================================
# CORS Configuration
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# Health Endpoint
# ============================================================

@app.get("/api/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """
    Check whether the GreenCloudOps API is running.
    """

    return HealthResponse(
        status="ok",
        service="GreenCloudOps API",
        data_mode="experiment",
    )


# ============================================================
# Cluster Overview
# ============================================================

@app.get("/api/cluster")
def cluster() -> dict:
    """
    Return the current cluster-level GreenCloudOps state.

    Data source:
    - CA-SPTS recommendation results
    - Context detection results
    """

    return get_cluster_data()


# ============================================================
# Context Detection
# ============================================================

@app.get("/api/context", response_model=ContextResponse)
def context() -> ContextResponse:
    """
    Return detected workload contexts and the latest
    context observation.
    """

    return ContextResponse(
        **get_context_data()
    )


# ============================================================
# CA-SPTS Recommendation
# ============================================================

@app.get(
    "/api/recommendation",
    response_model=RecommendationResponse,
)
def recommendation() -> RecommendationResponse:
    """
    Return CA-SPTS resource allocation recommendations.
    """

    return RecommendationResponse(
        **get_recommendation_data()
    )


# ============================================================
# Static-SPTS vs CA-SPTS Comparison
# ============================================================

@app.get(
    "/api/comparison",
    response_model=ComparisonResponse,
)
def comparison() -> ComparisonResponse:
    """
    Compare context-adaptive CA-SPTS decisions with
    the fixed-weight Static-SPTS baseline.
    """

    return ComparisonResponse(
        **get_comparison_data()
    )


# ============================================================
# Workload Prediction
# ============================================================

@app.get(
    "/api/prediction",
    response_model=PredictionResponse,
)
def prediction() -> PredictionResponse:
    """
    Return MAPIE prediction results including
    prediction intervals.
    """

    return PredictionResponse(
        **get_prediction_data()
    )


# ============================================================
# SHAP Explainability
# ============================================================

@app.get(
    "/api/explainability/shap",
    response_model=ExplainabilityResponse,
)
def shap() -> ExplainabilityResponse:
    """
    Return global SHAP feature importance results.

    SHAP explains the XGBoost workload prediction layer.
    """

    return ExplainabilityResponse(
        data=get_shap_data()
    )


# ============================================================
# DiCE Explainability
# ============================================================

@app.get(
    "/api/explainability/dice",
    response_model=ExplainabilityResponse,
)
def dice() -> ExplainabilityResponse:
    """
    Return DiCE counterfactual explanations.

    DiCE explains how changes in input features
    can affect the XGBoost prediction.
    """

    return ExplainabilityResponse(
        data=get_dice_data()
    )
