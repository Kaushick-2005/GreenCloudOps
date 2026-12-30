"""FastAPI service: /health, /recommend, /apply."""
from __future__ import annotations

import os
from functools import lru_cache

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import __version__
from .actuator import apply_recommendation
from .assistant import Assistant
from .config import load_config, path
from .fleet import FleetManager
from .pipeline import Recommender

app = FastAPI(title="GreenCloudOps API", version=__version__)


@lru_cache(maxsize=1)
def get_recommender() -> Recommender:
    cfg = load_config()
    model = path("models", "predictor.joblib")
    if not model.exists():  # first start (e.g. fresh container): train a quick model
        from .config import quick_config
        from .experiments import train

        train(quick_config(cfg) if os.environ.get("GCO_QUICK_BOOT", "1") == "1" else cfg)
    return Recommender.load(model, cfg)


class RecommendRequest(BaseModel):
    history: list[float] = Field(..., description="per-minute CPU demand (cores), oldest first, >= 61 samples")
    start_minute: int = 0
    carbon_intensity: float | None = Field(None, description="gCO2/kWh; default = config reference")
    mode: str = Field("context", pattern="^(context|static)$")
    explain: bool = True
    dice: bool = False


class ApplyRequest(BaseModel):
    namespace: str
    deployment: str
    container: str
    total_cores: float
    replicas: int = 1
    dry_run: bool = True


@app.get("/health")
def health():
    return {"status": "ok", "version": __version__, "model_loaded": path("models", "predictor.joblib").exists()}


@app.post("/recommend")
def recommend(req: RecommendRequest):
    try:
        return get_recommender().recommend(req.history, req.start_minute, req.carbon_intensity, req.mode, req.explain, dice=req.dice)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e


@app.post("/apply")
def apply(req: ApplyRequest):
    try:
        return apply_recommendation(req.namespace, req.deployment, req.container, req.total_cores, req.replicas, req.dry_run)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"{type(e).__name__}: {e}") from e


# ----------------------------------------------------------------------------- fleet (multi-app, CPU + memory, approvals)
@lru_cache(maxsize=1)
def get_fleet() -> FleetManager:
    return FleetManager.build(load_config(), state_path=path("results", "fleet_state.json"))


@lru_cache(maxsize=1)
def get_assistant() -> Assistant:
    return Assistant(get_fleet())


class ClockRequest(BaseModel):
    advance_minutes: int | None = None
    set_minute: int | None = None


class ChatRequest(BaseModel):
    message: str


class SurgeRequest(BaseModel):
    app: str
    factor: float = 3.0


@app.get("/fleet")
def fleet_state():
    f = get_fleet()
    return {"time": f.now_label(), "summary": f.summary(), "apps": f.recommend_all(), "pending": f.pending()}


@app.post("/fleet/clock")
def fleet_clock(req: ClockRequest):
    f = get_fleet()
    if req.set_minute is not None:
        f.set_clock(req.set_minute)
        f.tick()
    elif req.advance_minutes:
        f.advance(req.advance_minutes)
    return {"time": f.now_label(), "pending": f.pending()}


@app.post("/fleet/surge")
def fleet_surge(req: SurgeRequest):
    f = get_fleet()
    if req.app not in f.apps():
        raise HTTPException(status_code=404, detail="unknown app")
    f.inject_surge(req.app, req.factor)
    f.tick()
    return {"time": f.now_label(), "status": f.recommend(req.app)["status"]}


@app.get("/fleet/{app_id}/plan")
def fleet_plan(app_id: str, resource: str = "cpu"):
    f = get_fleet()
    if app_id not in f.apps():
        raise HTTPException(status_code=404, detail="unknown app")
    return f.daily_plan(app_id, resource).to_dict(orient="records")


@app.get("/proposals")
def proposals():
    return get_fleet().proposals


@app.post("/proposals/{pid}/approve")
def approve(pid: int):
    try:
        return get_fleet().approve(pid, by="admin (api)")
    except ValueError as e:
        raise HTTPException(status_code=409, detail=str(e)) from e


@app.post("/proposals/{pid}/reject")
def reject(pid: int):
    try:
        return get_fleet().reject(pid, by="admin (api)")
    except ValueError as e:
        raise HTTPException(status_code=409, detail=str(e)) from e


@app.post("/assistant")
def assistant(req: ChatRequest):
    return get_assistant().ask(req.message)
