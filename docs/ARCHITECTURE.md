# Architecture

```mermaid
flowchart LR
  K[Kubernetes cluster<br/>Online Boutique] --> P[Prometheus + Kepler]
  P --> D[Preprocessing]
  D --> F[Feature engineering]
  F --> M[XGBoost + MAPIE<br/>forecast + 90 % interval]
  M --> C[Candidate allocation generator]
  M --> X[Context detector]
  C --> S[CA-SPTS scorer<br/>weights + risk budget + carbon]
  X --> S
  S --> R[Recommended allocation]
  R --> E[SHAP + DiCE explanations]
  E --> UI[Streamlit dashboard / FastAPI]
  UI -->|manual approval| A[Actuator: patch Deployment]
  UI -.->|auto mode| A
  A --> K
```

| Stage | Module | Output |
|---|---|---|
| Ingest | `prometheus.py`, `data/loaders.py` | per-minute CPU demand, power |
| Features | `features.py` | lags, rolling stats, time-of-day (no leakage; tested) |
| Predict | `predict.py` | μ, 90 % interval |
| Candidates / score | `scoring.py` | allocation + component scores |
| Context | `context.py` | surge / peak / normal / idle |
| Explain | `explain.py` | SHAP top-k, DiCE what-ifs |
| Serve | `api.py`, `dashboard/app.py` | `/recommend`, `/apply`, UI |
| Act | `actuator.py`, `controller.py` | dry-run or real patch |
| Fleet / approvals | `fleet.py` | per-app CPU+memory recommendations, proposals, audit log, day report, 24 h plan |
| Seasonal checks | `seasonal.py` | typical level, expected daily profile, unexpected-surge flag |
| Plain language | `humanize.py` | SHAP/DiCE/context → sentences |
| Assistant | `assistant.py` | grounded Q&A, proposals, optional LLM rephrase |
| Evaluate | `simulate.py`, `policies.py`, `experiments.py`, `report.py` | tables, stats, figures |

Information rule: every policy decides at minute *t* using demand observed up to *t−1* only.
