# GreenCloudOps v2
**Explainable AIOps for Kubernetes: predict daily/weekly demand of many apps, right-size CPU & memory, explain it in plain
language, and let the administrator approve every change — with a chat assistant.**

```
metrics (Prometheus + Kepler) → seasonal features (today / yesterday / last week) → XGBoost + MAPIE forecast
  → candidate allocations → context (rapid rise / busy / normal / quiet) → CA-SPTS → recommendation (CPU + memory)
  → SHAP + DiCE explanation → proposal → ADMIN APPROVES (dashboard or chat) → apply (simulated or real Kubernetes patch)
```

## What you get
| Feature | Where |
|---|---|
| 4 illustrative apps (shopping, streaming, office SaaS, food delivery) with realistic **daily + weekly** patterns and **unexpected surges** | `data/synthetic.py` |
| Forecast of the next 5 min using usage now, **same time yesterday / last week**, weekday | `features.py`, `predict.py` |
| **CPU and memory** recommendations per app, energy / cost / carbon aware | `scoring.py`, `fleet.py` |
| **"Normal for this time" check** → 🚨 *unexpected surge* alerts | `seasonal.py` |
| **Next-24 h capacity plan** per app (your "9–10 am busy, 11–12 quiet" idea) | `Fleet.daily_plan` |
| **Approval workflow** (manual / auto scale-up only / auto), audit log | `fleet.py` |
| **Plain-language dashboard** (Overview, App details, Approvals, Assistant, Evidence, Help) | `dashboard/app.py` |
| **Chat assistant** (works offline; optional Ollama / OpenAI-compatible rephrasing) — creates *proposals*, never applies without approval | `assistant.py` |
| REST API + live-cluster actuator/controller + baselines/ablation/statistics | `api.py`, `actuator.py`, `experiments.py` |

> **Honest scope.** Everything runnable here uses a *simulated* cluster. Live-cluster tooling is provided but needs your cluster.
> Read `docs/FINDINGS.md`: large savings vs fixed capacity, but context-adaptive weights did not beat a fixed-weight score in the simulation, and HPA remains a strong baseline.

## Run it (Ubuntu / WSL)
```bash
python3 -m venv .venv && source .venv/bin/activate
make setup          # install
make all            # train CPU+memory models, run experiments, build results/ (~30 s)  <- required once (and after upgrading)
make test           # 31 tests
make dashboard      # http://localhost:8501   <- the main demo
make chat           # assistant in the terminal
make serve          # API http://localhost:8000/docs
```
Upgrading from v1? Run `make setup` then `make all` (old model files are detected and rejected/retrained).

## Demo script (5 minutes)
1. **Overview**: 4 apps, usage vs allocated vs recommended, savings of the last 24 h vs fixed capacity.
2. **Approvals**: approve ShopKart's proposal → allocation changes; see the audit log.
3. **App details**: usage, normal pattern band, planned capacity for the next 24 h; "Why this recommendation?" in plain English.
4. Sidebar → **Simulate surge** on ShopKart ×3 → 🚨 alert and an urgent proposal appear.
5. **Assistant**: "How is the cluster doing?", "When will StreamFlix be busiest tomorrow?", "What if ShopKart traffic doubles?",
   "Scale up FoodRush to 12 cores" (creates a proposal) → "approve #N".

## Assistant backends
Default `rules` (no LLM needed). For natural phrasing: `export GCO_ASSISTANT_BACKEND=ollama` (install Ollama, `ollama pull llama3.1`) or
`openai` (`OPENAI_API_KEY`, any OpenAI-compatible server in `config.yaml`). The LLM only re-words the grounded answer; state-changing
answers (approve/reject/proposals) never go through it; on any error it falls back to the rules answer.

## Approval modes (`config/config.yaml → approval.mode`)
`manual` (default) · `auto_scale_up` (urgent scale-ups applied automatically, scale-downs need approval) · `auto`.

## Real data & live cluster
* Trace CSV (Alibaba, Wikipedia, any): `python -m greencloudops.cli all --trace-csv file.csv --time-col timestamp --cpu-col cpu`.
  Minute 0 is treated as **Monday 00:00** (weekday features) — shift your trace accordingly.
* Live: `docs/RUNBOOK_K8S.md` (Minikube, Prometheus, Grafana, Kepler, Online Boutique as the *target app*, Locust load shaped like a real trace).
  Set `fleet.live.enabled: true` to make approvals patch real Deployments (dry-run by default).

## Other docs / commands
`docs/CA-SPTS.md` (method) · `docs/ARCHITECTURE.md` · `docs/GITHUB_SETUP.md` · `docs/FINDINGS.md`.
CLI: `python -m greencloudops.cli {data,train,experiment,report,all,demo,chat,serve,control}`; Docker: `make docker-up`.
