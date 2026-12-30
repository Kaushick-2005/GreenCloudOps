# Reference findings (simulated evaluation, v2: weekly app workloads, final seeds 5000+)

Regenerate with `make all`. Development/tuning used seeds 3000+; the 5000+ range was used only for the delivered run.
Workloads are illustrative (4 apps, daily peaks × weekday × unexpected events); costs/energy use assumptions from `config/config.yaml`.

## What works (strong, expected)
* **Forecast**: XGBoost with seasonal features, MAE 0.053 vs persistence 0.077 and "same time last week" 0.247
  (peak over the next 5 minutes). MAPIE 90 % interval covered 91.5 %.
* **vs fixed capacity** (provisioned once at last week's 95th percentile): GreenCloudOps cost 7.58 vs 18.00 USD (−58 %),
  energy 1.51 vs 2.02 kWh (−25 %), minutes at risk of slow responses 1.8 % vs 11.6 %.
* **Weights-only scoring is unsafe** (17 % violations, 15 % saturated minutes); the context risk budget is essential.

## What did NOT work as hoped (report it, do not hide it)
* **Context adaptation gave no measurable benefit**: Static-SPTS 0.80 % risk minutes vs CA-SPTS 1.79 % at the same cost/energy.
  In the matched-risk sweep the two frontiers coincide within ≈0.5 % cost. The ablation shows the individual terms mostly
  slide the system along one cost/risk frontier rather than improving it.
* **HPA is a strong baseline here**: 0.24 % risk minutes at 8.46 USD / 1.56 kWh. GreenCloudOps is ≈10 % cheaper and ≈3 % lower in
  energy but has higher slow-response risk. The simulator favours HPA (1-minute control, no pod start-up delay), so this
  comparison must be repeated on a real cluster before any claim.
* Forecast-only (no safety margin) is unusable (90 % risk minutes).

## Honest reading
The pipeline (seasonal forecast → uncertainty → candidate scoring → explanation → approval) delivers large savings over fixed
provisioning and a usable, explainable operator workflow. The specific "context-adaptive weights" idea is not yet shown to beat a
fixed-weight score. Next evidence-driven steps: live cluster runs, heteroscedastic conformal intervals, ε/weight sensitivity on a
validation split, and a Pareto-frontier presentation.
