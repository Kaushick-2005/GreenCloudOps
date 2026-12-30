# Live-cluster runbook (the evidence a paper needs)

The simulator proves the pipeline; **paper claims must come from this procedure.** Nothing here was executed in the
build environment (no cluster) — expect to adjust metric names/versions.

1. `scripts/cluster/00_setup_cluster.sh` → Minikube (or K3s).
2. `scripts/cluster/01_install_monitoring.sh` → Prometheus, Grafana, Kepler. Confirm `kepler_*` metric names
   (`curl localhost:9090/api/v1/label/__name__/values | grep kepler`) and fix `prometheus.power_query` in `config/config.yaml`.
3. `scripts/cluster/02_deploy_boutique.sh`; port-forward the frontend.
4. **Collect training data**: run Locust (`LOAD_PROFILE=diurnal|spike|flashcrowd`) for ≥ 24 h of wall-clock (or compress a
   "day" to 30 min as in `locustfile.py`) and export CPU via `greencloudops.prometheus.fetch_workload` to CSV.
5. **Calibrate power**: `greencloudops.power_model.fit_power_model(alloc, used, watts)` → put the coefficients in
   `config.sim.power_*`. Report R².
6. **Train on the real trace**: `python -m greencloudops.cli train --trace-csv your.csv --time-col timestamp --cpu-col cpu_cores`.
7. **One policy at a time** (never two autoscalers on one target), identical Locust profile and duration, ≥ 5 repeats:
   * static: fixed requests · HPA: `k8s/baselines/hpa-frontend.yaml` · VPA: `vpa-frontend.yaml`
   * prediction-only / Static-SPTS / CA-SPTS: `python -m greencloudops.cli control --namespace boutique --deployment frontend --container server --auto --apply`
     (omit `--apply` for dry-run; omit `--auto` for manual approval via the dashboard).
   * after each run: `python scripts/collect_run.py --namespace boutique --deployment frontend --policy <p> --profile <load> --run-id <n>`
8. Stats: `greencloudops.experiments.paired_stats` works on any `runs.csv` with the same columns
   (`profile, seed, policy, <metrics>`); also report the matched-SLA frontier.
9. Alibaba trace: extract one machine/container's CPU series (`time_col`, `cpu_col`), then use `--trace-csv` as above
   (needs ≥ 15 days at 1-min resolution with default settings, or shrink `sim.warmup_days/test_days`).
