"""Command line entry point:  python -m greencloudops.cli <stage>."""
from __future__ import annotations

import argparse
import json
import sys

from .config import load_config, path, quick_config
from .experiments import run_experiments, run_sweep, train
from .predict import Predictor


def _trace(a) -> dict | None:
    if getattr(a, "trace_csv", None):
        return {"csv": a.trace_csv, "time_col": a.time_col, "cpu_col": a.cpu_col, "scale_to_mean": a.scale_to_mean}
    return None


def _cfg(a):
    cfg = load_config(a.config)
    return quick_config(cfg) if a.quick else cfg


def stage_data(a):
    from .data.synthetic import generate_series

    cfg = _cfg(a)
    for p in cfg["sim"]["profiles"]:
        generate_series(p, cfg["sim"]["train_days"], 7, cfg).to_csv(path("data", "raw", f"synthetic_{p}.csv"))
    print("[data] wrote data/raw/synthetic_*.csv")


def stage_train(a):
    train(_cfg(a), _trace(a))


def stage_experiment(a):
    cfg = _cfg(a)
    pred = Predictor.load(path("models", "predictor.joblib")) if path("models", "predictor.joblib").exists() and not a.retrain else train(cfg, _trace(a))[0]
    run_experiments(cfg, pred, _trace(a))
    run_sweep(cfg, pred, _trace(a))


def stage_report(a):
    import pandas as pd

    from .experiments import paired_stats
    from .report import make_figures, write_report

    r = lambda n: pd.read_csv(path("results", n))  # noqa: E731
    runs = r("runs.csv")
    res = {"runs": runs, "summary": r("summary.csv"), "summary_pm": r("summary_pm.csv"), "ablation": r("ablation.csv"),
           "prediction": r("prediction_metrics.csv"), "stats": paired_stats(runs)}
    abl = pd.read_csv(path("results", "ablation_runs.csv"))
    res["ablation_pm"] = abl.groupby("variant").mean(numeric_only=True).reset_index()
    res["summary"]["policy"] = res["summary"]["policy"].astype(str)
    make_figures(res)
    write_report(res, a.label)
    print("[report] results/report.md + results/figures/")


def stage_all(a):
    stage_data(a)
    cfg = _cfg(a)
    pred, _ = train(cfg, _trace(a))
    from .experiments import run_experiments as run
    from .report import make_figures, write_report

    res = run(cfg, pred, _trace(a))
    run_sweep(cfg, pred, _trace(a))
    make_figures(res)
    write_report(res, "quick smoke run" if a.quick else ("real-trace evaluation" if _trace(a) else "simulated evaluation"))
    print("[all] done -> results/report.md")


def stage_demo(a):
    from .data.synthetic import generate_series
    from .pipeline import Recommender

    cfg = load_config(a.config)
    df = generate_series("flashcrowd", 3, 11, cfg)
    t = int(a.minute)
    rec = Recommender.load(cfg=cfg).recommend(df["demand"].values[:t], 0, float(df["ci"].values[t]), explain=True, dice=a.dice)
    rec.pop("candidates")
    print(json.dumps(rec, indent=2))


def stage_chat(a):
    from .assistant import Assistant
    from .fleet import FleetManager

    cfg = load_config(a.config)
    fm = FleetManager.build(cfg, state_path=path("results", "fleet_state.json"))
    fm.tick()
    bot = Assistant(fm, cfg)
    print("GreenCloudOps assistant (type 'quit' to exit). Try: How is the cluster doing?")
    while True:
        try:
            q = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in {"quit", "exit", "q"}:
            break
        if q:
            print("bot>", bot.ask(q)["answer"], "\n")


def stage_serve(a):
    import uvicorn

    uvicorn.run("greencloudops.api:app", host=a.host, port=a.port)


def stage_control(a):
    from .controller import run

    run(a.namespace, a.deployment, a.container, a.replicas, a.auto, not a.apply, a.interval, a.once)


def main(argv=None):
    p = argparse.ArgumentParser(prog="greencloudops")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name, fn, **kw):
        sp = sub.add_parser(name, help=kw.get("help"))
        sp.add_argument("--config")
        sp.add_argument("--quick", action="store_true", help="small/fast configuration (CI smoke)")
        sp.add_argument("--trace-csv", help="evaluate on a real trace instead of synthetic workloads")
        sp.add_argument("--time-col", default="timestamp")
        sp.add_argument("--cpu-col", default="cpu")
        sp.add_argument("--scale-to-mean", type=float, default=3.0, help="rescale trace so mean demand = N cores")
        sp.set_defaults(fn=fn)
        return sp

    add("data", stage_data, help="write synthetic sample traces to data/raw")
    add("train", stage_train, help="train XGBoost + MAPIE")
    e = add("experiment", stage_experiment, help="run baselines + ablation + statistics")
    e.add_argument("--retrain", action="store_true")
    r = add("report", stage_report, help="figures + results/report.md")
    r.add_argument("--label", default="simulated evaluation")
    add("all", stage_all, help="data -> train -> experiment -> report")
    d = add("demo", stage_demo, help="print one explained recommendation")
    d.add_argument("--minute", type=int, default=2900)
    d.add_argument("--dice", action="store_true")
    add("chat", stage_chat, help="talk to the administrator assistant in the terminal")
    s = add("serve", stage_serve, help="start FastAPI")
    s.add_argument("--host", default="0.0.0.0")
    s.add_argument("--port", type=int, default=8000)
    c = add("control", stage_control, help="closed-loop controller against a live cluster")
    c.add_argument("--namespace", required=True)
    c.add_argument("--deployment", required=True)
    c.add_argument("--container", required=True)
    c.add_argument("--replicas", type=int, default=1)
    c.add_argument("--auto", action="store_true", help="apply automatically (default: write pending recommendation for manual approval)")
    c.add_argument("--apply", action="store_true", help="really patch the deployment (default is dry-run)")
    c.add_argument("--interval", type=int, default=300)
    c.add_argument("--once", action="store_true")
    a = p.parse_args(argv)
    a.fn(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
