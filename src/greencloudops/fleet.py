"""Fleet manager: many applications, CPU + memory, simulated clock, approval workflow, audit log.

Simulation mode (default): illustrative weekly workloads for several apps. The same recommender / approval flow
drives a real cluster when `fleet.live.enabled` is set (see docs/RUNBOOK_K8S.md); the actuator then patches Deployments.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .actuator import apply_recommendation
from .config import load_config, path, res_cfg
from .data.synthetic import generate_app
from .experiments import _quantize, make_bundle
from .features import expected_features
from .humanize import CONTEXT_INFO, action_text, clock_label
from .pipeline import Recommender
from .policies import run_policy
from .predict import Predictor
from .scoring import select_allocation
from .seasonal import expected_profile
from .simulate import evaluate

TRIM = 10080 + 1500


class FleetManager:
    def __init__(self, cfg: dict, pred_cpu: Predictor, pred_mem: Predictor, data: dict, state_path: Path | None = None):
        self.cfg, self.pc, self.pm, self.data = cfg, pred_cpu, pred_mem, data
        self.cc, self.cm = res_cfg(cfg, "cpu"), res_cfg(cfg, "memory")
        self.rc, self.rm = Recommender(pred_cpu, self.cc), Recommender(pred_mem, self.cm)
        f = cfg["fleet"]
        self.hist = f["history_days"] * 1440
        self.total = len(next(iter(data.values())))
        self.now = self.hist + 8 * 60
        self.static = {a: {"cpu": _quantize(np.percentile(d["demand"].values[: self.hist], 95), self.cc["sim"]),
                           "memory": _quantize(np.percentile(d["mem"].values[: self.hist], 95), self.cm["sim"])} for a, d in data.items()}
        self.current = copy.deepcopy(self.static)
        self.proposals: list[dict] = []
        self.log: list[dict] = []
        self.events: list[dict] = []
        self.version = 0
        self._recs: dict = {}
        self._bundles: dict = {}
        self.state_path = state_path
        self._next_id = 1

    # ------------------------------------------------------------------ construction
    @classmethod
    def build(cls, cfg: dict | None = None, state_path: Path | None = None) -> FleetManager:
        cfg = cfg or load_config()
        mp, mm = path("models", "predictor.joblib"), path("models", "predictor_memory.joblib")
        stale = mp.exists() and set(Predictor.load(mp).features) != set(expected_features(cfg))
        if stale or not (mp.exists() and mm.exists()):     # missing or from an older version: (re)train (~15 s)
            from .experiments import train

            train(cfg, verbose=False)
        f = cfg["fleet"]
        days = f["history_days"] + f["sim_days"]
        data = {a: generate_app(a, days, f["seed"] + i, cfg) for i, a in enumerate(f["apps"])}
        fm = cls(cfg, Predictor.load(mp), Predictor.load(mm), data, state_path)
        if state_path and Path(state_path).exists():
            fm._load_state()
        return fm

    # ------------------------------------------------------------------ helpers
    def apps(self) -> list[str]:
        return list(self.cfg["fleet"]["apps"])

    def label(self, app: str) -> str:
        return self.cfg["fleet"]["apps"][app]["label"]

    def kind(self, app: str) -> str:
        return self.cfg["fleet"]["apps"][app]["kind"]

    def now_label(self) -> str:
        return clock_label(self.now)

    def _log(self, kind: str, text: str, **kw):
        self.log.append({"minute": self.now, "time": self.now_label(), "kind": kind, "text": text, **kw})
        self._save()

    def _series(self, app: str, res: str) -> np.ndarray:
        return self.data[app]["demand" if res == "cpu" else "mem"].values

    # ------------------------------------------------------------------ recommendations
    @staticmethod
    def _action(cur: float, rec: float, pct: float) -> str:
        if rec > cur * (1 + pct / 100):
            return "scale_up"
        if rec < cur * (1 - pct / 100):
            return "scale_down"
        return "keep"

    def recommend(self, app: str, explain: bool = False, dice: bool = False) -> dict:
        key = (app, self.now, self.version, explain, dice)
        if key in self._recs:
            return self._recs[key]
        ci = float(self.data[app]["ci"].values[self.now])
        start = max(0, self.now - TRIM)
        out = {}
        for res, rec in (("cpu", self.rc), ("memory", self.rm)):
            h = self._series(app, res)[start : self.now]
            r = rec.recommend(h, start, ci, "context", explain=explain, dice=dice)
            cur = self.current[app][res]
            pct = self.cfg["approval"]["min_change_pct"]
            r["current"] = cur
            r["action"] = self._action(cur, r["recommended_amount"], pct)
            r["action_text"] = action_text(r["action"], cur, r["recommended_amount"], r["unit"])
            r["usage_now"] = float(h[-1])
            out[res] = r
        cpu = out["cpu"]
        emoji, ctx_label, ctx_expl = CONTEXT_INFO[cpu["context"]]
        pat = cpu["pattern"]
        acts = {out["cpu"]["action"], out["memory"]["action"]}
        if pat["unexpected"]:
            status, head = "unexpected", f"🚨 Unexpected surge: traffic is {pat['ratio']:.1f}× what is normal for {self.now_label()}."
        elif "scale_up" in acts:
            status, head = "scale_up", f"{emoji} {ctx_label}: more capacity is needed."
        elif "scale_down" in acts:
            status, head = "scale_down", f"{emoji} {ctx_label}: capacity can be released."
        else:
            status, head = "ok", f"{emoji} {ctx_label}: current capacity is about right."
        res_ = {"app": app, "label": self.label(app), "kind": self.kind(app), "cpu": out["cpu"], "memory": out["memory"],
                "context": cpu["context"], "context_label": f"{emoji} {ctx_label}", "context_meaning": ctx_expl,
                "pattern": pat, "status": status, "headline": head, "time": self.now_label()}
        self._recs[key] = res_
        return res_

    def recommend_all(self) -> dict[str, dict]:
        return {a: self.recommend(a) for a in self.apps()}

    # ------------------------------------------------------------------ proposals & approval
    def tick(self) -> list[dict]:
        """Check every app; create (or refresh) approval proposals when a change is worthwhile."""
        created = []
        for app, r in self.recommend_all().items():
            if r["cpu"]["action"] == "keep" and r["memory"]["action"] == "keep":
                continue
            new = {"cpu": r["cpu"]["recommended_amount"], "memory": r["memory"]["recommended_amount"]}
            pend = [p for p in self.proposals if p["app"] == app and p["status"] == "pending"]
            if pend and all(abs(pend[-1][k]["to"] - new[k]) <= 0.05 * max(new[k], 1e-9) for k in ("cpu", "memory")):
                continue
            for p in pend:
                p["status"] = "superseded"
            cur = self.current[app]
            ups = new["cpu"] >= cur["cpu"] and new["memory"] >= cur["memory"]
            p = {"id": self._next_id, "app": app, "label": self.label(app), "created": self.now_label(), "minute": self.now,
                 "cpu": {"from": cur["cpu"], "to": new["cpu"]}, "memory": {"from": cur["memory"], "to": new["memory"]},
                 "context": r["context_label"], "reason": r["headline"] + " " + r["context_meaning"].capitalize() + ".",
                 "urgent": r["status"] == "unexpected", "kind": "scale_up" if ups else "adjust", "status": "pending", "decided_by": None}
            self._next_id += 1
            self.proposals.append(p)
            created.append(p)
            self._log("proposal", f"Proposal #{p['id']} for {p['label']}: CPU {cur['cpu']:.1f}→{new['cpu']:.1f}, memory {cur['memory']:.1f}→{new['memory']:.1f} GiB", id=p["id"])
            mode = self.cfg["approval"]["mode"]
            if mode == "auto" or (mode == "auto_scale_up" and ups):
                self.approve(p["id"], by=f"auto ({mode})")
        return created

    def pending(self) -> list[dict]:
        return [p for p in self.proposals if p["status"] == "pending"]

    def approve(self, pid: int, by: str = "admin") -> dict:
        p = next((x for x in self.proposals if x["id"] == pid), None)
        if p is None or p["status"] != "pending":
            raise ValueError(f"proposal #{pid} is not pending")
        live = self.cfg["fleet"]["live"]
        act = {"simulated": True}
        if live["enabled"]:
            act = apply_recommendation(live["namespace"], live["deployments"][p["app"]], live["container"], p["cpu"]["to"], 1,
                                       live["dry_run"], memory_gib=p["memory"]["to"])
        self.current[p["app"]] = {"cpu": p["cpu"]["to"], "memory": p["memory"]["to"]}
        p.update(status="approved", decided_by=by, decided=self.now_label(), actuation=act)
        self._log("approved", f"Proposal #{pid} ({p['label']}) approved by {by} and applied", id=pid)
        return p

    def reject(self, pid: int, by: str = "admin") -> dict:
        p = next((x for x in self.proposals if x["id"] == pid), None)
        if p is None or p["status"] != "pending":
            raise ValueError(f"proposal #{pid} is not pending")
        p.update(status="rejected", decided_by=by, decided=self.now_label())
        self._log("rejected", f"Proposal #{pid} ({p['label']}) rejected by {by}", id=pid)
        return p

    def manual_proposal(self, app: str, cpu: float | None = None, memory: float | None = None, why: str = "requested by administrator") -> dict:
        cur = self.current[app]
        cpu = _quantize(cpu if cpu is not None else cur["cpu"], self.cc["sim"])
        memory = _quantize(memory if memory is not None else cur["memory"], self.cm["sim"])
        for q in [x for x in self.proposals if x["app"] == app and x["status"] == "pending"]:
            q["status"] = "superseded"
        p = {"id": self._next_id, "app": app, "label": self.label(app), "created": self.now_label(), "minute": self.now,
             "cpu": {"from": cur["cpu"], "to": cpu}, "memory": {"from": cur["memory"], "to": memory}, "context": "—", "reason": why.capitalize() + ".",
             "urgent": False, "kind": "manual", "status": "pending", "decided_by": None}
        self._next_id += 1
        self.proposals.append(p)
        self._log("proposal", f"Manual proposal #{p['id']} for {p['label']}", id=p["id"])
        return p

    # ------------------------------------------------------------------ clock & events
    def set_clock(self, minute: int) -> None:
        self.now = int(np.clip(minute, self.hist, self.total - 1))
        self._save()

    def advance(self, minutes: int) -> list[dict]:
        self.set_clock(self.now + minutes)
        return self.tick()

    def inject_surge(self, app: str, factor: float = 3.0, lead: int = 10, duration: int = 45) -> None:
        """Demo: an unexpected surge that started `lead` minutes ago and lasts `duration` more minutes."""
        self._apply_surge(app, factor, lead, duration, self.now)
        self.events.append({"app": app, "factor": factor, "lead": lead, "duration": duration, "at": self.now})
        self._log("event", f"Simulated unexpected surge on {self.label(app)} (x{factor:g})")

    def _apply_surge(self, app, factor, lead, duration, at):
        a, b = max(0, at - lead), min(self.total, at + duration)
        shape = np.minimum(1.0, np.minimum(np.arange(b - a) + 1, b - a - np.arange(b - a)) / 3.0)
        d = self.data[app]
        d.iloc[a:b, d.columns.get_loc("demand")] *= 1 + (factor - 1) * shape
        d.iloc[a:b, d.columns.get_loc("mem")] *= 1 + 0.25 * (factor - 1) * shape
        self.version += 1

    # ------------------------------------------------------------------ analysis for the dashboard / assistant
    def chart_frames(self, app: str, res: str = "cpu") -> dict[str, pd.DataFrame]:
        d = self._series(app, res)
        a = max(0, self.now - 1440)
        actual = pd.DataFrame({"minute": np.arange(a, self.now), "value": d[a : self.now]})
        exp = expected_profile(d[: self.now], self.now)
        return {"actual": actual, "expected": exp}

    def daily_plan(self, app: str, res: str = "cpu") -> pd.DataFrame:
        """Planned capacity for each of the next 24 hours from the typical pattern of the same weekday in earlier weeks.

        Uses the same CA-SPTS scorer as the live recommender ('normal' context) on the expected 5-minute peak of each hour.
        """
        cfg = self.cc if res == "cpu" else self.cm
        d = self._series(app, res)[: self.now]
        peak = pd.Series(d).rolling(5, min_periods=1).max().values
        e = expected_profile(peak, self.now)
        if e.empty:
            return e
        mu = e["expected"].values
        sigma = np.maximum((e["high"].values - e["low"].values) / 3.3, 0.1 * mu)
        alloc, _ = select_allocation(mu, mu - 1.645 * sigma, mu + 1.645 * sigma, np.array(["normal"] * len(mu), dtype=object), None, cfg)
        e = e.assign(hour_label=[clock_label(m) for m in e["minute"]], planned=alloc, static=self.static[app][res])
        return e

    def explain(self, app: str, dice: bool = False) -> dict:
        return self.recommend(app, explain=True, dice=dice)

    def what_if(self, app: str, factor: float) -> dict:
        """What would we recommend if the last 15 minutes of traffic were `factor` times higher?"""
        ci = float(self.data[app]["ci"].values[self.now])
        start = max(0, self.now - TRIM)
        out = {}
        for res, rec in (("cpu", self.rc), ("memory", self.rm)):
            h = self._series(app, res)[start : self.now].copy()
            f = factor if res == "cpu" else 1 + 0.25 * (factor - 1)
            h[-15:] = h[-15:] * f
            r = rec.recommend(h, start, ci, "context", explain=False)
            out[res] = {"recommended": r["recommended_amount"], "forecast": r["predicted_peak_cores"], "context": r["context"], "unit": r["unit"]}
        return out

    def _bundle(self, app: str, res: str) -> dict:
        key = (app, res, self.version)
        if key not in self._bundles:
            cfg, pred = (self.cc, self.pc) if res == "cpu" else (self.cm, self.pm)
            df = pd.DataFrame({"demand": self._series(app, res), "ci": self.data[app]["ci"].values})
            self._bundles[key] = make_bundle(df, pred, cfg)
        return self._bundles[key]

    def day_report(self, app: str | None = None) -> dict:
        """Last 24 h: always-provisioned-for-peak (static) vs GreenCloudOps, CPU + memory (simulated cluster)."""
        apps = [app] if app else self.apps()
        tot = {"static": {"energy_kwh": 0.0, "cost_usd": 0.0, "carbon_kg": 0.0}, "greencloudops": {"energy_kwh": 0.0, "cost_usd": 0.0, "carbon_kg": 0.0}}
        per: dict = {}
        sla = {"static": [], "greencloudops": []}
        sat = {"static": [], "greencloudops": []}
        for a in apps:
            for res, cfg in (("cpu", self.cc), ("memory", self.cm)):
                b = dict(self._bundle(a, res))
                b["start"], b["n"] = self.now - 1440, 1440
                sl = slice(b["start"], b["start"] + 1440)
                for name, pol in (("static", "static"), ("greencloudops", "ca_spts")):
                    alloc = run_policy(pol, b, cfg, self.static[a][res])
                    m = evaluate(alloc, b["d"][sl], b["ci"][sl], cfg)
                    for k in ("energy_kwh", "cost_usd", "carbon_kg"):
                        tot[name][k] += m[k]
                    if res == "cpu":
                        sla[name].append(m["sla_violation_pct"])
                        sat[name].append(m["saturation_pct"])
                    per.setdefault(a, {}).setdefault(res, {})[name] = m
        for name in tot:
            tot[name]["sla_risk_minutes_pct"] = float(np.mean(sla[name]))
            tot[name]["saturated_minutes_pct"] = float(np.mean(sat[name]))
        sv = {k: 100 * (1 - tot["greencloudops"][k] / tot["static"][k]) for k in ("energy_kwh", "cost_usd", "carbon_kg")}
        return {"totals": tot, "savings_pct": sv, "per_app": per}

    def summary(self) -> dict:
        recs = self.recommend_all()
        cur_cpu = sum(self.current[a]["cpu"] for a in recs)
        rec_cpu = sum(r["cpu"]["recommended_amount"] for r in recs.values())
        use = sum(r["cpu"]["usage_now"] for r in recs.values())
        cur_mem = sum(self.current[a]["memory"] for a in recs)
        rec_mem = sum(r["memory"]["recommended_amount"] for r in recs.values())
        return {"apps": len(recs), "cpu_in_use": use, "cpu_allocated": cur_cpu, "cpu_recommended": rec_cpu,
                "memory_allocated": cur_mem, "memory_recommended": rec_mem, "pending": len(self.pending()),
                "unexpected": [a for a, r in recs.items() if r["status"] == "unexpected"], "time": self.now_label()}

    # ------------------------------------------------------------------ persistence
    def _save(self):
        if not self.state_path:
            return
        Path(self.state_path).parent.mkdir(parents=True, exist_ok=True)
        with open(self.state_path, "w") as f:
            json.dump({"now": self.now, "current": self.current, "proposals": self.proposals, "log": self.log[-500:],
                       "events": self.events, "next_id": self._next_id}, f, indent=1)

    def _load_state(self):
        s = json.load(open(self.state_path))
        for e in s.get("events", []):
            self._apply_surge(e["app"], e["factor"], e["lead"], e["duration"], e["at"])
        self.events = s.get("events", [])
        self.now, self.current, self.proposals = s["now"], s["current"], s["proposals"]
        self.log, self._next_id = s.get("log", []), s.get("next_id", 1)
