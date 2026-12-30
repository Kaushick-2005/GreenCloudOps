"""Administrator assistant: answers questions about the fleet and proposes (never executes) changes.

Safety design
* Every number comes from the FleetManager (forecasts, SHAP explanations, plans, savings): the assistant reads facts, it never invents them.
* Changes are only ever *proposals*; they take effect when an administrator approves (button or explicit 'approve #N').
* backend `rules` (default) needs no LLM. Optional LLM backends (ollama / OpenAI-compatible) only re-phrase the grounded answer;
  they are given the facts, may not add numbers, and any failure falls back to the rules answer.
"""
from __future__ import annotations

import json
import os
import re

import requests

from .humanize import CONTEXT_INFO, plain_dice, plain_shap

ALIASES = {
    "shop": ["shop", "shopkart", "flipkart", "amazon", "ecommerce", "e-commerce", "shopping"],
    "stream": ["stream", "streamflix", "netflix", "youtube", "video", "movie"],
    "office": ["office", "workdesk", "bank", "banking", "saas", "business"],
    "food": ["food", "foodrush", "swiggy", "zomato", "delivery"],
}
EXAMPLES = ["How is the cluster doing?", "Why does ShopKart need more capacity?", "When will StreamFlix be busiest tomorrow?",
            "How much energy did we save today?", "What if ShopKart traffic doubles?", "Scale up FoodRush to 10 cores",
            "Show pending proposals", "Approve #1"]


class Assistant:
    def __init__(self, fleet, cfg: dict | None = None):
        self.fleet = fleet
        self.cfg = (cfg or fleet.cfg)["assistant"]
        self.last_app: str | None = None

    # ------------------------------------------------------------------ public
    def ask(self, text: str) -> dict:
        t = text.strip()
        out = self._rules(t)
        if out.get("llm_ok", False) and self.backend() != "rules":
            try:
                out["answer"] = self._llm(t, out["answer"], out.get("facts", {}))
                out["backend"] = self.backend()
            except Exception as e:  # noqa: BLE001 - never fail the conversation because of the LLM
                out["backend"] = f"rules (LLM unavailable: {type(e).__name__})"
        else:
            out["backend"] = "rules"
        out.pop("llm_ok", None)
        return out

    def backend(self) -> str:
        return os.environ.get("GCO_ASSISTANT_BACKEND", self.cfg.get("backend", "rules"))

    # ------------------------------------------------------------------ intent handling
    def _app_in(self, t: str) -> str | None:
        tl = t.lower()
        for app, words in ALIASES.items():
            if any(re.search(rf"\b{re.escape(w)}\b", tl) for w in words):
                self.last_app = app
                return app
        return None

    def _rules(self, t: str) -> dict:
        tl = t.lower()
        f = self.fleet
        app = self._app_in(t)
        m_id = re.search(r"#?\b(\d+)\b", tl)

        if re.search(r"\b(approve|accept|confirm)\b|^(yes|ok|okay|go ahead)\b", tl):
            pid = int(m_id.group(1)) if m_id else None
            pend = f.pending()
            if pid is None and len(pend) == 1:
                pid = pend[0]["id"]
            if pid is None:
                return {"answer": "Which proposal? Say e.g. “approve #2”. " + self._pending_text(), "actions": []}
            try:
                p = f.approve(pid, by="admin (chat)")
            except ValueError as e:
                return {"answer": f"I could not approve: {e}.", "actions": []}
            return {"answer": f"✅ Approved and applied proposal #{pid}: {p['label']} CPU {p['cpu']['from']:.1f}→{p['cpu']['to']:.1f} cores, memory {p['memory']['from']:.1f}→{p['memory']['to']:.1f} GiB.",
                    "actions": [{"type": "approved", "id": pid}]}
        if re.search(r"\b(reject|decline|cancel|deny|no)\b", tl) and (m_id or len(f.pending()) == 1) and not re.search(r"\b(scale|increase|reduce)\b", tl):
            pid = int(m_id.group(1)) if m_id else f.pending()[0]["id"]
            try:
                f.reject(pid, by="admin (chat)")
            except ValueError as e:
                return {"answer": f"I could not reject: {e}.", "actions": []}
            return {"answer": f"Proposal #{pid} rejected. Nothing was changed.", "actions": [{"type": "rejected", "id": pid}]}
        if re.search(r"\b(pending|proposals?|waiting|approvals?)\b", tl):
            return {"answer": self._pending_text(), "actions": [], "llm_ok": False}

        m_scale = re.search(r"\b(scale\s*(up|down)?|increase|raise|reduce|decrease|lower|set|change)\b", tl)
        if m_scale and app:
            num = re.search(r"(?:to|=)\s*(\d+(?:\.\d+)?)\s*(gib|gb|g|cores?|cpu|vcpu)?", tl)
            res_is_mem = bool(re.search(r"\b(memory|ram|gib|gb)\b", tl))
            if num:
                v = float(num.group(1))
                p = f.manual_proposal(app, memory=v if res_is_mem else None, cpu=None if res_is_mem else v)
            else:
                r = f.recommend(app)
                p = f.manual_proposal(app, r["cpu"]["recommended_amount"], r["memory"]["recommended_amount"], "following the system recommendation")
            return {"answer": (f"I created **proposal #{p['id']}** for {p['label']} (not applied yet): CPU {p['cpu']['from']:.1f}→{p['cpu']['to']:.1f} cores, "
                               f"memory {p['memory']['from']:.1f}→{p['memory']['to']:.1f} GiB. Reply “approve #{p['id']}” or use the Approvals page."),
                    "actions": [{"type": "proposal", "id": p["id"]}]}

        if re.search(r"\b(what if|what-if|suppose|if traffic|doubles?|triples?|times)\b", tl) and app:
            fac = 2.0 if "doubl" in tl else 3.0 if "tripl" in tl else float(re.search(r"(\d+(?:\.\d+)?)\s*(?:x|times)", tl).group(1)) if re.search(r"(\d+(?:\.\d+)?)\s*(?:x|times)", tl) else 2.0
            w, base = f.what_if(app, fac), f.recommend(app)
            a = (f"If {f.label(app)} traffic were **{fac:g}×** higher right now, I would recommend **{w['cpu']['recommended']:.1f} cores** and **{w['memory']['recommended']:.1f} GiB** "
                 f"(today's recommendation: {base['cpu']['recommended_amount']:.1f} cores, {base['memory']['recommended_amount']:.1f} GiB). Context would become “{CONTEXT_INFO[w['cpu']['context']][1]}”.")
            return {"answer": a, "actions": [], "facts": {"what_if": w, "factor": fac}, "llm_ok": True}

        if re.search(r"\b(why|explain|reason|because)\b", tl):
            app = app or self.last_app
            if not app:
                return {"answer": "Which application? (ShopKart, StreamFlix, WorkDesk or FoodRush)", "actions": []}
            r = f.explain(app, dice=bool(re.search(r"\b(what would|change|counterfactual)\b", tl)))
            c = r["cpu"]
            lines = [f"**{r['label']}** — {r['headline']}", f"• Forecast for the next 5 minutes: {c['predicted_peak_cores']:.1f} cores (90% range {c['interval_90'][0]:.1f}–{c['interval_90'][1]:.1f}); recommended {c['recommended_amount']:.1f}, allocated now {c['current']:.1f}.",
                     f"• Why this mode: {r['context_meaning']}."]
            lines += ["• " + x for x in plain_shap(c["shap"], "cores")]
            if "dice_lower" in c:
                lines += ["• What-if: " + x for x in plain_dice(c["dice_lower"], "cores", "lower")]
            return {"answer": "\n".join(lines), "actions": [], "facts": {"app": app, "context": r["context"], "cpu": {k: c[k] for k in ("predicted_peak_cores", "interval_90", "recommended_amount", "current")}}, "llm_ok": True}

        if re.search(r"\b(when|busiest|peak|quiet|tomorrow|next 24|plan|forecast|expected)\b", tl):
            if not app and not self.last_app:
                return {"answer": self._all_plans(), "actions": [], "llm_ok": True}
            app = app or self.last_app
            return {"answer": self._plan_text(app), "actions": [], "facts": {"app": app}, "llm_ok": True}

        if re.search(r"\b(sav(e|ed|ing|ings)|energy|carbon|cost|money|co2|electricity)\b", tl):
            rep = f.day_report(app)
            tt, sv = rep["totals"], rep["savings_pct"]
            who = f.label(app) if app else "the whole cluster"
            def said(v, what):
                return f"{abs(v):.0f}% {'less' if v >= 0 else 'MORE'} {what}"

            a = (f"Over the last 24 h for {who}, compared with keeping capacity fixed at last week's busy level (always-provisioned-for-peak): "
                 f"**{said(sv['energy_kwh'], 'energy')}** ({tt['greencloudops']['energy_kwh']:.1f} vs {tt['static']['energy_kwh']:.1f} kWh), "
                 f"**{said(sv['cost_usd'], 'cost')}**, **{said(sv['carbon_kg'], 'carbon')}**. Minutes at risk of slow responses (CPU): "
                 f"{tt['greencloudops']['sla_risk_minutes_pct']:.1f}% with GreenCloudOps vs {tt['static']['sla_risk_minutes_pct']:.1f}% fixed. "
                 "These numbers come from the simulated cluster; the assumptions are in config/config.yaml.")
            return {"answer": a, "actions": [], "facts": {"savings_pct": sv, "totals": tt}, "llm_ok": True}

        if re.search(r"\b(unexpected|anomal|surge|spike|unusual|alert)\b", tl):
            un = [a for a, r in f.recommend_all().items() if r["status"] == "unexpected"]
            if not un:
                return {"answer": f"No unexpected surges right now ({f.now_label()}). Every app is within its normal pattern for this time.", "actions": [], "llm_ok": True}
            return {"answer": "🚨 Unexpected surge on: " + ", ".join(f.label(a) for a in un) + ". " + self._pending_text(), "actions": [], "llm_ok": True}

        if app and not m_scale:
            r = f.recommend(app)
            return {"answer": self._app_status(r), "actions": [], "facts": {"app": app}, "llm_ok": True}

        if re.search(r"\b(status|overview|summary|how is|doing|cluster|fleet|all)\b", tl) or re.search(r"^(hi|hello|hey)\b", tl):
            return {"answer": self._overview(), "actions": [], "llm_ok": True}

        return {"answer": "I can explain recommendations, show tomorrow's plan, report savings, simulate “what if” traffic, and create proposals that you approve. Try:\n" + "\n".join("• " + e for e in EXAMPLES), "actions": []}

    # ------------------------------------------------------------------ text builders
    def _app_status(self, r: dict) -> str:
        c, m = r["cpu"], r["memory"]
        return (f"**{r['label']}** ({r['kind']}) at {r['time']}: {r['headline']} CPU in use {c['usage_now']:.1f} cores, allocated {c['current']:.1f}, recommended {c['recommended_amount']:.1f}. "
                f"Memory in use {m['usage_now']:.1f} GiB, allocated {m['current']:.1f}, recommended {m['recommended_amount']:.1f}.")

    def _overview(self) -> str:
        f = self.fleet
        s = f.summary()
        lines = [f"**Cluster at {s['time']}** — {s['apps']} apps. CPU in use {s['cpu_in_use']:.1f} cores of {s['cpu_allocated']:.1f} allocated (recommended total {s['cpu_recommended']:.1f}). "
                 f"{s['pending']} proposal(s) waiting for approval."]
        for r in f.recommend_all().values():
            lines.append(f"• {r['label']}: {r['context_label']} — CPU {r['cpu']['current']:.1f}→{r['cpu']['recommended_amount']:.1f} cores, memory {r['memory']['current']:.1f}→{r['memory']['recommended_amount']:.1f} GiB")
        if s["unexpected"]:
            lines.append("🚨 Unexpected surge: " + ", ".join(f.label(a) for a in s["unexpected"]))
        return "\n".join(lines)

    def _pending_text(self) -> str:
        p = self.fleet.pending()
        if not p:
            return "No proposals are waiting for approval."
        return "Waiting for approval:\n" + "\n".join(
            f"• #{x['id']} {x['label']}: CPU {x['cpu']['from']:.1f}→{x['cpu']['to']:.1f} cores, memory {x['memory']['from']:.1f}→{x['memory']['to']:.1f} GiB{' 🚨 urgent' if x['urgent'] else ''}" for x in p)

    def _plan_text(self, app: str) -> str:
        pl = self.fleet.daily_plan(app)
        if pl.empty:
            return "Not enough history yet to build a daily pattern."
        hi, lo = pl.loc[pl["planned"].idxmax()], pl.loc[pl["planned"].idxmin()]
        busy = pl[pl["planned"] >= 0.8 * hi["planned"]]["hour_label"].tolist()
        return (f"**{self.fleet.label(app)}** — from the same weekday in earlier weeks: busiest around **{hi['hour_label']}** (plan ≈ {hi['planned']:.1f} cores), "
                f"quietest around **{lo['hour_label']}** (plan ≈ {lo['planned']:.1f} cores). Busy hours (≥80% of the top plan): {', '.join(busy[:6])}. "
                f"A fixed allocation would keep {self.fleet.static[app]['cpu']:.1f} cores all day.")

    def _all_plans(self) -> str:
        return "\n".join(self._plan_text(a) for a in self.fleet.apps())

    # ------------------------------------------------------------------ optional LLM (rephrase only)
    def _llm(self, question: str, draft: str, facts: dict) -> str:
        system = ("You are the GreenCloudOps assistant for a Kubernetes administrator. Rewrite the DRAFT ANSWER clearly and briefly for the question. "
                  "Use ONLY the facts in DRAFT ANSWER and FACTS. Do not add numbers, apps, or actions. Do not say you executed anything; changes are proposals the administrator approves.")
        user = f"QUESTION: {question}\n\nDRAFT ANSWER:\n{draft}\n\nFACTS (JSON):\n{json.dumps(facts, default=str)[:3000]}"
        b = self.backend()
        if b == "ollama":
            r = requests.post(self.cfg["ollama_url"].rstrip("/") + "/api/chat", timeout=60, json={
                "model": self.cfg["ollama_model"], "stream": False, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
            r.raise_for_status()
            return r.json()["message"]["content"].strip()
        if b == "openai":
            r = requests.post(self.cfg["openai_base_url"].rstrip("/") + "/chat/completions", timeout=60,
                              headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"},
                              json={"model": self.cfg["openai_model"], "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"].strip()
        raise ValueError(f"unknown backend {b}")
