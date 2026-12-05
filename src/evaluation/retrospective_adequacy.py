"""
Retrospective adequacy of Static-SPTS vs CA-SPTS recommendations (offline replay).
Run from project root:  python src/evaluation/retrospective_adequacy.py
Input : results/metrics/spts_comparison.csv
Output: results/metrics/retrospective_adequacy.csv  (+ printed summary)

For each row t, the recommended CPU is compared with the CPU actually observed at t+lag
(lag=1 by default = the next 10 s sample). Metrics per method:
  under_rate  : share of rows where recommendation < realised CPU   (SLA-risk proxy)
  mean_slack  : mean of max(recommended - realised, 0) in mCPU      (over-provisioning proxy)
Paired exact sign test (binomial) on rows where the two methods differ in under-provisioning.
This is a replay on recorded data, NOT a deployment: it measures adequacy, not latency or energy.
"""
import argparse
import numpy as np, pandas as pd
from scipy.stats import binomtest

ap = argparse.ArgumentParser()
ap.add_argument("--csv", default="results/metrics/spts_comparison.csv")
ap.add_argument("--out", default="results/metrics/retrospective_adequacy.csv")
ap.add_argument("--lag", type=int, default=1)
a = ap.parse_args()

d = pd.read_csv(a.csv).sort_values("Timestamp").reset_index(drop=True)
d["realised"] = d["CA_Observed_CPU_m"].shift(-a.lag)
d = d.dropna(subset=["realised"]).copy()
for m, col in (("CA", "CA_Recommended_CPU_m"), ("Static", "Static_Recommended_CPU_m")):
    d[f"{m}_under"] = d[col] < d["realised"]
    d[f"{m}_slack"] = (d[col] - d["realised"]).clip(lower=0)

rows = []
for name, g in [("ALL", d)] + [(c, x) for c, x in d.groupby("CA_Context")]:
    b = int((g.Static_under & ~g.CA_under).sum())   # CA fixes an under-provision
    c_ = int((~g.Static_under & g.CA_under).sum())  # CA creates one
    p = binomtest(b, b + c_, 0.5).pvalue if (b + c_) > 0 else float("nan")
    rows.append({"context": name, "n": len(g),
                 "static_under_rate": g.Static_under.mean(), "ca_under_rate": g.CA_under.mean(),
                 "static_mean_slack_m": g.Static_slack.mean(), "ca_mean_slack_m": g.CA_slack.mean(),
                 "ca_fixes": b, "ca_creates": c_, "sign_test_p": p})
out = pd.DataFrame(rows)
out.to_csv(a.out, index=False)
print(out.round(4).to_string(index=False))
