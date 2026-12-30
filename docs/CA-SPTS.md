# CA-SPTS — Context-Adaptive Sustainability–Performance Trade-off Score

**Problem.** Static allocation, HPA and VPA are reactive or fixed-margin; prediction-only policies ignore
uncertainty; fixed-weight multi-objective scores ignore that the *right* trade-off depends on the cluster state.

**Proposed.** For each 5-minute decision, forecast the peak demand `D` of the next interval with XGBoost, wrap it
in a MAPIE conformal interval (`sigma = width / (2 z_{1-α/2})`), score a ladder of candidate allocations `a`
(0.8×–2.0× the forecast, 25 values), detect the **context**, and pick the best eligible candidate.

## Components (all in [0,1], higher is better; `D ~ N(μ, σ)`)
| symbol | definition |
|---|---|
| perf | `P(D ≤ θ·a)`, θ = SLO utilisation (0.8) |
| util | `E[min(D,a)] / a` |
| cost | min–max inverted `a` across candidates |
| energy | min–max inverted `a·p_idle + E[min(D,a)]·p_dyn` across candidates |
| reliability | `P(D ≤ a)` |

## Context
`surge` (forecast > 1.3× last-15-min mean) > `peak` (≥ 85th pct of last 24 h) > `idle` (≤ 25th pct) > `normal`.
Each context has a weight vector `w_c` (config `caspts.context_weights`) **and a risk budget** ε_c
(surge 1 %, peak 2 %, normal 5 %, idle 10 %): only candidates with `reliability ≥ 1-ε_c` are eligible.
The energy weight is additionally scaled by `clip((CI/CI_ref)^γ, 0.5, 2)` so greener grid hours matter less
and dirtier hours more (`green` block).

```
a* = argmax_{a : P(D≤a) ≥ 1-ε_c}  Σ_i  w_i(c, CI) · score_i(a)
```
Static-SPTS = uniform weights, one fixed ε, no carbon scaling. The ablation table removes each ingredient.

## Why the risk budget exists (finding from development)
Weights alone are unsafe: in `idle` the perf+reliability weights sum to 0.25, so the score selected the
*lowest* candidate (0.8× forecast) and saturated ~17 % of minutes. The ablation row "w/o risk budget"
keeps this failure visible on purpose.

## Known limitations (state them in the paper)
* Gaussian predictive assumption; MAPIE split-conformal intervals are marginal and homoscedastic, so they
  under-cover during surges. A normalised / quantile conformal variant is the obvious extension.
* Weights, ε_c and context thresholds are design hyper-parameters, not learned; report sensitivity
  (the `sweep` stage scales all ε).
* Power / cost / carbon numbers in `config.yaml` are assumptions until calibrated with Kepler / billing data.
