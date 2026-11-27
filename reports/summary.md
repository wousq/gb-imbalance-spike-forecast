# Walk-forward results

**τ = trailing 28-day 95th percentile (primary)**: 32,112 out-of-sample half-hours over 22 test months, pooled positive rate 0.063

| model | PR-AUC (month mean) | PR-AUC lift (month mean) | Brier skill (month mean) | precision@5% (month mean) | PR-AUC (pooled) | PR-AUC lift (pooled) | Brier skill (pooled) |
|---|---|---|---|---|---|---|---|
| Seasonal prior | 0.178 | 3.656 | 0.000 | 0.246 | 0.169 | 2.693 | 0.000 |
| Logistic regression | 0.341 | 7.690 | 0.066 | 0.360 | 0.288 | 4.600 | 0.059 |
| Persistence: last price / τ | 0.244 | 4.719 | 0.056 | 0.328 | 0.268 | 4.269 | 0.054 |
| Persistence: 24 h max / τ | 0.145 | 2.307 | -0.208 | 0.148 | 0.139 | 2.216 | -0.208 |
| LightGBM, price + calendar only | 0.276 | 6.254 | 0.062 | 0.318 | 0.281 | 4.488 | 0.057 |
| LightGBM without NDF | 0.296 | 6.478 | 0.063 | 0.343 | 0.262 | 4.187 | 0.056 |
| LightGBM + isotonic | 0.332 | 6.702 | 0.087 | 0.375 | 0.298 | 4.756 | 0.079 |
| LightGBM + sigmoid | 0.332 | 6.702 | 0.102 | 0.375 | 0.298 | 4.756 | 0.094 |
| LightGBM (raw) | 0.332 | 6.702 | 0.084 | 0.375 | 0.298 | 4.756 | 0.050 |

Month means over 22 of 22 test months with at least one spike.

Paired per-month PR-AUC differences, LightGBM + isotonic minus each model:

| LightGBM + isotonic vs | mean PR-AUC difference | 95% bootstrap CI | months won |
|---|---|---|---|
| Seasonal prior | 0.154 | [+0.113, +0.195] | 22/22 |
| LightGBM without NDF | 0.036 | [+0.018, +0.055] | 20/22 |
| LightGBM, price + calendar only | 0.056 | [+0.022, +0.089] | 18/22 |
| Logistic regression | -0.009 | [-0.039, +0.019] | 11/22 |
| Persistence: last price / τ | 0.088 | [+0.054, +0.125] | 19/22 |
| Persistence: 24 h max / τ | 0.187 | [+0.146, +0.227] | 21/22 |

- **Does it beat persistence (24 h max / τ)?** LightGBM + isotonic minus Persistence: 24 h max / τ: mean per-month PR-AUC difference +0.187 (95% CI [+0.146, +0.227]); LightGBM wins 21 of 22 months; the interval excludes zero.
- **Does it beat persistence (last price / τ)?** LightGBM + isotonic minus Persistence: last price / τ: mean per-month PR-AUC difference +0.088 (95% CI [+0.054, +0.125]); LightGBM wins 19 of 22 months; the interval excludes zero.
- **Value of the grid features (vs LightGBM on price + calendar only):** LightGBM + isotonic minus LightGBM, price + calendar only: mean per-month PR-AUC difference +0.056 (95% CI [+0.022, +0.089]); LightGBM wins 18 of 22 months; the interval excludes zero.
- **Effect of the NDF features (vs LightGBM without them):** LightGBM + isotonic minus LightGBM without NDF: mean per-month PR-AUC difference +0.036 (95% CI [+0.018, +0.055]); LightGBM wins 20 of 22 months; the interval excludes zero.
- **Versus logistic regression:** LightGBM + isotonic minus Logistic regression: mean per-month PR-AUC difference -0.009 (95% CI [-0.039, +0.019]); LightGBM wins 11 of 22 months; the interval includes zero, so the difference is not distinguishable from noise.

Monthly positive rate under trailing95: 0.005 to 0.151; 20 of 22 months inside 1-15 percent.

Largest mean |SHAP| contributions (log-odds, LightGBM, trailing95): `price_p95_28d` (0.723), `residual_load_ndf_mw` (0.569), `wind_penetration_ndf` (0.372), `price_max_24h` (0.306), `ndf_ramp_3h` (0.293), `wind_fc_mw` (0.273).

## Sensitivity modes

**τ = 95th percentile of the training window (legacy, sensitivity)**: pooled positive rate 0.153; month means over 22 of 22 months with a spike.

| model | PR-AUC (month mean) | PR-AUC lift (month mean) | Brier skill (month mean) | PR-AUC (pooled) | PR-AUC lift (pooled) |
|---|---|---|---|---|---|
| Seasonal prior | 0.277 | 2.996 | 0.000 | 0.262 | 1.715 |
| Logistic regression | 0.417 | 9.469 | 0.209 | 0.596 | 3.902 |
| Persistence: last price / τ | 0.322 | 5.185 | 0.155 | 0.487 | 3.187 |
| LightGBM + isotonic | 0.415 | 10.130 | 0.161 | 0.449 | 2.942 |

LightGBM + isotonic minus logistic regression, per-month PR-AUC: -0.002 (95% CI [-0.035, +0.035]), 11 of 22 months won.

**τ = £200/MWh (sensitivity)**: pooled positive rate 0.028; month means over 16 of 22 months with a spike.

| model | PR-AUC (month mean) | PR-AUC lift (month mean) | Brier skill (month mean) | PR-AUC (pooled) | PR-AUC lift (pooled) |
|---|---|---|---|---|---|
| Seasonal prior | 0.081 | 5.718 | 0.000 | 0.172 | 6.114 |
| Logistic regression | 0.268 | 51.407 | -0.043 | 0.397 | 14.108 |
| Persistence: last price / τ | 0.180 | 20.515 | -0.690 | 0.354 | 12.558 |
| LightGBM + isotonic | 0.217 | 37.787 | -0.268 | 0.287 | 10.206 |

LightGBM + isotonic minus logistic regression, per-month PR-AUC: -0.051 (95% CI [-0.150, +0.023]), 6 of 16 months won.

## Latency

One month (1,488 half-hours): features + scoring in 0.40 s (median of 5 runs). Single row from a 30-day raw window: p50 303 ms, p95 318 ms (200 random half-hours).
