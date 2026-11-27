# Walk-forward results

**τ = 95th percentile of the training window** — 32,112 out-of-sample half-hours, positive rate 0.153

| model | pr_auc | roc_auc | brier | brier_skill | log_loss | precision_top5 |
|---|---|---|---|---|---|---|
| Seasonal prior | 0.2618 | 0.6621 | 0.1348 | 0.0000 | 0.4818 | 0.3616 |
| Logistic regression | 0.4607 | 0.8191 | 0.1112 | 0.1753 | 0.3882 | 0.4080 |
| LightGBM (raw) | 0.4238 | 0.8103 | 0.1275 | 0.0546 | 0.5067 | 0.4384 |
| LightGBM + isotonic | 0.5163 | 0.8633 | 0.0988 | 0.2670 | 0.3686 | 0.4316 |
| LightGBM + sigmoid | 0.5241 | 0.8680 | 0.0988 | 0.2673 | 0.3129 | 0.4384 |

**τ = £200/MWh (sensitivity)** — 32,112 out-of-sample half-hours, positive rate 0.028

| model | pr_auc | roc_auc | brier | brier_skill | log_loss | precision_top5 |
|---|---|---|---|---|---|---|
| Seasonal prior | 0.1721 | 0.7387 | 0.0275 | 0.0000 | 0.1358 | 0.0799 |
| Logistic regression | 0.2946 | 0.9416 | 0.0268 | 0.0241 | 0.1577 | 0.1028 |
| LightGBM (raw) | 0.3120 | 0.9381 | 0.0274 | 0.0006 | 0.1862 | 0.1015 |
| LightGBM + isotonic | 0.4067 | 0.9530 | 0.0219 | 0.2012 | 0.0815 | 0.1034 |
| LightGBM + sigmoid | 0.4091 | 0.9525 | 0.0221 | 0.1941 | 0.0798 | 0.1015 |

Per-fold τ (quantile95): £125.0–£150.4/MWh (median £134.6).

Latency: one month (1,488 rows) features + scoring in 0.28 s (median of runs); single row p50 210 ms, p95 221 ms.
