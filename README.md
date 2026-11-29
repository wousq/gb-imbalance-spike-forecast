# gb-imbalance-spike-forecast

<!-- FINDINGS:START -->
- **Leak-free by design and by test.** Each input is restricted to what was published by the decision time d = t − 60 min, with per-dataset availability rules set from publication delays measured on the live API; deliberately leaky builds are caught by the test suite.
- **Spike forecasts beat persistence by a wide margin.** Month-mean PR-AUC: LightGBM 0.33 (≈6.7× chance), logistic regression 0.34 (≈7.7× chance), 24 h-max persistence 0.14 (≈2.3× chance). LightGBM minus persistence: +0.187 (95% CI [+0.146, +0.227]), better in 21 of 22 months.
- **A linear model matches LightGBM.** LightGBM minus logistic regression: −0.009 (95% CI [−0.039, +0.019]), an interval that spans zero. The gains come from leak-free features and better data (adding the National Demand Forecast: +0.036 (95% CI [+0.018, +0.055])), not from model complexity.
- **No battery value here.** For a 1 MW / 2 MWh imbalance-exposed battery, forecast-driven dispatch earns £14,078/MW/year against £14,183 for a fixed daily schedule (−0.7%); even perfect spike knowledge adds only 8.5%.
<!-- FINDINGS:END -->

One hour before each half-hour starts, gb-imbalance-spike-forecast estimates the probability that the GB System Price
(the imbalance price, £/MWh) will spike above the 95th percentile of the previous 28 days. It uses only
public Elexon Insights data: wind and demand forecasts, the National Demand Forecast, the realised fuel
mix and lagged prices. Every input is restricted to what had actually been published at decision time,
and tests check this mechanically. Models are compared over 22 expanding-window monthly folds
(January 2025 → October 2026): a seasonal prior, two persistence rules, and the two learned models,
logistic regression and calibrated LightGBM. A battery backtest then asks whether the forecasts are
worth money.

## Why you can trust these numbers

**Decision time.** For a target half-hour starting at `t`, the decision time is `d = t − 60 min`. All
timestamps are UTC, and each dataset has an explicit availability rule:

| Source | Rule at decision time `d` | Basis |
|---|---|---|
| Wind forecast (WINDFOR), day-ahead demand (DATL), National Demand Forecast (NDF) | For each delivery time, the latest vintage with `publishTime ≤ d`, at most 60 h old | A forecast exists only once it is published; hourly WINDFOR is interpolated within each vintage, never across vintages |
| Fuel mix (FUELHH) | `startTime ≤ t − 120 min` **and** `publishTime ≤ d` per row | Elexon stamps `publishTime` at period end, but data appear a few minutes later, so the spec's 90-minute lag is moved to 120 |
| System price, NIV | `startTime ≤ t − 120 min` | The first price for a period appears about 18 minutes after it ends |
| Spike threshold | 95th percentile of prices over the 28 days ending at `t − 120 min` | Known at decision time, recomputed for every half-hour |

The publication delays were measured against the live API ([docs/DATA_NOTES.md](docs/DATA_NOTES.md)).
Shifts and rolling windows run only on a gap-free 30-minute spine. There are no random splits, and every
hyperparameter, threshold and strategy parameter is fixed in `src/config.py` or chosen only from data
before the month being evaluated.

**How the tests prove it.** `tests/test_leakage.py` runs on synthetic data spanning a clock change:

1. Every `*__publish_time` audit column (wind, demand, NDF, ramp references, fuel mix) is ≤ `t − 60 min`.
2. Multiplying everything not yet available at `d` by 10 and adding 999 (prices, NIV, fuel-mix rows,
   and forecast vintages published after `d`) leaves the feature vector bit-for-bit unchanged.
3. Injecting absurd WINDFOR, DATL and NDF vintages at `t − 59 min` changes nothing.
4. The same edits exactly at the allowed boundary (`t − 120` price, a vintage at `t − 61 min`, an on-time
   fuel-mix row) *do* change the features, so tests 2 and 3 are not vacuous.
5. Single-row scoring from a 30-day raw window equals the batch row bit for bit.
6. Changing test-month prices never changes a training threshold or label; the trailing threshold
   ignores prices after `t − 120 min`, moves when an in-window price moves, and never uses `price_t`.
7. The configured lags cover the measured publication delays.

The tests were also run against deliberately broken builds: a 2-minute look-ahead in the as-of join, a
missing fuel-mix publish mask, lags that are too short, and a trailing threshold whose window ends at
`t − 60`. Each broken build was caught, and the broken code was deleted.

**The target was fixed after the first round.** Originally a spike meant "above the 95th percentile of
the whole training window". Prices rose through 2026 while that threshold lagged behind, so in the last
test months about half of all half-hours counted as spikes and pooled metrics looked better than they
were. The trailing 28-day threshold keeps the spike rate stable (see
`reports/positive_rate_by_month.png`), and headline metrics are now per-month means with paired
bootstrap intervals. The original results are kept in [reports/v1_baseline](reports/v1_baseline/summary.md).

## Architecture

```mermaid
flowchart LR
    A[Elexon Insights API<br/>prices, WINDFOR, FUELHH, DATL, NDF] -->|src.ingest<br/>paced, retried, resumable| B[(data/raw<br/>one Parquet file per dataset per day)]
    B -->|src.features + src.align<br/>DuckDB as-of joins at d = t − 60 min| C[(data/processed<br/>features_spine.parquet<br/>dq_report.json)]
    C -->|src.train_eval<br/>22 monthly folds, trailing τ| D[Seasonal prior · persistence<br/>logistic regression<br/>LightGBM + ablations]
    D -->|src.metrics + src.report| E[(reports/<br/>metrics, paired CIs,<br/>predictions, plots)]
    E -->|src.value<br/>out-of-sample predictions only| F[(reports/value/<br/>battery backtest)]
    B -.->|--score-latest| G[next half-hour p̂ and top contributions]
```

| Module | Job |
|---|---|
| `src/config.py` | Every constant (lags, endpoints, model parameters, fold dates, battery) in one frozen dataclass |
| `src/ingest.py` | Elexon client (0.15 s pacing, exponential backoff, `Retry-After`), atomic day partitions, `load_raw` via DuckDB |
| `src/align.py` | UTC spine, settlement-period mapping, per-vintage upsampling, DuckDB `ASOF` join |
| `src/features.py` | `build_features` (pure, no I/O), single-row path, data-quality report, CLI |
| `src/train_eval.py` | Folds, thresholds and labels, all models, calibration, walk-forward, CLI |
| `src/metrics.py`, `src/report.py` | Per-month and pooled metrics, paired bootstrap, plots, README blocks |
| `src/scoring.py` | Saved model bundle, single-row scoring, latency, `--score-latest` |
| `src/value.py`, `src/value_report.py` | Battery backtest and its artefacts |

The specification is [docs/SPEC.md](docs/SPEC.md) (§12 covers phase 2). Every deviation is logged in
[docs/DECISIONS.md](docs/DECISIONS.md).

## Results

Primary target: trailing 28-day 95th percentile. Ranking metrics (PR-AUC, precision when flagging
the top 5% of each month) use each model's raw score; PR-AUC lift is PR-AUC divided by the month's
spike rate, averaged over months (1.0 = no skill). Brier skill (against the seasonal prior) uses the
calibrated probability. "Month mean" averages the 22 test months.

<!-- RESULTS:START -->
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
<!-- RESULTS:END -->

**The two learned models are statistically tied.** Month by month, logistic regression and LightGBM
rank spikes equally well: the paired interval for their difference spans zero (table above).
LightGBM has the better Brier skill, but on ranking a simpler, interpretable linear model is as good,
so logistic regression is the recommended model on the grounds of simplicity at equal skill. Both
beat the seasonal prior and both persistence rules. The gains come from the features and data rather
than from model complexity: the trailing price level is the largest single SHAP contribution, NDF-based
residual load and wind penetration come next, and the grid features (wind, demand, fuel mix and
especially NDF) add a measurable amount on top of a price-and-calendar-only LightGBM. The National
Demand Forecast is the clearest single gain: it is republished every half-hour, so at decision time
it is minutes old, and it had no gap when DATL stopped being published in early 2026.
"Persistence: 24 h max / τ" ranks below the seasonal prior: after one spike, the 24-hour maximum stays
above τ for a whole day.

| | |
|---|---|
| ![PR-AUC by month](reports/pr_auc_by_fold.png) | ![Spike rate by month](reports/positive_rate_by_month.png) |
| ![Reliability LightGBM](reports/reliability_lgbm.png) | ![Reliability logistic regression and persistence](reports/reliability_logreg.png) |
| ![PR curves](reports/pr_curves.png) | ![Mean SHAP](reports/feature_importance_shap.png) |

Per-month numbers: `reports/metrics_by_fold.csv`; paired comparisons: `reports/paired_comparison.csv`;
headline table: `reports/metrics_headline.csv`; predictions: `reports/predictions.parquet`.

## What is the forecast worth?

A stylised test of whether the spike probabilities make money. A 1 MW / 2 MWh battery with 88%
round-trip efficiency charges in the four cheapest night slots and discharges at most 0.5 MWh per
half-hour. Every import and export settles at that half-hour's System Price. The fixed daily schedule
discharges in the four dearest daytime slots. Charge and peak slots are chosen per fold from the
training window only. Forecast strategies discharge whenever `p̂ ≥ θ`; "+ fallback" also follows the
fixed schedule on days without an alert. θ for each test month is the value that would have made the
most money over the earlier test months (0.5 for the first three). The oracle replaces `p̂` with the
true label and is an upper bound, not a strategy. All predictions are out-of-sample.

<!-- VALUE:START -->
With degradation at £10/MWh exported, forecast + fallback driven by LightGBM earns £14,078/MW/year against £14,183/MW/year for the fixed daily schedule (-0.7%), and captures 91.5% of the oracle with the same fallback (£15,383/MW/year). The same strategy driven by logistic regression earns £12,463/MW/year and by persistence (24 h max) £13,906/MW/year.

**Why.** Even perfect spike knowledge with the fallback adds only +8.5% over the fixed schedule. The oracle that discharges only on true spikes earns less than the fixed schedule (-4.1%): knowing that a half-hour is a spike is not the same as knowing it is one of the day's best hours to discharge. A 2 MWh battery at 1 MW can discharge for only about 2 hours a day, and the evening peak slots already capture most of the value, so the spike label is not aligned with this battery's decision. The θ chosen from earlier months for LightGBM + fallback stayed at 0.50, where alerts rarely fire: the strategy discharged in 2,649 half-hours against 2,676 for the fixed schedule, so it effectively reverted to it.

All strategies, degradation £10/MWh (trailing95 predictions, 22 test months):

| strategy | £/MW/year | vs fixed | % of matching oracle | cycles/year | discharges on true spikes |
|---|---|---|---|---|---|
| Fixed daily schedule | 14,183 | +0.0% | 104.3% | 321.2 | 18.6% |
| Forecast + fallback: LightGBM | 14,078 | -0.7% | 91.5% | 319.0 | 18.3% |
| Forecast + fallback: logistic regression | 12,463 | -12.1% | 81.0% | 319.7 | 18.7% |
| Forecast + fallback: persistence (24 h max) | 13,906 | -2.0% | 90.4% | 321.2 | 18.3% |
| Oracle (true spikes) + fallback | 15,383 | +8.5% | 100.0% | 307.8 | 34.5% |
| Forecast only: LightGBM | 2,152 | -84.8% | 15.8% | 65.8 | 30.7% |
| Forecast only: logistic regression | 5,000 | -64.7% | 36.8% | 190.8 | 19.0% |
| Forecast only: persistence (24 h max) | 764 | -94.6% | 5.6% | 74.7 | 15.7% |
| Oracle (true spikes), forecast only | 13,602 | -4.1% | 100.0% | 130.8 | 100.0% |

Degradation sensitivity (£/MW/year):

| strategy | £0/MWh | £10/MWh | £20/MWh |
|---|---|---|---|
| Fixed daily schedule | 20,607 | 14,183 | 7,759 |
| Forecast + fallback: LightGBM | 20,403 | 14,078 | 7,697 |
| Forecast + fallback: logistic regression | 18,856 | 12,463 | 6,069 |
| Forecast + fallback: persistence (24 h max) | 20,330 | 13,906 | 7,482 |
| Oracle (true spikes) + fallback | 21,539 | 15,383 | 9,227 |
<!-- VALUE:END -->

![Cumulative profit](reports/value/cumulative_profit.png)

Forecast strategies without the fallback lose most of the routine evening arbitrage. Better
classification is not, on its own, worth money for this asset; a different dispatch rule (holding
charge back on high-alert days) or a larger battery would be needed to test that properly.
`reports/value/theta_sensitivity.png` shows profit against a fixed θ over the whole test period; it
is in-sample and was not used for any choice.

### Post-hoc exploration: rolling-rank rule

The models rank half-hours well, but the strategies above use a fixed yes/no threshold θ. This
rule ranks instead: at each non-charge half-hour it discharges when p̂ is at or above the
1 − K/N quantile of p̂ over the previous 7 days (K = 4 target discharges a day, N = non-charge
half-hours a day), using only predictions strictly before that half-hour, and follows the fixed
schedule for the first 7 days. **It was designed after seeing the results above, so its numbers are
exploratory, not a test-clean result.** K and the window were fixed in advance and run once.

<!-- POSTHOC:START -->
Fixed schedule for reference: £14,183/MW/year (degradation £10/MWh).

| strategy | £/MW/year | vs fixed | discharge half-hours/day | discharges on true spikes |
|---|---|---|---|---|
| Rolling rank + fallback: logistic regression (post hoc) | 10,244 | -27.8% | 3.8 | 15.9% |
| Rolling rank + fallback: LightGBM (post hoc) | 8,782 | -38.1% | 3.9 | 13.9% |
| Rolling rank + fallback: persistence (post hoc) | 6,855 | -51.7% | 4.0 | 13.0% |
| Rolling rank: logistic regression (post hoc) | 6,473 | -54.4% | 2.1 | 24.7% |
| Rolling rank: LightGBM (post hoc) | 4,852 | -65.8% | 2.3 | 20.5% |
| Rolling rank: persistence (post hoc) | -436 | -103.1% | 1.6 | 13.4% |

None of them beats the fixed schedule (best: Rolling rank + fallback: logistic regression (post hoc), -27.8%), so the conclusion does not change.
<!-- POSTHOC:END -->

**Caveats.** The battery is stylised and imbalance-only: it ignores wholesale, Balancing Mechanism and
ancillary-service revenue stacking, the rules on imbalance exposure, any price impact, and later price
revisions. At 1 MW it is too small to move prices. Results are for one 22-month period.

## Sensitivity: other spike definitions

The same walk-forward with the original training-window 95th percentile (legacy) and a fixed £200/MWh
threshold. Under the legacy definition the spike rate drifts with the price level (see the spike-rate
plot), which is why the target was changed. Above £200/MWh is rare, and several test months have no
such half-hour at all.

<!-- SENSITIVITY:START -->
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
<!-- SENSITIVITY:END -->

The original (phase 1) results, before the trailing threshold, persistence baselines and NDF, are in
[reports/v1_baseline](reports/v1_baseline/summary.md).

## Limitations

- **Price revisions.** The API serves only the latest settlement run of the System Price; historical
  rows are all a re-run from about a day after the period. Lagged price features, the trailing
  threshold and the labels may therefore contain revisions published after `d`. No endpoint has earlier
  versions, so this residual leakage channel can't be measured.
- **FUELHH timing.** `publishTime` is a nominal period-end stamp; the extra 30 minutes of lag is a
  margin based on live observation, not on recorded publication times. Only one version of each row
  is served.
- **DATL outages.** The day-ahead demand forecast is missing for 120 of 1,038 publish days, including
  1 January → 13 March 2026. The only copies available were uploaded weeks later and are rejected by the
  as-of rule. DATL features are blank there; the NDF features cover the gap.
- **NDF.** About 1% of vintages arrive late, and a few gaps between vintages exceed an hour. The as-of
  rule then uses the previous vintage, so the feature is older but still causal.
- **Forecast staleness.** DATL is day-ahead only (12–37 h old at `d`). Before late October 2024 WINDFOR
  vintages only covered delivery from 21:00 on their publish day, so wind forecasts were often 12–20 h old.
- **Battery backtest.** Stylised and imbalance-only (see the caveats above).
- **Live scoring.** `--score-latest` scores the next slot whose decision time is still ahead; if run
  well before `d`, the latest price may not be published yet and is treated as missing.
- No bank-holiday flag. All data facts above are documented in [docs/DATA_NOTES.md](docs/DATA_NOTES.md).

## How to run

From a clean clone (Python 3.11+; times measured on a laptop):

```bash
python -m venv .venv && . .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -e ".[dev]"                                   # ~1 min
python -m src.ingest --start 2024-01-01 --end 2026-10-31  # resumable backfill of 5 datasets, ~5,200 calls, ~15 min
python -m src.features                                    # -> data/processed/features_spine.parquet, ~10 s
python -m src.train_eval                                  # 22 folds × 3 targets -> reports/, ~5 min
python -m src.value                                       # battery backtest -> reports/value/, ~10 s
python -m src.train_eval --score-latest                   # refresh recent data, score the next half-hour
pytest                                                    # offline suite (~1 min); pytest -m network for live API checks
ruff check . && ruff format --check .
```

If the backfill is interrupted, run it again: days already on disk are skipped.
`scripts/run_backfill.py` repeats it until no day fails, and `scripts/run_job.sh <name> <args>` runs
any long job detached with a log in `logs/`. The ingest, features, walk-forward and backtest steps
regenerate every table in this README.

**Latency.** <!-- LATENCY:START -->
One month (1,488 half-hours): features + scoring in 0.40 s (median of 5 runs). Single row from a 30-day raw window: p50 303 ms, p95 318 ms (200 random half-hours).
<!-- LATENCY:END -->
Timings vary between runs and machines; `reports/latency.json` has the raw numbers.

## Licence and data

Code: MIT licence (see `LICENSE`).

Contains BMRS data © Elexon Limited. Data are sourced via the Elexon Insights Solution and are not
included in this repository; `python -m src.ingest` downloads them.
