# SPEC — GB Electricity Imbalance Price Spike Predictor

A leak-free, gradient-boosted classification pipeline on half-hourly grid data from Elexon Insights.

**Stack:** Python 3.11+, LightGBM, DuckDB, pandas, PyArrow, scikit-learn, matplotlib, pytest.
**Data:** Elexon Insights public API, `https://data.elexon.co.uk/bmrs/api/v1` (JSON, no key).

This spec supersedes the original PDF proposal. §11 lists what changed and why.

---

## 1. Problem

GB settles electricity in half-hour **settlement periods** (SP 1 = 00:00–00:30 local clock time ...
SP 48 = 23:30–00:00). Clock-change days have 46 periods (March) or 50 periods (October). When
wind under-delivers against forecast, or evening demand ramps faster than expected, NESO buys
short-notice flexibility. The marginal cost of those actions sets the half-hourly **System Price**
(`systemSellPrice`; since P305 `systemSellPrice == systemBuyPrice`). In normal conditions it sits
around £50–90/MWh. When margins tighten it can exceed £250–1,000/MWh within one period.

### 1.1 Prediction task

| Symbol | Meaning |
|---|---|
| `t` | UTC start of the target delivery half-hour (the spine index) |
| `d = t − 60 min` | Decision time: the feature vector may use only information available at `d` |
| `y_t` | 1 if `systemSellPrice_t > τ`, else 0 |
| `τ` | 95th percentile of `systemSellPrice` over the **training window** of the current fold |
| `p̂_t` | Calibrated `P(y_t = 1 | X_t)` |

Offline we evaluate on unseen future months. The same code path must support live scoring of the next
half-hour (see §8.4).

### 1.2 Primary engineering constraint: zero look-ahead leakage

Every value in `X_t` must have been publicly available at `d`. §4 defines exactly what "available"
means for each dataset. `tests/test_leakage.py` (§9) proves it mechanically.

---

## 2. Repository layout

```
gb-imbalance-spike-forecast/  # repo root = the current directory
├── CLAUDE.md
├── README.md                    # architecture, how to run, results table and plots (generated)
├── pyproject.toml
├── .gitignore                   # data/, reports/*.parquet, .venv, __pycache__, .pytest_cache
├── docs/
│   ├── SPEC.md                  # this file
│   ├── IMPLEMENTATION_PLAN.md
│   ├── DATA_NOTES.md            # confirmed API facts (created in M1)
│   └── DECISIONS.md             # deviation log
├── data/
│   ├── raw/                     # cached API responses, one Parquet file per dataset per day
│   │   ├── prices/date=YYYY-MM-DD.parquet
│   │   ├── windfor/date=YYYY-MM-DD.parquet
│   │   ├── fuelhh/date=YYYY-MM-DD.parquet
│   │   └── datl/date=YYYY-MM-DD.parquet
│   └── processed/
│       ├── features_spine.parquet
│       └── dq_report.json
├── reports/                     # metrics, plots, predictions (generated)
├── scripts/probe_api.py         # M1 live-API probe (throwaway, kept for reference)
├── src/
│   ├── __init__.py
│   ├── config.py                # all constants, frozen dataclass
│   ├── ingest.py                # keyless Elexon client: pacing, retries, idempotent Parquet cache
│   ├── features.py              # UTC spine and strictly causal features
│   └── train_eval.py            # walk-forward: baselines vs calibrated LightGBM, metrics, plots
└── tests/
    ├── conftest.py              # synthetic raw-table fixtures (offline)
    ├── fixtures/samples/        # small real JSON samples captured in M1 (a few KB each)
    ├── test_spine.py
    ├── test_ingest.py
    ├── test_leakage.py
    └── test_train_eval.py
```

---

## 3. Data sources

> **Verify first.** The endpoints below come from Elexon's published OpenAPI descriptions and client
> libraries. They could not be called while this spec was written. Milestone M1 probes each one live
> and records the confirmed facts in `docs/DATA_NOTES.md`, which then takes precedence. Documentation:
> `https://bmrs.elexon.co.uk/api-documentation` and `https://developer.data.elexon.co.uk`.

### 3.1 System prices: target and lagged price state

- **Endpoint:** `GET /balancing/settlement/system-prices/{settlementDate}?format=json` (one call per
  settlement date, `YYYY-MM-DD`).
- **Fields used:** `settlementDate`, `settlementPeriod`, `startTime` (UTC), `systemSellPrice` (£/MWh),
  `systemBuyPrice`, `netImbalanceVolume` (MWh; positive = system short, i.e. a grid deficit).
  Keep `createdDateTime` (or whatever timestamp the payload has) as metadata only.
- **Timing:** Elexon publishes System Prices up to 15 min after the end of a period. Later
  settlement runs can revise them. The API returns the current value, not the first-published one
  (see §10 limitations).
- **Rows per day:** 46 / 48 / 50. Assert this per local settlement date.

### 3.2 WINDFOR: wind generation forecast (supply)

- **Primary endpoint:** `GET /datasets/WINDFOR?publishDateTimeFrom=...&publishDateTimeTo=...&format=json`
  (one day of publish times per call).
- **Fallback:** `GET /forecast/generation/wind/history?publishTime=<ISO>&format=json` returns one
  vintage per call. Vintages are published up to 8×/day at about 03:30, 05:30, 08:30, 10:30, 12:30,
  16:30, 19:30 and 23:30. Enumerate them via the dataset endpoint, or by trying those times.
- **Fields:** `publishTime`, `startTime`, `settlementDate`, `settlementPeriod`, `generation` (MW).
- **Resolution:** expected **hourly** delivery points. M1 must confirm. Conversion to half-hourly
  happens **within each vintage** (§4.3).
- **Coverage:** transmission-metered wind farms visible to NESO. This matches FUELHH `WIND`, so
  forecast errors are like-for-like.

### 3.3 FUELHH: half-hourly outturn generation by fuel type (realised mix)

- **Endpoint:** `GET /datasets/FUELHH?settlementDateFrom=YYYY-MM-DD&settlementDateTo=YYYY-MM-DD&format=json`.
  Fallback: `publishDateTimeFrom/To`.
- **Fields:** `publishTime`, `startTime`, `settlementDate`, `settlementPeriod`, `fuelType`,
  `generation` (MW, half-hour average).
- **Fuel types:** e.g. `WIND`, `CCGT`, `OCGT`, `NUCLEAR`, `BIOMASS`, `COAL`, `OIL`, `NPSHYD`, `PS`, `OTHER`,
  and interconnectors prefixed `INT` (`INTFR`, `INTIRL`, `INTNED`, `INTEW`, `INTNEM`, `INTELEC`,
  `INTIFA2`, `INTNSL`, `INTVKL`, `INTGRNL`, ...). Treat any `INT*` as an interconnector. Don't hard-code
  the list.
- **M1 must measure** the distribution of `publishTime − (startTime + 30 min)` to set `FUELHH_LAG_MIN` (§4.2).

### 3.4 DATL: day-ahead total load forecast (demand)

- **Endpoint:** `GET /datasets/DATL?publishDateTimeFrom=...&publishDateTimeTo=...&format=json`
  (B0620, Day-Ahead Total Load Forecast per Bidding Zone).
  Fallback: `GET /forecast/demand/total/day-ahead?from=...&to=...` (7-day max range).
- **Fields:** `publishTime`, `startTime`, `settlementDate`, `settlementPeriod`, `quantity` (MW).
  The value field name must be confirmed in M1.
- **Timing:** typically one vintage per day, published D−1. At decision time the usable vintage is
  usually yesterday's. That is correct and realistic.
- **Optional upgrade (M8):** NDF/TSDF day-ahead demand forecasts (`/datasets/NDF`, `/datasets/TSDF`)
  update intraday and may be more informative. Same as-of rules apply.

### 3.5 Ingestion rules (`src/ingest.py`)

- `requests.Session`, `User-Agent: gb-imbalance-spike-forecast/0.1`, timeout 30 s.
- **Pacing:** sleep `REQUEST_DELAY_S = 0.15` between calls.
- **Retries:** up to 5 attempts on 429, 5xx and connection errors. Exponential backoff starts at 1 s,
  doubles each time (×2), adds jitter and is capped at 30 s. Honour `Retry-After` when present.
  4xx other than 429 fail fast with a clear error.
- **Partitioning:** one file per dataset per calendar day:
  `data/raw/{dataset}/date=YYYY-MM-DD.parquet`. For prices and FUELHH the day is the settlement date.
  For WINDFOR and DATL it is the publish date.
- **Idempotent and resumable:** skip a day if its partition exists. Write to `*.tmp`, then
  `os.replace()` (atomic). A day with zero rows writes an empty Parquet file with the correct schema,
  so it isn't re-fetched. Treat today and yesterday as always stale and re-fetch them. `--force`
  re-downloads.
- **Normalisation at write time:** parse all time fields to `datetime64[ns, UTC]`. Keep original
  column names plus `_ingested_at` (UTC). Numeric fields are float64.
- **CLI:** `python -m src.ingest --start 2024-01-01 --end 2026-10-31 [--datasets prices,windfor,fuelhh,datl] [--force]`.
  Show a progress line per dataset and print a summary at the end: days fetched, skipped, empty, failed.
- **Volume:** about 1,035 days × 4 datasets ≈ 4,100 calls, roughly 20–40 min. Run in the background.
- **Forecast lookback:** fetch WINDFOR and DATL from `start − 3 days` so the first target days have
  vintages available.

---

## 4. Timing semantics and the master spine

### 4.1 Spine

```python
# CLI dates are inclusive calendar days in UTC: --end 2026-10-31 means up to and including 23:30 on the 31st.
spine = pd.date_range(start, end + pd.Timedelta(days=1), freq="30min", tz="UTC", inclusive="left")  # index name: "t"
```

The spine is regular with no gaps or duplicates. All datasets join onto it by UTC `startTime`. Local
settlement date and period are derived only for diagnostics and for the 46/50-period assertions.

### 4.2 Availability rules (the core of leak-freedom)

All lags live in `config.py`:

| Constant | Default | Meaning |
|---|---|---|
| `DECISION_LEAD_MIN` | 60 | `d = t − 60 min` |
| `PRICE_LAG_MIN` | 120 | Latest usable price row has `startTime = t − 120` (period ended `t − 90`, published ≤ `t − 75`) |
| `FUELHH_LAG_MIN` | 90 (set from M1 probe) | Latest usable FUELHH row has `startTime = t − FUELHH_LAG_MIN`, **and** its `publishTime ≤ d` |

**Setting `FUELHH_LAG_MIN` from data.** Choose the smallest `L ∈ {90, 120, 150}` such that at least
99.5% of FUELHH rows satisfy `publishTime ≤ startTime + L − 60 min`. Record the measured distribution
and the choice in `DATA_NOTES.md`. The per-row `publishTime ≤ d` mask is enforced regardless. Rows
that fail it become NaN, not "the previous row".

**Forecasts (WINDFOR, DATL):** for delivery time `x` evaluated at decision time `d`, use the row with
the largest `publishTime ≤ d` among rows with `startTime == x`. If there is none, the result is NaN.

### 4.3 Hourly-to-half-hourly conversion for forecasts

If a dataset's delivery points are hourly, upsample **each vintage separately** before any as-of
join. For a vintage `v` and a half-hour `x` lying between hourly points `h₀ < x < h₁` of that same
vintage, interpolate linearly. Where only one neighbour exists in the vintage, carry it. Never mix
values from different vintages. After upsampling, each vintage has half-hourly `startTime` rows with
its original `publishTime`.

### 4.4 As-of join (DuckDB, the reference implementation)

```sql
-- requests: one row per (t, delivery_time x, decision_time d)
SELECT r.t, r.x, f.value, f.publishTime
FROM requests r
ASOF LEFT JOIN fc f
  ON r.x = f.startTime AND r.d >= f.publishTime;
```

An equivalent pandas `merge_asof(left_on="d", right_on="publishTime", by="startTime", direction="backward")`
is acceptable if both inputs are sorted by the `on` key. Pick one, use it everywhere, and keep the
selected `publishTime` as an audit column.

**Audit columns.** For every forecast-derived feature, keep `<name>__publish_time` in the processed
table. These columns are excluded from the model matrix. `test_leakage.py` asserts
`__publish_time ≤ t − 60 min` on every non-null row.

---

## 5. Target

- `price_t = systemSellPrice` at spine `t`. Rows with missing `price_t` are dropped from training and
  evaluation, but not from the feature table.
- **Fold threshold:** `τ_fold = quantile(price over the fold's full training window, 0.95)`, using
  `numpy` `method="linear"`. Apply the same `τ_fold` to that fold's train, calibration and test labels.
  Log `τ_fold` per fold. Expect roughly £150–250/MWh. Treat it as a sanity signal, not an assertion.
- **Sensitivity run:** repeat the whole walk-forward with a fixed `τ = £200/MWh`
  (`FIXED_THRESHOLD_GBP = 200`). Report it in a separate table.
- `features.py` stores the continuous `price_t` only. Labels are created inside `train_eval.py`
  per fold, which is what makes the threshold leak-free.

---

## 6. Features (`X_t`, all computed at `d = t − 60 min`)

Let `snap(ds, x)` be the as-of value of dataset `ds` for delivery time `x`, using the vintage
available at `d` (§4.2–4.4). Let `P(s)`, `NIV(s)` and `F(s, fuel)` be prices, net imbalance volume
and FUELHH generation reindexed to the spine. Let `kP = PRICE_LAG_MIN/30` and `kF = FUELHH_LAG_MIN/30`
be shift counts in periods.

### 6.1 Forecasted supply and demand at `t`

| Name | Definition |
|---|---|
| `wind_fc_mw` | `snap(WINDFOR, t)` |
| `demand_fc_mw` | `snap(DATL, t)` |
| `wind_penetration` | `wind_fc_mw / demand_fc_mw` (NaN if demand ≤ 0 or missing) |
| `residual_load_mw` | `demand_fc_mw − wind_fc_mw` |
| `wind_fc_age_min` | `(d − wind_fc_mw__publish_time)` in minutes |
| `demand_fc_age_min` | `(d − demand_fc_mw__publish_time)` in minutes |

### 6.2 Expected ramps (same snapshot at `d`)

| Name | Definition |
|---|---|
| `demand_ramp_1h` | `snap(DATL, t) − snap(DATL, t − 60m)` |
| `demand_ramp_3h` | `snap(DATL, t) − snap(DATL, t − 180m)` |
| `wind_ramp_1h` | `snap(WINDFOR, t) − snap(WINDFOR, t − 60m)` |
| `wind_ramp_3h` | `snap(WINDFOR, t) − snap(WINDFOR, t − 180m)` |

All four use the vintage available at `d`, not the vintage that was latest at `t − 60m` or `t − 180m`.

### 6.3 Lagged wind forecast error (momentum)

Define the realised error for period `s` as `err(s) = F(s, WIND) − pre_fc(s)`. Here `pre_fc(s)` is the
WINDFOR value for `s` from the latest vintage with `publishTime ≤ s − 60 min`, i.e. the forecast
that `s`'s own decision would have used.

| Name | Definition |
|---|---|
| `wind_err_lag1` | `err(t − FUELHH_LAG_MIN)` (default `t − 90`) |
| `wind_err_lag2` | `err(t − FUELHH_LAG_MIN − 30m)` (default `t − 120`) |
| `wind_err_mean_3h` | mean of `err` over the 6 periods ending at `t − FUELHH_LAG_MIN` (min 4 non-null) |

The FUELHH `publishTime ≤ d` mask applies to every period used.

### 6.4 Recent price and thermal tightness state

| Name | Definition |
|---|---|
| `price_last` | `P(t − PRICE_LAG_MIN)` |
| `price_prev` | `P(t − PRICE_LAG_MIN − 30m)` |
| `niv_last` | `NIV(t − PRICE_LAG_MIN)` |
| `price_std_24h` | std of `P` over the 48 periods ending at `t − PRICE_LAG_MIN` (min 36 non-null) |
| `price_max_24h` | max over the same window |
| `ccgt_share` | `F(s, CCGT) / Σ_{non-INT} F(s, ·)` at `s = t − FUELHH_LAG_MIN` |
| `interconnector_mw` | `Σ_{INT*} F(s, ·)` at the same `s` |

Implementation pattern: build `P` as a Series on the full spine, then
`P.rolling(48, min_periods=36).std().shift(kP)`. Shift **after** rolling, so the window ends at the
lag.

### 6.5 Calendar (deterministic functions of `t`; no leakage risk)

`hour_sin`, `hour_cos` from UTC fractional hour `(h + m/60)/24`. `local_hour_sin`, `local_hour_cos`
from Europe/London clock time, because load follows the clock. `dow_sin`, `dow_cos` (UTC weekday / 7).
`is_weekend`. `month_sin`, `month_cos`. `halfhour_utc_idx` (0–47) is an integer used by Baseline 1
only.

### 6.6 Output table: `data/processed/features_spine.parquet`

Columns: `t` (UTC, unique, sorted), all features above, `price_t`, `niv_t` (diagnostic only, never a
feature), and the audit `*__publish_time` columns. `config.FEATURE_COLUMNS` is the explicit list the
models use. **The model matrix is selected by that list, never by "all columns except ..."**.

Also write `data/processed/dq_report.json` containing: spine length, per-column null rate, number of
spine rows with no price, forecast-age percentiles (p50/p95/max), the measured FUELHH publish delay
summary, and the per-local-day period counts that were not 46/48/50.

---

## 7. Models

All three models consume the same rows. Baseline 1 uses only `halfhour_utc_idx` and `is_weekend`.

1. **Baseline 1: seasonal prior.** The spike rate per (`halfhour_utc_idx`, `is_weekend`) cell on the
   training window, with Laplace smoothing `(k + 1)/(n + 2)`.
2. **Baseline 2: L2 logistic regression.**
   `Pipeline([SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)])`
   on `FEATURE_COLUMNS`. Not calibrated.
3. **Primary: calibrated LightGBM.**
   ```python
   LGBM_PARAMS = dict(objective="binary", learning_rate=0.03, n_estimators=500, max_depth=5,
                      num_leaves=23, min_child_samples=50, subsample=0.8, subsample_freq=1,
                      colsample_bytree=0.8, reg_lambda=1.0, random_state=42, deterministic=True,
                      verbose=-1)
   ```
   No `is_unbalance` or `scale_pos_weight`, because they distort probabilities. NaNs are passed
   through natively.

### 7.1 Calibration (inner chronological split)

Within each fold's training window, `cal` = the last `CAL_MONTHS = 2` calendar months and `core` =
everything before. Fit LightGBM on `core` and predict raw scores on `cal`. Then fit:

- **isotonic** (primary): `IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)` on (raw, y_cal);
- **sigmoid** (sensitivity): 1-D `LogisticRegression` on `logit(clip(raw, 1e-6, 1−1e-6))`.

Score the test month with `calibrator(lgbm_core.predict_proba(X_test)[:, 1])`. Implement calibration
by hand as above, not with `CalibratedClassifierCV`, which assumes non-temporal CV. If `cal` has fewer
than 30 positives, fall back to sigmoid for that fold and log it.

---

## 8. Walk-forward evaluation (`src/train_eval.py`)

### 8.1 Folds

- Data: 2024-01-01 → 2026-10-31 (34 months, ≈ 49,600 half-hours).
- Initial training window is 12 months (2024-01 → 2024-12). The first test month is 2025-01.
- Expanding window, one-month steps. The last test month is 2026-10, giving **22 folds**.
- Fold `k`: `train = [2024-01-01, M_k)`, `test = [M_k, M_k + 1 month)`. All boundaries in UTC.
- Assert `train.t.max() < test.t.min()` and that test sets don't overlap.

### 8.2 Metrics (per fold and pooled over all out-of-sample predictions)

| Metric | Implementation | Why |
|---|---|---|
| PR-AUC (primary) | `average_precision_score` | Rare-event ranking; not inflated by the ~95% negatives |
| ROC-AUC | `roc_auc_score` | Secondary, for reference |
| Brier score | `brier_score_loss` | Calibration plus sharpness |
| Brier skill score | `1 − Brier/Brier_baseline1` | Skill over the seasonal prior |
| Log loss | `log_loss` (clip 1e-15) | — |
| Precision@top-5% | Per test month, flag the top `ceil(0.05·n)` rows by `p̂`; precision = mean `y` among them | Operational alert hit rate |
| Reliability | 10 quantile bins: mean `p̂` vs observed rate, with counts | Is 60% really 60%? |
| Latency | See §8.3 | Real-time readiness |

Also report the test positive rate per fold. It drifts from 5% because `τ` comes from training data.

### 8.3 Latency benchmark

- **Batch:** wall time to build features for one month from cached raw tables and to score it. Use
  median of 5 runs.
- **Single row:** `score_single(t, raw, model)` builds `X_t` from raw tables filtered to a 3-day
  lookback window and predicts. Report p50/p95 over 200 random `t` in ms, written to
  `reports/latency.json`.

### 8.4 Live scoring hook

`python -m src.train_eval --score-latest` loads the model saved from the final fold
(`reports/model_final.txt` plus the calibrator saved as a pickle). It refreshes the last 3 days of raw
data via `ingest`, then prints `t`, `p̂_t` and the top 5 feature contributions for the next deliverable
half-hour. Here `t` is the first spine slot with `t − 60 ≥ now`, rounded up to the next slot.

### 8.5 Outputs in `reports/`

- `metrics_by_fold.csv`: one row per (fold, model, threshold_mode).
- `metrics_summary.json` and `summary.md`: pooled metrics table, models × metrics, for both threshold modes.
- `predictions.parquet`: `t, fold, y, tau, p_baseline1, p_logreg, p_lgbm_raw, p_lgbm_iso, p_lgbm_sig`.
- `reliability_lgbm.png`, `reliability_logreg.png`, `pr_curves.png`, `pr_auc_by_fold.png`.
- `feature_importance_shap.png`: mean |SHAP| from LightGBM's built-in
  `booster_.predict(X, pred_contrib=True)` on pooled test rows. No `shap` dependency needed.
- `latency.json`, `tau_by_fold.csv`.
- `train_eval` rewrites the results table in `README.md` between
  `<!-- RESULTS:START -->` and `<!-- RESULTS:END -->`.

---

## 9. Test suite (offline by default)

`tests/conftest.py` provides a synthetic generator of raw tables covering about 10 days that span the
2025-03-30 clock change. It includes multiple WINDFOR vintages per day at hourly resolution, a daily
DATL vintage, FUELHH with realistic publish delays and a few fuel types including two `INT*`, and
prices. It uses seeded RNG and runs in under a second.

### 9.1 `tests/test_leakage.py` (must exist exactly as specified; may be extended, never weakened)

1. **Publish-time audit.** For every non-null `*__publish_time`: `≤ t − 60 min`.
2. **Future perturbation invariance.** Pick 20 random target `t`. Multiply by 10 and add 999 to:
   price and NIV rows with `startTime > t − PRICE_LAG_MIN`; FUELHH rows with
   `startTime > t − FUELHH_LAG_MIN` or `publishTime > t − 60m`. This covers `t`, `t + 30m` and
   `t + 60m` (the proposal's "t+1, t+2") and also the not-yet-published recent past. Rebuild the
   features. Assert `X_t` is **bit-for-bit identical** using
   `pd.testing.assert_series_equal(check_exact=True)` on `FEATURE_COLUMNS`.
3. **Late-vintage injection.** Insert a WINDFOR and a DATL vintage with `publishTime = t − 59 min` and
   absurd values for all delivery times. Assert `X_t` is unchanged.
4. **Positive control.** Perturb `P(t − PRICE_LAG_MIN)` and assert `price_last` *changes*. Inject a
   vintage at `t − 61 min` and assert `wind_fc_mw` *changes*. This shows tests 2–3 are not vacuous.
5. **Batch/single-row parity.** `score_single`'s feature vector equals the batch row for the same
   `t`, bit for bit.
6. **Threshold isolation.** Changing test-month prices doesn't change `τ_fold` or any training label.

### 9.2 Other tests

- `test_spine.py`: the spine is regular, unique and UTC. Local dates 2025-03-30 and 2025-10-26 map to
  46 and 50 periods. Round-trip SP ↔ UTC for both clock-change days.
- `test_ingest.py`: uses mocked HTTP (`monkeypatch` on `Session.get`). Covers: an existing partition
  makes no request; 429 then 200 retries and succeeds; Retry-After is honoured; 404 fails fast; the
  write is atomic (no `*.tmp` remains); an empty day writes an empty, schema-correct file.
- `test_train_eval.py`: folds are chronological with 22 folds over the full range; precision@k is
  correct on a toy example; Baseline 1 probabilities are in (0, 1); the calibrator output is monotone;
  the pipeline runs end-to-end on synthetic data in under 30 s.
- `@pytest.mark.network` smoke tests: one day per endpoint returns the expected fields.

---

## 10. Known limitations (state these in the README)

- **Price revisions.** The API serves the latest settlement-run System Price. Lagged price features
  and labels may therefore reflect revisions published after `d`. This is a residual, documented
  leakage channel. If M1 finds any way to see revision history, quantify how often prices change.
- **FUELHH revisions.** If FUELHH rows are re-published, keep the earliest `publishTime` per
  (`startTime`, `fuelType`) with `publishTime ≤ d`. If only the latest version is served, document it.
- DATL is day-ahead only, so the demand forecast is up to about 36 h old at `d`.
- No bank-holiday flag (optional in M8).

---

## 11. Changes from the original proposal

| # | Original | Now | Reason |
|---|---|---|---|
| 1 | Lagged price "completed at or before t−60" | `startTime ≤ t − 120` | The period ending at `t − 60` is published up to 15 min after it ends, so it isn't available at `d` |
| 2 | FUELHH lags at t−90 / t−120 assumed available | Same lags, plus a per-row `publishTime ≤ d` mask; `FUELHH_LAG_MIN` set from measured delays | Availability depends on actual publish delay |
| 3 | WINDFOR treated as half-hourly | Per-vintage hourly→half-hourly interpolation | WINDFOR has hourly points, published up to 8×/day |
| 4 | Ramps implicitly use latest forecasts | All ramp terms use the snapshot at `d` | Avoids mixing vintages from different decision times |
| 5 | "Isotonic / Sigmoid" unspecified | Isotonic primary, sigmoid sensitivity, manual fit on the last 2 training months | `CalibratedClassifierCV` CV assumes exchangeable data |
| 6 | Leakage test perturbs t+1, t+2 | Also perturbs unpublished recent past, injects late vintages, adds positive controls and batch/live parity | A test that can't fail proves nothing |
| 7 | UTC hour only | Adds Europe/London clock-hour encoding | Demand follows clock time across DST |
| 8 | SHAP plots (implied `shap` dependency) | LightGBM `pred_contrib` | Same values, one less dependency |
| 9 | Dependency list | Adds `matplotlib`, `numpy`; `ruff` for dev | Plots and linting |
| 10 | Endpoint params stated as `from`/`to` | Probe-first M1 with documented fallbacks | Elexon endpoints differ in parameter names |

---

## 12. Phase 2 addendum

Where this section conflicts with earlier sections, §12 wins.

### 12.1 Trailing spike threshold (primary target)

- `tau_trailing_t` = 95th percentile (linear interpolation) of `systemSellPrice` over the 1,344 spine
  periods (28 days) ending at `startTime = t − PRICE_LAG_MIN`:
  `P.rolling(1344, min_periods=1000).quantile(0.95).shift(kP)` on the spine-reindexed price series.
  It is known at `d`, so it is stored in `features_spine.parquet` and also used as the feature
  `price_p95_28d` in `FEATURE_COLUMNS`.
- Label (`threshold_mode = "trailing95"`, the primary mode): `y_t = 1[price_t > tau_trailing_t]`. Rows
  with NaN `tau_trailing_t` (about the first 28 days) are dropped from training and evaluation.
- Sensitivity modes: `quantile95` (the §5 training-window percentile, now "legacy") and `fixed200`.
- Baseline 1 under every mode: Laplace-smoothed per-cell rate of that mode's label on the training window.
- Feature history needed for row `t` grows to 28 days + 2 h, so `feature_history_days` and the
  single-row lookback become 30 days.

### 12.2 Evaluation

- Headline metrics are per-month means over the 22 test months, reported next to pooled values:
  PR-AUC, PR-AUC lift (= PR-AUC / that month's positive rate; 1.0 = no skill), Brier skill vs Baseline 1,
  precision@top-5%. Months without a positive are excluded from ranking metrics and counted.
- Paired comparison (`reports/paired_comparison.csv`): per-month PR-AUC difference for lgbm vs every other
  model; mean, months won, and a 95% percentile bootstrap CI of the mean (10,000 resamples of months,
  seed 42).
- Positive rate per month and mode: `reports/positive_rate_by_month.csv` / `.png`.

### 12.3 Models (registry)

`baseline1`, `logreg`, `persist_last`, `persist_max24`, `lgbm_price_only`, `lgbm`, plus ablation
`lgbm_no_ndf` and calibration variants of `lgbm` (raw, sigmoid).

- `persist_last` score = `price_last / τ`, `persist_max24` score = `price_max_24h / τ`, where τ is
  `tau_trailing_t` (trailing95) or the fold's constant threshold. Probabilities come from the §7.1 manual
  isotonic calibration on the fold's last `CAL_MONTHS` training months; nothing else is fitted.
- `lgbm_price_only`: §7 LightGBM and calibration on price-state features (`price_last`, `price_prev`,
  `niv_last`, `price_std_24h`, `price_max_24h`, `price_p95_28d`) plus calendar features.
- `lgbm_no_ndf`: `lgbm` without the §12.4 NDF features.

### 12.4 NDF features

From Elexon dataset NDF (national boundary only), half-hourly delivery, many vintages per day, with the
§4.2 as-of rule (`publishTime ≤ d`, at most `forecast_max_age_h` old) and `__publish_time` audit columns:
`ndf_mw = snap(NDF, t)`, `ndf_age_min`, `ndf_ramp_1h`, `ndf_ramp_3h` (same-snapshot differences),
`residual_load_ndf_mw = ndf_mw − wind_fc_mw`, `wind_penetration_ndf = wind_fc_mw / ndf_mw` (NaN if
`ndf_mw ≤ 0`). DATL features are kept.

### 12.5 Value backtest (`src/value.py`)

A stylised, imbalance-exposed battery, used only on out-of-sample predictions:

- 1 MW / 2 MWh; round-trip efficiency 0.88 (`η_c = η_d = √0.88`); SoC in `[0, E]`, starting at 0. A
  full-power half-hour moves 0.5 MWh at the grid connection: discharge exports 0.5 MWh and removes
  `0.5/η_d` from SoC; charge imports 0.5 MWh and adds `0.5·η_c`. Actions are reduced only to respect SoC
  bounds. All flows settle at `price_t`. Degradation £10/MWh exported (sensitivity 0/10/20). No action
  when `price_t` is missing.
- The action for `t` is fixed at `d` from `p̂_t`, the battery state and slot schedules only.
- Per fold, from the training window (Europe/London clock slots): CHARGE_SLOTS = 4 lowest mean-price
  slots within 22:00–07:00; PEAK_SLOTS = 4 highest within 07:00–22:00.
- Every strategy charges in a CHARGE_SLOT when SoC < E and never discharges there. `fixed_schedule`
  discharges in PEAK_SLOTs. `forecast_<m>` discharges outside CHARGE_SLOTs when `p̂_t ≥ θ`.
  `forecast_with_fallback_<m>` also follows the fixed schedule in a PEAK_SLOT if no alert-driven discharge
  has happened that local day. Oracles replace `p̂_t` with `y_t` (θ = 0.5).
- θ for test month k: the grid value in {0.05, …, 0.90} that maximises total profit over test months
  before k (fresh battery per month); θ = 0.5 when fewer than 3 prior months exist. The main simulation
  runs continuously across all test months.
