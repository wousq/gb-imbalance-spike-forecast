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
