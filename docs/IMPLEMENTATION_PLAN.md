# IMPLEMENTATION PLAN

Build in order. Each milestone ends with `pytest` green, `ruff` clean, its checkboxes ticked, and a
commit. Spec references (§) point to `docs/SPEC.md`.

---

## M0 — Scaffold

Already created in Step 0: `CLAUDE.md`, `README.md` (stub), `pyproject.toml`, `.gitignore`,
`docs/SPEC.md`, `docs/IMPLEMENTATION_PLAN.md`. Don't recreate them.

- [x] `git init` if this is not already a git repo. Create the rest of the SPEC §2 layout, including `data/raw/`, `data/processed/` and
      `reports/` with `.gitkeep` files.
- [x] Create a venv and check that `pip install -e ".[dev]"` works.
- [x] `src/__init__.py`, plus `src/config.py` with a frozen `Config` dataclass holding every constant
      from SPEC §3.5, §4.2, §5, §7 and §8.1, the `FEATURE_COLUMNS` list, paths, and a `CFG` singleton.
- [x] Empty `docs/DECISIONS.md` with a header and a table: date | decision | reason | spec §.
- [x] A trivial test imports every module.

**Done when:** `pip install -e ".[dev]" && pytest && ruff check .` passes.

## M1 — Live API probe (do this before writing parsers)

- [x] Write a throwaway script `scripts/probe_api.py`. For each of the 4 datasets, call the primary
      endpoint (SPEC §3) for **2025-03-30** (clock change) and **2025-06-15**. On 4xx or an empty
      result, try the documented fallback.
- [x] Save trimmed samples (≤ 50 records each) to `tests/fixtures/samples/{dataset}_{date}.json`.
- [x] Create `docs/DATA_NOTES.md` recording, per dataset: the working URL and parameter names, the max
      range per call if there is an error for large ranges, the exact field names and dtypes, the
      delivery resolution (hourly or half-hourly), vintages per day and their publish times, rows per
      day (check 46 on 2025-03-30), and how revisions appear.
- [x] Measure the FUELHH `publishTime − (startTime + 30 min)` distribution over at least 7 days.
      Set `FUELHH_LAG_MIN` with the SPEC §4.2 rule and record it.
- [x] Check whether the system-price payload carries any publish or creation timestamp, and what it
      represents. If a reliable first-publication time exists, note it, but keep the structural
      `PRICE_LAG_MIN` rule.
- [x] Update `src/config.py` with the confirmed endpoints, parameter names and lags. Log any SPEC
      deviation in `DECISIONS.md`.

**Done when:** `DATA_NOTES.md` answers every question above, and a `@pytest.mark.network` smoke test
per endpoint passes with `pytest -m network`.

## M2 — Ingestion (`src/ingest.py`)

- [x] `ElexonClient` with session, pacing, retry/backoff and `Retry-After` handling (SPEC §3.5).
- [x] One fetcher per dataset returning a normalised DataFrame (UTC datetimes, float64 values,
      `_ingested_at`).
- [x] Partition writer: atomic `.tmp` → `os.replace`, empty-day files, skip-if-exists, re-fetch of
      today and yesterday, `--force`.
- [x] `load_raw(dataset, start, end) -> DataFrame` reads partitions with DuckDB `read_parquet(glob)`.
      Everything else uses this.
- [x] CLI per SPEC §3.5, with an end-of-run summary.
- [x] `tests/test_ingest.py` per SPEC §9.2, using mocked HTTP only.
- [x] Run a short real backfill (`--start 2025-03-28 --end 2025-04-02`) and check the row counts
      against `DATA_NOTES.md`.

**Done when:** the tests pass. Re-running the short backfill makes 0 HTTP calls for past days (log
shows all skipped). Killing it mid-run and restarting resumes cleanly.

## M3 — Spine and raw alignment (`src/features.py`, part 1)

- [x] `make_spine(start, end)` per SPEC §4.1, plus a helper mapping UTC ↔ (local settlement date, SP).
- [x] `RawTables` dataclass: `prices`, `windfor`, `fuelhh`, `datl`.
- [x] `upsample_vintages(fc)`: per-vintage hourly→half-hourly interpolation (SPEC §4.3). No-op if
      already half-hourly.
- [x] `asof_snapshot(fc, requests_df)`: the DuckDB ASOF join (SPEC §4.4) returning value plus
      `__publish_time`.
- [x] `tests/conftest.py`: the synthetic raw-table generator (SPEC §9).
- [x] `tests/test_spine.py` per SPEC §9.2.
- [x] Unit tests for `upsample_vintages` (no cross-vintage mixing) and `asof_snapshot` (picks the
      latest `publishTime ≤ d`; returns NaN when nothing qualifies; ties are deterministic).

**Done when:** the spine and as-of tests pass, including both clock-change days.

## M4 — Causal feature builder (`src/features.py`, part 2)

- [x] `build_features(raw, start, end, cfg=CFG) -> DataFrame`: a pure function implementing every
      feature in SPEC §6.1–6.5 with exactly those names. It internally loads `start − 3 days` of
      history from `raw` for lags and rolling windows, and returns only rows in `[start, end)`.
- [x] FUELHH: pivot to wide (`startTime` × `fuelType`), carrying the per-row `publishTime`. Reindex to
      the spine, shift by `kF`, then mask rows where the shifted `publishTime > d`.
- [x] `err(s)` uses `pre_fc(s)` from the vintage available at `s − 60m` (SPEC §6.3).
- [x] `score_single(t, raw, ...)` feature path: calls `build_features(raw_window, t, t + 30m)`, so
      batch and single-row share one code path.
- [x] **`tests/test_leakage.py`: all 6 tests from SPEC §9.1.** Write them before finishing the
      feature code and watch them fail, then pass.
- [x] CLI `python -m src.features [--start --end]` (defaults from config): loads raw via `load_raw`,
      writes `features_spine.parquet` and `dq_report.json` (SPEC §6.6).

**Done when:** all leakage tests pass. On the short real backfill, `dq_report.json` shows null rates
under 5% for core features (excluding the first lookback day). Record any exceptions in
`DATA_NOTES.md`.

## M5 — Full backfill

- [x] `python -m src.ingest --start 2024-01-01 --end 2026-10-31`, run in the background and chunked if
      needed. Re-run until the summary reports 0 failed.
- [x] `python -m src.features` over the full range.
- [x] Review `dq_report.json`: spine ≈ 49,600 rows, price coverage over 99%, forecast age p95 under 24 h
      for WINDFOR and under 48 h for DATL. Investigate and document gaps (e.g. API outages) in
      `DATA_NOTES.md`.

**Done when:** the processed table exists and the data-quality findings are recorded.

## M6 — Models and walk-forward (`src/train_eval.py`)

- [x] `make_folds(cfg)`: 22 expanding monthly folds (SPEC §8.1), with assertions.
- [x] `label(price, tau)` and per-fold `tau` (SPEC §5). Both threshold modes: `quantile95` and `fixed200`.
- [x] Baseline 1, Baseline 2 and LightGBM with core/cal split and manual isotonic + sigmoid
      calibration (SPEC §7).
- [x] All metrics (SPEC §8.2), per fold and pooled.
- [x] Every artefact in SPEC §8.5, including the plots and `predictions.parquet`.
- [x] Latency benchmark (SPEC §8.3).
- [x] Save the final-fold model and calibrator. Implement `--score-latest` (SPEC §8.4).
- [x] `tests/test_train_eval.py` per SPEC §9.2, including leakage test 6 (threshold isolation), if it
      isn't already in `test_leakage.py`.
- [x] CLI `python -m src.train_eval [--threshold-mode quantile95|fixed200|both] [--score-latest]`,
      default `both`.

**Done when:** a full run completes, every artefact exists, and the pooled metrics table prints.

## M7 — README and results

- [x] `README.md` sections: overview (1 paragraph), architecture (a mermaid diagram:
      ingest → raw Parquet → as-of features → walk-forward → reports), the leakage guarantees (the
      §4.2 rules plus the tests that prove them), how to run (the commands from CLAUDE.md), the results
      table (auto-generated between the markers), embedded plots (reliability, PR curves, PR-AUC by
      fold, SHAP importance), latency, limitations (SPEC §10), and the data licence/attribution line
      for Elexon.
- [x] A short, honest interpretation: does LightGBM beat both baselines on PR-AUC and Brier skill?
      Which features dominate? Which months fail?

**Done when:** a fresh clone can follow the README end to end. `pytest` green, `ruff` clean.

## M8 — Optional extensions (only after M7; each one is a separate commit and must keep the leakage tests green)

- [ ] NDF/TSDF intraday demand forecasts as extra features (SPEC §3.4).
- [ ] GB bank-holiday flag (pure function of the date; `holidays` dependency logged in DECISIONS).
- [ ] Rolling 7-day spike count at the fixed £200 threshold (lagged by `PRICE_LAG_MIN`).
- [ ] An ablation table: LightGBM without price-state features, to show how much signal comes from
      the forecast-error and ramp features alone.

---

# Phase 2 (M9–M13)

Auto-mode rules: no questions; choose the option most conservative about leakage and simplest to
implement, and log it in DECISIONS.md. Write `docs/BLOCKED.md` only if a required step can't be done
leak-free with the available data. Long jobs run detached with logs in `logs/` and a PID file. No tuning
on test months. Report results honestly. Snapshot `reports/` to `reports/v1_baseline/` before M9's re-run.
SPEC §12 has the definitions.

## M9 — Trailing spike threshold and honest evaluation

- [x] `tau_trailing_t`: 95th percentile of `P` over the 1,344 periods ending at `t − PRICE_LAG_MIN`
      (`P.rolling(1344, min_periods=1000).quantile(0.95).shift(kP)`), stored in the feature table and also
      used as the feature `price_p95_28d` (in `FEATURE_COLUMNS`).
- [x] Threshold modes `("trailing95", "quantile95", "fixed200")` with primary `trailing95`; label
      `y = price_t > tau_trailing_t`; rows with NaN `tau_trailing_t` dropped from train and test.
      Baseline 1 under trailing95 is the smoothed per-cell rate of that label.
- [x] Leakage tests: `tau_trailing_t` is invariant to prices after `t − PRICE_LAG_MIN`; positive control
      (an in-window price set to 10× the window max changes it); perturbing `price_t` changes only `y_t`.
      Confirm the tests fail against a deliberately leaky variant, then delete the variant.
- [x] Headline metrics are per-month means (PR-AUC, PR-AUC lift, Brier skill, precision@top-5%) next to
      pooled values. `reports/paired_comparison.csv`: per-month PR-AUC differences, months won, 95%
      bootstrap CI (10,000 resamples over months, seed 42).
- [x] `reports/positive_rate_by_month.csv` and `.png` for every mode; log whether at least 18/22
      trailing95 months have a positive rate of 1–15%.
- [x] Snapshot `reports/` → `reports/v1_baseline/` (text and PNG). Re-run the walk-forward, detached.

**Done when:** new leakage tests pass (and failed on the leaky variant); trailing95 results exist; README
shows per-month and pooled metrics with trailing95 as primary.

## M10 — Persistence baselines and price-only ablation

- [x] `persist_last` = `price_last / τ`, `persist_max24` = `price_max_24h / τ` (τ of the current mode),
      isotonic-calibrated on the fold's last `CAL_MONTHS` training months.
- [x] `lgbm_price_only`: LightGBM on price-state plus calendar features, same params and calibration.
- [x] New models in `predictions.parquet`, `metrics_by_fold.csv`, the paired comparison and the
      reliability plots.
- [x] Tests: persistence scores come only from the feature frame; isotonic output is monotone; the
      registry has baseline1, logreg, persist_last, persist_max24, lgbm_price_only, lgbm.

**Done when:** the re-run includes the new models and the README answers "Does it beat persistence?"
with paired numbers.

## M11 — National Demand Forecast (NDF) features

- [x] Probe NDF (M1 method); record fields, boundary, resolution, vintages, publish delay and late
      copies in DATA_NOTES "NDF"; save a sample; add a network smoke test.
- [x] Ingest `ndf` partitioned by publish date; backfill 2024-01-01 → 2026-10-31 detached until 0 failed.
- [x] Features at `d`: `ndf_mw`, `ndf_age_min`, `ndf_ramp_1h`, `ndf_ramp_3h`, `residual_load_ndf_mw`,
      `wind_penetration_ndf`, with `__publish_time` audit columns. Keep DATL features.
- [x] Leakage tests cover NDF: audit, late-vintage injection at `t − 59 min`, positive control at `t − 61 min`.
- [x] dq_report: `ndf_mw` null rate < 2% after the first lookback day, or gaps documented.
- [x] Re-run walk-forward with an ablation `lgbm_no_ndf`.

**Done when:** NDF features are in the matrix, leakage tests cover NDF, and the README states the
paired per-month PR-AUC effect of NDF.

## M12 — Battery value backtest (`src/value.py`)

- [x] `BATTERY_*` config: 1 MW / 2 MWh, round-trip efficiency 0.88, degradation £10/MWh exported
      (sensitivity 0, 10, 20); settles at `price_t`; actions fixed at `d`.
- [x] Per-fold CHARGE_SLOTS (4 cheapest local slots, 22:00–07:00) and PEAK_SLOTS (4 dearest, 07:00–22:00)
      from the training window → `reports/value/slots_by_fold.csv`.
- [x] Strategies: fixed_schedule; forecast_<m> and forecast_with_fallback_<m> for m ∈ {lgbm, logreg,
      persist_max24}; perfect_spike_forecast and perfect_spike_with_fallback (oracle).
- [x] Causal θ per (strategy, month) from prior test months (grid 0.05–0.90; θ = 0.5 with < 3 prior
      months) → `theta_by_month.csv`; main simulation continuous across 22 months.
- [x] Outputs: strategy_summary.csv, monthly_profit.csv, cumulative_profit.png, theta_sensitivity.png
      (diagnostic), value_summary.md → README between `<!-- VALUE:START -->` / `<!-- VALUE:END -->`.
- [x] `tests/test_value.py`: SoC bounds and energy accounting, causality, θ causality, oracle dominance
      and a hand-computed fixed schedule, slot causality, no discharge in CHARGE_SLOTs.

**Done when:** `python -m src.value` runs, tests pass, artefacts exist, README has "What is the forecast
worth?" with caveats.

## M13 — Final README and polish

- [x] README restructured (pitch, trust, architecture, results, value, sensitivity, limitations, how to
      run, attribution); every number generated from or quoted exactly from `reports/`.
- [x] Reproducibility: features → train_eval → value from cached raw data, detached; README numbers
      regenerate unchanged.
- [x] Housekeeping: CLAUDE.md, plan fully ticked, DECISIONS complete, .gitignore (logs/, binaries),
      ruff clean, dead code and leaky variants removed.
