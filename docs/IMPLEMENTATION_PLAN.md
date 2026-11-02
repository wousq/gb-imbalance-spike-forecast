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
