# Decisions

Deviations from `docs/SPEC.md` and the reason for each.

| date | decision | reason | spec § |
|---|---|---|---|
| 2026-11-29 | Added `extend-exclude = ["*.md"]` to `[tool.ruff]` in `pyproject.toml` | ruff 0.17 formats Python code blocks inside Markdown, which rewrote `docs/SPEC.md`; the docs must stay verbatim | §2 |
| 2026-11-29 | venv on Python 3.12; resolved versions include pandas 3.1, duckdb 2.0, numpy 2.5 | 3.12 is the newest local interpreter with mature wheels; dependency lower bounds in `pyproject.toml` are unchanged | — |
| 2026-11-29 | All time columns are cast explicitly to `datetime64[ns, UTC]` | pandas 3 infers microsecond resolution by default; SPEC requires ns | §3.5 |
| 2026-11-29 | `FUELHH_LAG_MIN = 120`, not the 90 that the §4.2 rule gives | FUELHH `publishTime` is exactly the period end on every row (zero spread), so it is a nominal stamp. Live, a period is served 0–5 min after it ends, so with L=90 the period ending at `d` is not really available at `d`. 120 keeps a full period of margin | §4.2, §6.3, §6.4 |
| 2026-11-29 | WINDFOR has no `settlementDate`/`settlementPeriod`; DATL value field is `quantity`; DATL delivery day is the UTC day | Confirmed live (DATA_NOTES) | §3.2, §3.4 |
| 2026-11-29 | Publish-time windows are queried as `[day 00:00Z, day 23:59Z]` | `publishDateTimeTo` is inclusive; this stops a vintage at exactly 00:00Z landing in two partitions | §3.5 |
| 2026-11-29 | Prices: keep `PRICE_LAG_MIN = 120` although initial publication is ~18 min after period end (SPEC: ≤ 15) | Row for `t−120` is still out by ≈ `t−72` < `d`. Historical rows are a revised run (~24.7 h after start); no revision history is served | §3.1, §10 |
| 2026-11-29 | Only the columns in `CFG.keep_columns` are stored in raw partitions (plus `_ingested_at`) | The price payload has 22 columns, most unused; SPEC says "keep original column names", which we do for the kept ones | §3.5 |
| 2026-11-29 | The 3-day history lookback applies to every dataset, not only WINDFOR/DATL | Lagged prices (24 h window + 2 h lag) and FUELHH/wind-error features need history before `start` too; costs 6 extra calls | §3.5 |
| 2026-11-29 | Days after today (UTC) are never requested | Nothing is published for them; writing empty files would freeze a future day as "empty" | §3.5 |
| 2026-11-29 | `scripts/run_backfill.py` re-runs the backfill (up to 6 rounds) until 0 days fail | Plan says to re-run until the summary shows 0 failed; this lets it run detached | M5 |
| 2026-11-29 | Forecast as-of lookups ignore vintages older than `forecast_max_age_h = 60` h at `d` | Makes every feature depend only on raw data within 3 days of `t`, so `score_single` on a 3-day window is bit-identical to the batch row. Normal ages are ≤ 4 h (WINDFOR) and ≤ 36 h (DATL) | §4.2, §8.3 |
| 2026-11-29 | Each WINDFOR vintage's half-hourly grid runs from its first hourly point to its last point + 30 min (carried) | The hourly point at `h` covers `[h, h+60)`; nothing before the first point is created | §4.3 |
| 2026-11-29 | Duplicate (publishTime, startTime) forecast rows: stable sort on value, keep last | Deterministic ties regardless of input order | §4.4 |
| 2026-11-29 | `build_features` returns a frame indexed by `t`; the Parquet file stores `t` as a column | Index makes `.loc[t]` lookups and joins simple; on disk it matches SPEC §6.6 | §6.6 |
| 2026-11-29 | Extra audit columns: `*_m60__publish_time`, `*_m180__publish_time` (ramp references) and `fuelhh__publish_time` | The leakage audit then covers every snapshot and the FUELHH mask, not just the two headline forecasts | §4.4, §9.1 |
| 2026-11-29 | `ccgt_share`/`interconnector_mw` use only FUELHH cells with `publishTime ≤ d` (late fuels drop out of the sums) | Treating "late" differently from "absent" would use knowledge that a row will arrive later. In real data all fuels of a period share one publishTime, so this never biases the share | §6.4 |
| 2026-11-29 | `is_weekend` uses the Europe/London weekday | Demand follows the local calendar. `dow_sin/cos` stay on the UTC weekday as SPEC says | §6.5 |
| 2026-11-29 | 24 h price std/max are computed per window (NumPy sliding windows), not with `pandas.rolling` | pandas' online rolling variance depends on where the series starts, which breaks bit-for-bit batch/single parity | §6.4, §9.1 |
| 2026-11-29 | Leakage suite extended: future forecast vintages perturbed, FUELHH positive control, lags pinned to measured publication delays (`price_publish_delay_min = 20`, `fuelhh_publish_delay_min = 5`) | Mutation runs showed tests 2–4 can't catch a lag set too short, because they define "future" from the same config | §9.1 |
| 2026-11-29 | DATL outage days stay NaN; no gap-filling from another dataset | The fallback has only late-published rows. Mixing in NDF (a different demand definition) would put level shifts into one feature; NDF is added as separate features in M8 instead | §3.4, M5 |
| 2026-11-29 | Plots, tables and README writing live in `src/report.py` | Keeps `train_eval.py` under ~600 lines, as CLAUDE.md asks | §2 |
| 2026-11-29 | Added `force_row_wise=True` to `LGBM_PARAMS` | LightGBM docs say `deterministic=True` needs `force_row_wise` or `force_col_wise` to be fully reproducible; no effect on the model | §7 |
| 2026-11-29 | `predictions.parquet` holds both threshold modes, with an extra `threshold_mode` column | One file per run; filter on the column | §8.5 |
| 2026-11-29 | SHAP plot: each fold's own booster explains its own test month (quantile95), pooled | Every row is explained by the model that actually scored it | §8.5 |
| 2026-11-29 | Saved final model = last fold (test 2026-10) core booster plus its calibrator, quantile95 mode | SPEC: "model saved from the final fold"; the booster is the core fit the calibrator was trained on | §8.4 |
| 2026-11-29 | Pooled precision@top-5% = total hits / total flagged, with flags chosen per test month | Matches the per-month alert rule in §8.2 | §8.2 |
| 2026-11-29 | Baseline 1 gives an unseen (half-hour, weekend) cell (0+1)/(0+2) = 0.5; the calibrator returns raw scores if `cal` holds one class | Edge cases only; with ≥ 12 months every cell is seen | §7 |
| 2026-11-29 | `--score-latest` refreshes the last 7 days of raw data (not 3) | Feature history (3 days) plus the forecast age cap needs ~66 h before `t`, and the cache stops at 2026-10-31 | §8.4 |
| 2026-11-29 | Also writes `reports/shap_importance.csv` | The README interpretation quotes the numbers | §8.5 |
| 2026-11-29 | Added `reports/model_final.txt` to `.gitignore` | 1.2 MB and fully reproducible by `python -m src.train_eval`; CLAUDE.md says not to commit large artefacts | §8.5 |
| 2026-11-29 | Phase 2: `features.py` split into `align.py` (spine, settlement mapping, RawTables, vintages, as-of join) and `features.py` (builder, CLI); metrics moved from `train_eval.py` to `metrics.py`. Old import paths still work (re-exports) | Rule 0.9: keep modules under ~600 lines (features was 594 before adding M9/M11) | §2 |
| 2026-11-29 | `feature_history_days` and `single_lookback_days` raised from 3 to 30 | `tau_trailing_t` needs 28 days + 2 h of prices; the single-row window must cover it for bit-exact parity | §12.1 |
