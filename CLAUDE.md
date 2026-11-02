# CLAUDE.md — gb-imbalance-spike-forecast (GB imbalance price spike forecast)

## What this project is

A leak-free binary classifier that predicts, **one hour before delivery**, whether the GB half-hourly
System Price (`systemSellPrice`, £/MWh) for the settlement period starting at UTC time `t` will exceed
the 95th percentile of its training window. It uses the Elexon Insights public API (no API key) and is
evaluated by expanding-window walk-forward validation.

Where things are:

| Document | What it holds | Authority |
|---|---|---|
| `docs/SPEC.md` | Full technical specification: data, timing rules, features, models, metrics, outputs | Source of truth for behaviour |
| `docs/IMPLEMENTATION_PLAN.md` | Ordered milestones M0–M8 with tasks and acceptance criteria | Source of truth for build order |
| `docs/DATA_NOTES.md` | Confirmed live-API facts (you create it in M1) | **Overrides SPEC §3 where they differ** |
| `docs/DECISIONS.md` | Log of every deviation from SPEC and why (you maintain it) | — |

The primary target is `trailing95` (SPEC §12): spike = price above the 95th percentile of the
trailing 28 days, known at decision time.

## Commands

```bash
pip install -e ".[dev]"                                   # Python 3.11+
python -m src.ingest --start 2024-01-01 --end 2026-10-31  # resumable backfill -> data/raw/
python -m src.features                                    # -> data/processed/features_spine.parquet
python -m src.train_eval                                  # walk-forward (all threshold modes) -> reports/
python -m src.train_eval --score-latest                   # score the next deliverable half-hour
python -m src.value                                       # battery value backtest -> reports/value/
python scripts/reproduce.py                               # features -> train_eval -> value from cached raw data
bash scripts/run_job.sh <job> <python args>               # run a long job detached (log + PID in logs/)
pytest                                                    # offline suite (default excludes network)
pytest -m network                                         # opt-in live API smoke tests
ruff check . && ruff format --check .
```

## Non-negotiable invariants (leakage rules)

1. **UTC everywhere.** All timestamps are tz-aware UTC (`datetime64[ns, UTC]`). Join only on UTC
   `startTime`. `Europe/London` is used only to derive calendar features and to map settlement dates.
2. **Decision time `d = t − 60 min`.** A feature row for target `t` may use only:
   - forecast rows (WINDFOR, DATL) with `publishTime ≤ d`, taking the latest such vintage per delivery time;
   - FUELHH rows with `startTime ≤ t − FUELHH_LAG_MIN` **and** `publishTime ≤ d`;
   - system-price rows with `startTime ≤ t − PRICE_LAG_MIN` (default 120 min; there is no trustworthy
     original publish timestamp for prices).
3. **Shift and roll only on the regular spine.** Reindex every series to the full 30-min UTC spine
   before any `.shift()` / `.rolling()`. Never shift a series with gaps.
4. **Threshold `τ` comes from the training window only**, recomputed per fold.
5. **No random splits.** No shuffling, no `KFold`, no `CalibratedClassifierCV(cv=...)`. Walk-forward only.
   Hyperparameters are fixed in `src/config.py`. Never tune on test months.
6. **Never weaken, skip, xfail or delete a test in `tests/test_leakage.py` to make it pass.** If it fails,
   the feature code is wrong. You may add tests.
7. **Default tests are offline.** Use the synthetic fixtures in `tests/conftest.py`. Any test that does
   HTTP must be marked `@pytest.mark.network`.
8. **No tuning on test months.** Every hyperparameter, threshold and strategy parameter is fixed in
   `src/config.py` or chosen by a rule that uses only data before the month being evaluated (fold slot
   schedules from the training window; value-backtest θ from earlier test months only).
9. **Honest reporting.** If a model, feature or strategy doesn't help, say so in the README. Never change
   a rule after seeing test results. A genuine bug is fixed, re-run, and logged with before/after numbers.
10. **Long jobs run detached:** `nohup python -m ... > logs/<job>_<timestamp>.log 2>&1 &` with the PID in
   `logs/<job>.pid`. Never start a second copy of a running job.

## Code conventions

- Package is literally named `src` (so `python -m src.ingest` works). Modules: `src/config.py`,
  `src/ingest.py`, `src/align.py` (spine, vintages, as-of join), `src/features.py`,
  `src/train_eval.py`, `src/metrics.py`, `src/report.py` (tables, plots, README blocks),
  `src/scoring.py` (model bundle, single-row and live scoring), `src/value.py` and
  `src/value_report.py` (battery backtest). README numbers live between generated markers
  (RESULTS, SENSITIVITY, VALUE, LATENCY); never hand-type a result into the README. Add small helper modules only if a module
  passes ~600 lines; record it in `docs/DECISIONS.md`.
- All constants (lags, paths, LightGBM params, seeds, fold dates) live in `src/config.py` as a frozen
  dataclass. No magic numbers in other modules.
- `features.build_features(raw, start, end)` is a **pure function** of in-memory raw tables. No I/O
  inside it. This is what makes the leakage tests possible.
- Type hints on all public functions; docstrings state units (MW, MWh, £/MWh) and time semantics.
- Use `logging`, not `print` (CLI end-of-run summaries may print).
- Seeds fixed at 42; LightGBM `deterministic=True`, `n_jobs` from config.
- Parquet via pyarrow; DuckDB for reading partitioned raw data and for the as-of joins.
- Dependencies are pinned in `pyproject.toml`. Don't add new ones without a line in `docs/DECISIONS.md`.

## Workflow rules

- Build milestone by milestone in `docs/IMPLEMENTATION_PLAN.md`. After each one, run `pytest` and
  `ruff`, tick its checkboxes, and commit with a message like `M3: causal feature builder`.
- If the live API differs from SPEC (field names, parameters, resolution, publish delays), record the
  fact in `docs/DATA_NOTES.md`, adapt the code, and move on. Never guess silently.
- The full backfill takes ~20–40 min. Run it in the background or in chunks; it is resumable.
- Don't commit `data/`, `reports/*.parquet` or large artefacts (see `.gitignore`).
- Report results honestly. If LightGBM doesn't beat the baselines, say so in the README.
