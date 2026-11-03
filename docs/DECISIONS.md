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
