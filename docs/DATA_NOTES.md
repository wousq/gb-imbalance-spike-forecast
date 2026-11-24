# DATA NOTES — confirmed live-API facts

Probed on 2026-11-29 with `scripts/probe_api.py` (plus two ad-hoc checks of the same endpoints).
This file overrides SPEC §3 where they differ. Base URL `https://data.elexon.co.uk/bmrs/api/v1`,
no key, `format=json`. Every endpoint returns `{"data": [...]}` (prices also carry `metadata`).

## Common

- All range endpoints reject ranges over **7 days inclusive** with HTTP 400
  (`"The date range between ... inclusive must not exceed 7 days"`). We fetch one day per call anyway.
- History reaches back past 2024-01-01 for all four datasets.
- Timestamps are ISO-8601 strings with `Z`. Values are JSON ints or floats; we cast to float64.
- Samples (≤ 50 records) are in `tests/fixtures/samples/{dataset}_{date}.json` for 2025-03-30 and 2025-06-15.

## System prices (`prices`)

- **URL:** `GET /balancing/settlement/system-prices/{settlementDate}` — works as in SPEC.
  Per-period variant `/{settlementDate}/{period}` also exists. `/datasets/DISEBSP` is 404.
- **Fields (22):** `settlementDate` (str), `settlementPeriod` (int), `startTime` (str, UTC),
  `createdDateTime` (str, UTC), `systemSellPrice`, `systemBuyPrice`, `netImbalanceVolume` (float), plus
  `bsadDefaulted` (bool), `priceDerivationCode` (str), `reserveScarcityPrice`, adjustment and
  accepted-volume fields (float; `totalSystemTaggedAdjustmentSellVolume` can be null).
- **Rows per day:** 46 on 2025-03-30, 48 on 2025-06-15, 50 on 2025-10-26. `systemSellPrice == systemBuyPrice` on every row checked.
- **`createdDateTime`:** for today's periods it is about **start + 48 min** (≈ 18 min after the period
  ends), e.g. SP for 11:30Z created 12:18:24Z. That is the initial publication. About **24.7 h after
  start** the row is replaced with a later run: every historical row we looked at has
  `createdDateTime − startTime` ≈ 1 day 00:44–00:46 (one 2025-06-15 period showed +24h45m on a
  per-period call). So:
  - **Revisions do happen and the API keeps only the latest value.** There is no endpoint with
    earlier versions, so the size of revisions can't be measured from history.
  - Initial publication takes ~18 min after period end, not "up to 15". `PRICE_LAG_MIN = 120` still
    holds: the row for `t − 120` ends at `t − 90` and is out by about `t − 72`, before `d = t − 60`.
    `PRICE_LAG_MIN = 90` would not work (`t − 90` period ends `t − 60`, published ≈ `t − 42`).
  - `createdDateTime` is stored as metadata only, never as an availability time.

## WINDFOR (`windfor`)

- **URL:** `GET /datasets/WINDFOR?publishDateTimeFrom=YYYY-MM-DDTHH:MMZ&publishDateTimeTo=...` — works.
  Both bounds are **inclusive** (03:30–05:30 returned both vintages). Fallback not needed.
  We query `[day 00:00Z, day 23:59Z]` so a vintage never lands in two partitions.
- **Fields:** `dataset`, `publishTime`, `startTime`, `generation` (int, MW). **No `settlementDate` or
  `settlementPeriod`** (SPEC listed them).
- **Resolution:** **hourly** (`startTime` minute is always 0). Upsampled per vintage (SPEC §4.3).
- **Vintages:** 8 per day. On 2025-03-30 and 2025-06-15 they were at 03:30, 05:30, 08:30, 10:30, 12:30,
  16:30, 19:30, 23:30 UTC. On 2026-11-29 (GMT) they were at 02:30, 04:30, 07:30, 09:30, 11:30 UTC, …,
  so the schedule moves around; we never assume it.
- **Horizon:** each vintage spans ~72–73 hourly points from about 6–7 h *before* its publish time to about
  D+2 20:00Z. Points with `startTime < publishTime` are harmless: availability depends only on
  `publishTime ≤ d`, whatever the delivery time.
- **Revisions:** none visible; each vintage is an independent row set keyed by `publishTime`.

## FUELHH (`fuelhh`)

- **URL:** `GET /datasets/FUELHH?settlementDateFrom=YYYY-MM-DD&settlementDateTo=YYYY-MM-DD` — works.
- **Fields:** `dataset`, `publishTime`, `startTime`, `settlementDate`, `settlementPeriod`, `fuelType`,
  `generation` (int, MW).
- **Fuel types (2025):** BIOMASS, CCGT, COAL, INTELEC, INTEW, INTFR, INTGRNL, INTIFA2, INTIRL, INTNED,
  INTNEM, INTNSL, INTVKL, NPSHYD, NUCLEAR, OCGT, OIL, OTHER, PS, WIND (20). 2024-01-01 has 19 (an INT
  link is missing early on). Interconnectors are detected by the `INT` prefix.
- **Rows per day:** 46 × 20 on 2025-03-30, 48 × 20 on 2025-06-15, 50 periods on 2025-10-26.
- **Publish delay:** over 2025-06-01 → 2025-06-14 (13,440 rows), `publishTime − (startTime + 30 min)` is
  **exactly 0 for every row**, so `publishTime` is the nominal period end, not an observed release
  time. Live check at 12:34:59Z: the period 12:00–12:30Z was already served, so real release takes
  0–5 min after period end.
- **`FUELHH_LAG_MIN`:** the SPEC §4.2 rule gives 90 (100% of rows have `publishTime ≤ startTime + 30`).
  But with L = 90 the period used ends exactly at `d` and is really released a few minutes *after*
  `d`. We therefore set **`FUELHH_LAG_MIN = 120`** (period ends `d − 30`). See DECISIONS.md.
  The per-row `publishTime ≤ d` mask is still enforced.
- **Revisions:** no duplicate (`startTime`, `fuelType`) rows; only one version is served.

## DATL (`datl`)

- **URL:** `GET /datasets/DATL?publishDateTimeFrom=...&publishDateTimeTo=...` — works. Fallback not needed.
- **Fields:** `dataset`, `documentId`, `documentRevisionNumber` (int), `publishTime`, `startTime`,
  `settlementDate`, `settlementPeriod`, `quantity` (float, MW). Value field is **`quantity`**.
- **Resolution:** half-hourly (minutes 0 and 30).
- **Vintages:** one per day at ~12:00:06Z, covering the next **UTC** day 00:00Z–23:30Z (48 rows, also on
  clock-change days because the delivery day is in UTC). At decision time the usable vintage is 12–36 h old.
- **Revisions:** `documentRevisionNumber` was 1 for every vintage checked (2025-06-01 → 06-06).

## Short real backfill check (2025-03-28 → 2025-04-02, M4)

- 288 spine rows, price coverage 100%, every core feature 0% null.
- Forecast age at `d`: WINDFOR p50 90 min, p95 210 min, max 270 min; DATL p50 22.7 h, p95 33.5 h, max 34.5 h.
- FUELHH publish delay (nominal): exactly 0 min on all 5,760 rows. Price period counts as expected (46 on 2025-03-30).

## Full backfill and data quality (M5, 2024-01-01 → 2026-10-31)

Backfill: 4,116 HTTP requests (≈ 12 min at the 0.15 s pacing), 0 failed in round 1. Features build in ~5 s.

| check | result | target |
|---|---|---|
| spine length | 49,680 (1,035 days × 48) | ≈ 49,600 |
| price coverage | 100% (0 spine rows without a price) | > 99% |
| price days with an unexpected period count | none (46/50 on every clock-change day) | — |
| WINDFOR age at `d` | p50 90 min, p95 930 min (15.5 h), max 21 h | p95 < 24 h |
| DATL age at `d` | p50 22.5 h, p95 33.5 h, max 37.5 h | p95 < 48 h |

**DATL outages (the main gap).** 120 of 1,038 publish days return no DATL rows:
2026-01-01 → 2026-03-13 (72 days), 2026-04-30 → 2026-05-19 (20 days), and 28 scattered single days or pairs.
The fallback `/forecast/demand/total/day-ahead` either returns nothing for those days or returns rows
stamped with a much later `publishTime` (e.g. delivery 2026-02-01 → published 2026-03-15; delivery
2025-08-10 → published 2025-09-15). Those were backfilled after the fact, so they were **not available at
decision time** and the as-of rule rightly ignores them. Each DATL vintage covers only the next UTC day, so a
missing vintage means no demand forecast for that day: `demand_fc_mw` (and penetration, residual load, demand
ramps and age) is **NaN on 11.6% of spine rows**, including most of the 2026-01 → 2026-03 and 2026-05 test months.
LightGBM handles the NaNs natively; logistic regression median-imputes them. NDF (published every 30 min, no gap
in Feb 2026) is the natural fix and is the M8 extension.

**WINDFOR schedule change.** Until late Oct 2024 each vintage published on day D covers delivery from
**D 21:00Z** to D+2 21:00Z (49 hourly points). Delivery times during day D are therefore covered only by the
previous day's vintages, so forecast age at `d` is often 12–20 h; that's why p95 is 15.5 h. From about
2024-10-20 vintages start ~6 h before their publish time (73 points), and age falls to ≤ 4.5 h.
7 days have 7 vintages instead of 8.

**FUELHH late rows.** 1,819 rows (92 periods) have a publishTime 1–204 min after period end (otherwise exactly
0). The `publishTime ≤ d` mask blanks them: FUELHH-derived features are 0.08–0.14% null.

Other core features are 0% null.

## NDF (M11, probed 2026-11-29 with `scripts/probe_ndf.py`)

- **URL:** `GET /datasets/NDF?publishDateTimeFrom=YYYY-MM-DDT00:00Z&publishDateTimeTo=YYYY-MM-DDT23:59Z`
  works (primary); 7-day range cap like the other datasets. Fallbacks not needed
  (`/forecast/demand/day-ahead/history?publishTime=` returns one vintage; `/evolution` needs settlement params).
- **Fields:** `dataset`, `demand` (int, MW), `publishTime`, `startTime`, `settlementDate`, `settlementPeriod`,
  `boundary`. The value field is **`demand`**. `boundary` is always `"N"` (national) in every row fetched
  (2,921,158 rows); we still filter on `"N"`.
- **Resolution:** half-hourly delivery (minutes 0 and 30), so per-vintage upsampling is a no-op.
- **Vintages:** a new vintage every 30 min, normally published at hh:15–18 and hh:45–48 UTC. Each covers
  the next half-hour (first delivery ≈ 13 min after publish) through 03:30–04:30Z of the next day (≈ 27 h).
  Over the backfill: 1,013 of 1,038 publish days have exactly 48 vintages (8 have 46, 13 have 47, 4 have
  49–50); 496 vintages (~1%) were published off the usual minute, up to ~40 min late; 24 gaps between
  consecutive vintages exceed 60 min (max 270 min).
- **Late copies / revisions:** no duplicate (publishTime, startTime) rows, and no bulk re-uploads with a
  much later publishTime (unlike the DATL fallback). 553 rows have `publishTime > startTime` (delayed
  vintages that include an already-started half-hour); the as-of rule ignores them for any `d` before
  their publish time.
- **At decision time:** NDF age at `d` is p50 14 min, p95 15 min, max 285 min; `ndf_mw` is **0% null** across
  the full spine, including the DATL outage 2026-01-01 → 2026-03-13 (where DATL is 98.6% null).
- Backfill: 1,029 days fetched (plus 9 cached from the short run), 0 empty, 0 failed in round 1.
