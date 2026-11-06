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
