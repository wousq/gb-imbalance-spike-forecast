"""Seeded synthetic raw tables (45 days spanning the 2025-03-30 clock change) for offline tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features import RawTables, make_spine, utc_to_settlement

SYN_START = "2025-02-20"
SYN_DAYS = 45
WINDFOR_HOURS = (3, 5, 8, 10, 12, 16, 19, 23)
FUELS = ("WIND", "CCGT", "NUCLEAR", "BIOMASS", "INTFR", "INTNED")
NS = "datetime64[ns, UTC]"


def make_synthetic_raw(seed: int = 7, start: str = SYN_START, days: int = SYN_DAYS) -> RawTables:
    """Seeded synthetic :class:`RawTables` covering ``days`` UTC days from ``start``."""
    rng = np.random.default_rng(seed)
    spine = make_spine(start, pd.Timestamp(start) + pd.Timedelta(days=days - 1))
    n = len(spine)
    hours = np.asarray(spine.hour + spine.minute / 60, dtype=float)
    now = pd.Timestamp("2026-11-29", tz="UTC")

    # true wind (MW) and demand (MW) paths on the spine
    wind = 9000 + 4000 * np.sin(np.arange(n) / 37.0) + rng.normal(0, 300, n).cumsum() / 5
    wind = np.clip(wind, 300, None)
    demand = 27000 + 6000 * np.sin((hours - 7) / 24 * 2 * np.pi) + rng.normal(0, 400, n)

    # prices (GBP/MWh): tight when residual load is high, plus random spikes
    resid = demand - wind
    price = 60 + 0.004 * (resid - resid.mean()) + rng.normal(0, 12, n)
    spikes = rng.random(n) < 0.05
    price[spikes] += rng.uniform(150, 600, spikes.sum())
    sp = utc_to_settlement(spine)
    prices = pd.DataFrame(
        {
            "settlementDate": sp["settlementDate"].to_numpy(),
            "settlementPeriod": sp["settlementPeriod"].to_numpy().astype("int64"),
            "startTime": spine,
            "createdDateTime": spine + pd.Timedelta(hours=24, minutes=45),
            "systemSellPrice": price,
            "systemBuyPrice": price,
            "netImbalanceVolume": rng.normal(0, 300, n),
        }
    )
    # drop a few rows (by time) to exercise the regular-spine reindex
    gaps = [spine[100], spine[101], pd.Timestamp("2025-04-01 08:00", tz="UTC")]
    prices = prices[~prices["startTime"].isin(gaps)].reset_index(drop=True)

    wind_s = pd.Series(wind, index=spine)
    demand_s = pd.Series(demand, index=spine)

    # WINDFOR: hourly vintages
    rows = []
    for day in pd.date_range(start, periods=days, freq="D", tz="UTC"):
        for h in WINDFOR_HOURS:
            pub = day + pd.Timedelta(hours=h, minutes=30)
            pts = pd.date_range(pub.floor("h") - pd.Timedelta(hours=6), periods=67, freq="h")
            truth = wind_s.reindex(pts).interpolate(limit_direction="both").to_numpy()
            noise = rng.normal(0, 600, len(pts))
            rows.append(
                pd.DataFrame(
                    {"publishTime": pub, "startTime": pts, "generation": np.round(truth + noise)}
                )
            )
    windfor = pd.concat(rows, ignore_index=True)

    # DATL: daily vintage covering the next UTC day
    rows = []
    for day in pd.date_range(start, periods=days, freq="D", tz="UTC"):
        pub = day + pd.Timedelta(hours=12, seconds=6)
        pts = pd.date_range(day + pd.Timedelta(days=1), periods=48, freq="30min")
        truth = demand_s.reindex(pts).to_numpy()
        truth = np.where(np.isnan(truth), 27000.0, truth)
        q = np.round(truth + rng.normal(0, 500, len(pts)))
        spd = utc_to_settlement(pd.DatetimeIndex(pts))
        rows.append(
            pd.DataFrame(
                {
                    "publishTime": pub,
                    "startTime": pts,
                    "settlementDate": spd["settlementDate"].to_numpy(),
                    "settlementPeriod": spd["settlementPeriod"].to_numpy().astype("int64"),
                    "documentRevisionNumber": np.int64(1),
                    "quantity": q,
                }
            )
        )
    datl = pd.concat(rows, ignore_index=True)

    # FUELHH
    base = {"CCGT": 8000, "NUCLEAR": 4500, "BIOMASS": 2000, "INTFR": 1500, "INTNED": -400}
    rows = []
    for fuel in FUELS:
        gen = wind if fuel == "WIND" else base[fuel] + rng.normal(0, 300, n)
        delay = rng.uniform(0, 8, n)
        late = rng.random(n) < 0.03
        delay[late] = rng.uniform(40, 120, late.sum())
        rows.append(
            pd.DataFrame(
                {
                    "publishTime": spine
                    + pd.Timedelta(minutes=30)
                    + pd.to_timedelta(delay, unit="min"),
                    "startTime": spine,
                    "settlementDate": sp["settlementDate"].to_numpy(),
                    "settlementPeriod": sp["settlementPeriod"].to_numpy().astype("int64"),
                    "fuelType": fuel,
                    "generation": np.round(gen),
                }
            )
        )
    fuelhh = pd.concat(rows, ignore_index=True)

    # NDF: 48 half-hourly vintages per day (published hh:16 / hh:46), each covering the next
    # half-hour to 04:00 the following day; plus one day of non-national rows ("B7") with absurd
    # values that the boundary filter must drop.
    # pandas 3 date_range defaults to microseconds; pin ns because .asi8 arithmetic follows
    pubs = pd.date_range(start, periods=days * 48, freq="30min", tz="UTC").as_unit("ns")
    pubs = pubs + pd.Timedelta(minutes=16)
    firsts = pubs.ceil("30min")
    lasts = pubs.floor("D") + pd.Timedelta(days=1, hours=4)
    counts = ((lasts - firsts) // pd.Timedelta("30min")).astype("int64") + 1
    rep = np.asarray(counts)
    st = np.repeat(firsts.asi8, rep) + np.concatenate([np.arange(k) for k in rep]) * 1_800 * 10**9
    st = pd.DatetimeIndex(st).tz_localize("UTC")
    truth = demand_s.reindex(st).to_numpy()
    truth = np.where(np.isnan(truth), 25000.0, truth) * 0.9
    ndf = pd.DataFrame(
        {
            "publishTime": np.repeat(pubs.asi8, rep),
            "startTime": st,
            "boundary": "N",
            "demand": np.round(truth + rng.normal(0, 300, len(st))),
        }
    )
    ndf["publishTime"] = pd.DatetimeIndex(ndf["publishTime"]).tz_localize("UTC")
    sp_n = utc_to_settlement(pd.DatetimeIndex(ndf["startTime"]))
    ndf["settlementDate"] = sp_n["settlementDate"].to_numpy()
    ndf["settlementPeriod"] = sp_n["settlementPeriod"].to_numpy().astype("int64")
    other = ndf[ndf["publishTime"].dt.date == pd.Timestamp("2025-03-31").date()].copy()
    other["boundary"], other["demand"] = "B7", 7.77e6
    ndf = pd.concat([ndf, other], ignore_index=True)

    def finish(df: pd.DataFrame, time_cols: tuple[str, ...]) -> pd.DataFrame:
        """Cast time columns to ns UTC, values to float64, add _ingested_at."""
        for c in time_cols:
            df[c] = pd.to_datetime(df[c], utc=True).astype(NS)
        for c in df.columns:
            if df[c].dtype.kind in "if" and c not in ("settlementPeriod", "documentRevisionNumber"):
                df[c] = df[c].astype("float64")
        df["_ingested_at"] = pd.Series(now, index=df.index).astype(NS)
        return df

    return RawTables(
        prices=finish(prices, ("startTime", "createdDateTime")),
        windfor=finish(windfor, ("publishTime", "startTime")),
        fuelhh=finish(fuelhh, ("publishTime", "startTime")),
        datl=finish(datl, ("publishTime", "startTime")),
        ndf=finish(ndf, ("publishTime", "startTime")),
    )


@pytest.fixture(scope="session")
def raw_session() -> RawTables:
    """Build the synthetic raw tables once per session."""
    return make_synthetic_raw()


@pytest.fixture
def raw(raw_session: RawTables) -> RawTables:
    """Fresh copies so tests can mutate freely."""
    return RawTables(
        prices=raw_session.prices.copy(),
        windfor=raw_session.windfor.copy(),
        fuelhh=raw_session.fuelhh.copy(),
        datl=raw_session.datl.copy(),
        ndf=raw_session.ndf.copy(),
    )
