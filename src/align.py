"""UTC spine, settlement-period mapping, forecast vintages and the DuckDB as-of join (SPEC §4)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import duckdb
import numpy as np
import pandas as pd

from src.config import CFG, Config

NS_UTC = "datetime64[ns, UTC]"


# ---------------------------------------------------------------------------------------------
# Spine and settlement-period mapping
# ---------------------------------------------------------------------------------------------


def _ts(x: object) -> pd.Timestamp:
    """Return ``x`` as a tz-aware UTC Timestamp."""
    ts = pd.Timestamp(x)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def make_spine(start: object, end: object, cfg: Config = CFG) -> pd.DatetimeIndex:
    """Regular 30-min UTC spine for inclusive calendar days ``[start, end]`` (SPEC §4.1).

    ``--end 2026-10-31`` means up to and including the slot starting 23:30Z on the 31st.
    """
    s = _ts(start).normalize()
    e = _ts(end).normalize() + pd.Timedelta(days=1)
    return spine_between(s, e, cfg)


def spine_between(start: pd.Timestamp, end: pd.Timestamp, cfg: Config = CFG) -> pd.DatetimeIndex:
    """Half-open 30-min UTC spine ``[start, end)``; both ends must lie on a slot boundary."""
    start, end = _ts(start), _ts(end)
    step = pd.Timedelta(minutes=cfg.period_min)
    if (start - start.normalize()) % step or (end - end.normalize()) % step:
        raise ValueError(f"spine bounds must be on a {cfg.period_min}-min boundary")
    idx = pd.date_range(start, end, freq=step, inclusive="left")
    return pd.DatetimeIndex(idx.as_unit("ns"), name="t")


def utc_to_settlement(ts: pd.DatetimeIndex | pd.Series, cfg: Config = CFG) -> pd.DataFrame:
    """Map UTC slot starts to (local ``settlementDate``, ``settlementPeriod``).

    SP 1 starts at local midnight; the period number is the elapsed real time since local midnight
    divided by 30 min, plus 1, so clock-change days get 46 or 50 periods.
    """
    t = pd.DatetimeIndex(ts).tz_convert("UTC")
    local = t.tz_convert(cfg.local_tz)
    midnight = local.normalize().tz_convert("UTC")
    sp = ((t - midnight) // pd.Timedelta(minutes=cfg.period_min)).astype("int64") + 1
    return pd.DataFrame(
        {"settlementDate": local.strftime("%Y-%m-%d"), "settlementPeriod": np.asarray(sp)},
        index=pd.DatetimeIndex(t, name="t"),
    )


def settlement_to_utc(settlement_date: str | date, period: int, cfg: Config = CFG) -> pd.Timestamp:
    """UTC start of ``period`` on local ``settlement_date``.

    Inverse of :func:`utc_to_settlement`.
    """
    midnight = pd.Timestamp(str(settlement_date)).tz_localize(cfg.local_tz).tz_convert("UTC")
    return midnight + pd.Timedelta(minutes=cfg.period_min * (int(period) - 1))


def periods_per_local_day(spine: pd.DatetimeIndex, cfg: Config = CFG) -> pd.Series:
    """Number of spine slots falling on each local settlement date."""
    return utc_to_settlement(spine, cfg).groupby("settlementDate").size()


# ---------------------------------------------------------------------------------------------
# Raw tables
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class RawTables:
    """In-memory raw tables in the ingest schema (all times UTC).

    prices: startTime, systemSellPrice (GBP/MWh), netImbalanceVolume (MWh); windfor, datl, ndf:
    publishTime, startTime and a value in MW; fuelhh adds fuelType. ndf is optional.
    """

    prices: pd.DataFrame
    windfor: pd.DataFrame
    fuelhh: pd.DataFrame
    datl: pd.DataFrame
    ndf: pd.DataFrame | None = None

    def window(self, lo: pd.Timestamp, hi: pd.Timestamp) -> RawTables:
        """Rows whose availability-relevant time lies in ``[lo, hi)``.

        Prices and FUELHH are filtered on ``startTime``; forecasts on ``publishTime``.
        """
        lo, hi = _ts(lo), _ts(hi)

        def cut(df: pd.DataFrame, col: str) -> pd.DataFrame:
            """Keep rows with ``lo <= df[col] < hi``."""
            return df[(df[col] >= lo) & (df[col] < hi)].reset_index(drop=True)

        return RawTables(
            prices=cut(self.prices, "startTime"),
            windfor=cut(self.windfor, "publishTime"),
            fuelhh=cut(self.fuelhh, "startTime"),
            datl=cut(self.datl, "publishTime"),
            ndf=None if self.ndf is None else cut(self.ndf, "publishTime"),
        )


# ---------------------------------------------------------------------------------------------
# Forecast vintages
# ---------------------------------------------------------------------------------------------


def dedupe_vintages(fc: pd.DataFrame, value_col: str) -> pd.DataFrame:
    """One row per (publishTime, startTime), chosen independently of input order.

    Duplicates are resolved by a stable sort on (publishTime, startTime, value), keeping the
    last, so ties are deterministic.
    """
    out = fc[["publishTime", "startTime", value_col]].sort_values(
        ["publishTime", "startTime", value_col], kind="mergesort"
    )
    out = out.drop_duplicates(["publishTime", "startTime"], keep="last")
    return out.reset_index(drop=True)


def upsample_vintages(fc: pd.DataFrame, value_col: str, cfg: Config = CFG) -> pd.DataFrame:
    """Convert hourly forecast vintages to half-hourly within each vintage only (SPEC §4.3).

    Half-hours between two hourly points of one vintage are interpolated linearly; the half-hour
    after the last point carries it. Half-hourly input is returned deduplicated and unchanged.
    """
    fc = dedupe_vintages(fc, value_col)
    if fc.empty:
        return fc
    step = pd.Timedelta(minutes=cfg.period_min)
    gaps = fc.groupby("publishTime")["startTime"].diff().dropna()
    if len(gaps) and (gaps <= step).any():
        return fc  # already half-hourly

    bounds = fc.groupby("publishTime")["startTime"].agg(["min", "max"])
    n = ((bounds["max"] - bounds["min"]) // step).astype("int64") + 2
    reps = n.to_numpy()
    pub = np.repeat(bounds.index.tz_convert(None).to_numpy(), reps)
    first = np.repeat(bounds["min"].dt.tz_convert(None).to_numpy(), reps)
    offs = np.concatenate([np.arange(k) for k in reps]) * step
    grid = pd.DataFrame(
        {
            "publishTime": pd.DatetimeIndex(pub).tz_localize("UTC").as_unit("ns"),
            "startTime": pd.DatetimeIndex(first + offs).tz_localize("UTC").as_unit("ns"),
        }
    ).sort_values("startTime", kind="mergesort")
    pts = fc.rename(columns={"startTime": "h", value_col: "v"})
    pts["startTime"] = pts["h"]
    pts = pts.sort_values("startTime", kind="mergesort")
    back = pd.merge_asof(grid, pts, on="startTime", by="publishTime", direction="backward")
    fwd = pd.merge_asof(grid, pts, on="startTime", by="publishTime", direction="forward")
    h0, v0 = back["h"], back["v"].to_numpy()
    h1, v1 = fwd["h"], fwd["v"].to_numpy()
    span = (h1 - h0).dt.total_seconds().to_numpy()
    pos = (back["startTime"] - h0).dt.total_seconds().to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        interp = v0 + (v1 - v0) * (pos / span)
    # interior: interpolate; on an hourly point or past the last one: carry the backward value
    val = np.where(span > 0, interp, v0)
    out = pd.DataFrame(
        {"publishTime": back["publishTime"], "startTime": back["startTime"], value_col: val}
    )
    return out.sort_values(["publishTime", "startTime"], kind="mergesort").reset_index(drop=True)


def asof_snapshot(
    fc: pd.DataFrame,
    requests_df: pd.DataFrame,
    value_col: str,
    max_age: pd.Timedelta | None = None,
) -> pd.DataFrame:
    """Pick, per request (x, d), the latest vintage with startTime == x and publishTime <= d.

    DuckDB ASOF join (SPEC §4.4). Returns ``value`` and ``publish_time`` aligned with
    ``requests_df``; both are NaN/NaT if nothing qualifies or the vintage is older than max_age.
    """
    req = pd.DataFrame(
        {
            "rid": np.arange(len(requests_df), dtype="int64"),
            "x": pd.DatetimeIndex(requests_df["x"]).tz_convert("UTC").as_unit("us"),
            "d": pd.DatetimeIndex(requests_df["d"]).tz_convert("UTC").as_unit("us"),
        }
    )
    f = pd.DataFrame(
        {
            "startTime": pd.DatetimeIndex(fc["startTime"]).tz_convert("UTC").as_unit("us"),
            "publishTime": pd.DatetimeIndex(fc["publishTime"]).tz_convert("UTC").as_unit("us"),
            "value": fc[value_col].astype("float64").to_numpy(),
        }
    )
    con = duckdb.connect()
    try:
        con.execute("SET TimeZone = 'UTC'")
        con.register("requests", req)
        con.register("fc", f)
        res = con.execute(
            """
            SELECT r.rid, f.value, f.publishTime AS publish_time
            FROM requests r
            ASOF LEFT JOIN fc f
              ON r.x = f.startTime AND r.d >= f.publishTime
            ORDER BY r.rid
            """
        ).df()
    finally:
        con.close()
    pub = pd.to_datetime(res["publish_time"], utc=True).astype(NS_UTC)
    value = res["value"].astype("float64").to_numpy()
    if max_age is not None:
        d = pd.DatetimeIndex(requests_df["d"]).tz_convert("UTC").as_unit("ns")
        too_old = (d - pd.DatetimeIndex(pub)) > max_age
        too_old = np.asarray(too_old, dtype=bool)
        value = np.where(too_old, np.nan, value)
        pub = pub.mask(too_old)
    out = pd.DataFrame({"value": value}, index=requests_df.index)
    out["publish_time"] = pd.DatetimeIndex(pub).tz_convert("UTC").as_unit("ns")
    return out
