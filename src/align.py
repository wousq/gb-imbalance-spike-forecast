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
