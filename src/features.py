"""Build strictly causal features on the 30-min UTC spine (SPEC §6, §12).
CLI: ``python -m src.features [--start YYYY-MM-DD --end YYYY-MM-DD]``.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys

import numpy as np
import pandas as pd

from src.align import (  # noqa: F401 - re-exported for callers and tests
    NS_UTC,
    RawTables,
    _ts,
    asof_snapshot,
    dedupe_vintages,
    make_spine,
    periods_per_local_day,
    settlement_to_utc,
    spine_between,
    upsample_vintages,
    utc_to_settlement,
)
from src.config import CFG, Config

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------------------------
# Feature builder
# ---------------------------------------------------------------------------------------------


def _window_stat(a: np.ndarray, w: int, min_periods: int, how: str) -> np.ndarray:
    """Trailing-window statistic ending at each position (NaN-aware), computed per window.

    Unlike ``pandas.rolling`` (an online algorithm whose rounding depends on where the series
    starts), each window is reduced independently, so a slot's value depends only on the ``w``
    values in its window. That makes batch and single-row features bit-identical.
    """
    out = np.full(len(a), np.nan)
    if len(a) < w:
        return out
    v = np.lib.stride_tricks.sliding_window_view(a, w)
    cnt = (~np.isnan(v)).sum(axis=1)
    ok = cnt >= min_periods
    res = np.full(len(v), np.nan)
    if ok.any():
        vv = np.ascontiguousarray(v[ok])
        if how == "std":
            res[ok] = np.nanstd(vv, axis=1, ddof=1)
        elif how == "max":
            res[ok] = np.nanmax(vv, axis=1)
        else:
            raise ValueError(how)
    out[w - 1 :] = res
    return out


def _series_on_spine(
    df: pd.DataFrame, value_col: str, spine: pd.DatetimeIndex, order_col: str
) -> pd.Series:
    """One value per ``startTime`` (latest ``order_col`` wins) reindexed to the regular spine."""
    if df.empty:
        return pd.Series(np.nan, index=spine)
    x = df[["startTime", order_col, value_col]].sort_values(
        ["startTime", order_col], kind="mergesort"
    )
    x = x.drop_duplicates("startTime", keep="last").set_index("startTime")[value_col]
    return x.astype("float64").reindex(spine)


def _fuel_wide(fuelhh: pd.DataFrame, spine: pd.DatetimeIndex) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pivot FUELHH to (spine x fuelType) generation (MW) and publishTime.

    Duplicate (startTime, fuelType) rows keep the earliest publishTime (SPEC §10).
    """
    f = fuelhh[["startTime", "fuelType", "publishTime", "generation"]].copy()
    f["fuelType"] = f["fuelType"].astype(str)
    f = f.sort_values(["startTime", "fuelType", "publishTime", "generation"], kind="mergesort")
    f = f.drop_duplicates(["startTime", "fuelType"], keep="first")
    fuels = sorted(f["fuelType"].unique())
    gen = f.pivot(index="startTime", columns="fuelType", values="generation")
    pub = f.pivot(index="startTime", columns="fuelType", values="publishTime")
    gen = gen.reindex(index=spine, columns=fuels).astype("float64")
    pub = pub.reindex(index=spine, columns=fuels)
    return gen, pub


def _shift_mask(
    gen: pd.DataFrame, pub: pd.DataFrame, k: int, d: pd.DatetimeIndex
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Shift by ``k`` spine periods, then blank every cell whose publishTime is after ``d``."""
    g = gen.shift(k)
    p = pub.shift(k)
    d_arr = d.tz_convert("UTC").as_unit("ns").asi8[:, None]
    p_arr = (
        np.column_stack(
            [pd.DatetimeIndex(p[c]).tz_convert("UTC").as_unit("ns").asi8 for c in p.columns]
        )
        if len(p.columns)
        else np.empty((len(p), 0), dtype="int64")
    )
    nat = (
        np.column_stack([p[c].isna().to_numpy() for c in p.columns])
        if len(p.columns)
        else (np.empty((len(p), 0), dtype=bool))
    )
    late = nat | (p_arr > d_arr)
    return g.mask(late), p.mask(late)


def _ndf_national(raw: RawTables, cfg: Config) -> pd.DataFrame:
    """NDF rows for the national boundary only (empty frame when NDF is absent)."""
    cols = ["publishTime", "startTime", "demand"]
    if raw.ndf is None or raw.ndf.empty:
        empty = pd.DataFrame({c: pd.Series(dtype=NS_UTC) for c in cols[:2]})
        empty["demand"] = pd.Series(dtype="float64")
        return empty
    nd = raw.ndf
    if "boundary" in nd:
        nd = nd[nd["boundary"].astype(str) == cfg.ndf_boundary]
    return nd[cols]
