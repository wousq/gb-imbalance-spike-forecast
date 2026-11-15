"""Exact-value checks of individual feature definitions (SPEC §6)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import CFG
from src.features import asof_snapshot, build_features, upsample_vintages

START = pd.Timestamp("2025-03-27", tz="UTC")
END = pd.Timestamp("2025-04-03", tz="UTC")
LEAD = pd.Timedelta(minutes=CFG.decision_lead_min)
T = pd.Timestamp("2025-03-31 17:00", tz="UTC")


@pytest.fixture(scope="module")
def feats(raw_session):
    """Build features once for the module."""
    return build_features(raw_session, START, END)


def _price(raw, ts, col="systemSellPrice"):
    """Return the raw price column value at ``ts`` (NaN if absent)."""
    m = raw.prices["startTime"] == ts
    return float(raw.prices.loc[m, col].iloc[0]) if m.any() else np.nan


def test_price_lags(feats, raw_session) -> None:
    """Price lags and 24 h window stats use rows up to t - PRICE_LAG only."""
    lag = pd.Timedelta(minutes=CFG.price_lag_min)
    assert feats.loc[T, "price_last"] == _price(raw_session, T - lag)
    assert feats.loc[T, "price_prev"] == _price(raw_session, T - lag - pd.Timedelta("30min"))
    assert feats.loc[T, "niv_last"] == _price(raw_session, T - lag, "netImbalanceVolume")
    window = pd.date_range(T - lag - pd.Timedelta(hours=23, minutes=30), T - lag, freq="30min")
    vals = np.array([_price(raw_session, x) for x in window])
    assert feats.loc[T, "price_max_24h"] == np.nanmax(vals)
    assert feats.loc[T, "price_std_24h"] == pytest.approx(np.nanstd(vals, ddof=1), rel=1e-12)
    assert feats.loc[T, "price_t"] == _price(raw_session, T)


def test_missing_price_rows_are_nan_not_previous(feats, raw_session) -> None:
    # conftest drops the price row at 2025-04-01 08:00Z
    """A missing price row gives NaN, not the previous value."""
    gap = pd.Timestamp("2025-04-01 08:00", tz="UTC")
    assert np.isnan(feats.loc[gap, "price_t"])
    t = gap + pd.Timedelta(minutes=CFG.price_lag_min)
    assert np.isnan(feats.loc[t, "price_last"])


def test_fuel_features(feats, raw_session) -> None:
    """CCGT share and interconnector sum use on-time FUELHH rows at t - FUELHH_LAG."""
    s = T - pd.Timedelta(minutes=CFG.fuelhh_lag_min)
    f = raw_session.fuelhh
    rows = f[(f["startTime"] == s) & (f["publishTime"] <= T - LEAD)].set_index("fuelType")
    gen = rows["generation"]
    non_int = gen[[not c.startswith("INT") for c in gen.index]]
    if "CCGT" in gen:
        assert feats.loc[T, "ccgt_share"] == pytest.approx(gen["CCGT"] / non_int.sum(), rel=1e-12)
    ints = gen[[c.startswith("INT") for c in gen.index]]
    assert feats.loc[T, "interconnector_mw"] == pytest.approx(ints.sum(), rel=1e-12)


def test_snapshots_and_derived(feats, raw_session) -> None:
    """Forecast snapshots, ages, ramps and derived ratios match direct as-of lookups."""
    wf = upsample_vintages(raw_session.windfor, "generation")
    dl = upsample_vintages(raw_session.datl, "quantity")
    d = T - LEAD

    def snap(fc, col, x):
        """Return the as-of value and publish time for one delivery time."""
        r = asof_snapshot(fc, pd.DataFrame({"x": [x], "d": [d]}), col)
        return r["value"].iloc[0], r["publish_time"].iloc[0]

    w, wp = snap(wf, "generation", T)
    dm, dp = snap(dl, "quantity", T)
    assert feats.loc[T, "wind_fc_mw"] == w and feats.loc[T, "demand_fc_mw"] == dm
    assert feats.loc[T, "wind_penetration"] == w / dm
    assert feats.loc[T, "residual_load_mw"] == dm - w
    assert feats.loc[T, "wind_fc_age_min"] == (d - wp) / pd.Timedelta(minutes=1)
    assert feats.loc[T, "demand_fc_age_min"] == (d - dp) / pd.Timedelta(minutes=1)
    w60, _ = snap(wf, "generation", T - pd.Timedelta("60min"))
    d180, _ = snap(dl, "quantity", T - pd.Timedelta("180min"))
    assert feats.loc[T, "wind_ramp_1h"] == w - w60
    assert feats.loc[T, "demand_ramp_3h"] == dm - d180


def test_wind_error_uses_forecast_from_its_own_decision_time(feats, raw_session) -> None:
    """Wind error uses the forecast available at s - 60 min."""
    wf = upsample_vintages(raw_session.windfor, "generation")
    s = T - pd.Timedelta(minutes=CFG.fuelhh_lag_min)
    pre = asof_snapshot(wf, pd.DataFrame({"x": [s], "d": [s - LEAD]}), "generation")
    f = raw_session.fuelhh
    row = f[(f["startTime"] == s) & (f["fuelType"] == "WIND")].iloc[0]
    expect = row["generation"] - pre["value"].iloc[0] if row["publishTime"] <= T - LEAD else np.nan
    got = feats.loc[T, "wind_err_lag1"]
    assert (np.isnan(got) and np.isnan(expect)) or got == expect


def test_calendar(feats) -> None:
    """Calendar features follow UTC and Europe/London clock time."""
    r = feats.loc[T]
    assert r["hour_sin"] == np.sin(2 * np.pi * 17 / 24)
    assert r["local_hour_cos"] == np.cos(2 * np.pi * 18 / 24)  # BST after 2025-03-30
    assert (
        r["is_weekend"] == 0.0
        and feats.loc[pd.Timestamp("2025-03-29 12:00", tz="UTC"), "is_weekend"] == 1.0
    )
    assert r["halfhour_utc_idx"] == 34


def test_core_null_rates_low(feats) -> None:
    """Core features are rarely null on the synthetic data."""
    rates = feats[list(CFG.feature_columns)].isna().mean()
    # synthetic FUELHH has ~3% rows published 40-120 min late by design, so the lagged wind-error
    # features are masked a little more often than the rest
    limit = pd.Series(0.05, index=rates.index)
    limit[["wind_err_lag1", "wind_err_lag2", "wind_err_mean_3h"]] = 0.06
    assert (rates < limit).all(), rates[rates >= limit]
