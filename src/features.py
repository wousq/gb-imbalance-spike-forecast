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


def build_features(raw: RawTables, start: object, end: object, cfg: Config = CFG) -> pd.DataFrame:
    """Build the causal feature table for target slots [start, end) (SPEC §6, §12). Pure: no I/O.

    Indexed by UTC t; every feature uses only data available at d = t - 60 min. Also returns price_t
    (GBP/MWh), niv_t (MWh), tau_trailing_t and the *__publish_time audit columns.
    """
    start, end = _ts(start), _ts(end)
    lead = pd.Timedelta(minutes=cfg.decision_lead_min)
    hist = pd.Timedelta(days=cfg.feature_history_days)
    max_age = pd.Timedelta(hours=cfg.forecast_max_age_h)
    spine = spine_between(start - hist, end, cfg)  # internal spine incl. history
    out_idx = spine_between(start, end, cfg)
    d_all = spine - lead
    raw = raw.window(start - hist - max_age, end)

    # ---- prices / NIV: structural lag kP ------------------------------------------------------
    P = _series_on_spine(raw.prices, "systemSellPrice", spine, "createdDateTime")  # noqa: N806
    NIV = _series_on_spine(raw.prices, "netImbalanceVolume", spine, "createdDateTime")  # noqa: N806
    kP, kF = cfg.kP, cfg.kF  # noqa: N806
    w, mp = cfg.price_window_periods, cfg.price_window_min_periods
    feats = pd.DataFrame(index=spine)
    feats["price_last"] = P.shift(kP)
    feats["price_prev"] = P.shift(kP + 1)
    feats["niv_last"] = NIV.shift(kP)
    p_arr = P.to_numpy()
    feats["price_std_24h"] = pd.Series(_window_stat(p_arr, w, mp, "std"), spine).shift(kP)
    feats["price_max_24h"] = pd.Series(_window_stat(p_arr, w, mp, "max"), spine).shift(kP)
    feats["price_t"] = P
    feats["niv_t"] = NIV
    # SPEC §12.1: trailing 28-day 95th percentile ending at t - PRICE_LAG (shift after rolling).
    # pandas' rolling quantile is an exact order statistic of the window's values, so it depends
    # only on the window contents (batch/single parity holds).
    tau_tr = (
        P.rolling(cfg.trailing_window_periods, min_periods=cfg.trailing_min_periods)
        .quantile(cfg.spike_quantile, interpolation="linear")
        .shift(kP)
    )
    feats["tau_trailing_t"] = tau_tr
    feats["price_p95_28d"] = tau_tr

    # ---- FUELHH: lag kF plus publishTime <= d mask ---------------------------------------------
    gen, pub = _fuel_wide(raw.fuelhh, spine)
    g0, p0 = _shift_mask(gen, pub, kF, d_all)
    is_int = np.array([c.startswith("INT") for c in g0.columns], dtype=bool)
    denom = g0.loc[:, ~is_int].sum(axis=1, min_count=1)
    ccgt = g0["CCGT"] if "CCGT" in g0 else pd.Series(np.nan, index=spine)
    feats["ccgt_share"] = (ccgt / denom).where(denom > 0)
    feats["interconnector_mw"] = g0.loc[:, is_int].sum(axis=1, min_count=1)
    feats["fuelhh__publish_time"] = p0.max(axis=1)

    # ---- lagged wind forecast error -----------------------------------------------------------
    wf = upsample_vintages(raw.windfor, "generation", cfg)
    dl = upsample_vintages(raw.datl, "quantity", cfg)
    nd = _ndf_national(raw, cfg)  # SPEC 12.4: national boundary, half-hourly (no-op upsample)
    nd = upsample_vintages(nd, "demand", cfg)
    # pre_fc(s): WINDFOR for s from the vintage available at s - 60 min (s's own decision time)
    pre = asof_snapshot(wf, pd.DataFrame({"x": spine, "d": d_all}), "generation", max_age)
    err = (
        pd.DataFrame({"WIND": gen["WIND"].to_numpy() - pre["value"].to_numpy()}, index=spine)
        if "WIND" in gen
        else pd.DataFrame({"WIND": np.nan}, index=spine)
    )
    wind_pub = pub[["WIND"]] if "WIND" in pub else pd.DataFrame({"WIND": pd.NaT}, index=spine)
    lags = []
    for j in range(cfg.err_window_periods):
        e, _ = _shift_mask(err, wind_pub, kF + j, d_all)
        lags.append(e["WIND"].to_numpy())
    E = np.column_stack(lags)  # noqa: N806 - column j is err(t - FUELHH_LAG - 30j)
    cnt = (~np.isnan(E)).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.nansum(E, axis=1) / cnt
    feats["wind_err_lag1"] = E[:, 0]
    feats["wind_err_lag2"] = E[:, 1]
    feats["wind_err_mean_3h"] = np.where(cnt >= cfg.err_window_min_periods, mean, np.nan)

    # ---- forecast snapshots at d (target and ramp references use the same d) ------------------
    out = feats.loc[out_idx].copy()
    d_out = out_idx - lead
    offsets = {
        "": pd.Timedelta(0),
        "_m60": pd.Timedelta(minutes=cfg.ramp_short_min),
        "_m180": pd.Timedelta(minutes=cfg.ramp_long_min),
    }
    req = pd.DataFrame(
        {
            "x": pd.DatetimeIndex(
                np.concatenate([(out_idx - o).asi8 for o in offsets.values()])
            ).tz_localize("UTC"),
            "d": pd.DatetimeIndex(np.concatenate([d_out.asi8] * len(offsets))).tz_localize("UTC"),
        }
    )
    n = len(out_idx)
    snap: dict[str, pd.Series] = {}
    sources = (("wind", wf, "generation"), ("demand", dl, "quantity"), ("ndf", nd, "demand"))
    for name, fc, col in sources:
        res = asof_snapshot(fc, req, col, max_age)
        for j, suffix in enumerate(offsets):
            part = res.iloc[j * n : (j + 1) * n]
            snap[name + suffix] = pd.Series(part["value"].to_numpy(), index=out_idx)
            snap[name + suffix + "__pub"] = pd.Series(
                pd.DatetimeIndex(part["publish_time"]), index=out_idx
            )
    wind, demand = snap["wind"], snap["demand"]
    d_ser = pd.Series(d_out, index=out_idx)
    minute = pd.Timedelta(minutes=1)
    out["wind_fc_mw"] = wind
    out["demand_fc_mw"] = demand
    out["wind_penetration"] = (wind / demand).where(demand > 0)
    out["residual_load_mw"] = demand - wind
    out["wind_fc_age_min"] = (d_ser - snap["wind__pub"]) / minute
    out["demand_fc_age_min"] = (d_ser - snap["demand__pub"]) / minute
    out["demand_ramp_1h"] = demand - snap["demand_m60"]
    out["demand_ramp_3h"] = demand - snap["demand_m180"]
    out["wind_ramp_1h"] = wind - snap["wind_m60"]
    out["wind_ramp_3h"] = wind - snap["wind_m180"]
    ndf = snap["ndf"]
    out["ndf_mw"] = ndf
    out["ndf_age_min"] = (d_ser - snap["ndf__pub"]) / minute
    out["ndf_ramp_1h"] = ndf - snap["ndf_m60"]
    out["ndf_ramp_3h"] = ndf - snap["ndf_m180"]
    out["residual_load_ndf_mw"] = ndf - wind
    out["wind_penetration_ndf"] = (wind / ndf).where(ndf > 0)
    for name, stem in (("wind", "wind_fc_mw"), ("demand", "demand_fc_mw"), ("ndf", "ndf_mw")):
        for suffix in offsets:
            out[f"{stem}{suffix}__publish_time"] = snap[f"{name}{suffix}__pub"]

    # ---- calendar: deterministic functions of t ------------------------------------------------
    t = out_idx
    local = t.tz_convert(cfg.local_tz)
    tau = 2 * np.pi
    frac = np.asarray((t.hour + t.minute / 60) / 24, dtype="float64")
    lfrac = np.asarray((local.hour + local.minute / 60) / 24, dtype="float64")
    dow = np.asarray(t.day_of_week, dtype="float64")
    mon = np.asarray(t.month - 1, dtype="float64")
    out["hour_sin"], out["hour_cos"] = np.sin(tau * frac), np.cos(tau * frac)
    out["local_hour_sin"], out["local_hour_cos"] = np.sin(tau * lfrac), np.cos(tau * lfrac)
    out["dow_sin"], out["dow_cos"] = np.sin(tau * dow / 7), np.cos(tau * dow / 7)
    out["is_weekend"] = np.asarray(local.day_of_week >= 5, dtype="float64")
    out["month_sin"], out["month_cos"] = np.sin(tau * mon / 12), np.cos(tau * mon / 12)
    out["halfhour_utc_idx"] = np.asarray(t.hour * 2 + t.minute // 30, dtype="int64")

    audit = sorted(c for c in out.columns if c.endswith("__publish_time"))
    for c in audit:
        out[c] = pd.to_datetime(out[c], utc=True).astype(NS_UTC)
    extra = ["halfhour_utc_idx", "price_t", "niv_t", "tau_trailing_t"]
    out = out[list(cfg.feature_columns) + extra + audit]
    out = out.astype({c: "float64" for c in cfg.feature_columns})
    out.index.name = "t"
    return out


def features_single(t: object, raw: RawTables, cfg: Config = CFG) -> pd.DataFrame:
    """Feature row for one target ``t`` from raw tables cut to a 3-day lookback window.

    Calls :func:`build_features` on ``[t, t + 30 min)``, so batch and single-row share one code
    path.
    """
    t = _ts(t)
    step = pd.Timedelta(minutes=cfg.period_min)
    lo = t - pd.Timedelta(days=cfg.single_lookback_days)
    return build_features(raw.window(lo, t + step), t, t + step, cfg)


# ---------------------------------------------------------------------------------------------
# I/O wrappers and CLI (build_features above never touches disk)
# ---------------------------------------------------------------------------------------------


def load_raw_tables(start: object, end: object, cfg: Config = CFG) -> RawTables:
    """Read every raw partition needed to build features for target slots ``[start, end)``."""
    from src.ingest import load_raw

    lo = (
        _ts(start)
        - pd.Timedelta(days=cfg.feature_history_days)
        - pd.Timedelta(hours=cfg.forecast_max_age_h)
        - pd.Timedelta(days=1)
    ).date()
    hi = _ts(end).date()
    tables = {ds: load_raw(ds, lo, hi, cfg) for ds in cfg.datasets}
    return RawTables(**tables)


def _pct(s: pd.Series) -> dict[str, float | None]:
    """Return p50/p95/max of the non-null values."""
    s = s.dropna()
    if s.empty:
        return {"p50": None, "p95": None, "max": None}
    return {
        k: float(v)
        for k, v in zip(("p50", "p95", "max"), np.percentile(s, [50, 95, 100]), strict=True)
    }


def dq_report(feats: pd.DataFrame, raw: RawTables, cfg: Config = CFG) -> dict:
    """Data-quality summary written to ``dq_report.json`` (SPEC §6.6)."""
    spine = feats.index
    fh = raw.fuelhh
    fh = fh[(fh["startTime"] >= spine[0]) & (fh["startTime"] <= spine[-1])]
    delay = fh["publishTime"] - fh["startTime"] - pd.Timedelta(minutes=cfg.period_min)
    delay_min = delay / pd.Timedelta(minutes=1)
    expected = periods_per_local_day(spine, cfg)
    # only whole local days inside the spine
    expected = expected.iloc[1:-1] if len(expected) > 2 else expected.iloc[0:0]
    pr = raw.prices
    got = pr[pr["startTime"].isin(spine)].groupby("settlementDate")["startTime"].nunique()
    bad = {
        d: {"expected": int(n), "got": int(got.get(d, 0))}
        for d, n in expected.items()
        if int(got.get(d, 0)) != int(n)
    }
    odd = {d: int(n) for d, n in got.items() if d in expected.index and int(n) not in (46, 48, 50)}
    return {
        "spine_start": str(spine[0]),
        "spine_end": str(spine[-1]),
        "spine_length": int(len(spine)),
        "rows_without_price": int(feats["price_t"].isna().sum()),
        "price_coverage": float(feats["price_t"].notna().mean()),
        "null_rate": {c: float(feats[c].isna().mean()) for c in feats.columns},
        "forecast_age_min": {
            "wind": _pct(feats["wind_fc_age_min"]),
            "demand": _pct(feats["demand_fc_age_min"]),
            "ndf": _pct(feats["ndf_age_min"]),
        },
        "fuelhh_publish_delay_min": {
            **_pct(delay_min),
            "min": float(delay_min.min()) if len(delay_min) else None,
            "n_rows": int(len(delay_min)),
        },
        "price_days_with_unexpected_period_count": bad,
        "price_days_not_46_48_50": odd,
    }


def _atomic_write_bytes(path, data: bytes) -> None:  # noqa: ANN001
    """Write bytes via a temporary file and os.replace."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def main(argv: list[str] | None = None) -> int:
    """Build ``features_spine.parquet`` and ``dq_report.json`` for inclusive UTC days."""
    ap = argparse.ArgumentParser(description="Build the causal feature table.")
    ap.add_argument("--start", default=CFG.data_start)
    ap.add_argument("--end", default=CFG.data_end)
    args = ap.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stdout
    )
    start = _ts(args.start).normalize()
    end = _ts(args.end).normalize() + pd.Timedelta(days=1)
    raw = load_raw_tables(start, end)
    log.info("raw rows: %s", {k: len(getattr(raw, k)) for k in CFG.datasets})
    feats = build_features(raw, start, end)
    CFG.processed_dir.mkdir(parents=True, exist_ok=True)
    out = CFG.processed_dir / CFG.features_file
    tmp = out.with_suffix(".parquet.tmp")
    feats.reset_index().to_parquet(tmp, index=False)
    os.replace(tmp, out)
    rep = dq_report(feats, raw)
    _atomic_write_bytes(CFG.processed_dir / CFG.dq_file, json.dumps(rep, indent=2).encode())
    core = [c for c in CFG.feature_columns]
    print(f"features: {len(feats)} rows x {len(feats.columns)} cols -> {out}")
    print(f"price coverage {rep['price_coverage']:.4f}; worst null rates:")
    for c, r in sorted(((c, rep["null_rate"][c]) for c in core), key=lambda x: -x[1])[:8]:
        print(f"  {c:<22} {r:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
