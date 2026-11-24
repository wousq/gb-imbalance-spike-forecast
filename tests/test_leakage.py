"""Mechanical proof of zero look-ahead leakage (SPEC §9.1).
These tests may be extended but never weakened, skipped, xfailed or deleted.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import CFG
from src.features import RawTables, build_features, features_single
from src.train_eval import Fold, compute_tau, fold_frames, label

START = pd.Timestamp("2025-03-27 00:00", tz="UTC")
END = pd.Timestamp("2025-04-04 00:00", tz="UTC")  # exclusive
LEAD = pd.Timedelta(minutes=CFG.decision_lead_min)
PRICE_LAG = pd.Timedelta(minutes=CFG.price_lag_min)
FUEL_LAG = pd.Timedelta(minutes=CFG.fuelhh_lag_min)
FEATS = list(CFG.feature_columns)


def copy_raw(raw: RawTables) -> RawTables:
    """Deep-copy every raw table."""
    ndf = None if raw.ndf is None else raw.ndf.copy()
    return RawTables(raw.prices.copy(), raw.windfor.copy(), raw.fuelhh.copy(), raw.datl.copy(), ndf)


def pick_targets(n: int = 20, seed: int = 42) -> list[pd.Timestamp]:
    """Pick seeded random target slots in the test window."""
    slots = pd.date_range(START, END, freq="30min", inclusive="left")
    rng = np.random.default_rng(seed)
    return [slots[i] for i in sorted(rng.choice(len(slots), size=n, replace=False))]


def row(feats: pd.DataFrame, t: pd.Timestamp) -> pd.Series:
    """Return the model features of row t."""
    return feats.loc[t, FEATS]


def absurd_vintage(
    pub: pd.Timestamp, t: pd.Timestamp, freq: str, col: str, template: pd.DataFrame
) -> pd.DataFrame:
    """A vintage published at ``pub`` with absurd values for every delivery time near ``t``."""
    pts = pd.date_range(
        t.floor("D") - pd.Timedelta(days=2), t.floor("D") + pd.Timedelta(days=3), freq=freq
    )
    df = pd.DataFrame({"publishTime": pub, "startTime": pts, col: 9.99e6})
    for c in template.columns:
        if c not in df:
            df[c] = template[c].iloc[0]
    df = df[template.columns]
    return df.astype(template.dtypes.to_dict())


@pytest.fixture(scope="module")
def base(raw_session: RawTables) -> pd.DataFrame:
    """Build the unperturbed feature table once per module."""
    return build_features(raw_session, START, END)


def test_output_rows_and_columns(base: pd.DataFrame) -> None:
    """Output covers [START, END) with features, targets and audit columns separated."""
    assert base.index.name == "t"
    assert base.index[0] == START and base.index[-1] == END - pd.Timedelta(minutes=30)
    assert base.index.is_unique and base.index.is_monotonic_increasing
    assert set(FEATS) <= set(base.columns)
    assert not set(CFG.audit_columns) & set(FEATS)
    assert set(CFG.audit_columns) <= set(base.columns)
    assert {"price_t", "niv_t"} <= set(base.columns) and not {"price_t", "niv_t"} & set(FEATS)


# 1. publish-time audit ------------------------------------------------------------------------
def test_publish_time_audit(base: pd.DataFrame) -> None:
    """Every non-null ``*__publish_time`` is <= t - 60 min."""
    audit = [c for c in base.columns if c.endswith("__publish_time")]
    assert set(CFG.audit_columns) <= set(audit)
    d = base.index - LEAD
    for col in audit:
        pub = base[col]
        ok = pub.isna() | (pub <= d)
        assert ok.all(), f"{col} has {int((~ok).sum())} rows published after d"
        assert pub.notna().mean() > 0.9, f"{col} is mostly null: audit would be vacuous"


# 2. future perturbation ----------------------------------------------------------------------
def perturb_future(raw: RawTables, t: pd.Timestamp) -> RawTables:
    """x10 + 999 on everything not yet available at d = t - 60."""
    r = copy_raw(raw)
    p = r.prices
    m = p["startTime"] > t - PRICE_LAG
    for c in ("systemSellPrice", "systemBuyPrice", "netImbalanceVolume"):
        p.loc[m, c] = p.loc[m, c] * 10 + 999
    f = r.fuelhh
    m = (f["startTime"] > t - FUEL_LAG) | (f["publishTime"] > t - LEAD)
    f.loc[m, "generation"] = f.loc[m, "generation"] * 10 + 999
    return r


@pytest.mark.parametrize("t", pick_targets())
def test_future_perturbation_invariance(
    raw_session: RawTables, base: pd.DataFrame, t: pd.Timestamp
) -> None:
    """Perturbing data not yet available at d leaves X_t bit-for-bit unchanged."""
    raw2 = perturb_future(raw_session, t)
    assert not raw2.prices.equals(raw_session.prices)  # something really changed
    pert = build_features(raw2, START, END)
    pd.testing.assert_series_equal(row(pert, t), row(base, t), check_exact=True)


@pytest.mark.parametrize("t", pick_targets(8, seed=7))
def test_future_forecast_vintages_invariance(
    raw_session: RawTables, base: pd.DataFrame, t: pd.Timestamp
) -> None:
    """Extension: perturbing every forecast vintage published after d leaves X_t unchanged."""
    r = copy_raw(raw_session)
    for df, col in ((r.windfor, "generation"), (r.datl, "quantity"), (r.ndf, "demand")):
        m = df["publishTime"] > t - LEAD
        df.loc[m, col] = df.loc[m, col] * 10 + 999
    pert = build_features(r, START, END)
    pd.testing.assert_series_equal(row(pert, t), row(base, t), check_exact=True)


# 3. late-vintage injection -------------------------------------------------------------------
def inject(raw: RawTables, t: pd.Timestamp, offset: pd.Timedelta) -> RawTables:
    """Add absurd WINDFOR, DATL and NDF vintages published at t - offset."""
    r = copy_raw(raw)
    pub = t - offset
    wf = absurd_vintage(pub, t, "h", "generation", raw.windfor)
    dl = absurd_vintage(pub, t, "30min", "quantity", raw.datl)
    nd = absurd_vintage(pub, t, "30min", "demand", raw.ndf)
    return RawTables(
        prices=r.prices,
        windfor=pd.concat([r.windfor, wf], ignore_index=True),
        fuelhh=r.fuelhh,
        datl=pd.concat([r.datl, dl], ignore_index=True),
        ndf=pd.concat([r.ndf, nd], ignore_index=True),
    )


@pytest.mark.parametrize("t", pick_targets(10, seed=3))
def test_late_vintage_injection(
    raw_session: RawTables, base: pd.DataFrame, t: pd.Timestamp
) -> None:
    """Vintages published at t - 59 min never reach X_t."""
    raw2 = inject(raw_session, t, pd.Timedelta(minutes=59))
    pert = build_features(raw2, START, END)
    pd.testing.assert_series_equal(row(pert, t), row(base, t), check_exact=True)


# 4. positive controls ------------------------------------------------------------------------
@pytest.mark.parametrize("t", pick_targets(5, seed=11))
def test_positive_controls(raw_session: RawTables, base: pd.DataFrame, t: pd.Timestamp) -> None:
    # price row at exactly t - PRICE_LAG is available -> price_last must change
    """Edits exactly at the availability boundary do change X_t."""
    r = copy_raw(raw_session)
    m = r.prices["startTime"] == t - PRICE_LAG
    assert m.sum() == 1 or np.isnan(base.loc[t, "price_last"])
    r.prices.loc[m, "systemSellPrice"] = r.prices.loc[m, "systemSellPrice"] * 10 + 999
    pert = build_features(r, START, END)
    if m.sum():
        assert pert.loc[t, "price_last"] != base.loc[t, "price_last"]

    # a vintage at t - 61 min is available -> wind_fc_mw must change
    raw2 = inject(raw_session, t, pd.Timedelta(minutes=61))
    pert = build_features(raw2, START, END)
    assert pert.loc[t, "wind_fc_mw"] == 9.99e6
    assert pert.loc[t, "demand_fc_mw"] == 9.99e6
    assert pert.loc[t, "wind_fc_mw__publish_time"] == t - pd.Timedelta(minutes=61)
    assert pert.loc[t, "ndf_mw"] == 9.99e6
    assert pert.loc[t, "ndf_mw__publish_time"] == t - pd.Timedelta(minutes=61)


def test_positive_control_fuelhh(raw_session: RawTables, base: pd.DataFrame) -> None:
    """Extension: an available FUELHH row at t - FUELHH_LAG feeds ccgt_share and wind_err_lag1."""
    hits = 0
    for t in pick_targets(10, seed=5):
        r = copy_raw(raw_session)
        f = r.fuelhh
        m = (f["startTime"] == t - FUEL_LAG) & (f["publishTime"] <= t - LEAD)
        if not (m & (f["fuelType"] == "CCGT")).any() or not (m & (f["fuelType"] == "WIND")).any():
            continue
        f.loc[m, "generation"] = f.loc[m, "generation"] * 10 + 999
        pert = build_features(r, START, END)
        assert pert.loc[t, "ccgt_share"] != base.loc[t, "ccgt_share"]
        assert pert.loc[t, "wind_err_lag1"] != base.loc[t, "wind_err_lag1"]
        hits += 1
    assert hits >= 5


# 5. batch/single-row parity ------------------------------------------------------------------
PARITY_T = pick_targets(15, seed=99) + [
    START,
    pd.Timestamp("2025-03-30 00:30", tz="UTC"),
    pd.Timestamp("2025-03-30 01:00", tz="UTC"),  # clock change
    END - pd.Timedelta(minutes=30),
]


@pytest.mark.parametrize("t", PARITY_T)
def test_batch_single_row_parity(
    raw_session: RawTables, base: pd.DataFrame, t: pd.Timestamp
) -> None:
    """The single-row path equals the batch row bit for bit."""
    single = features_single(t, raw_session)
    assert list(single.index) == [t]
    pd.testing.assert_series_equal(row(single, t), row(base, t), check_exact=True)


# 6. threshold isolation ----------------------------------------------------------------------
# Constant-threshold modes (one tau per fold); trailing95's per-row tau has its own test below.
CONSTANT_MODES = [m for m in CFG.threshold_modes if m != "trailing95"]


@pytest.mark.parametrize("mode", CONSTANT_MODES)
def test_threshold_isolation(base: pd.DataFrame, mode: str) -> None:
    """Test-month prices change neither a constant tau nor any training label."""
    fold = Fold(
        k=0, train_start=START, test_start=pd.Timestamp("2025-04-01", tz="UTC"), test_end=END
    )
    train, test = fold_frames(base, fold)
    tau = compute_tau(train["price_t"], mode)
    y_train = label(train["price_t"], tau)

    changed = base.copy()
    tm = changed.index >= fold.test_start
    changed.loc[tm, "price_t"] = changed.loc[tm, "price_t"] * 10 + 999
    train2, test2 = fold_frames(changed, fold)
    tau2 = compute_tau(train2["price_t"], mode)
    assert tau2 == tau
    pd.testing.assert_series_equal(label(train2["price_t"], tau2), y_train, check_exact=True)
    assert not test2["price_t"].equals(test["price_t"])
    assert train["price_t"].index.max() < test["price_t"].index.min()


# 7. lags vs measured publication delays ------------------------------------------------------
def test_lags_cover_measured_publication_delays() -> None:
    """Tests 2-4 define 'future' from the configured lags, so they cannot catch a lag that is too
    short. This pins each lag to the real publication delays measured live (DATA_NOTES.md): the
    latest row used must have been released by d."""
    d = -CFG.decision_lead_min
    price_released = -CFG.price_lag_min + CFG.period_min + CFG.price_publish_delay_min
    fuel_released = -CFG.fuelhh_lag_min + CFG.period_min + CFG.fuelhh_publish_delay_min
    assert price_released <= d, "PRICE_LAG_MIN too short for the measured price publication delay"
    assert fuel_released <= d, "FUELHH_LAG_MIN too short for the measured FUELHH release delay"
    assert CFG.price_lag_min % CFG.period_min == 0 and CFG.fuelhh_lag_min % CFG.period_min == 0


# 8. trailing spike threshold -----------------------------------------------------------------
WINDOW = pd.Timedelta(minutes=CFG.period_min * CFG.trailing_window_periods)


def test_trailing_threshold_isolation(raw_session: RawTables, base: pd.DataFrame) -> None:
    """Raw prices from the test month on change no training row's tau or label."""
    test_start = pd.Timestamp("2025-04-01", tz="UTC")
    r = copy_raw(raw_session)
    m = r.prices["startTime"] >= test_start
    r.prices.loc[m, "systemSellPrice"] = r.prices.loc[m, "systemSellPrice"] * 10 + 999
    pert = build_features(r, START, END)
    tr = base.index < test_start
    assert base.loc[tr, "tau_trailing_t"].notna().all()
    pd.testing.assert_series_equal(
        pert.loc[tr, "tau_trailing_t"], base.loc[tr, "tau_trailing_t"], check_exact=True
    )
    pd.testing.assert_series_equal(
        label(pert.loc[tr, "price_t"], pert.loc[tr, "tau_trailing_t"]),
        label(base.loc[tr, "price_t"], base.loc[tr, "tau_trailing_t"]),
        check_exact=True,
    )


@pytest.mark.parametrize("t", pick_targets(10, seed=21))
def test_trailing_tau_ignores_unpublished_prices(
    raw_session: RawTables, base: pd.DataFrame, t: pd.Timestamp
) -> None:
    """tau_trailing_t ignores prices after t - PRICE_LAG."""
    r = copy_raw(raw_session)
    m = r.prices["startTime"] > t - PRICE_LAG
    r.prices.loc[m, "systemSellPrice"] = r.prices.loc[m, "systemSellPrice"] * 10 + 999
    pert = build_features(r, START, END)
    assert not np.isnan(base.loc[t, "tau_trailing_t"])
    assert pert.loc[t, "tau_trailing_t"] == base.loc[t, "tau_trailing_t"]
    assert pert.loc[t, "price_p95_28d"] == base.loc[t, "price_p95_28d"]


@pytest.mark.parametrize("t", pick_targets(5, seed=22))
def test_trailing_tau_positive_control(
    raw_session: RawTables, base: pd.DataFrame, t: pd.Timestamp
) -> None:
    """Raising one in-window price (the window minimum) to 10x the window max moves the p95."""
    r = copy_raw(raw_session)
    p = r.prices
    inwin = (p["startTime"] <= t - PRICE_LAG) & (p["startTime"] > t - PRICE_LAG - WINDOW)
    wmax = p.loc[inwin, "systemSellPrice"].max()
    i = p.loc[inwin, "systemSellPrice"].idxmin()
    p.loc[i, "systemSellPrice"] = 10 * wmax
    pert = build_features(r, START, END)
    assert pert.loc[t, "tau_trailing_t"] != base.loc[t, "tau_trailing_t"]
    assert pert.loc[t, "price_p95_28d"] != base.loc[t, "price_p95_28d"]


@pytest.mark.parametrize("t", pick_targets(5, seed=23))
def test_price_t_changes_only_its_label(
    raw_session: RawTables, base: pd.DataFrame, t: pd.Timestamp
) -> None:
    """tau never uses price_t: moving price_t across tau flips y_t and changes nothing else at t."""
    tau = base.loc[t, "tau_trailing_t"]
    y0 = int(base.loc[t, "price_t"] > tau)
    r = copy_raw(raw_session)
    m = r.prices["startTime"] == t
    assert m.sum() == 1
    r.prices.loc[m, "systemSellPrice"] = tau - 1000.0 if y0 else tau + 1000.0
    pert = build_features(r, START, END)
    pd.testing.assert_series_equal(row(pert, t), row(base, t), check_exact=True)
    assert pert.loc[t, "tau_trailing_t"] == tau
    assert int(pert.loc[t, "price_t"] > pert.loc[t, "tau_trailing_t"]) == 1 - y0


# 9. NDF --------------------------------------------------------------------------------------
def test_ndf_uses_national_boundary_only(base: pd.DataFrame) -> None:
    """Decoy non-national NDF rows (7.77e6 MW) never reach the features."""
    assert base["ndf_mw"].notna().mean() > 0.95
    assert (base["ndf_mw"].dropna() < 1e6).all()


@pytest.mark.parametrize("t", pick_targets(6, seed=31))
def test_ndf_snapshot_is_latest_vintage_at_d(
    raw_session: RawTables, base: pd.DataFrame, t: pd.Timestamp
) -> None:
    """ndf_mw is the latest national vintage published by d."""
    nd = raw_session.ndf
    nd = nd[(nd["boundary"] == "N") & (nd["startTime"] == t) & (nd["publishTime"] <= t - LEAD)]
    latest = nd.sort_values("publishTime").iloc[-1]
    assert base.loc[t, "ndf_mw"] == latest["demand"]
    assert base.loc[t, "ndf_mw__publish_time"] == latest["publishTime"]
