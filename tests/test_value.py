"""Battery value backtest (SPEC §12.5) on small toy series, offline."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pandas as pd
import pytest

from src.config import CFG
from src.value import (
    FIXED,
    ORACLE,
    choose_slots,
    local_day,
    local_slot,
    posthoc_strategies,
    rolling_rank_threshold,
    run_value,
    select_theta,
    settle,
    simulate,
    strategies,
)

ETA = math.sqrt(CFG.battery_rte)


def _toy_days(n_days: int = 2, start: str = "2025-01-06") -> pd.DatetimeIndex:
    # January: Europe/London = UTC, so local slots equal UTC slots
    """Return n_days of UTC half-hours in January (local time equals UTC)."""
    return pd.date_range(start, periods=48 * n_days, freq="30min", tz="UTC").as_unit("ns")


def _masks(t: pd.DatetimeIndex, charge: set[int], peak: set[int]):
    """Return slots, local days and CHARGE/PEAK masks for given slot sets."""
    slot = local_slot(t)
    return slot, local_day(t), np.isin(slot, list(charge)), np.isin(slot, list(peak))


def test_fixed_schedule_matches_hand_computation() -> None:
    """The fixed schedule's flows and profit match a hand calculation."""
    t = _toy_days(2)
    slot, day, ch, pk = _masks(t, {0, 1, 2, 3}, {36, 37, 38, 39})
    price = np.where(ch, 10.0, np.where(pk, 100.0, 50.0))
    sim = simulate(np.ones(len(t), bool), None, slot, day, ch, pk, np.nan, False)
    # per day: import 4 x 0.5 MWh (SoC ~1.876 < 2), then export it all back: 2.0 * eta^2 MWh
    assert sim.imports.sum() == pytest.approx(4.0)
    assert sim.exports.sum() == pytest.approx(2 * 2.0 * CFG.battery_rte)
    per_day = 2.0 * CFG.battery_rte * 100 - 2.0 * 10 - CFG.battery_deg_cost * 2.0 * CFG.battery_rte
    assert settle(sim, price, CFG.battery_deg_cost).sum() == pytest.approx(2 * per_day)
    assert sim.soc_end == pytest.approx(0.0, abs=1e-12)


def test_soc_bounds_and_energy_accounting() -> None:
    """SoC stays in [0, E] and energy balances with the efficiencies."""
    rng = np.random.default_rng(0)
    t = _toy_days(10)
    slot, day, ch, pk = _masks(t, {0, 1, 2, 3, 46, 47}, {34, 35, 36, 37})
    p = rng.random(len(t))
    valid = rng.random(len(t)) > 0.05
    for soc0 in (0.0, 1.3):
        sim = simulate(valid, p, slot, day, ch, pk, 0.6, True, soc0=soc0)
        assert (sim.soc >= -1e-12).all() and (sim.soc <= CFG.battery_energy_mwh + 1e-12).all()
        assert sim.exports.sum() <= CFG.battery_rte * sim.imports.sum() + soc0 * ETA + 1e-9
        balance = soc0 + ETA * sim.imports.sum() - sim.exports.sum() / ETA
        assert sim.soc_end == pytest.approx(balance)
        assert (sim.imports[~valid] == 0).all() and (sim.exports[~valid] == 0).all()
        step = CFG.battery_power_mw * CFG.period_min / 60
        assert sim.imports.max() <= step + 1e-12 and sim.exports.max() <= step + 1e-12


def test_never_discharges_in_charge_slot() -> None:
    """No strategy discharges in a CHARGE_SLOT."""
    t = _toy_days(5)
    slot, day, ch, pk = _masks(t, {0, 1, 2, 3}, {36, 37, 38, 39})
    always = np.ones(len(t))
    for fb in (False, True):
        sim = simulate(np.ones(len(t), bool), always, slot, day, ch, pk, 0.0, fb, soc0=2.0)
        assert (sim.exports[ch] == 0).all()
        assert sim.exports.sum() > 0


def test_actions_do_not_depend_on_price() -> None:
    """Actions cannot depend on price_t; settlement does."""
    rng = np.random.default_rng(1)
    t = _toy_days(6)
    slot, day, ch, pk = _masks(t, {2, 3, 4, 5}, {34, 35, 36, 37})
    p = rng.random(len(t))
    price = rng.normal(80, 30, len(t))
    a = simulate(np.ones(len(t), bool), p, slot, day, ch, pk, 0.7, True)
    price2 = price * 10 + 999
    import inspect

    # the action simulator has no price input at all, so actions can't depend on price_t
    assert not any("price" in name for name in inspect.signature(simulate).parameters)
    assert settle(a, price, 10).sum() != settle(a, price2, 10).sum()


def test_theta_uses_only_earlier_months() -> None:
    """theta for month k depends only on months before k."""
    rng = np.random.default_rng(2)
    months = [f"2025-{m:02d}" for m in range(1, 9)]
    grid = pd.DataFrame(
        rng.normal(size=(8, len(CFG.value_theta_grid))),
        index=months,
        columns=list(CFG.value_theta_grid),
    )
    th = select_theta(grid)
    assert (th.iloc[: CFG.value_min_prior_months] == CFG.theta_default).all()
    for k in range(CFG.value_min_prior_months, 8):
        g2 = grid.copy()
        g2.iloc[k:] = rng.normal(size=g2.iloc[k:].shape) * 100  # month k and later
        assert select_theta(g2).iloc[k] == th.iloc[k]
        assert th.iloc[k] == float(grid.iloc[:k].sum().idxmax())


def test_slots_use_training_window_only() -> None:
    """Charge and peak slots come from the training window only."""
    t = pd.date_range("2024-01-01", "2024-04-01", freq="30min", tz="UTC", inclusive="left")
    rng = np.random.default_rng(3)
    price = pd.Series(
        rng.normal(70, 20, len(t)) + 30 * np.sin(np.arange(len(t)) / 48 * 2 * np.pi), index=t
    )
    test_start = pd.Timestamp("2024-03-01", tz="UTC")
    start = pd.Timestamp("2024-01-01", tz="UTC")
    ch, pk = choose_slots(price, start, test_start)
    p2 = price.copy()
    p2[p2.index >= test_start] = p2[p2.index >= test_start] * 10 + 999
    assert choose_slots(p2, start, test_start) == (ch, pk)
    assert len(ch) == len(pk) == CFG.battery_n_slots
    assert all(s >= 44 or s < 14 for s in ch) and all(14 <= s < 44 for s in pk)


# ---- end to end on a toy market with clear spikes -------------------------------------------


def _toy_market(seed: int = 5):
    """Jan-Jun 2024: daily shape plus clear daytime spikes; noisy forecasts and a perfect label."""
    rng = np.random.default_rng(seed)
    t = pd.date_range("2024-01-01", "2024-07-01", freq="30min", tz="UTC", inclusive="left").as_unit(
        "ns"
    )
    hours = np.asarray(t.hour + t.minute / 60, dtype=float)
    base = 60 + 25 * np.sin((hours - 9) / 24 * 2 * np.pi) + rng.normal(0, 5, len(t))
    spike = (rng.random(len(t)) < 0.02) & (hours >= 8) & (hours < 21)
    price = pd.Series(np.where(spike, 900.0, base), index=t)
    test = t >= pd.Timestamp("2024-02-01", tz="UTC")
    y = spike[test].astype(int)
    noisy = np.clip(y * 0.6 + rng.random(test.sum()) * 0.5, 0, 1)
    preds = pd.DataFrame(
        {
            "t": t[test],
            "fold": t[test].strftime("%Y-%m"),
            "threshold_mode": "trailing95",
            "y": y,
            "tau": 200.0,
            "p_lgbm_iso": noisy,
            "p_logreg": rng.random(test.sum()),
            "p_persist_max24": np.clip(noisy + rng.normal(0, 0.2, test.sum()), 0, 1),
        }
    )
    return preds, price


@pytest.fixture(scope="module")
def toy_result():
    """Run the backtest once on the toy market."""
    preds, price = _toy_market()
    cfg = dataclasses.replace(CFG, train_start="2024-01-01")
    return run_value(preds, price, "trailing95", cfg), preds, price, cfg


def test_oracle_dominates_and_outputs(toy_result) -> None:
    """The oracle beats every forecast-only strategy and every output is present."""
    res, *_ = toy_result
    s = res.summary[res.summary["deg_cost"] == CFG.battery_deg_cost].set_index("strategy")
    assert set(s.index) == set(strategies()) | set(posthoc_strategies())
    assert (
        s.loc[list(posthoc_strategies()), "posthoc"].all()
        and not s.loc[list(strategies()), "posthoc"].any()
    )
    for name in s.index:
        if name.startswith("forecast_"):
            assert s.loc[ORACLE, "profit_gbp"] >= s.loc[name, "profit_gbp"], name
    assert s.loc[ORACLE, "share_discharge_on_spikes"] == 1.0
    assert s.loc["forecast_lgbm", "profit_gbp"] > s.loc["forecast_logreg", "profit_gbp"]
    assert s.loc[FIXED, "uplift_vs_fixed_gbp"] == 0.0
    assert len(res.theta) and set(res.theta["month"]) == {f"2024-0{m}" for m in range(2, 7)}


def test_last_month_prices_change_profit_not_actions(toy_result) -> None:
    """Changing last-month prices changes profit but not the actions."""
    res, preds, price, cfg = toy_result
    p2 = price.copy()
    last = p2.index >= pd.Timestamp("2024-06-01", tz="UTC")
    p2[last] = p2[last] * 3 + 50  # last test month only: no later theta or slot depends on it
    res2 = run_value(preds, p2, "trailing95", cfg)
    a = res.summary.set_index(["strategy", "deg_cost"])
    b = res2.summary.set_index(["strategy", "deg_cost"])
    pd.testing.assert_series_equal(a["mwh_exported"], b["mwh_exported"])
    pd.testing.assert_series_equal(a["discharge_halfhours"], b["discharge_halfhours"])
    assert (a["profit_gbp"] != b["profit_gbp"]).any()
    early = [c for c in res.monthly.index if c < "2024-06"]
    pd.testing.assert_frame_equal(res.monthly.loc[early], res2.monthly.loc[early])


def test_theta_by_month_ignores_later_predictions(toy_result) -> None:
    """theta choices ignore predictions from later months."""
    res, preds, price, cfg = toy_result
    p2 = preds.copy()
    late = p2["fold"] >= "2024-05"
    p2.loc[late, "p_lgbm_iso"] = 1 - p2.loc[late, "p_lgbm_iso"]
    res2 = run_value(p2, price, "trailing95", cfg)
    key = ["strategy", "deg_cost", "month"]
    a = res.theta.set_index(key)["theta"]
    b = res2.theta.set_index(key)["theta"]
    upto = a.index.get_level_values("month") <= "2024-05"  # theta for May uses Feb-Apr only
    pd.testing.assert_series_equal(a[upto], b[upto])


# ---- post-hoc rolling-rank rule -------------------------------------------------------------


def _rank_setup(n_days: int = 20, seed: int = 8):
    """Return toy half-hours, slots, days, masks and random p_hat for the rolling-rank tests."""
    t = _toy_days(n_days)
    slot, day, ch, pk = _masks(t, {0, 1, 2, 3}, {36, 37, 38, 39})
    p = np.random.default_rng(seed).random(len(t))
    return t, slot, day, ch, pk, p


def test_rolling_rank_threshold_uses_only_earlier_predictions() -> None:
    """q_t depends only on p_hat strictly before t."""
    t, slot, day, ch, pk, p = _rank_setup()
    q, warm, level = rolling_rank_threshold(t, p, ~ch, day)
    assert level == pytest.approx(1 - CFG.rolling_rank_k / 44)
    for k in (400, 500, 777):
        p2 = p.copy()
        p2[k:] = 1 - p2[k:]  # change p_hat at and after index k
        q2, _, _ = rolling_rank_threshold(t, p2, ~ch, day)
        np.testing.assert_array_equal(q2[: k + 1], q[: k + 1])
    assert np.isnan(q[warm]).all() and not np.isnan(q[~warm & ~ch]).any()


def test_rolling_rank_never_discharges_in_charge_slot() -> None:
    """The rolling-rank rule never discharges in a CHARGE_SLOT."""
    t, slot, day, ch, pk, p = _rank_setup()
    q, warm, _ = rolling_rank_threshold(t, p, ~ch, day)
    for fb in (False, True):
        sim = simulate(
            np.ones(len(t), bool), p, slot, day, ch, pk, q, fb, soc0=2.0, forced_fixed=warm
        )
        assert (sim.exports[ch] == 0).all() and sim.exports.sum() > 0


def test_rolling_rank_discharges_about_k_per_day() -> None:
    """With SoC never binding, about K half-hours a day clear the rolling quantile."""
    t, slot, day, ch, pk, p = _rank_setup(n_days=40)
    q, warm, _ = rolling_rank_threshold(t, p, ~ch, day)
    big = dataclasses.replace(CFG, battery_energy_mwh=1e6)
    sim = simulate(
        np.ones(len(t), bool), p, slot, day, ch, pk, q, False, big, soc0=1e5, forced_fixed=warm
    )
    per_day = pd.Series(sim.exports[~warm] > 0).groupby(day[~warm]).sum()
    assert abs(per_day.mean() - CFG.rolling_rank_k) < 0.5


def test_rolling_rank_uses_fixed_schedule_during_warm_up() -> None:
    """For the first rolling_rank_days days the rule behaves exactly like the fixed schedule."""
    t, slot, day, ch, pk, p = _rank_setup()
    q, warm, _ = rolling_rank_threshold(t, p, ~ch, day)
    assert warm.sum() == CFG.rolling_rank_days * 48
    ranked = simulate(np.ones(len(t), bool), p, slot, day, ch, pk, q, False, forced_fixed=warm)
    fixed = simulate(np.ones(len(t), bool), None, slot, day, ch, pk, np.nan, False)
    np.testing.assert_array_equal(ranked.exports[warm], fixed.exports[warm])
    np.testing.assert_array_equal(ranked.imports[warm], fixed.imports[warm])
    assert not np.array_equal(ranked.exports[~warm], fixed.exports[~warm])
