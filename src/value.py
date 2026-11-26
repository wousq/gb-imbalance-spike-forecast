"""Backtest a stylised imbalance-exposed battery on out-of-sample spike probabilities (SPEC §12.5).
CLI: ``python -m src.value [--threshold-mode trailing95]``.
"""

from __future__ import annotations

import argparse
import logging
import math
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import CFG, Config

log = logging.getLogger(__name__)

FIXED, ORACLE, ORACLE_FB = "fixed_schedule", "perfect_spike_forecast", "perfect_spike_with_fallback"


# ---------------------------------------------------------------------------------------------
# Slots (training window only)
# ---------------------------------------------------------------------------------------------


def local_slot(t: pd.DatetimeIndex, cfg: Config = CFG) -> np.ndarray:
    """Europe/London clock half-hour of day (0 = 00:00-00:30 ... 47 = 23:30-00:00)."""
    loc = pd.DatetimeIndex(t).tz_convert(cfg.local_tz)
    return np.asarray(loc.hour * 2 + loc.minute // 30, dtype="int64")


def local_day(t: pd.DatetimeIndex, cfg: Config = CFG) -> np.ndarray:
    """Europe/London calendar day as an integer code (days since epoch)."""
    loc = pd.DatetimeIndex(t).tz_convert(cfg.local_tz).tz_localize(None).normalize()
    return np.asarray(loc.asi8 // (86_400 * 10**9), dtype="int64")


def _in_window(slots: np.ndarray, window: tuple[int, int]) -> np.ndarray:
    """Mask slots inside a local-hour window that may wrap midnight."""
    lo, hi = window[0] * 2, window[1] * 2
    return (slots >= lo) & (slots < hi) if lo < hi else (slots >= lo) | (slots < hi)


def choose_slots(
    price: pd.Series, train_start: pd.Timestamp, test_start: pd.Timestamp, cfg: Config = CFG
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """(CHARGE_SLOTS, PEAK_SLOTS) from mean training-window prices per local slot.

    Charge: the ``battery_n_slots`` cheapest slots inside ``battery_charge_window`` (local hours,
    wrapping midnight); peak: the dearest inside ``battery_peak_window``. Only rows with
    ``train_start <= t < test_start`` are used. Ties break on the lower slot index.
    """
    p = price[(price.index >= train_start) & (price.index < test_start)].dropna()
    means = p.groupby(local_slot(p.index, cfg)).mean()
    idx = means.index.to_numpy()
    charge = means[_in_window(idx, cfg.battery_charge_window)]
    peak = means[_in_window(idx, cfg.battery_peak_window)]
    n = cfg.battery_n_slots
    ch = charge.sort_index().sort_values(kind="mergesort").index[:n]
    pk = peak.sort_index().sort_values(ascending=False, kind="mergesort").index[:n]
    return tuple(sorted(int(s) for s in ch)), tuple(sorted(int(s) for s in pk))


# ---------------------------------------------------------------------------------------------
# Battery simulation
# ---------------------------------------------------------------------------------------------


@dataclass
class Sim:
    """Per-half-hour energy flows at the grid connection (MWh) and the SoC after each step."""

    imports: np.ndarray
    exports: np.ndarray
    soc: np.ndarray
    alert: np.ndarray  # discharge driven by p_hat >= theta (not by the fallback schedule)
    soc_end: float


def simulate(
    valid: np.ndarray,
    p: np.ndarray | None,
    slot: np.ndarray,
    day: np.ndarray,
    charge_slots: np.ndarray,
    peak_slots: np.ndarray,
    theta: np.ndarray | float,
    fallback: bool,
    cfg: Config = CFG,
    soc0: float = 0.0,
    forced_fixed: np.ndarray | None = None,
) -> Sim:
    """Simulate the battery over consecutive half-hours and return its energy flows (MWh).

    Actions depend only on valid, p, slot masks, theta and SoC. Price is not an input, so the action
    at t cannot depend on price_t. p=None runs the fixed schedule.
    """
    n = len(valid)
    e_cap = cfg.battery_energy_mwh
    step = cfg.battery_power_mw * cfg.period_min / 60
    eta = math.sqrt(cfg.battery_rte)
    th = np.broadcast_to(np.asarray(theta, dtype="float64"), (n,))
    imp, exp_, socs, alert = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n, dtype=bool)
    soc = float(soc0)
    cur_day, alerted_today = None, False
    for i in range(n):
        if day[i] != cur_day:
            cur_day, alerted_today = day[i], False
        if valid[i]:
            if charge_slots[i]:
                if soc < e_cap:
                    e = min(step, (e_cap - soc) / eta)
                    imp[i] = e
                    soc = min(e_cap, soc + e * eta)
            else:
                forced = forced_fixed is not None and forced_fixed[i]
                is_alert = p is not None and not forced and p[i] >= th[i]
                fixed = peak_slots[i] and (p is None or forced or (fallback and not alerted_today))
                if (is_alert or fixed) and soc > 0:
                    e = min(step, soc * eta)
                    exp_[i] = e
                    soc = max(0.0, soc - e / eta)
                    if is_alert:
                        alert[i] = True
                        alerted_today = True
        socs[i] = soc
    return Sim(imports=imp, exports=exp_, soc=socs, alert=alert, soc_end=soc)


def settle(sim: Sim, price: np.ndarray, deg_cost: float) -> np.ndarray:
    """GBP per half-hour: exports earn price, imports pay price, degradation per MWh exported."""
    pr = np.nan_to_num(np.asarray(price, dtype="float64"))
    return (sim.exports - sim.imports) * pr - deg_cost * sim.exports


# ---------------------------------------------------------------------------------------------
# Strategies, theta selection and the full backtest
# ---------------------------------------------------------------------------------------------


def strategies(cfg: Config = CFG) -> dict[str, tuple[str | None, bool]]:
    """name -> (probability source, fallback). Source is a model name, 'oracle' or None (fixed)."""
    out: dict[str, tuple[str | None, bool]] = {FIXED: (None, False)}
    for m in cfg.value_models:
        out[f"forecast_{m}"] = (m, False)
        out[f"forecast_with_fallback_{m}"] = (m, True)
    out[ORACLE] = ("oracle", False)
    out[ORACLE_FB] = ("oracle", True)
    return out


def posthoc_strategies(cfg: Config = CFG) -> dict[str, tuple[str, bool]]:
    """List post-hoc rolling-rank strategies (designed after the results): name -> (model, fb)."""
    out: dict[str, tuple[str, bool]] = {}
    for m in cfg.value_models:
        out[f"rolling_rank_{m}"] = (m, False)
        out[f"rolling_rank_with_fallback_{m}"] = (m, True)
    return out


def rolling_rank_threshold(
    t: pd.DatetimeIndex, p: np.ndarray, noncharge: np.ndarray, day: np.ndarray, cfg: Config = CFG
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return (q_t, warm-up mask, quantile level) for the rolling-rank rule.

    q_t is the quantile at level 1 - K/N of p_hat over non-charge half-hours in [t - days, t),
    strictly before t; N is the median non-charge count per local day. Warm-up rows (fewer than
    ``rolling_rank_days`` days of predictions so far) follow the fixed schedule.
    """
    ns = pd.DatetimeIndex(t).as_unit("ns").asi8
    win = pd.Timedelta(days=cfg.rolling_rank_days).value
    per_day = pd.Series(noncharge).groupby(day).sum()
    level = 1 - cfg.rolling_rank_k / float(per_day.median())
    has = ~np.isnan(p)
    ok = np.flatnonzero(noncharge & has)
    times, vals = ns[ok], p[ok]
    q = np.full(len(ns), np.nan)
    first = ns[np.flatnonzero(has)[0]] if has.any() else np.iinfo("int64").max - win
    warm = ns < first + win
    for i in np.flatnonzero(noncharge & ~warm):
        lo = np.searchsorted(times, ns[i] - win, side="left")
        hi = np.searchsorted(times, ns[i], side="left")
        if hi > lo:
            q[i] = np.quantile(vals[lo:hi], level)
    return q, warm, level


def build_frame(
    preds: pd.DataFrame, price: pd.Series, mode: str, cfg: Config = CFG
) -> pd.DataFrame:
    """Return every test-month half-hour with price_t, y, fold and out-of-sample p_hat per model."""
    pr = preds[preds["threshold_mode"] == mode].copy()
    if "t" in pr.columns:
        pr = pr.set_index("t")
    months = sorted(pr["fold"].unique())
    start = pd.Timestamp(months[0] + "-01", tz="UTC")
    end = pd.Timestamp(months[-1] + "-01", tz="UTC") + pd.offsets.MonthBegin(1)
    t = pd.date_range(start, end, freq=f"{cfg.period_min}min", inclusive="left").as_unit("ns")
    f = pd.DataFrame(index=pd.DatetimeIndex(t, name="t"))
    f["fold"] = f.index.strftime("%Y-%m")
    f["price_t"] = price.reindex(f.index)
    f["y"] = pr["y"].reindex(f.index)
    for m in cfg.value_models:
        f[f"p_{m}"] = pr[cfg.model_registry[m][1]].reindex(f.index)
    f["p_oracle"] = f["y"]
    f["valid"] = f["price_t"].notna() & f["y"].notna()
    f["slot"] = local_slot(f.index, cfg)
    f["day"] = local_day(f.index, cfg)
    return f


def _p(frame: pd.DataFrame, source: str | None) -> np.ndarray | None:
    """Return p_hat for a source (-1 where missing), or None for the fixed schedule."""
    return None if source is None else frame[f"p_{source}"].fillna(-1.0).to_numpy()


def _slot_masks(frame: pd.DataFrame, slots: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Build per-row CHARGE/PEAK masks from each fold's slot schedule."""
    ch = np.zeros(len(frame), dtype=bool)
    pk = np.zeros(len(frame), dtype=bool)
    for fold, g in frame.groupby("fold", sort=False):
        row = slots.loc[fold]
        idx = frame.index.get_indexer(g.index)
        ch[idx] = np.isin(g["slot"].to_numpy(), row["charge_slots"])
        pk[idx] = np.isin(g["slot"].to_numpy(), row["peak_slots"])
    return ch, pk


def month_grids(
    frame: pd.DataFrame,
    ch: np.ndarray,
    pk: np.ndarray,
    source: str,
    fallback: bool,
    cfg: Config = CFG,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Each test month simulated alone (fresh battery) for every theta in the grid.

    Returns (trading revenue GBP before degradation, MWh exported), months x theta. Profit for a
    degradation cost ``c`` is ``revenue - c * exported`` (actions don't depend on ``c``).
    """
    rev, exp_ = {}, {}
    for fold, g in frame.groupby("fold", sort=True):
        idx = frame.index.get_indexer(g.index)
        p = _p(g, source)
        r, e = [], []
        for th in cfg.value_theta_grid:
            sim = simulate(
                g["valid"].to_numpy(),
                p,
                g["slot"].to_numpy(),
                g["day"].to_numpy(),
                ch[idx],
                pk[idx],
                th,
                fallback,
                cfg,
            )
            r.append(settle(sim, g["price_t"].to_numpy(), 0.0).sum())
            e.append(sim.exports.sum())
        rev[fold], exp_[fold] = r, e
    cols = list(cfg.value_theta_grid)
    return (
        pd.DataFrame.from_dict(rev, orient="index", columns=cols),
        pd.DataFrame.from_dict(exp_, orient="index", columns=cols),
    )


def select_theta(grid: pd.DataFrame, cfg: Config = CFG) -> pd.Series:
    """Choose theta per month: best total profit over strictly earlier months (default if < 3)."""
    out = {}
    months = list(grid.index)
    for k, month in enumerate(months):
        if k < cfg.value_min_prior_months:
            out[month] = cfg.theta_default
        else:
            tot = grid.iloc[:k].sum(axis=0)
            out[month] = float(tot.idxmax())  # first maximum = smallest theta on ties
    return pd.Series(out, name="theta")


@dataclass
class ValueResult:
    """Tables produced by one backtest run."""

    summary: pd.DataFrame
    monthly: pd.DataFrame
    theta: pd.DataFrame
    slots: pd.DataFrame
    cumulative: pd.DataFrame
    theta_sensitivity: pd.DataFrame


def fold_slots(price: pd.Series, months: list[str], cfg: Config = CFG) -> pd.DataFrame:
    """CHARGE/PEAK slots per test month, from that fold's training window."""
    rows = []
    start = pd.Timestamp(cfg.train_start, tz="UTC")
    for m in months:
        ch, pk = choose_slots(price, start, pd.Timestamp(m + "-01", tz="UTC"), cfg)
        rows.append({"fold": m, "charge_slots": ch, "peak_slots": pk})
    return pd.DataFrame(rows).set_index("fold")


def run_value(preds: pd.DataFrame, price: pd.Series, mode: str, cfg: Config = CFG) -> ValueResult:
    """Full backtest: slots, causal theta, continuous simulation, summary tables."""
    frame = build_frame(preds, price, mode, cfg)
    months = sorted(frame["fold"].unique())
    slots = fold_slots(price, months, cfg)
    ch, pk = _slot_masks(frame, slots)
    valid, slot, day = frame["valid"].to_numpy(), frame["slot"].to_numpy(), frame["day"].to_numpy()
    pr = frame["price_t"].to_numpy()
    span = frame.index[-1] - frame.index[0] + pd.Timedelta(minutes=cfg.period_min)
    years = span / pd.Timedelta(days=365)

    grids = {
        name: month_grids(frame, ch, pk, src, fb, cfg)
        for name, (src, fb) in strategies(cfg).items()
        if src not in (None, "oracle")
    }
    post = posthoc_strategies(cfg)
    ranks = {
        src: rolling_rank_threshold(
            frame.index, frame[f"p_{src}"].to_numpy(dtype="float64"), ~ch, day, cfg
        )
        for src in {v[0] for v in post.values()}
    }
    every = {**strategies(cfg), **post}
    summ, monthly, thetas, cum = [], {}, [], {}
    for deg in cfg.battery_deg_costs:
        res = {}
        for name, (source, fb) in strategies(cfg).items():
            if source is None:
                th = np.full(len(frame), np.nan)
            elif source == "oracle":
                th = np.full(len(frame), cfg.oracle_theta)
            else:
                rev, exported = grids[name]
                sel = select_theta(rev - deg * exported, cfg)
                th = frame["fold"].map(sel).to_numpy(dtype="float64")
                thetas += [
                    {"strategy": name, "deg_cost": deg, "month": m, "theta": v}
                    for m, v in sel.items()
                ]
            sim = simulate(valid, _p(frame, source), slot, day, ch, pk, th, fb, cfg)
            cash = settle(sim, pr, deg)
            res[name] = (sim, cash)
            monthly[(name, deg)] = pd.Series(cash, index=frame.index).groupby(frame["fold"]).sum()
            if deg == cfg.battery_deg_cost:
                cum[name] = pd.Series(cash, index=frame.index).cumsum()
        for name, (source, fb) in post.items():
            q, warm, _ = ranks[source]
            sim = simulate(
                valid, _p(frame, source), slot, day, ch, pk, q, fb, cfg, forced_fixed=warm
            )
            cash = settle(sim, pr, deg)
            res[name] = (sim, cash)
            monthly[(name, deg)] = pd.Series(cash, index=frame.index).groupby(frame["fold"]).sum()
            if deg == cfg.battery_deg_cost:
                cum[name] = pd.Series(cash, index=frame.index).cumsum()
        base = res[FIXED][1].sum()
        orc = res[ORACLE][1].sum()
        orc_fb = res[ORACLE_FB][1].sum()
        for name, (sim, cash) in res.items():
            dis = sim.exports > 0
            total = float(cash.sum())
            exported = float(sim.exports.sum())
            fb = every[name][1]
            summ.append(
                {
                    "strategy": name,
                    "posthoc": name in post,
                    "deg_cost": deg,
                    "profit_gbp": total,
                    "gbp_per_mw_year": total / cfg.battery_power_mw / years,
                    "mwh_exported": exported,
                    "cycles_per_year": exported / cfg.battery_energy_mwh / years,
                    "discharge_halfhours": int(dis.sum()),
                    "share_discharge_on_spikes": float(frame["y"].to_numpy()[dis].mean())
                    if dis.any()
                    else float("nan"),
                    "uplift_vs_fixed_gbp": total - base,
                    "uplift_vs_fixed_pct": (total - base) / abs(base) * 100
                    if base
                    else float("nan"),
                    "pct_of_oracle": total / orc * 100 if orc else float("nan"),
                    "pct_of_matching_oracle": total / (orc_fb if fb else orc) * 100
                    if (orc_fb if fb else orc)
                    else float("nan"),
                }
            )
    monthly_df = pd.DataFrame(monthly)
    monthly_df.columns = [f"{s}__deg{int(d)}" for s, d in monthly_df.columns]
    # theta sensitivity (diagnostic, in-sample over the test period; never used for selection)
    sens = {}
    for name in (
        f"forecast_{cfg.value_models[0]}",
        f"forecast_with_fallback_{cfg.value_models[0]}",
    ):
        source, fb = strategies(cfg)[name]
        sens[name] = [
            settle(
                simulate(valid, _p(frame, source), slot, day, ch, pk, th, fb, cfg),
                pr,
                cfg.battery_deg_cost,
            ).sum()
            for th in cfg.value_theta_grid
        ]
    sens_df = pd.DataFrame(sens, index=pd.Index(cfg.value_theta_grid, name="theta"))
    slots_out = slots.assign(
        charge_slots=[" ".join(_fmt_slot(s) for s in v) for v in slots["charge_slots"]],
        peak_slots=[" ".join(_fmt_slot(s) for s in v) for v in slots["peak_slots"]],
    )
    return ValueResult(
        summary=pd.DataFrame(summ),
        monthly=monthly_df,
        theta=pd.DataFrame(thetas),
        slots=slots_out,
        cumulative=pd.DataFrame(cum),
        theta_sensitivity=sens_df,
    )


def _fmt_slot(s: int) -> str:
    """Format a slot index as local HH:MM."""
    return f"{s // 2:02d}:{(s % 2) * 30:02d}"


# ---------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    """Run the backtest on reports/predictions.parquet and write reports/value/."""
    from src.value_report import write_value_reports

    ap = argparse.ArgumentParser(description="Battery value backtest on out-of-sample predictions.")
    ap.add_argument(
        "--threshold-mode", default=CFG.primary_threshold_mode, choices=list(CFG.threshold_modes)
    )
    args = ap.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stdout
    )
    preds = pd.read_parquet(CFG.reports_dir / "predictions.parquet")
    feats = pd.read_parquet(CFG.processed_dir / CFG.features_file, columns=["t", "price_t"])
    price = feats.set_index("t")["price_t"]
    res = run_value(preds, price, args.threshold_mode, CFG)
    write_value_reports(res, args.threshold_mode, CFG)
    main_deg = res.summary[res.summary["deg_cost"] == CFG.battery_deg_cost]
    cols = ["strategy", "gbp_per_mw_year", "uplift_vs_fixed_pct", "pct_of_oracle"]
    print(main_deg[cols].round(1).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
