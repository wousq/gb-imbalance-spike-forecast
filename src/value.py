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
                is_alert = p is not None and p[i] >= th[i]
                fixed = peak_slots[i] and (p is None or (fallback and not alerted_today))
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
