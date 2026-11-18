"""Save and load the final model, score single half-hours and benchmark latency (SPEC §8.3-8.4)."""

from __future__ import annotations

import pickle
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.config import CFG, Config

if TYPE_CHECKING:
    from src.train_eval import Calibrator, FoldResult


# ---------------------------------------------------------------------------------------------
# Single-row scoring, persistence and latency
# ---------------------------------------------------------------------------------------------


@dataclass
class ModelBundle:
    """Final-fold LightGBM booster plus its calibrator (what ``--score-latest`` loads)."""

    booster: lgb.Booster
    calibrator: Calibrator
    tau: float
    mode: str
    feature_columns: tuple[str, ...]

    def predict(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:  # noqa: N803
        """Return raw and calibrated probabilities for the rows of X."""
        raw = self.booster.predict(X.loc[:, list(self.feature_columns)])
        return raw, self.calibrator.predict_iso(raw)


def bundle_from(res: FoldResult, mode: str, cfg: Config = CFG) -> ModelBundle:
    """Bundle a fold's booster and calibrator for saving."""
    return ModelBundle(
        booster=res.booster.booster_,
        calibrator=res.calibrator,
        tau=res.tau,
        mode=mode,
        feature_columns=cfg.feature_columns,
    )


def save_bundle(b: ModelBundle, cfg: Config = CFG) -> None:
    """Save the booster (text) and calibrator (pickle) to the reports directory."""
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    b.booster.save_model(str(cfg.reports_dir / cfg.model_file))
    meta = {
        "calibrator": b.calibrator,
        "tau": b.tau,
        "mode": b.mode,
        "feature_columns": b.feature_columns,
    }
    with open(cfg.reports_dir / cfg.calibrator_file, "wb") as fh:
        pickle.dump(meta, fh)


def load_bundle(cfg: Config = CFG) -> ModelBundle:
    """Load the bundle written by save_bundle."""
    booster = lgb.Booster(model_file=str(cfg.reports_dir / cfg.model_file))
    with open(cfg.reports_dir / cfg.calibrator_file, "rb") as fh:
        meta = pickle.load(fh)  # noqa: S301 - our own artefact
    return ModelBundle(booster=booster, **meta)


def score_single(
    t: object, raw: Any, model: ModelBundle, cfg: Config = CFG
) -> tuple[float, pd.DataFrame]:
    """Build ``X_t`` from raw tables (3-day lookback, same path as batch) and score it.

    Returns the calibrated probability ``p_hat_t`` and the one-row feature frame.
    """
    from src.features import features_single

    x = features_single(t, raw, cfg)
    _, p = model.predict(x)
    return float(p[0]), x


def latency_benchmark(raw: Any, model: ModelBundle, cfg: Config = CFG) -> dict[str, Any]:
    """SPEC §8.3: batch month (median of runs) and single-row p50/p95 in milliseconds."""
    from src.features import build_features

    m0 = pd.Timestamp(cfg.latency_month + "-01", tz="UTC")
    m1 = m0 + pd.offsets.MonthBegin(1)
    runs = []
    for _ in range(cfg.latency_batch_runs):
        t0 = time.perf_counter()
        feats = build_features(raw, m0, m1, cfg)
        model.predict(feats)
        runs.append(time.perf_counter() - t0)
    rng = np.random.default_rng(cfg.seed)
    slots = pd.date_range(m0, m1, freq="30min", inclusive="left")
    times = []
    for i in rng.choice(len(slots), size=cfg.latency_single_n, replace=True):
        t0 = time.perf_counter()
        score_single(slots[i], raw, model, cfg)
        times.append((time.perf_counter() - t0) * 1000)
    return {
        "month": cfg.latency_month,
        "batch_rows": int(len(slots)),
        "batch_seconds_median": float(np.median(runs)),
        "batch_seconds_runs": [float(r) for r in runs],
        "single_n": cfg.latency_single_n,
        "lookback_days": cfg.single_lookback_days,
        "single_ms_p50": float(np.percentile(times, 50)),
        "single_ms_p95": float(np.percentile(times, 95)),
    }


def next_slot(now: pd.Timestamp, cfg: Config = CFG) -> pd.Timestamp:
    """First spine slot ``t`` with ``t - lead >= now`` (rounded up to the next 30-min slot)."""
    return (now + pd.Timedelta(minutes=cfg.decision_lead_min)).ceil(f"{cfg.period_min}min")


def score_latest(cfg: Config = CFG) -> int:
    """``--score-latest``: refresh recent raw data, score the next deliverable half-hour."""
    from src.features import load_raw_tables
    from src.ingest import ingest_range

    model = load_bundle(cfg)
    now = pd.Timestamp.now(tz="UTC")
    today = now.date()
    ingest_range(
        today - pd.Timedelta(days=cfg.score_refresh_days - cfg.forecast_lookback_days),
        today,
        cfg=cfg,
    )
    t = next_slot(now, cfg)
    raw = load_raw_tables(t, t + pd.Timedelta(minutes=cfg.period_min), cfg)
    p, x = score_single(t, raw, model, cfg)
    contrib = model.booster.predict(x.loc[:, list(model.feature_columns)], pred_contrib=True)[0]
    top = pd.Series(contrib[:-1], index=model.feature_columns).sort_values(
        key=np.abs, ascending=False
    )
    print(
        f"now={now:%Y-%m-%d %H:%M}Z  t={t:%Y-%m-%d %H:%M}Z  (decision time "
        f"{t - pd.Timedelta(minutes=cfg.decision_lead_min):%H:%M}Z)"
    )
    tau = float(x.iloc[0]["tau_trailing_t"]) if model.mode == "trailing95" else model.tau
    print(f"P(System Price > {tau:.2f} GBP/MWh) = {p:.4f}   [threshold mode {model.mode}]")
    print("top 5 contributions (log-odds):")
    for name, v in top.head(5).items():
        print(f"  {name:<22} {v:+.3f}   (x = {x.iloc[0][name]:.4g})")
    return 0
