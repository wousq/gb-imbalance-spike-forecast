"""Walk-forward pieces: folds, metrics, baselines, calibration, persistence, end-to-end run."""

from __future__ import annotations

import dataclasses
import time

import numpy as np
import pandas as pd
import pytest

from src.config import CFG
from src.features import build_features
from src.train_eval import (
    Calibrator,
    Fold,
    SeasonalPrior,
    bundle_from,
    compute_tau,
    load_bundle,
    make_folds,
    next_slot,
    precision_at_top,
    reliability,
    run_fold,
    save_bundle,
    score_single,
    walk_forward,
)


def test_folds_are_22_chronological_expanding_months() -> None:
    """There are 22 contiguous, expanding monthly folds in UTC."""
    folds = make_folds()
    assert len(folds) == 22
    assert folds[0].test_start == pd.Timestamp("2025-01-01", tz="UTC")
    assert folds[-1].test_end == pd.Timestamp("2026-11-01", tz="UTC")
    for a, b in zip(folds, folds[1:], strict=False):
        assert a.test_end == b.test_start  # contiguous, non-overlapping
        assert a.train_start == b.train_start  # expanding
    assert all(f.train_start == pd.Timestamp("2024-01-01", tz="UTC") for f in folds)
    assert all(str(f.test_start.tz) == "UTC" for f in folds)


def test_precision_at_top_toy() -> None:
    """Precision at the top fraction counts the right rows."""
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1])
    p = np.linspace(1, 0, len(y))  # descending scores
    hits, k = precision_at_top(y, p, 0.05)
    assert k == 2 and hits == 1  # ceil(0.05 * 21) = 2, top two are [1, 0]
    hits, k = precision_at_top(y, p, 0.15)
    assert k == 4 and hits == 2


def test_tau_quantile_linear() -> None:
    """tau uses the linear 95th percentile or the fixed threshold."""
    s = pd.Series(np.arange(101, dtype=float))
    assert compute_tau(s, "quantile95") == 95.0
    assert compute_tau(s, "fixed200") == CFG.fixed_threshold_gbp
    with pytest.raises(ValueError):
        compute_tau(s, "nope")


def test_baseline1_probabilities_in_open_unit_interval() -> None:
    """The seasonal prior stays strictly inside (0, 1) and ranks cells correctly."""
    idx = pd.date_range("2024-01-01", periods=48 * 14, freq="30min", tz="UTC")
    df = pd.DataFrame(
        {
            "halfhour_utc_idx": idx.hour * 2 + idx.minute // 30,
            "is_weekend": (idx.dayofweek >= 5).astype(float),
        },
        index=idx,
    )
    y = pd.Series((idx.hour == 17).astype(int), index=idx)  # cells with all-0 and all-1 labels
    p = SeasonalPrior().fit(df, y).predict(df)
    assert ((p > 0) & (p < 1)).all()
    assert p[idx.hour == 17].min() > p[idx.hour != 17].max()


def test_calibrator_is_monotone() -> None:
    """Isotonic and sigmoid calibrators are monotone and bounded."""
    rng = np.random.default_rng(0)
    raw = rng.random(3000)
    y = (rng.random(3000) < raw**2).astype(int)
    cal = Calibrator.fit(raw, y)
    assert not cal.iso_fallback
    grid = np.linspace(0, 1, 501)
    assert (np.diff(cal.predict_iso(grid)) >= 0).all()
    assert (np.diff(cal.predict_sig(grid)) > 0).all()
    assert ((cal.predict_iso(grid) >= 0) & (cal.predict_iso(grid) <= 1)).all()


def test_calibrator_falls_back_to_sigmoid_with_few_positives() -> None:
    """Few calibration positives switch isotonic to the sigmoid."""
    raw = np.linspace(0, 1, 400)
    y = np.zeros(400, dtype=int)
    y[-10:] = 1
    cal = Calibrator.fit(raw, y)
    assert cal.iso_fallback
    np.testing.assert_array_equal(cal.predict_iso(raw), cal.predict_sig(raw))


def test_reliability_bins() -> None:
    """Reliability uses equal-count bins covering every row."""
    rng = np.random.default_rng(1)
    p = rng.random(1000)
    r = reliability((rng.random(1000) < p).astype(int), p, 10)
    assert len(r) == 10 and r["count"].sum() == 1000
    assert r["mean_pred"].is_monotonic_increasing


def test_next_slot() -> None:
    """The live slot is the first t with t - 60 min >= now."""
    now = pd.Timestamp("2026-11-29 12:34:56", tz="UTC")
    t = next_slot(now)
    assert t == pd.Timestamp("2026-11-29 14:00", tz="UTC")
    assert t - pd.Timedelta(minutes=60) >= now
    assert next_slot(pd.Timestamp("2026-11-29 12:30", tz="UTC")) == pd.Timestamp(
        "2026-11-29 13:30", tz="UTC"
    )


# ---- end-to-end on synthetic data ------------------------------------------------------------


def synthetic_features(months: int = 6, seed: int = 0) -> pd.DataFrame:
    """A feature-table-shaped frame with a learnable spike signal (no raw data needed)."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(
        "2024-01-01",
        pd.Timestamp("2024-01-01") + pd.DateOffset(months=months),
        freq="30min",
        tz="UTC",
        inclusive="left",
        name="t",
    )
    n = len(idx)
    df = pd.DataFrame(
        rng.normal(size=(n, len(CFG.feature_columns))), columns=list(CFG.feature_columns), index=idx
    )
    df.loc[rng.random(n) < 0.05, "demand_fc_mw"] = np.nan  # NaNs pass through
    df["is_weekend"] = (idx.dayofweek >= 5).astype(float)
    df["halfhour_utc_idx"] = idx.hour * 2 + idx.minute // 30
    signal = 1.5 * df["residual_load_mw"].fillna(0) + 1.0 * df["price_last"]
    df["price_t"] = 70 + 40 * signal + rng.normal(0, 30, n)
    df["niv_t"] = rng.normal(size=n)
    tau = df["price_t"].rolling(CFG.trailing_window_periods, min_periods=CFG.trailing_min_periods)
    df["tau_trailing_t"] = tau.quantile(0.95).shift(CFG.kP)
    df["price_p95_28d"] = df["tau_trailing_t"]
    return df


def test_end_to_end_walk_forward_and_reports(tmp_path) -> None:
    """The walk-forward runs end to end on synthetic data and writes every artefact."""
    cfg = dataclasses.replace(
        CFG,
        first_test_month="2024-05",
        last_test_month="2024-06",
        reports_dir=tmp_path,
        readme_path=tmp_path / "README.md",
    )
    (tmp_path / "README.md").write_text("x\n<!-- RESULTS:START -->\nold\n<!-- RESULTS:END -->\n")
    df = synthetic_features()
    t0 = time.perf_counter()
    wf = walk_forward(df, cfg.threshold_modes, make_folds(cfg), cfg)
    from src.report import write_reports

    lat = {
        "batch_rows": 1,
        "batch_seconds_median": 0.1,
        "batch_seconds_runs": [0.1],
        "single_ms_p50": 1.0,
        "single_ms_p95": 2.0,
        "single_n": 1,
        "lookback_days": 30,
    }
    write_reports(wf, lat, cfg)
    assert time.perf_counter() - t0 < 30
    assert set(wf.by_fold["fold"]) == {"2024-05", "2024-06"}
    n_models = len(set(wf.by_fold["model"]))
    assert n_models == len(cfg.model_registry)
    assert len(wf.by_fold) == len(cfg.threshold_modes) * 2 * n_models
    lg = wf.pooled.set_index(["threshold_mode", "model"])
    for mode in cfg.threshold_modes:
        assert lg.loc[(mode, "lgbm"), "pr_auc"] > lg.loc[(mode, "baseline1"), "pr_auc"]
    # trailing95 labels use each row's own threshold
    tr = wf.preds[wf.preds.threshold_mode == "trailing95"]
    np.testing.assert_array_equal(tr["tau"].to_numpy(), df.loc[tr.index, "tau_trailing_t"])
    assert (tr["y"] == (df.loc[tr.index, "price_t"] > df.loc[tr.index, "tau_trailing_t"])).all()
    assert len(wf.paired) and {"mean_diff", "ci_low", "ci_high", "months_won"} <= set(wf.paired)
    for name in [
        "metrics_by_fold.csv",
        "metrics_summary.json",
        "summary.md",
        "predictions.parquet",
        "reliability_lgbm.png",
        "reliability_logreg.png",
        "pr_curves.png",
        "pr_auc_by_fold.png",
        "feature_importance_shap.png",
        "latency.json",
        "tau_by_fold.csv",
        "paired_comparison.csv",
        "positive_rate_by_month.csv",
        "positive_rate_by_month.png",
        "metrics_headline.csv",
    ]:
        assert (tmp_path / name).exists(), name
    pred = pd.read_parquet(tmp_path / "predictions.parquet")
    assert {
        "t",
        "fold",
        "y",
        "tau",
        "p_baseline1",
        "p_logreg",
        "p_lgbm_raw",
        "p_lgbm_iso",
        "p_lgbm_sig",
    } <= set(pred.columns)
    readme = (tmp_path / "README.md").read_text()
    assert "STALE_BLOCK" not in readme and "Seasonal prior" in readme
    # tau per fold comes from that fold's training window only
    tau = wf.preds[wf.preds.threshold_mode == "quantile95"].groupby("fold")["tau"].first()
    train_may = df[(df.index < pd.Timestamp("2024-05-01", tz="UTC"))]["price_t"]
    assert tau["2024-05"] == compute_tau(train_may, "quantile95")


def test_bundle_roundtrip_and_score_single(tmp_path) -> None:
    """A saved bundle reloads and single-row scores equal batch scores."""
    from tests.conftest import make_synthetic_raw

    cfg = dataclasses.replace(CFG, reports_dir=tmp_path)
    raw = make_synthetic_raw(seed=3, start="2024-12-28", days=100)
    start = pd.Timestamp("2025-01-01", tz="UTC")
    feats = build_features(raw, start, pd.Timestamp("2025-04-06", tz="UTC"))
    fold = Fold(
        0, start, pd.Timestamp("2025-04-01", tz="UTC"), pd.Timestamp("2025-04-06", tz="UTC")
    )
    res = run_fold(feats, fold, "quantile95", cfg)
    save_bundle(bundle_from(res, "quantile95", cfg), cfg)
    b = load_bundle(cfg)
    for t in (
        pd.Timestamp("2025-04-02 17:30", tz="UTC"),
        pd.Timestamp("2025-04-05 03:00", tz="UTC"),
    ):
        p, x = score_single(t, raw, b)
        _, p_batch = b.predict(feats.loc[[t]])
        assert p == p_batch[0]
        assert p == res.preds.loc[t, "p_lgbm_iso"]


# ---- persistence baselines, price-only ablation, registry -----------------------------------


def test_registry_has_all_models() -> None:
    """The model registry includes every required model."""
    required = {"baseline1", "logreg", "persist_last", "persist_max24", "lgbm_price_only", "lgbm"}
    assert required <= set(CFG.model_registry)


def test_persistence_scores_use_only_feature_frame_columns() -> None:
    """Persistence scores depend only on price_last, price_max_24h and tau."""
    from src.train_eval import persistence_scores

    df = synthetic_features(months=2)
    tau = df["tau_trailing_t"]
    s = persistence_scores(df, tau)
    pd.testing.assert_series_equal(s["s_persist_last"], df["price_last"] / tau, check_names=False)
    pd.testing.assert_series_equal(
        s["s_persist_max24"], df["price_max_24h"] / tau, check_names=False
    )
    # nothing else in the frame (target, diagnostics, other features) feeds the scores
    other = df.copy()
    for c in other.columns:
        if c not in ("price_last", "price_max_24h"):
            other[c] = other[c] * 10 + 999
    pd.testing.assert_frame_equal(persistence_scores(other, tau), s)


def test_isotonic_on_ratio_scores_is_monotone() -> None:
    """Calibrating ratio scores stays monotone, including the sigmoid fallback."""
    rng = np.random.default_rng(4)
    s = rng.uniform(-0.5, 3.0, 4000)  # persistence ratios, not probabilities
    y = (rng.random(4000) < 1 / (1 + np.exp(-(s - 1.5) * 3))).astype(int)
    cal = Calibrator.fit(s, y, prob_input=False)
    grid = np.linspace(-1, 4, 501)
    assert not cal.iso_fallback
    assert (np.diff(cal.predict_iso(grid)) >= 0).all()
    assert (np.diff(cal.predict_sig(grid)) > 0).all()  # sigmoid on the raw ratio, not its logit
    few = y.copy()
    few[np.argsort(-s)[20:]] = 0  # < 30 positives -> sigmoid fallback, still monotone
    cal2 = Calibrator.fit(s, few, prob_input=False)
    assert cal2.iso_fallback and (np.diff(cal2.predict_iso(grid)) > 0).all()


def test_fold_persistence_and_price_only_columns() -> None:
    """A fold produces persistence and price-only predictions in [0, 1]."""
    cfg = dataclasses.replace(CFG, first_test_month="2024-05", last_test_month="2024-05")
    df = synthetic_features(months=5)
    fold = make_folds(cfg)[0]
    res = run_fold(df, fold, "trailing95", cfg)
    p = res.preds
    test = df.loc[p.index]
    np.testing.assert_allclose(p["s_persist_max24"], test["price_max_24h"] / test["tau_trailing_t"])
    for c in ("p_persist_last", "p_persist_max24", "p_lgbm_price_only"):
        assert p[c].between(0, 1).all(), c
    assert not np.allclose(p["p_lgbm_price_only_raw"], p["p_lgbm_raw"])
