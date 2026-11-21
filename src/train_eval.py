"""Walk-forward evaluation of baselines, logistic regression and LightGBM (SPEC §7-8, §12).
CLI: ``python -m src.train_eval [--threshold-mode MODE|all] [--score-latest]``.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import CFG, Config
from src.metrics import (  # noqa: F401 - precision_at_top/reliability re-exported for callers
    headline_table,
    metric_table,
    paired_comparison,
    pooled_metrics,
    positive_rate_by_month,
    precision_at_top,
    reliability,
)
from src.scoring import (  # noqa: F401 - re-exported for callers and tests
    ModelBundle,
    bundle_from,
    latency_benchmark,
    load_bundle,
    next_slot,
    save_bundle,
    score_latest,
    score_single,
)

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------------------------
# Folds, thresholds, labels
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Fold:
    """Expanding fold: train ``[train_start, test_start)``, test ``[test_start, test_end)``."""

    k: int
    train_start: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp

    @property
    def name(self) -> str:
        """Return the test month as YYYY-MM."""
        return self.test_start.strftime("%Y-%m")


def make_folds(cfg: Config = CFG) -> list[Fold]:
    """Monthly expanding folds from ``first_test_month`` to ``last_test_month`` (SPEC §8.1)."""
    start = pd.Timestamp(cfg.train_start, tz="UTC")
    months = pd.date_range(
        pd.Timestamp(cfg.first_test_month + "-01", tz="UTC"),
        pd.Timestamp(cfg.last_test_month + "-01", tz="UTC"),
        freq="MS",
    )
    folds = [
        Fold(k=i, train_start=start, test_start=m, test_end=m + pd.offsets.MonthBegin(1))
        for i, m in enumerate(months)
    ]
    for a, b in zip(folds, folds[1:], strict=False):
        assert a.test_end <= b.test_start, "test sets overlap"
    for f in folds:
        assert f.train_start < f.test_start < f.test_end
    return folds


def fold_frames(
    df: pd.DataFrame, fold: Fold, mode: str | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a feature table (indexed by UTC ``t``) into train and test rows with a known price.

    Under ``trailing95`` rows without a trailing threshold (the first ~28 days) are dropped too.
    """
    t = df.index
    have = df["price_t"].notna()
    if mode == "trailing95":
        have &= df["tau_trailing_t"].notna()
    train = df[(t >= fold.train_start) & (t < fold.test_start) & have]
    test = df[(t >= fold.test_start) & (t < fold.test_end) & have]
    if len(train) and len(test):
        assert train.index.max() < test.index.min()
    return train, test


def compute_tau(train_prices: pd.Series, mode: str, cfg: Config = CFG) -> float:
    """Spike threshold tau (GBP/MWh) from the training window only (SPEC §5)."""
    if mode == "quantile95":
        vals = train_prices.dropna().to_numpy(dtype="float64")
        return float(np.quantile(vals, cfg.spike_quantile, method="linear"))
    if mode == "fixed200":
        return float(cfg.fixed_threshold_gbp)
    raise ValueError(f"unknown threshold mode {mode!r}")


def fold_thresholds(
    train: pd.DataFrame, test: pd.DataFrame, mode: str, cfg: Config = CFG
) -> tuple[pd.Series, pd.Series]:
    """Row-wise tau (GBP/MWh) for the train and test rows of one fold.

    ``trailing95`` uses each row's own ``tau_trailing_t`` (known at decision time). The constant
    modes broadcast :func:`compute_tau` of the training prices to every row.
    """
    if mode == "trailing95":
        return train["tau_trailing_t"].astype("float64"), test["tau_trailing_t"].astype("float64")
    tau = compute_tau(train["price_t"], mode, cfg)
    return (
        pd.Series(tau, index=train.index, dtype="float64"),
        pd.Series(tau, index=test.index, dtype="float64"),
    )


def label(price: pd.Series, tau: float | pd.Series) -> pd.Series:
    """Binary spike label ``1[price > tau]`` as int8 (NaN prices must be dropped beforehand)."""
    return (price > tau).astype("int8")


# ---------------------------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------------------------


def model_matrix(df: pd.DataFrame, cfg: Config = CFG) -> pd.DataFrame:
    """The model inputs, selected by the explicit ``FEATURE_COLUMNS`` list (never by exclusion)."""
    return df.loc[:, list(cfg.feature_columns)]


@dataclass
class SeasonalPrior:
    """Baseline 1: Laplace-smoothed spike rate per (``halfhour_utc_idx``, ``is_weekend``) cell."""

    rates: dict[tuple[int, int], float] = field(default_factory=dict)

    def fit(self, df: pd.DataFrame, y: pd.Series) -> SeasonalPrior:
        """Fit the smoothed spike rate per cell on the training rows."""
        g = pd.DataFrame(
            {"h": df["halfhour_utc_idx"].astype(int), "w": df["is_weekend"].astype(int), "y": y}
        )
        agg = g.groupby(["h", "w"])["y"].agg(["sum", "count"])
        self.rates = {
            k: (s + 1) / (n + 2)
            for k, s, n in zip(agg.index, agg["sum"], agg["count"], strict=True)
        }
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Return each row's cell rate (0.5 for an unseen cell)."""
        keys = zip(df["halfhour_utc_idx"].astype(int), df["is_weekend"].astype(int), strict=True)
        return np.array([self.rates.get(k, 0.5) for k in keys], dtype="float64")


def make_logreg(cfg: Config = CFG) -> Pipeline:
    """Baseline 2: median impute -> standardise -> L2 logistic regression (not calibrated)."""
    return Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("lr", LogisticRegression(C=cfg.logreg_c, max_iter=cfg.logreg_max_iter)),
        ]
    )


def make_lgbm(cfg: Config = CFG) -> lgb.LGBMClassifier:
    """Primary model with the fixed SPEC §7 hyperparameters."""
    return lgb.LGBMClassifier(**dict(cfg.lgbm_params), n_jobs=cfg.n_jobs)


def _logit(p: np.ndarray, clip: float) -> np.ndarray:
    """Return the clipped logit of p as a column vector."""
    p = np.clip(p, clip, 1 - clip)
    return np.log(p / (1 - p)).reshape(-1, 1)


@dataclass
class Calibrator:
    """Post-hoc calibration fitted on the chronological cal split (SPEC §7.1).

    predict_iso falls back to the sigmoid when cal has too few positives; prob_input=False fits the
    sigmoid on raw scores that are not probabilities (persistence ratios).
    """

    iso: IsotonicRegression | None
    sig: LogisticRegression | None
    iso_fallback: bool
    clip: float = CFG.prob_clip
    prob_input: bool = True

    def _sig_x(self, raw: np.ndarray) -> np.ndarray:
        """Return the sigmoid input: logit of p, or the raw score."""
        raw = np.asarray(raw, dtype="float64")
        return _logit(raw, self.clip) if self.prob_input else raw.reshape(-1, 1)

    @classmethod
    def fit(
        cls, raw: np.ndarray, y: np.ndarray, cfg: Config = CFG, prob_input: bool = True
    ) -> Calibrator:
        """Fit isotonic and sigmoid calibrators on the cal split."""
        y = np.asarray(y)
        kw = {"clip": cfg.prob_clip, "prob_input": prob_input}
        if len(np.unique(y)) < 2:
            log.warning("calibration split has one class; calibrators fall back to raw scores")
            return cls(iso=None, sig=None, iso_fallback=True, **kw)
        x = cls(iso=None, sig=None, iso_fallback=True, **kw)._sig_x(raw)
        sig = LogisticRegression(C=cfg.sigmoid_c).fit(x, y)
        npos = int(y.sum())
        if npos < cfg.min_cal_positives:
            log.warning(
                "cal has %d positives (< %d): isotonic falls back to sigmoid",
                npos,
                cfg.min_cal_positives,
            )
            return cls(iso=None, sig=sig, iso_fallback=True, **kw)
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(raw, y)
        return cls(iso=iso, sig=sig, iso_fallback=False, **kw)

    def predict_sig(self, raw: np.ndarray) -> np.ndarray:
        """Return sigmoid-calibrated probabilities."""
        if self.sig is None:
            return np.clip(np.asarray(raw, dtype="float64"), 0.0, 1.0)
        return self.sig.predict_proba(self._sig_x(raw))[:, 1]

    def predict_iso(self, raw: np.ndarray) -> np.ndarray:
        """Return isotonic-calibrated probabilities (sigmoid on fallback)."""
        if self.iso is None:
            return self.predict_sig(raw)
        return self.iso.predict(raw)


def persistence_scores(frame: pd.DataFrame, tau: pd.Series) -> pd.DataFrame:
    """Persistence ranking scores (SPEC 12.3), built only from feature-frame columns known at d.

    ``s_persist_last = price_last / tau`` and ``s_persist_max24 = price_max_24h / tau`` (unitless).
    """
    return pd.DataFrame(
        {
            "s_persist_last": frame["price_last"] / tau,
            "s_persist_max24": frame["price_max_24h"] / tau,
        },
        index=frame.index,
    )


def _fit_lgbm(
    X_tr: pd.DataFrame,  # noqa: N803
    y_tr: pd.Series,
    core: np.ndarray,
    X_te: pd.DataFrame,  # noqa: N803
    cfg: Config,
) -> tuple[lgb.LGBMClassifier, Calibrator, np.ndarray]:
    """LightGBM on the core split, calibrated on the cal split; returns raw test scores."""
    booster = make_lgbm(cfg).fit(X_tr[core], y_tr[core])
    calib = Calibrator.fit(booster.predict_proba(X_tr[~core])[:, 1], y_tr[~core].to_numpy(), cfg)
    return booster, calib, booster.predict_proba(X_te)[:, 1]


@dataclass
class FoldResult:
    """Predictions and fitted LightGBM pieces from one fold."""

    preds: pd.DataFrame
    booster: lgb.LGBMClassifier
    calibrator: Calibrator
    tau: float
    contrib: pd.DataFrame | None = None


def run_fold(
    df: pd.DataFrame, fold: Fold, mode: str, cfg: Config = CFG, with_contrib: bool = False
) -> FoldResult:
    """Fit all models on the fold's training window and predict its test month."""
    train, test = fold_frames(df, fold, mode)
    tau_tr, tau_te = fold_thresholds(train, test, mode, cfg)
    y_tr, y_te = label(train["price_t"], tau_tr), label(test["price_t"], tau_te)
    tau = float(tau_tr.iloc[-1]) if mode == "trailing95" else float(tau_tr.iloc[0])
    X_tr, X_te = model_matrix(train, cfg), model_matrix(test, cfg)  # noqa: N806

    b1 = SeasonalPrior().fit(train, y_tr)
    lr = make_logreg(cfg).fit(X_tr, y_tr)

    cal_start = fold.test_start - pd.DateOffset(months=cfg.cal_months)
    core = np.asarray(train.index < cal_start)
    booster, calib, raw_te = _fit_lgbm(X_tr, y_tr, core, X_te, cfg)

    # price-state + calendar ablation (SPEC 12.3)
    po = list(cfg.price_only_features)
    _, calib_po, raw_po = _fit_lgbm(X_tr[po], y_tr, core, X_te[po], cfg)

    # NDF ablation (SPEC 12.3): same model without the NDF features
    no_ndf = [c for c in cfg.feature_columns if c not in cfg.ndf_features]
    _, calib_nn, raw_nn = _fit_lgbm(X_tr[no_ndf], y_tr, core, X_te[no_ndf], cfg)

    # persistence: ratio scores ranked directly, isotonic-calibrated on the cal split only
    s_tr, s_te = persistence_scores(train, tau_tr), persistence_scores(test, tau_te)
    persist = {}
    for name in ("persist_last", "persist_max24"):
        col = f"s_{name}"
        fill = float(s_tr.loc[core, col].median())  # rare NaN lags (missing price rows)
        tr_s, te_s = s_tr[col].fillna(fill).to_numpy(), s_te[col].fillna(fill).to_numpy()
        c = Calibrator.fit(tr_s[~core], y_tr[~core].to_numpy(), cfg, prob_input=False)
        persist[col], persist[f"p_{name}"] = te_s, c.predict_iso(te_s)

    preds = pd.DataFrame(
        {
            "fold": fold.name,
            "threshold_mode": mode,
            "y": y_te.to_numpy(),
            "tau": tau_te.to_numpy(),
            "price_t": test["price_t"].to_numpy(),
            "p_baseline1": b1.predict(test),
            "p_logreg": lr.predict_proba(X_te)[:, 1],
            "p_lgbm_raw": raw_te,
            "p_lgbm_iso": calib.predict_iso(raw_te),
            "p_lgbm_sig": calib.predict_sig(raw_te),
            "p_lgbm_price_only_raw": raw_po,
            "p_lgbm_price_only": calib_po.predict_iso(raw_po),
            "p_lgbm_no_ndf_raw": raw_nn,
            "p_lgbm_no_ndf": calib_nn.predict_iso(raw_nn),
            **persist,
            "iso_fallback": calib.iso_fallback,
        },
        index=test.index,
    )
    log.info(
        "fold %s %-10s tau=%7.2f train=%d (core %d) test=%d pos_rate=%.3f%s",
        fold.name,
        mode,
        float(tau_te.mean()),
        len(train),
        int(core.sum()),
        len(test),
        y_te.mean(),
        " [iso->sigmoid]" if calib.iso_fallback else "",
    )
    contrib = None
    if with_contrib:
        c = booster.booster_.predict(X_te, pred_contrib=True)
        contrib = pd.DataFrame(c[:, :-1], columns=list(cfg.feature_columns), index=test.index)
    return FoldResult(preds=preds, booster=booster, calibrator=calib, tau=tau, contrib=contrib)


# ---------------------------------------------------------------------------------------------
# Walk-forward driver
# ---------------------------------------------------------------------------------------------


@dataclass
class WalkForward:
    """All folds' predictions plus the metric tables built from them."""

    preds: pd.DataFrame
    by_fold: pd.DataFrame
    pooled: pd.DataFrame
    contrib: pd.DataFrame | None
    final: dict[str, FoldResult]
    headline: pd.DataFrame | None = None
    paired: pd.DataFrame | None = None
    pos_rate: pd.DataFrame | None = None


def walk_forward(
    df: pd.DataFrame, modes: tuple[str, ...], folds: list[Fold] | None = None, cfg: Config = CFG
) -> WalkForward:
    """Run every fold for every threshold mode; returns predictions and metric tables."""
    folds = folds or make_folds(cfg)
    all_preds, contribs, final = [], [], {}
    for mode in modes:
        for fold in folds:
            res = run_fold(df, fold, mode, cfg, with_contrib=(mode == cfg.shap_mode))
            all_preds.append(res.preds)
            if res.contrib is not None:
                contribs.append(res.contrib)
            final[mode] = res  # last fold wins
    preds = pd.concat(all_preds)
    preds.index.name = "t"
    by_fold = metric_table(preds, cfg)
    pooled = pooled_metrics(preds, cfg)
    pos = positive_rate_by_month(preds)
    _log_pos_rate_band(pos, cfg)
    return WalkForward(
        preds=preds,
        by_fold=by_fold,
        pooled=pooled,
        contrib=pd.concat(contribs) if contribs else None,
        final=final,
        headline=headline_table(by_fold, pooled),
        paired=paired_comparison(by_fold, "lgbm", cfg),
        pos_rate=pos,
    )


def _log_pos_rate_band(pos: pd.DataFrame, cfg: Config) -> None:
    """SPEC §12.2 sanity check (logged, not asserted): trailing95 monthly positive rates."""
    if cfg.primary_threshold_mode not in pos:
        return
    lo, hi = cfg.pos_rate_band
    r = pos[cfg.primary_threshold_mode]
    inside = int(((r >= lo) & (r <= hi)).sum())
    level = logging.INFO if inside >= cfg.pos_rate_band_min_months else logging.WARNING
    log.log(
        level,
        "%s: %d/%d months have a positive rate in [%.0f%%, %.0f%%]",
        cfg.primary_threshold_mode,
        inside,
        len(r),
        lo * 100,
        hi * 100,
    )


# ---------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    """Run the walk-forward and write every SPEC §8.5 artefact, or score the latest slot."""
    ap = argparse.ArgumentParser(description="Walk-forward evaluation and live scoring.")
    ap.add_argument(
        "--threshold-mode",
        choices=[*CFG.threshold_modes, "all"],
        default="all",
        help="threshold mode(s) to run (default: all three)",
    )
    ap.add_argument("--score-latest", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stdout
    )
    if args.score_latest:
        return score_latest(CFG)

    from src.features import load_raw_tables
    from src.report import write_reports

    df = pd.read_parquet(CFG.processed_dir / CFG.features_file).set_index("t")
    modes = CFG.threshold_modes if args.threshold_mode == "all" else (args.threshold_mode,)
    t0 = time.perf_counter()
    wf = walk_forward(df, modes)
    log.info("walk-forward done in %.0fs", time.perf_counter() - t0)

    bundle_mode = CFG.shap_mode if CFG.shap_mode in wf.final else modes[0]
    bundle = bundle_from(wf.final[bundle_mode], bundle_mode)
    save_bundle(bundle)
    m0 = pd.Timestamp(CFG.latency_month + "-01", tz="UTC")
    raw = load_raw_tables(m0, m0 + pd.offsets.MonthBegin(1))
    lat = latency_benchmark(raw, bundle)
    write_reports(wf, lat, CFG)
    print(json.dumps(lat, indent=1))
    print(wf.pooled.round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
