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
