"""Per-month and pooled evaluation metrics and the paired bootstrap comparison (SPEC §12.2)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from src.config import CFG, Config

HEADLINE = ("pr_auc", "pr_auc_lift", "brier_skill", "precision_top5")


def precision_at_top(y: np.ndarray, p: np.ndarray, frac: float) -> tuple[int, int]:
    """(hits, flagged): flag the top ``ceil(frac*n)`` rows by ``p`` (ties broken by position)."""
    n = len(y)
    if n == 0:
        return 0, 0
    k = math.ceil(frac * n)
    order = np.argsort(-np.asarray(p, dtype="float64"), kind="mergesort")[:k]
    return int(np.asarray(y)[order].sum()), k


def reliability(y: np.ndarray, p: np.ndarray, bins: int = 10) -> pd.DataFrame:
    """Quantile-binned reliability: mean predicted vs observed rate, with counts."""
    p = pd.Series(np.asarray(p, dtype="float64"))
    b = pd.qcut(p.rank(method="first"), bins, labels=False)
    df = pd.DataFrame({"bin": b, "p": p, "y": np.asarray(y)})
    return (
        df.groupby("bin")
        .agg(mean_pred=("p", "mean"), observed=("y", "mean"), count=("y", "size"))
        .reset_index()
    )


def _scores(y: np.ndarray, s: np.ndarray, p: np.ndarray, cfg: Config) -> dict[str, float]:
    """Compute ranking metrics on the score and probability metrics on p."""
    y = np.asarray(y, dtype="int64")
    s = np.asarray(s, dtype="float64")
    p = np.asarray(p, dtype="float64")
    both = len(np.unique(y)) == 2
    pc = np.clip(p, cfg.logloss_clip, 1 - cfg.logloss_clip)
    nan = float("nan")
    pr = float(average_precision_score(y, s)) if both else nan
    rate = float(y.mean()) if len(y) else nan
    return {
        "pr_auc": pr,
        "pr_auc_lift": pr / rate if both and rate > 0 else nan,
        "pr_auc_prob": float(average_precision_score(y, p)) if both else nan,
        "roc_auc": float(roc_auc_score(y, s)) if both else nan,
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, pc, labels=[0, 1])),
    }


def _models(preds: pd.DataFrame, cfg: Config) -> list[str]:
    """List registry models whose columns are present in the predictions."""
    return [m for m, (s, p) in cfg.model_registry.items() if s in preds and p in preds]


def metric_table(preds: pd.DataFrame, cfg: Config = CFG) -> pd.DataFrame:
    """Per-(mode, test month, model) metrics."""
    rows = []
    for (mode, fold), g in preds.groupby(["threshold_mode", "fold"], sort=True):
        y = g["y"].to_numpy()
        b1 = brier_score_loss(y, g["p_baseline1"])
        for m in _models(preds, cfg):
            s_col, p_col = cfg.model_registry[m]
            met = _scores(y, g[s_col].to_numpy(), g[p_col].to_numpy(), cfg)
            hits, k = precision_at_top(y, g[s_col].to_numpy(), cfg.top_frac)
            rows.append(
                {
                    "threshold_mode": mode,
                    "fold": fold,
                    "model": m,
                    **met,
                    "brier_skill": 1 - met["brier"] / b1 if b1 > 0 else float("nan"),
                    "precision_top5": hits / k if k else float("nan"),
                    "n": len(g),
                    "positives": int(y.sum()),
                    "pos_rate": float(y.mean()),
                    "tau_mean": float(g["tau"].mean()),
                }
            )
    return pd.DataFrame(rows)


def pooled_metrics(preds: pd.DataFrame, cfg: Config = CFG) -> pd.DataFrame:
    """Metrics over all out-of-sample predictions of each mode (top-5% flagged per month)."""
    rows = []
    for mode, g in preds.groupby("threshold_mode", sort=True):
        y = g["y"].to_numpy()
        b1 = brier_score_loss(y, g["p_baseline1"])
        for m in _models(preds, cfg):
            s_col, p_col = cfg.model_registry[m]
            met = _scores(y, g[s_col].to_numpy(), g[p_col].to_numpy(), cfg)
            hits = flagged = 0
            for _, gm in g.groupby("fold"):
                h, k = precision_at_top(gm["y"].to_numpy(), gm[s_col].to_numpy(), cfg.top_frac)
                hits, flagged = hits + h, flagged + k
            rows.append(
                {
                    "threshold_mode": mode,
                    "model": m,
                    **met,
                    "brier_skill": 1 - met["brier"] / b1,
                    "precision_top5": hits / flagged,
                    "n": len(g),
                    "pos_rate": float(y.mean()),
                }
            )
    return pd.DataFrame(rows)


def headline_table(by_fold: pd.DataFrame, pooled: pd.DataFrame) -> pd.DataFrame:
    """Per-month means of the headline metrics next to the pooled values (SPEC §12.2)."""
    g = by_fold.groupby(["threshold_mode", "model"], sort=False)
    out = g[list(HEADLINE)].mean().add_suffix("_month_mean")
    out["months_scored"] = g["pr_auc"].count()
    out["months"] = g["fold"].nunique()
    pool = pooled.set_index(["threshold_mode", "model"])[list(HEADLINE)].add_suffix("_pooled")
    return out.join(pool).reset_index()


def paired_comparison(
    by_fold: pd.DataFrame, ref: str = "lgbm", cfg: Config = CFG, metric: str = "pr_auc"
) -> pd.DataFrame:
    """Per-month ``metric`` differences ``ref - other`` with months won and a bootstrap CI.

    Months where either model's metric is undefined (no positives) are excluded and counted. The CI
    is the 2.5/97.5 percentile of the mean difference over ``bootstrap_resamples`` resamples of
    months with replacement (seed ``cfg.seed``).
    """
    rows = []
    for mode, g in by_fold.groupby("threshold_mode", sort=False):
        piv = g.pivot(index="fold", columns="model", values=metric)
        if ref not in piv:
            continue
        same_score = {
            m
            for m, sp in cfg.model_registry.items()
            if ref in cfg.model_registry and sp[0] == cfg.model_registry[ref][0]
        }
        # variants that share ref's ranking score have identical PR-AUC by construction
        for other in [c for c in piv.columns if c != ref and c not in same_score]:
            d = (piv[ref] - piv[other]).dropna().to_numpy()
            rng = np.random.default_rng(cfg.seed)
            if len(d):
                idx = rng.integers(0, len(d), size=(cfg.bootstrap_resamples, len(d)))
                boot = d[idx].mean(axis=1)
                lo, hi = np.percentile(boot, [2.5, 97.5])
            else:
                lo = hi = float("nan")
            rows.append(
                {
                    "threshold_mode": mode,
                    "model": ref,
                    "vs": other,
                    "metric": metric,
                    "mean_diff": float(d.mean()) if len(d) else float("nan"),
                    "ci_low": float(lo),
                    "ci_high": float(hi),
                    "months_won": int((d > 0).sum()),
                    "months_compared": int(len(d)),
                    "months_total": int(len(piv)),
                }
            )
    return pd.DataFrame(rows)


def positive_rate_by_month(preds: pd.DataFrame) -> pd.DataFrame:
    """Share of test half-hours labelled as spikes, per month (rows) and mode (columns)."""
    tab = preds.groupby(["fold", "threshold_mode"])["y"].mean().unstack("threshold_mode")
    tab.index.name = "month"
    return tab
