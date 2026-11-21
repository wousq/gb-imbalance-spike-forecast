"""Write walk-forward tables, plots and the generated README blocks (SPEC §8.5)."""

from __future__ import annotations

import json
import logging
import re
from typing import TYPE_CHECKING, Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402
from sklearn.metrics import precision_recall_curve  # noqa: E402

from src.config import CFG, Config  # noqa: E402

if TYPE_CHECKING:
    from src.train_eval import WalkForward

log = logging.getLogger(__name__)

# Validated 8-slot categorical palette (light surface): one fixed colour per model in every chart.
COLOR = {
    "lgbm": "#257de0",
    "logreg": "#f47230",
    "baseline1": "#00b894",
    "persist_max24": "#f2a600",
    "lgbm_price_only": "#ee7fac",
    "persist_last": "#008a17",
    "lgbm_sig": "#6a4ce2",
    "lgbm_raw": "#ec4647",
}
NAME = {
    "lgbm": "LightGBM + isotonic",
    "lgbm_sig": "LightGBM + sigmoid",
    "lgbm_raw": "LightGBM (raw)",
    "lgbm_no_ndf": "LightGBM without NDF",
    "lgbm_price_only": "LightGBM, price + calendar only",
    "logreg": "Logistic regression",
    "persist_last": "Persistence: last price / \u03c4",
    "persist_max24": "Persistence: 24 h max / \u03c4",
    "baseline1": "Seasonal prior",
}
MODE_TITLE = {
    "trailing95": "\u03c4 = trailing 28-day 95th percentile (primary)",
    "quantile95": "\u03c4 = 95th percentile of the training window (legacy, sensitivity)",
    "fixed200": "\u03c4 = \u00a3200/MWh (sensitivity)",
}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
METRIC_COLS = [
    "pr_auc",
    "pr_auc_lift",
    "roc_auc",
    "brier",
    "brier_skill",
    "log_loss",
    "precision_top5",
    "pr_auc_prob",
]
MARKERS = {
    "results": ("<!-- RESULTS:START -->", "<!-- RESULTS:END -->"),
    "latency": ("<!-- LATENCY:START -->", "<!-- LATENCY:END -->"),
    "sensitivity": ("<!-- SENSITIVITY:START -->", "<!-- SENSITIVITY:END -->"),
}


def _style(ax: plt.Axes, title: str, xlabel: str, ylabel: str) -> None:
    """Apply the shared chart style (recessive grid and axes)."""
    ax.set_title(title, loc="left", color=INK, fontsize=11, pad=10)
    ax.set_xlabel(xlabel, color=INK2, fontsize=9)
    ax.set_ylabel(ylabel, color=INK2, fontsize=9)
    ax.tick_params(colors=INK2, labelsize=8, length=0)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)


def _legend(ax: plt.Axes, **kw: Any) -> None:
    """Add a frameless legend in secondary ink."""
    leg = ax.legend(frameon=False, fontsize=8, labelcolor=INK2, **kw)
    for h in leg.legend_handles:
        h.set_alpha(1)


def _save(fig: plt.Figure, name: str, cfg: Config) -> None:
    """Save a figure into the reports directory and close it."""
    fig.tight_layout()
    fig.savefig(cfg.reports_dir / name, dpi=150, facecolor="white")
    plt.close(fig)


def plot_reliability(
    preds: pd.DataFrame, models: list[str], name: str, title: str, cfg: Config
) -> None:
    """Plot decile reliability curves for the given models."""
    from src.metrics import reliability

    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    hi = 0.0
    for m in models:
        if m not in cfg.model_registry or cfg.model_registry[m][1] not in preds:
            continue
        r = reliability(preds["y"], preds[cfg.model_registry[m][1]], cfg.reliability_bins)
        hi = max(hi, r["mean_pred"].max(), r["observed"].max())
        ax.plot(
            r["mean_pred"],
            r["observed"],
            color=COLOR[m],
            lw=2,
            marker="o",
            ms=5,
            mec="white",
            mew=1.5,
            label=NAME[m],
        )
    hi = min(1.0, hi * 1.08 + 0.01)
    ax.plot([0, hi], [0, hi], color=AXIS, lw=1, ls="--", label="Perfect calibration")
    ax.set_xlim(0, hi)
    ax.set_ylim(0, hi)
    _style(ax, title, "Mean predicted probability (decile bin)", "Observed spike rate")
    _legend(ax, loc="upper left")
    _save(fig, name, cfg)


def plot_pr_curves(preds: pd.DataFrame, cfg: Config) -> None:
    """Plot pooled precision-recall curves on each model's ranking score."""
    fig, ax = plt.subplots(figsize=(5.8, 4.6))
    for m in ("lgbm", "lgbm_price_only", "persist_max24", "logreg", "baseline1"):
        if m not in cfg.model_registry:
            continue
        score = cfg.model_registry[m][0]
        if score not in preds:
            continue
        p, r, _ = precision_recall_curve(preds["y"], preds[score])
        ax.plot(r, p, color=COLOR[m], lw=2, label=NAME[m], drawstyle="steps-post")
    base = preds["y"].mean()
    ax.axhline(base, color=AXIS, lw=1, ls="--", label=f"No skill (positive rate {base:.3f})")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    _style(ax, "Precision\u2013recall, pooled out-of-sample", "Recall", "Precision")
    _legend(ax, loc="upper right")
    _save(fig, "pr_curves.png", cfg)


def plot_pr_auc_by_fold(by_fold: pd.DataFrame, cfg: Config) -> None:
    """Plot PR-AUC per test month against the no-skill rate."""
    fig, ax = plt.subplots(figsize=(8, 4.2))
    folds = sorted(by_fold["fold"].unique())
    x = np.arange(len(folds))
    for m in ("lgbm", "persist_max24", "logreg", "baseline1"):
        if m not in set(by_fold["model"]):
            continue
        s = by_fold[by_fold["model"] == m].set_index("fold").reindex(folds)["pr_auc"]
        ax.plot(
            x,
            s.to_numpy(),
            color=COLOR[m],
            lw=2,
            marker="o",
            ms=4,
            mec="white",
            mew=1.2,
            label=NAME[m],
        )
    pos = by_fold[by_fold["model"] == "baseline1"].set_index("fold").reindex(folds)["pos_rate"]
    ax.plot(x, pos.to_numpy(), color=AXIS, lw=1, ls="--", label="No skill (positive rate)")
    ax.set_xticks(x, folds, rotation=60, ha="right")
    ax.set_xlim(-0.5, len(folds) - 0.5)
    ax.set_ylim(0, None)
    _style(ax, "PR-AUC by test month", "Test month", "PR-AUC")
    _legend(ax, loc="upper left", ncol=2)
    _save(fig, "pr_auc_by_fold.png", cfg)


def plot_shap(contrib: pd.DataFrame, cfg: Config) -> pd.Series:
    """Plot mean |SHAP| per feature and return it sorted (log-odds)."""
    imp = contrib.abs().mean().sort_values()
    fig, ax = plt.subplots(figsize=(6.4, 6.4))
    y = np.arange(len(imp))
    ax.barh(y, imp.to_numpy(), height=0.62, color=COLOR["lgbm"], edgecolor="white", lw=1)
    ax.set_yticks(y, imp.index)
    for i, v in enumerate(imp.to_numpy()):
        if i >= len(imp) - 5:  # label only the top five
            ax.annotate(
                f"{v:.3f}",
                (v, i),
                xytext=(4, 0),
                textcoords="offset points",
                va="center",
                fontsize=8,
                color=INK2,
            )
    _style(ax, "LightGBM mean |SHAP| (log-odds), pooled test rows", "Mean |contribution|", "")
    ax.grid(True, axis="x", color=GRID, linewidth=0.8)
    ax.grid(False, axis="y")
    _save(fig, "feature_importance_shap.png", cfg)
    return imp.sort_values(ascending=False)
