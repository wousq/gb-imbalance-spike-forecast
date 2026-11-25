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
    "findings": ("<!-- FINDINGS:START -->", "<!-- FINDINGS:END -->"),
    "posthoc": ("<!-- POSTHOC:START -->", "<!-- POSTHOC:END -->"),
}
TIMES, ABOUT, MINUS = "\u00d7", "\u2248", "\u2212"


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


def _md_table(df: pd.DataFrame, digits: int = 3) -> str:
    """Render a DataFrame as a Markdown table."""
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        cells = [f"{v:.{digits}f}" if isinstance(v, float) else str(v) for v in r.to_numpy()]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _ordered_modes(df: pd.DataFrame, cfg: Config) -> list[str]:
    """Return the threshold modes present, in config order."""
    present = set(df["threshold_mode"])
    return [m for m in cfg.threshold_modes if m in present]


def headline_markdown(head: pd.DataFrame, mode: str, cfg: Config) -> str:
    """Per-month means and pooled values for one mode, models in registry order."""
    h = head[head["threshold_mode"] == mode].set_index("model")
    order = [m for m in cfg.model_registry if m in h.index]
    t = pd.DataFrame(
        {
            "model": [NAME.get(m, m) for m in order],
            "PR-AUC (month mean)": h.loc[order, "pr_auc_month_mean"].to_numpy(),
            "PR-AUC lift (month mean)": h.loc[order, "pr_auc_lift_month_mean"].to_numpy(),
            "Brier skill (month mean)": h.loc[order, "brier_skill_month_mean"].to_numpy(),
            "precision@5% (month mean)": h.loc[order, "precision_top5_month_mean"].to_numpy(),
            "PR-AUC (pooled)": h.loc[order, "pr_auc_pooled"].to_numpy(),
            "PR-AUC lift (pooled)": h.loc[order, "pr_auc_lift_pooled"].to_numpy(),
            "Brier skill (pooled)": h.loc[order, "brier_skill_pooled"].to_numpy(),
        }
    )
    n = int(h["months_scored"].iloc[0])
    tot = int(h["months"].iloc[0])
    return _md_table(t) + f"\n\nMonth means over {n} of {tot} test months with at least one spike."


def paired_markdown(paired: pd.DataFrame, mode: str) -> str:
    """lgbm vs every other model: mean per-month PR-AUC difference, CI and months won."""
    p = paired[paired["threshold_mode"] == mode]
    cis = [f"[{lo:+.3f}, {hi:+.3f}]" for lo, hi in zip(p["ci_low"], p["ci_high"], strict=True)]
    won = [f"{w}/{c}" for w, c in zip(p["months_won"], p["months_compared"], strict=True)]
    t = pd.DataFrame(
        {
            "LightGBM + isotonic vs": [NAME.get(v, v) for v in p["vs"]],
            "mean PR-AUC difference": p["mean_diff"].to_numpy(),
            "95% bootstrap CI": cis,
            "months won": won,
        }
    )
    return _md_table(t)


FINDINGS = (
    ("persist_max24", "Does it beat persistence (24 h max / \u03c4)?"),
    ("persist_last", "Does it beat persistence (last price / \u03c4)?"),
    ("lgbm_price_only", "Value of the grid features (vs LightGBM on price + calendar only):"),
    ("lgbm_no_ndf", "Effect of the NDF features (vs LightGBM without them):"),
    ("logreg", "Versus logistic regression:"),
)


def paired_findings_markdown(paired: pd.DataFrame, mode: str) -> str:
    """Generated sentences from the paired table (so README numbers never drift)."""
    p = paired[paired["threshold_mode"] == mode].set_index("vs")
    lines = []
    for other, q in FINDINGS:
        if other not in p.index:
            continue
        r = p.loc[other]
        sig = r["ci_low"] > 0 or r["ci_high"] < 0
        verdict = (
            "the interval excludes zero"
            if sig
            else "the interval includes zero, so the difference is not distinguishable from noise"
        )
        lines.append(
            f"- **{q}** LightGBM + isotonic minus {NAME.get(other, other)}: mean per-month PR-AUC "
            f"difference {r['mean_diff']:+.3f} (95% CI [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]); "
            f"LightGBM wins {int(r['months_won'])} of {int(r['months_compared'])} months; "
            f"{verdict}."
        )
    return "\n".join(lines)


def results_markdown(
    wf: WalkForward, cfg: Config = CFG, importance: pd.Series | None = None
) -> str:
    """Primary-mode results block: headline table, paired comparison, generated findings,
    positive-rate check and top features. Every number comes from the run's tables."""
    prim = cfg.primary_threshold_mode
    g = wf.pooled[wf.pooled["threshold_mode"] == prim]
    n, pr = int(g["n"].iloc[0]), float(g["pos_rate"].iloc[0])
    parts = [
        f"**{MODE_TITLE.get(prim, prim)}**: {n:,} out-of-sample half-hours over "
        f"{int(wf.headline['months'].iloc[0])} test months, pooled positive rate {pr:.3f}\n\n"
        + headline_markdown(wf.headline, prim, cfg)
    ]
    if wf.paired is not None:
        parts.append(
            "Paired per-month PR-AUC differences, LightGBM + isotonic minus each model:\n\n"
            + paired_markdown(wf.paired, prim)
        )
        parts.append(paired_findings_markdown(wf.paired, prim))
    if wf.pos_rate is not None and prim in wf.pos_rate:
        r = wf.pos_rate[prim]
        lo, hi = cfg.pos_rate_band
        inside = int(((r >= lo) & (r <= hi)).sum())
        parts.append(
            f"Monthly positive rate under {prim}: {r.min():.3f} to {r.max():.3f}; "
            f"{inside} of {len(r)} months inside {lo * 100:.0f}-{hi * 100:.0f} percent."
        )
    if importance is not None and len(importance):
        top = ", ".join(f"`{k}` ({v:.3f})" for k, v in importance.head(6).items())
        parts.append(f"Largest mean |SHAP| contributions (log-odds, LightGBM, {prim}): {top}.")
    return "\n\n".join(parts)


def sensitivity_markdown(wf: WalkForward, cfg: Config = CFG) -> str:
    """Compact tables for the non-primary threshold modes."""
    parts = []
    keep = ["baseline1", "logreg", "persist_last", "lgbm"]
    for mode in _ordered_modes(wf.pooled, cfg):
        if mode == cfg.primary_threshold_mode:
            continue
        h = wf.headline[wf.headline["threshold_mode"] == mode].set_index("model")
        order = [m for m in keep if m in h.index]
        t = pd.DataFrame(
            {
                "model": [NAME.get(m, m) for m in order],
                "PR-AUC (month mean)": h.loc[order, "pr_auc_month_mean"].to_numpy(),
                "PR-AUC lift (month mean)": h.loc[order, "pr_auc_lift_month_mean"].to_numpy(),
                "Brier skill (month mean)": h.loc[order, "brier_skill_month_mean"].to_numpy(),
                "PR-AUC (pooled)": h.loc[order, "pr_auc_pooled"].to_numpy(),
                "PR-AUC lift (pooled)": h.loc[order, "pr_auc_lift_pooled"].to_numpy(),
            }
        )
        pr = float(wf.pooled[wf.pooled["threshold_mode"] == mode]["pos_rate"].iloc[0])
        scored = int(h["months_scored"].iloc[0])
        text = (
            f"**{MODE_TITLE.get(mode, mode)}**: pooled positive rate {pr:.3f}; month means "
            f"over {scored} of {int(h['months'].iloc[0])} months with a spike.\n\n" + _md_table(t)
        )
        if wf.paired is not None:
            q = wf.paired[(wf.paired["threshold_mode"] == mode) & (wf.paired["vs"] == "logreg")]
            if len(q):
                r = q.iloc[0]
                text += (
                    f"\n\nLightGBM + isotonic minus logistic regression, per-month PR-AUC: "
                    f"{r['mean_diff']:+.3f} (95% CI [{r['ci_low']:+.3f}, "
                    f"{r['ci_high']:+.3f}]), {int(r['months_won'])} of "
                    f"{int(r['months_compared'])} months won."
                )
        parts.append(text)
    return "\n\n".join(parts)


def _ci(r: pd.Series) -> str:
    """Format a paired-comparison row as 'diff (95% CI [lo, hi])'."""
    lo, hi, d = (f"{r[k]:+.3f}".replace("-", MINUS) for k in ("ci_low", "ci_high", "mean_diff"))
    return f"{d} (95% CI [{lo}, {hi}])"


def findings_markdown(cfg: Config = CFG) -> str:
    """Build the README key-findings block from the CSVs in reports/ (no hand-typed numbers)."""
    prim = cfg.primary_threshold_mode
    out = cfg.reports_dir
    head = pd.read_csv(out / "metrics_headline.csv")
    head = head[head["threshold_mode"] == prim].set_index("model")
    pair = pd.read_csv(out / "paired_comparison.csv")
    pair = pair[pair["threshold_mode"] == prim].set_index("vs")

    def score(m: str) -> str:
        r = head.loc[m]
        return (
            f"{r['pr_auc_month_mean']:.2f} ({ABOUT}{r['pr_auc_lift_month_mean']:.1f}{TIMES} chance)"
        )

    pm, lr, nd = pair.loc["persist_max24"], pair.loc["logreg"], pair.loc["lgbm_no_ndf"]
    tie = lr["ci_low"] <= 0 <= lr["ci_high"]
    lines = [
        "- **Leak-free by design and by test.** Each input is restricted to what was published by "
        f"the decision time d = t {MINUS} {cfg.decision_lead_min} min, with per-dataset "
        "availability rules set from publication delays measured on the live API; deliberately "
        "leaky builds are caught by the test suite.",
        "- **Spike forecasts beat persistence by a wide margin.** Month-mean PR-AUC: LightGBM "
        f"{score('lgbm')}, logistic regression {score('logreg')}, 24 h-max persistence "
        f"{score('persist_max24')}. LightGBM minus persistence: {_ci(pm)}, better in "
        f"{int(pm['months_won'])} of {int(pm['months_compared'])} months.",
        (
            "- **A linear model matches LightGBM.** "
            if tie
            else "- **LightGBM and the linear model differ.** "
        )
        + f"LightGBM minus logistic regression: {_ci(lr)}"
        + (", an interval that spans zero. " if tie else ". ")
        + "The gains come from leak-free features and better data (adding the National Demand "
        f"Forecast: {_ci(nd)}), not from model complexity.",
    ]
    value = out / "value" / "strategy_summary.csv"
    if value.exists():
        v = pd.read_csv(value)
        v = v[v["deg_cost"] == cfg.battery_deg_cost].set_index("strategy")
        fx, fb = v.loc["fixed_schedule"], v.loc["forecast_with_fallback_lgbm"]
        orc = v.loc["perfect_spike_with_fallback"]
        gbp = "\u00a3"
        lines.append(
            f"- **No battery value here.** For a {cfg.battery_power_mw:g} MW / "
            f"{cfg.battery_energy_mwh:g} MWh imbalance-exposed battery, forecast-driven dispatch "
            f"earns {gbp}{fb['gbp_per_mw_year']:,.0f}/MW/year against "
            f"{gbp}{fx['gbp_per_mw_year']:,.0f} for a fixed daily schedule "
            f"({fb['uplift_vs_fixed_pct']:+.1f}%); even perfect spike knowledge adds only "
            f"{orc['uplift_vs_fixed_pct']:.1f}%.".replace("(-", f"({MINUS}")
        )
    return "\n".join(lines)


def latency_markdown(lat: dict[str, Any]) -> str:
    """Latency sentence (kept in its own README block: timings differ between runs)."""
    return (
        f"One month ({lat['batch_rows']:,} half-hours): features + scoring in "
        f"{lat['batch_seconds_median']:.2f} s (median of {len(lat['batch_seconds_runs'])} runs). "
        f"Single row from a {lat.get('lookback_days', '?')}-day raw window: p50 "
        f"{lat['single_ms_p50']:.0f} ms, p95 {lat['single_ms_p95']:.0f} ms "
        f"({lat['single_n']} random half-hours)."
    )


def update_readme(block: str, cfg: Config = CFG, which: str = "results") -> None:
    """Replace the text between a pair of README markers."""
    start, end = MARKERS[which]
    path = cfg.readme_path
    text = path.read_text(encoding="utf-8")
    if start not in text or end not in text:
        log.warning("README has no %s markers; not updated", which)
        return
    pat = re.compile(re.escape(start) + ".*?" + re.escape(end), re.S)
    new = pat.sub(lambda _: f"{start}\n{block}\n{end}", text)
    path.write_text(new, encoding="utf-8", newline="\n")


def plot_positive_rate(pos: pd.DataFrame, cfg: Config) -> None:
    """Monthly positive rate per threshold mode, with the trailing95 sanity band."""
    fig, ax = plt.subplots(figsize=(8, 4.0))
    x = np.arange(len(pos))
    colors = ["#257de0", "#f47230", "#00b894"]
    modes = [m for m in cfg.threshold_modes if m in pos]
    for c, mode in zip(colors, modes, strict=False):
        ax.plot(
            x,
            pos[mode].to_numpy(),
            color=c,
            lw=2,
            marker="o",
            ms=4,
            mec="white",
            mew=1.2,
            label=mode,
        )
    lo, hi = cfg.pos_rate_band
    ax.axhspan(lo, hi, color=GRID, alpha=0.6, lw=0, label=f"{lo * 100:.0f}-{hi * 100:.0f}% band")
    ax.set_xticks(x, pos.index, rotation=60, ha="right")
    ax.set_xlim(-0.5, len(pos) - 0.5)
    ax.set_ylim(0, None)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    _style(ax, "Share of test half-hours labelled as spikes", "Test month", "Positive rate")
    _legend(ax, loc="upper left")
    _save(fig, "positive_rate_by_month.png", cfg)


def write_reports(
    wf: WalkForward, lat: dict[str, Any], cfg: Config = CFG, readme: bool = True
) -> None:
    """Write every SPEC §8.5 / §12.2 artefact to ``cfg.reports_dir``."""
    out = cfg.reports_dir
    out.mkdir(parents=True, exist_ok=True)
    wf.by_fold.to_csv(out / "metrics_by_fold.csv", index=False)
    pooled = {
        mode: {
            r["model"]: {k: r[k] for k in METRIC_COLS + ["n", "pos_rate"]} for _, r in g.iterrows()
        }
        for mode, g in wf.pooled.groupby("threshold_mode")
    }
    heads = {
        mode: {
            r["model"]: {k: v for k, v in r.items() if k not in ("threshold_mode", "model")}
            for _, r in g.iterrows()
        }
        for mode, g in wf.headline.groupby("threshold_mode")
    }
    (out / "metrics_summary.json").write_text(
        json.dumps({"pooled": pooled, "per_month": heads}, indent=2, default=float)
    )
    wf.headline.to_csv(out / "metrics_headline.csv", index=False)
    wf.paired.to_csv(out / "paired_comparison.csv", index=False)
    wf.pos_rate.to_csv(out / "positive_rate_by_month.csv")
    tau = (
        wf.preds.groupby(["threshold_mode", "fold"])
        .agg(
            tau_mean=("tau", "mean"),
            tau_min=("tau", "min"),
            tau_max=("tau", "max"),
            n=("y", "size"),
            pos_rate=("y", "mean"),
            iso_fallback=("iso_fallback", "first"),
        )
        .reset_index()
    )
    tau.to_csv(out / "tau_by_fold.csv", index=False)
    prob_cols = sorted({c for pair in cfg.model_registry.values() for c in pair if c in wf.preds})
    cols = ["fold", "threshold_mode", "y", "tau"] + prob_cols
    wf.preds[cols].reset_index().to_parquet(out / "predictions.parquet", index=False)
    (out / "latency.json").write_text(json.dumps(lat, indent=2))

    main = wf.preds[wf.preds["threshold_mode"] == cfg.shap_mode]
    if main.empty:
        main = wf.preds
    main_folds = wf.by_fold[wf.by_fold["threshold_mode"] == main["threshold_mode"].iloc[0]]
    plot_reliability(
        main,
        ["lgbm", "lgbm_sig", "lgbm_raw", "lgbm_price_only"],
        "reliability_lgbm.png",
        "Reliability: LightGBM",
        cfg,
    )
    plot_reliability(
        main,
        ["logreg", "persist_last", "persist_max24"],
        "reliability_logreg.png",
        "Reliability: logistic regression and persistence",
        cfg,
    )
    plot_pr_curves(main, cfg)
    plot_pr_auc_by_fold(main_folds, cfg)
    plot_positive_rate(wf.pos_rate, cfg)
    imp = None
    if wf.contrib is not None:
        imp = plot_shap(wf.contrib, cfg)
        imp.rename("mean_abs_shap").to_csv(out / "shap_importance.csv")

    block = results_markdown(wf, cfg, imp)
    sens = sensitivity_markdown(wf, cfg)
    (out / "summary.md").write_text(
        "# Walk-forward results\n\n"
        + block
        + "\n\n## Sensitivity modes\n\n"
        + sens
        + "\n\n## Latency\n\n"
        + latency_markdown(lat)
        + "\n",
        encoding="utf-8",
    )
    if readme:
        update_readme(block, cfg, "results")
        update_readme(sens, cfg, "sensitivity")
        update_readme(latency_markdown(lat), cfg, "latency")
        update_readme(findings_markdown(cfg), cfg, "findings")
