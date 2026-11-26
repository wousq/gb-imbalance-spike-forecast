"""Write the battery backtest CSVs, plots and the README VALUE block."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import CFG, Config  # noqa: E402
from src.report import (
    AXIS,
    GRID,
    INK2,
    _legend,
    _md_table,
    _style,
    findings_markdown,
    update_readme,
)  # noqa: E402
from src.value import FIXED, ORACLE, ORACLE_FB  # noqa: E402

if TYPE_CHECKING:
    from src.value import ValueResult

VALUE_MARKERS = ("<!-- VALUE:START -->", "<!-- VALUE:END -->")
GBP, THETA = "\u00a3", "\u03b8"  # README and plot symbols; source stays ASCII
LABEL = {
    FIXED: "Fixed daily schedule",
    "forecast_with_fallback_lgbm": "Forecast + fallback: LightGBM",
    "forecast_with_fallback_logreg": "Forecast + fallback: logistic regression",
    "forecast_with_fallback_persist_max24": "Forecast + fallback: persistence (24 h max)",
    ORACLE_FB: "Oracle (true spikes) + fallback",
    "forecast_lgbm": "Forecast only: LightGBM",
    "forecast_logreg": "Forecast only: logistic regression",
    "forecast_persist_max24": "Forecast only: persistence (24 h max)",
    ORACLE: "Oracle (true spikes), forecast only",
}
# Same entity colours as the model charts; fixed schedule is the neutral reference.
STYLE = {
    FIXED: ("#666666", "-"),
    "forecast_with_fallback_lgbm": ("#257de0", "-"),
    "forecast_with_fallback_logreg": ("#f47230", "-"),
    "forecast_with_fallback_persist_max24": ("#f2a600", "-"),
    ORACLE_FB: ("#6a4ce2", "--"),
}
POSTHOC_LABEL = {
    "rolling_rank_with_fallback_logreg": "Rolling rank + fallback: logistic regression (post hoc)",
    "rolling_rank_with_fallback_lgbm": "Rolling rank + fallback: LightGBM (post hoc)",
    "rolling_rank_with_fallback_persist_max24": "Rolling rank + fallback: persistence (post hoc)",
    "rolling_rank_logreg": "Rolling rank: logistic regression (post hoc)",
    "rolling_rank_lgbm": "Rolling rank: LightGBM (post hoc)",
    "rolling_rank_persist_max24": "Rolling rank: persistence (post hoc)",
}
POSTHOC_STYLE = {
    "rolling_rank_with_fallback_lgbm": ("#257de0", "--"),
    "rolling_rank_with_fallback_logreg": ("#f47230", "--"),
    "rolling_rank_with_fallback_persist_max24": ("#f2a600", "--"),
}


def _row(summary: pd.DataFrame, name: str, deg: float) -> pd.Series:
    """Return the summary row for a strategy and degradation cost."""
    s = summary[(summary["strategy"] == name) & (summary["deg_cost"] == deg)]
    return s.iloc[0]


def explain_markdown(res: ValueResult, cfg: Config = CFG) -> str:
    """Explain the battery result with generated numbers (why spike forecasts add little here)."""
    s, deg = res.summary, cfg.battery_deg_cost
    fx, orc, ofb = _row(s, FIXED, deg), _row(s, ORACLE, deg), _row(s, ORACLE_FB, deg)
    lg = _row(s, "forecast_with_fallback_lgbm", deg)
    th = res.theta[
        (res.theta["strategy"] == "forecast_with_fallback_lgbm") & (res.theta["deg_cost"] == deg)
    ]["theta"]
    hours = cfg.battery_energy_mwh / cfg.battery_power_mw
    span = (
        f"at {th.min():.2f}"
        if th.min() == th.max()
        else f"between {th.min():.2f} and {th.max():.2f}"
    )
    orc_vs = "less" if orc["uplift_vs_fixed_pct"] < 0 else "more"
    return (
        f"**Why.** Even perfect spike knowledge with the fallback adds only "
        f"{ofb['uplift_vs_fixed_pct']:+.1f}% over the fixed schedule. The oracle that discharges "
        f"only on true spikes earns {orc_vs} than the fixed schedule "
        f"({orc['uplift_vs_fixed_pct']:+.1f}%): knowing that a half-hour is a spike is not "
        "the same as knowing it is one of the day's best hours to discharge. "
        f"A {cfg.battery_energy_mwh:g} MWh battery at {cfg.battery_power_mw:g} MW can discharge "
        f"for only about {hours:g} hours a day, and the evening peak slots already capture most "
        "of the value, so the spike label is not aligned with this battery's decision. The "
        f"{THETA} chosen from earlier months for LightGBM + fallback stayed {span}, where alerts "
        "rarely fire: the strategy discharged "
        f"in {int(lg['discharge_halfhours']):,} half-hours against "
        f"{int(fx['discharge_halfhours']):,} for the fixed schedule, so it effectively reverted "
        "to it."
    )


def value_markdown(res: ValueResult, mode: str, cfg: Config = CFG) -> str:
    """Generated value section: headline sentence, strategy table, degradation sensitivity."""
    s, deg = res.summary, cfg.battery_deg_cost
    lg = _row(s, "forecast_with_fallback_lgbm", deg)
    fx = _row(s, FIXED, deg)
    ofb = _row(s, ORACLE_FB, deg)
    pm = _row(s, "forecast_with_fallback_persist_max24", deg)
    lr = _row(s, "forecast_with_fallback_logreg", deg)
    head = (
        f"With degradation at {GBP}{deg:.0f}/MWh exported, forecast + fallback driven by LightGBM "
        "earns "
        f"{GBP}{lg['gbp_per_mw_year']:,.0f}/MW/year against "
        f"{GBP}{fx['gbp_per_mw_year']:,.0f}/MW/year for "
        f"the fixed daily schedule ({lg['uplift_vs_fixed_pct']:+.1f}%), and captures "
        f"{lg['pct_of_matching_oracle']:.1f}% of the oracle with the same fallback "
        f"({GBP}{ofb['gbp_per_mw_year']:,.0f}/MW/year). The same strategy driven by logistic "
        f"regression earns {GBP}{lr['gbp_per_mw_year']:,.0f}/MW/year and by persistence (24 h max) "
        f"{GBP}{pm['gbp_per_mw_year']:,.0f}/MW/year."
    )
    why = explain_markdown(res, cfg)
    head = f"{head}\n\n{why}"
    main = s[(s["deg_cost"] == deg) & ~s["posthoc"]].copy()
    order = [k for k in LABEL if k in set(main["strategy"])]
    main = main.set_index("strategy").loc[order].reset_index()
    t = pd.DataFrame(
        {
            "strategy": [LABEL[k] for k in main["strategy"]],
            "\u00a3/MW/year": [f"{v:,.0f}" for v in main["gbp_per_mw_year"]],
            "vs fixed": [f"{v:+.1f}%" for v in main["uplift_vs_fixed_pct"]],
            "% of matching oracle": [f"{v:.1f}%" for v in main["pct_of_matching_oracle"]],
            "cycles/year": main["cycles_per_year"].to_numpy(),
            "discharges on true spikes": [f"{v:.1%}" for v in main["share_discharge_on_spikes"]],
        }
    )
    keys = [
        FIXED,
        "forecast_with_fallback_lgbm",
        "forecast_with_fallback_logreg",
        "forecast_with_fallback_persist_max24",
        ORACLE_FB,
    ]
    sens = pd.DataFrame(
        {"strategy": [LABEL[k] for k in keys]}
        | {
            f"{GBP}{d:.0f}/MWh": [f"{_row(s, k, d)['gbp_per_mw_year']:,.0f}" for k in keys]
            for d in cfg.battery_deg_costs
        }
    )
    return (
        f"{head}\n\nAll strategies, degradation {GBP}{deg:.0f}/MWh ({mode} predictions, "
        f"{len(res.monthly)} test months):\n\n{_md_table(t, 1)}\n\n"
        f"Degradation sensitivity (\u00a3/MW/year):\n\n{_md_table(sens)}"
    )


def posthoc_markdown(res: ValueResult, cfg: Config = CFG) -> str:
    """Build the post-hoc rolling-rank section: table and a verdict against the fixed schedule."""
    s, deg = res.summary, cfg.battery_deg_cost
    fx = _row(s, FIXED, deg)
    days = len(res.cumulative) / (24 * 60 / cfg.period_min)
    rows = [k for k in POSTHOC_LABEL if k in set(s["strategy"])]
    t = pd.DataFrame(
        {
            "strategy": [POSTHOC_LABEL[k] for k in rows],
            f"{GBP}/MW/year": [f"{_row(s, k, deg)['gbp_per_mw_year']:,.0f}" for k in rows],
            "vs fixed": [f"{_row(s, k, deg)['uplift_vs_fixed_pct']:+.1f}%" for k in rows],
            "discharge half-hours/day": [
                _row(s, k, deg)["discharge_halfhours"] / days for k in rows
            ],
            "discharges on true spikes": [
                f"{_row(s, k, deg)['share_discharge_on_spikes']:.1%}" for k in rows
            ],
        }
    )
    best = max(rows, key=lambda k: _row(s, k, deg)["gbp_per_mw_year"])
    b = _row(s, best, deg)
    if b["uplift_vs_fixed_pct"] > 0:
        verdict = (
            f"The best of them, {POSTHOC_LABEL[best]}, earns {b['uplift_vs_fixed_pct']:+.1f}% "
            "over the fixed schedule; because the rule was designed after seeing these "
            "results, this is a hypothesis to test on new data, not a change to the "
            "conclusion."
        )
    else:
        verdict = (
            f"None of them beats the fixed schedule (best: {POSTHOC_LABEL[best]}, "
            f"{b['uplift_vs_fixed_pct']:+.1f}%), so the conclusion does not change."
        )
    return (
        f"Fixed schedule for reference: {GBP}{fx['gbp_per_mw_year']:,.0f}/MW/year "
        f"(degradation {GBP}{deg:.0f}/MWh).\n\n{_md_table(t, 1)}\n\n{verdict}"
    )


def plot_cumulative(res: ValueResult, cfg: Config) -> None:
    """Plot cumulative profit for the main strategies."""
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for name, (color, ls) in (STYLE | POSTHOC_STYLE).items():
        if name not in res.cumulative:
            continue
        c = res.cumulative[name]
        ax.plot(
            c.index,
            c.to_numpy(),
            color=color,
            ls=ls,
            lw=1.6,
            label=LABEL.get(name) or POSTHOC_LABEL[name],
        )
    ax.axhline(0, color=AXIS, lw=1)
    _style(
        ax,
        f"Cumulative profit, 1 MW / 2 MWh battery "
        f"(degradation {GBP}{cfg.battery_deg_cost:.0f}/MWh)",
        "Test period",
        "\u00a3 cumulative",
    )
    _legend(ax, loc="upper left")
    _save(fig, cfg.value_dir / "cumulative_profit.png")


def plot_theta_sensitivity(res: ValueResult, cfg: Config) -> None:
    """Plot profit against a fixed theta (diagnostic only)."""
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    # LightGBM keeps its blue in every chart; the forecast-only rule is dashed
    dash = {"forecast_lgbm": "--", "forecast_with_fallback_lgbm": "-"}
    for name in res.theta_sensitivity.columns:
        ax.plot(
            res.theta_sensitivity.index,
            res.theta_sensitivity[name].to_numpy(),
            color="#257de0" if name.endswith("_lgbm") else INK2,
            ls=dash.get(name, "-"),
            lw=2,
            marker="o",
            ms=4,
            mec="white",
            mew=1.2,
            label=LABEL.get(name, name),
        )
    _style(
        ax,
        "Profit vs a fixed \u03b8: in-sample over the test period, not used for selection",
        "\u03b8 (alert threshold on p\u0302)",
        "\u00a3 total",
    )
    ax.title.set_fontsize(9.5)
    ax.grid(True, color=GRID)
    _legend(ax, loc="best")
    _save(fig, cfg.value_dir / "theta_sensitivity.png")


def _save(fig: plt.Figure, path) -> None:  # noqa: ANN001
    """Save a figure to ``path`` and close it."""
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def write_value_reports(
    res: ValueResult, mode: str, cfg: Config = CFG, readme: bool = True
) -> None:
    """Write reports/value/* and the README VALUE block."""
    out = cfg.value_dir
    out.mkdir(parents=True, exist_ok=True)
    res.summary.to_csv(out / "strategy_summary.csv", index=False)
    res.monthly.rename_axis("month").to_csv(out / "monthly_profit.csv")
    res.theta.to_csv(out / "theta_by_month.csv", index=False)
    res.slots.rename_axis("fold").to_csv(out / "slots_by_fold.csv")
    res.theta_sensitivity.to_csv(out / "theta_sensitivity.csv")
    plot_cumulative(res, cfg)
    plot_theta_sensitivity(res, cfg)
    block = value_markdown(res, mode, cfg)
    (out / "value_summary.md").write_text(
        "# Battery value backtest\n\n" + block + "\n", encoding="utf-8"
    )
    if readme:
        start, end = VALUE_MARKERS
        text = cfg.readme_path.read_text(encoding="utf-8")
        if start in text and end in text:
            pat = re.compile(re.escape(start) + ".*?" + re.escape(end), re.S)
            text = pat.sub(lambda _: f"{start}\n{block}\n{end}", text)
            cfg.readme_path.write_text(text, encoding="utf-8", newline="\n")
        update_readme(findings_markdown(cfg), cfg, "findings")
        update_readme(posthoc_markdown(res, cfg), cfg, "posthoc")
