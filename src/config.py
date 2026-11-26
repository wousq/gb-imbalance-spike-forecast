"""All project constants in one frozen dataclass (times UTC, lags in minutes, prices in GBP/MWh)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

ROOT = Path(__file__).resolve().parent.parent


def _frozen(d: dict[str, Any]) -> MappingProxyType:
    """Return a read-only mapping (keeps the frozen Config hashable-safe)."""
    return MappingProxyType(dict(d))


FEATURE_COLUMNS: tuple[str, ...] = (
    # 6.1 forecasted supply and demand at t
    "wind_fc_mw",
    "demand_fc_mw",
    "wind_penetration",
    "residual_load_mw",
    "wind_fc_age_min",
    "demand_fc_age_min",
    # 6.2 expected ramps (snapshot at d)
    "demand_ramp_1h",
    "demand_ramp_3h",
    "wind_ramp_1h",
    "wind_ramp_3h",
    # 6.3 lagged wind forecast error
    "wind_err_lag1",
    "wind_err_lag2",
    "wind_err_mean_3h",
    # 12.4 National Demand Forecast (NDF), snapshot at d
    "ndf_mw",
    "ndf_age_min",
    "ndf_ramp_1h",
    "ndf_ramp_3h",
    "residual_load_ndf_mw",
    "wind_penetration_ndf",
    # 6.4 recent price and thermal tightness state
    "price_last",
    "price_prev",
    "niv_last",
    "price_std_24h",
    "price_max_24h",
    "price_p95_28d",  # SPEC §12.1: trailing 28-day 95th percentile (= tau_trailing_t)
    "ccgt_share",
    "interconnector_mw",
    # 6.5 calendar
    "hour_sin",
    "hour_cos",
    "local_hour_sin",
    "local_hour_cos",
    "dow_sin",
    "dow_cos",
    "is_weekend",
    "month_sin",
    "month_cos",
)

# Audit columns: one per forecast-derived snapshot. Never part of the model matrix.
AUDIT_COLUMNS: tuple[str, ...] = (
    "wind_fc_mw__publish_time",
    "wind_fc_mw_m60__publish_time",
    "wind_fc_mw_m180__publish_time",
    "demand_fc_mw__publish_time",
    "demand_fc_mw_m60__publish_time",
    "demand_fc_mw_m180__publish_time",
    "ndf_mw__publish_time",
    "ndf_mw_m60__publish_time",
    "ndf_mw_m180__publish_time",
    "fuelhh__publish_time",
)

BASELINE1_COLUMNS: tuple[str, ...] = ("halfhour_utc_idx", "is_weekend")

NDF_FEATURES: tuple[str, ...] = tuple(
    c
    for c in FEATURE_COLUMNS
    if c.startswith(("ndf_", "residual_load_ndf", "wind_penetration_ndf"))
)

# SPEC 12.3 ablation: price-state plus calendar features only.
PRICE_ONLY_FEATURES: tuple[str, ...] = (
    "price_last",
    "price_prev",
    "niv_last",
    "price_std_24h",
    "price_max_24h",
    "price_p95_28d",
    "hour_sin",
    "hour_cos",
    "local_hour_sin",
    "local_hour_cos",
    "dow_sin",
    "dow_cos",
    "is_weekend",
    "month_sin",
    "month_cos",
)


@dataclass(frozen=True)
class Config:
    """Frozen project configuration. Use the module-level ``CFG`` singleton."""

    # ---- paths -------------------------------------------------------------------------------
    root: Path = ROOT
    raw_dir: Path = ROOT / "data" / "raw"
    processed_dir: Path = ROOT / "data" / "processed"
    reports_dir: Path = ROOT / "reports"
    features_file: str = "features_spine.parquet"
    dq_file: str = "dq_report.json"
    readme_path: Path = ROOT / "README.md"

    # ---- data range (inclusive UTC calendar days) --------------------------------------------
    data_start: str = "2024-01-01"
    data_end: str = "2026-10-31"
    local_tz: str = "Europe/London"

    # ---- Elexon API (SPEC §3, confirmed in docs/DATA_NOTES.md) --------------------------------
    api_base: str = "https://data.elexon.co.uk/bmrs/api/v1"
    user_agent: str = "gb-imbalance-spike-forecast/0.1"
    http_timeout_s: float = 30.0
    request_delay_s: float = 0.15
    max_attempts: int = 5
    backoff_base_s: float = 1.0
    backoff_factor: float = 2.0
    backoff_cap_s: float = 30.0
    backoff_jitter_s: float = 0.5
    forecast_lookback_days: int = 3
    stale_days: int = 2  # today and yesterday are always re-fetched
    datasets: tuple[str, ...] = ("prices", "windfor", "fuelhh", "datl", "ndf")
    # Confirmed live (docs/DATA_NOTES.md). "path" may contain {date}. "mode" is how a day is
    # queried: "path" = date in the URL, "settlement" = settlementDateFrom/To,
    # "publish" = publishDateTimeFrom/To.
    endpoints: MappingProxyType = field(
        default_factory=lambda: _frozen(
            {
                "prices": {"path": "/balancing/settlement/system-prices/{date}", "mode": "path"},
                "windfor": {"path": "/datasets/WINDFOR", "mode": "publish"},
                "fuelhh": {"path": "/datasets/FUELHH", "mode": "settlement"},
                "datl": {"path": "/datasets/DATL", "mode": "publish"},
                "ndf": {"path": "/datasets/NDF", "mode": "publish"},
            }
        )
    )
    # Time-like columns parsed to datetime64[ns, UTC] at write time, per dataset.
    time_columns: MappingProxyType = field(
        default_factory=lambda: _frozen(
            {
                "prices": ("startTime", "createdDateTime"),
                "windfor": ("publishTime", "startTime"),
                "fuelhh": ("publishTime", "startTime"),
                "datl": ("publishTime", "startTime"),
                "ndf": ("publishTime", "startTime"),
            }
        )
    )
    # Columns kept from each payload (anything else is dropped). Value columns become float64.
    keep_columns: MappingProxyType = field(
        default_factory=lambda: _frozen(
            {
                "prices": (
                    "settlementDate",
                    "settlementPeriod",
                    "startTime",
                    "createdDateTime",
                    "systemSellPrice",
                    "systemBuyPrice",
                    "netImbalanceVolume",
                ),
                "windfor": ("publishTime", "startTime", "generation"),
                "fuelhh": (
                    "publishTime",
                    "startTime",
                    "settlementDate",
                    "settlementPeriod",
                    "fuelType",
                    "generation",
                ),
                "datl": (
                    "publishTime",
                    "startTime",
                    "settlementDate",
                    "settlementPeriod",
                    "documentRevisionNumber",
                    "quantity",
                ),
                "ndf": (
                    "publishTime",
                    "startTime",
                    "settlementDate",
                    "settlementPeriod",
                    "boundary",
                    "demand",
                ),
            }
        )
    )
    float_columns: MappingProxyType = field(
        default_factory=lambda: _frozen(
            {
                "prices": ("systemSellPrice", "systemBuyPrice", "netImbalanceVolume"),
                "windfor": ("generation",),
                "fuelhh": ("generation",),
                "datl": ("quantity",),
                "ndf": ("demand",),
            }
        )
    )
    int_columns: tuple[str, ...] = ("settlementPeriod", "documentRevisionNumber")
    ndf_boundary: str = "N"  # national boundary only (SPEC 12.4)

    # ---- timing rules (SPEC §4.2) ------------------------------------------------------------
    period_min: int = 30
    decision_lead_min: int = 60
    price_lag_min: int = 120
    fuelhh_lag_min: int = 120  # SPEC rule gives 90; publishTime is nominal, so one period of margin
    # Measured real publication delay after period end (DATA_NOTES.md), rounded up.
    price_publish_delay_min: int = 20
    fuelhh_publish_delay_min: int = 5
    feature_history_days: int = 30  # SPEC §12.1: trailing threshold needs 28 days + 2 h
    forecast_max_age_h: int = 60  # as-of ignores older vintages (DECISIONS.md)

    # ---- feature windows (SPEC §6) -----------------------------------------------------------
    ramp_short_min: int = 60
    ramp_long_min: int = 180
    err_window_periods: int = 6
    err_window_min_periods: int = 4
    price_window_periods: int = 48
    price_window_min_periods: int = 36

    # ---- target (SPEC §5) --------------------------------------------------------------------
    spike_quantile: float = 0.95
    fixed_threshold_gbp: float = 200.0
    threshold_modes: tuple[str, ...] = ("trailing95", "quantile95", "fixed200")
    primary_threshold_mode: str = "trailing95"
    trailing_window_periods: int = 1344  # 28 days of half-hours (SPEC §12.1)
    trailing_min_periods: int = 1000
    # Sanity band for the trailing95 monthly positive rate (logged, not asserted).
    pos_rate_band: tuple[float, float] = (0.01, 0.15)
    pos_rate_band_min_months: int = 18

    # ---- models (SPEC §7) --------------------------------------------------------------------
    seed: int = 42
    n_jobs: int = 4
    cal_months: int = 2
    min_cal_positives: int = 30
    logreg_c: float = 1.0
    logreg_max_iter: int = 2000
    prob_clip: float = 1e-6
    logloss_clip: float = 1e-15
    lgbm_params: MappingProxyType = field(
        default_factory=lambda: _frozen(
            dict(
                objective="binary",
                learning_rate=0.03,
                n_estimators=500,
                max_depth=5,
                num_leaves=23,
                min_child_samples=50,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                reg_lambda=1.0,
                random_state=42,
                deterministic=True,
                force_row_wise=True,  # LightGBM docs: needed with deterministic=True
                verbose=-1,
            )
        )
    )
    sigmoid_c: float = 1.0
    shap_mode: str = "trailing95"  # threshold mode used for SHAP plot and the saved final model
    model_file: str = "model_final.txt"
    calibrator_file: str = "calibrator_final.pkl"
    latency_month: str = "2026-10"
    score_refresh_days: int = 7  # raw days refreshed by --score-latest (DECISIONS.md)

    # ---- walk-forward (SPEC §8.1) ------------------------------------------------------------
    train_start: str = "2024-01-01"
    first_test_month: str = "2025-01"
    last_test_month: str = "2026-10"
    top_frac: float = 0.05
    reliability_bins: int = 10
    bootstrap_resamples: int = 10_000
    # Model registry: name -> (ranking-score column, probability column) in predictions.parquet.
    # Ranking metrics (PR-AUC, lift, precision@top-5%) use the score; Brier/log loss use the
    # probability (DECISIONS.md, SPEC §12.3). "lgbm" is LightGBM + isotonic (SPEC §7.1).
    model_registry: MappingProxyType = field(
        default_factory=lambda: _frozen(
            {
                "baseline1": ("p_baseline1", "p_baseline1"),
                "logreg": ("p_logreg", "p_logreg"),
                "persist_last": ("s_persist_last", "p_persist_last"),
                "persist_max24": ("s_persist_max24", "p_persist_max24"),
                "lgbm_price_only": ("p_lgbm_price_only_raw", "p_lgbm_price_only"),
                "lgbm_no_ndf": ("p_lgbm_no_ndf_raw", "p_lgbm_no_ndf"),
                "lgbm": ("p_lgbm_raw", "p_lgbm_iso"),
                "lgbm_sig": ("p_lgbm_raw", "p_lgbm_sig"),
                "lgbm_raw": ("p_lgbm_raw", "p_lgbm_raw"),
            }
        )
    )

    # ---- battery value backtest (SPEC 12.5) ---------------------------------------------------
    value_dir: Path = ROOT / "reports" / "value"
    battery_power_mw: float = 1.0
    battery_energy_mwh: float = 2.0
    battery_rte: float = 0.88  # round trip; eta_charge = eta_discharge = sqrt(0.88)
    battery_deg_cost: float = 10.0  # GBP per MWh exported (headline)
    battery_deg_costs: tuple[float, ...] = (0.0, 10.0, 20.0)  # sensitivity
    battery_charge_window: tuple[int, int] = (22, 7)  # local hours, wraps midnight
    battery_peak_window: tuple[int, int] = (7, 22)
    battery_n_slots: int = 4
    value_models: tuple[str, ...] = ("lgbm", "logreg", "persist_max24")
    value_theta_grid: tuple[float, ...] = tuple(round(0.05 * i, 2) for i in range(1, 19))
    theta_default: float = 0.5
    oracle_theta: float = 0.5
    value_min_prior_months: int = 3
    # post-hoc rolling-rank rule (fixed, not tuned): target discharges per day, window days
    rolling_rank_k: int = 4
    rolling_rank_days: int = 7

    # ---- latency (SPEC §8.3) -----------------------------------------------------------------
    latency_batch_runs: int = 5
    latency_single_n: int = 200
    single_lookback_days: int = 30  # must cover feature_history_days for batch/single parity

    # ---- columns -----------------------------------------------------------------------------
    feature_columns: tuple[str, ...] = FEATURE_COLUMNS
    audit_columns: tuple[str, ...] = AUDIT_COLUMNS
    baseline1_columns: tuple[str, ...] = BASELINE1_COLUMNS
    price_only_features: tuple[str, ...] = PRICE_ONLY_FEATURES
    ndf_features: tuple[str, ...] = NDF_FEATURES

    @property
    def kP(self) -> int:  # noqa: N802 - matches SPEC notation
        """Price lag in spine periods."""
        return self.price_lag_min // self.period_min

    @property
    def kF(self) -> int:  # noqa: N802 - matches SPEC notation
        """FUELHH lag in spine periods."""
        return self.fuelhh_lag_min // self.period_min


CFG = Config()
