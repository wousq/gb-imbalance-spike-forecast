"""Spine, settlement-period mapping, per-vintage upsampling and the as-of join."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features import (
    asof_snapshot,
    make_spine,
    periods_per_local_day,
    settlement_to_utc,
    spine_between,
    upsample_vintages,
    utc_to_settlement,
)

U = "UTC"


def ts(s: str) -> pd.Timestamp:
    """Return a UTC Timestamp."""
    return pd.Timestamp(s, tz=U)


# ---- spine ----------------------------------------------------------------------------------


def test_spine_regular_unique_utc() -> None:
    """The spine is regular, unique, sorted and UTC."""
    sp = make_spine("2025-03-28", "2025-04-02")
    assert sp.name == "t"
    assert str(sp.dtype) == "datetime64[ns, UTC]"
    assert sp.is_unique and sp.is_monotonic_increasing
    assert (np.diff(sp.asi8) == 30 * 60 * 10**9).all()
    assert sp[0] == ts("2025-03-28 00:00") and sp[-1] == ts("2025-04-02 23:30")
    assert len(sp) == 6 * 48


def test_full_range_length() -> None:
    """The full data range has 48 slots per UTC day."""
    sp = make_spine("2024-01-01", "2026-10-31")
    assert len(sp) == (pd.Timestamp("2026-11-01") - pd.Timestamp("2024-01-01")).days * 48


def test_spine_between_rejects_unaligned() -> None:
    """Unaligned spine bounds are rejected."""
    with pytest.raises(ValueError):
        spine_between(ts("2025-01-01 00:10"), ts("2025-01-02"))


@pytest.mark.parametrize("day,n", [("2025-03-30", 46), ("2025-10-26", 50), ("2025-06-15", 48)])
def test_local_day_period_counts(day: str, n: int) -> None:
    """Clock-change days have 46 and 50 settlement periods."""
    sp = make_spine(
        pd.Timestamp(day) - pd.Timedelta(days=1), pd.Timestamp(day) + pd.Timedelta(days=1)
    )
    counts = periods_per_local_day(sp)
    assert counts[day] == n


@pytest.mark.parametrize("day,n", [("2025-03-30", 46), ("2025-10-26", 50)])
def test_settlement_roundtrip_clock_change(day: str, n: int) -> None:
    """UTC and (settlement date, period) round-trip on clock-change days."""
    starts = [settlement_to_utc(day, p) for p in range(1, n + 1)]
    back = utc_to_settlement(pd.DatetimeIndex(starts))
    assert (back["settlementDate"] == day).all()
    assert back["settlementPeriod"].tolist() == list(range(1, n + 1))
    # next local day's SP1 follows directly
    nxt = (pd.Timestamp(day) + pd.Timedelta(days=1)).date()
    assert settlement_to_utc(nxt, 1) == starts[-1] + pd.Timedelta(minutes=30)


def test_known_settlement_times() -> None:
    """Known settlement periods map to the right UTC starts."""
    assert settlement_to_utc("2025-06-15", 1) == ts("2025-06-14 23:00")  # BST
    assert settlement_to_utc("2025-03-30", 3) == ts("2025-03-30 01:00")  # after spring forward
    assert settlement_to_utc("2025-10-26", 5) == ts("2025-10-26 01:00")  # first 01:00 local (BST)
    assert settlement_to_utc("2025-10-26", 7) == ts("2025-10-26 02:00")  # 01:00 local again (GMT)


def test_mapping_matches_api_sample() -> None:
    """2025-06-15 SP 48 starts 22:30Z in the real FUELHH sample."""
    m = utc_to_settlement(pd.DatetimeIndex([ts("2025-06-15 22:30")]))
    assert m.iloc[0].tolist() == ["2025-06-15", 48]


# ---- upsample_vintages ----------------------------------------------------------------------


def _fc(rows: list[tuple[str, str, float]]) -> pd.DataFrame:
    """Build a small forecast table from (publish, start, value) rows."""
    return pd.DataFrame(
        {
            "publishTime": pd.to_datetime([r[0] for r in rows], utc=True).astype(
                "datetime64[ns, UTC]"
            ),
            "startTime": pd.to_datetime([r[1] for r in rows], utc=True).astype(
                "datetime64[ns, UTC]"
            ),
            "generation": [r[2] for r in rows],
        }
    )


def test_upsample_interpolates_within_vintage_only() -> None:
    """Upsampling interpolates inside each vintage and never mixes vintages."""
    fc = _fc(
        [
            ("2025-01-01 03:30", "2025-01-01 10:00", 100.0),
            ("2025-01-01 03:30", "2025-01-01 11:00", 200.0),
            ("2025-01-01 03:30", "2025-01-01 13:00", 400.0),  # 2-hour gap inside the vintage
            ("2025-01-01 05:30", "2025-01-01 10:00", 1000.0),
            ("2025-01-01 05:30", "2025-01-01 11:00", 3000.0),
        ]
    )
    up = upsample_vintages(fc, "generation")
    v1 = up[up.publishTime == ts("2025-01-01 03:30")].set_index("startTime")["generation"]
    v2 = up[up.publishTime == ts("2025-01-01 05:30")].set_index("startTime")["generation"]
    assert v1[ts("2025-01-01 10:30")] == 150.0
    assert v1[ts("2025-01-01 12:00")] == 300.0  # interpolated across the gap, same vintage
    assert v1[ts("2025-01-01 13:30")] == 400.0  # carried past last point
    assert v2[ts("2025-01-01 10:30")] == 2000.0
    assert v2[ts("2025-01-01 11:30")] == 3000.0
    assert ts("2025-01-01 09:30") not in v1.index  # nothing before the first point
    assert len(v1) == 8 and len(v2) == 4
    assert (up.groupby("publishTime").startTime.diff().dropna() == pd.Timedelta("30min")).all()


def test_upsample_noop_when_halfhourly() -> None:
    """Half-hourly input passes through unchanged."""
    fc = _fc(
        [
            ("2025-01-01 12:00", "2025-01-02 00:00", 1.0),
            ("2025-01-01 12:00", "2025-01-02 00:30", 2.0),
        ]
    )
    out = upsample_vintages(fc, "generation")
    pd.testing.assert_frame_equal(out, fc)


# ---- asof_snapshot --------------------------------------------------------------------------


def _req(pairs: list[tuple[str, str]]) -> pd.DataFrame:
    """Build an as-of request frame from (x, d) pairs."""
    return pd.DataFrame(
        {
            "x": pd.to_datetime([p[0] for p in pairs], utc=True),
            "d": pd.to_datetime([p[1] for p in pairs], utc=True),
        },
        index=pd.RangeIndex(10, 10 + len(pairs)),
    )


def test_asof_picks_latest_published_at_or_before_d() -> None:
    """The as-of join picks the latest publishTime <= d, else NaN."""
    fc = _fc(
        [
            ("2025-01-01 03:30", "2025-01-01 12:00", 1.0),
            ("2025-01-01 05:30", "2025-01-01 12:00", 2.0),
            ("2025-01-01 08:30", "2025-01-01 12:00", 3.0),
        ]
    )
    req = _req(
        [
            ("2025-01-01 12:00", "2025-01-01 05:30"),  # exactly at publish -> included
            ("2025-01-01 12:00", "2025-01-01 08:29"),
            ("2025-01-01 12:00", "2025-01-01 11:00"),
            ("2025-01-01 12:00", "2025-01-01 03:00"),  # nothing published yet
            ("2025-01-01 12:30", "2025-01-01 11:00"),  # no row for this delivery time
        ]
    )
    out = asof_snapshot(fc, req, "generation")
    assert out.index.equals(req.index)
    assert out["value"].iloc[:3].tolist() == [2.0, 2.0, 3.0]
    assert np.isnan(out["value"].iloc[3]) and np.isnan(out["value"].iloc[4])
    assert out["publish_time"].iloc[2] == ts("2025-01-01 08:30")
    assert pd.isna(out["publish_time"].iloc[3])
    assert str(out["publish_time"].dtype) == "datetime64[ns, UTC]"


def test_asof_max_age() -> None:
    """Vintages older than max_age are ignored."""
    fc = _fc([("2025-01-01 00:00", "2025-01-05 00:00", 5.0)])
    req = _req([("2025-01-05 00:00", "2025-01-02 00:00"), ("2025-01-05 00:00", "2025-01-04 00:00")])
    out = asof_snapshot(fc, req, "generation", max_age=pd.Timedelta(hours=60))
    assert out["value"].iloc[0] == 5.0
    assert np.isnan(out["value"].iloc[1]) and pd.isna(out["publish_time"].iloc[1])


def test_asof_ties_are_deterministic() -> None:
    """Duplicate vintages resolve the same way regardless of input order."""
    from src.features import dedupe_vintages

    rows = [
        ("2025-01-01 03:30", "2025-01-01 12:00", 7.0),
        ("2025-01-01 03:30", "2025-01-01 12:00", 9.0),
    ]
    a = dedupe_vintages(_fc(rows), "generation")
    b = dedupe_vintages(_fc(rows[::-1]), "generation")
    pd.testing.assert_frame_equal(a, b)
    out = asof_snapshot(a, _req([("2025-01-01 12:00", "2025-01-01 04:00")]), "generation")
    assert out["value"].iloc[0] == 9.0


def test_synthetic_fixture_shape(raw) -> None:
    """The synthetic fixture has the intended vintages and period counts."""
    assert raw.windfor.groupby(raw.windfor.publishTime.dt.date).publishTime.nunique().eq(8).all()
    assert raw.datl.publishTime.nunique() == 45
    assert {"INTFR", "INTNED"} <= set(raw.fuelhh.fuelType)
    assert raw.ndf[raw.ndf.boundary == "N"].publishTime.nunique() == 45 * 48
    counts = raw.prices.groupby("settlementDate").settlementPeriod.nunique()
    assert counts["2025-03-30"] == 46
