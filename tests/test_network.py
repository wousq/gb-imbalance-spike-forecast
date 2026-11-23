"""Opt-in live smoke tests: one day per endpoint returns the expected fields."""

from __future__ import annotations

import pytest
import requests

from src.config import CFG

DAY = "2025-06-15"
EXPECTED = {
    "prices": {
        "settlementDate",
        "settlementPeriod",
        "startTime",
        "systemSellPrice",
        "netImbalanceVolume",
        "createdDateTime",
    },
    "windfor": {"publishTime", "startTime", "generation"},
    "fuelhh": {"publishTime", "startTime", "settlementPeriod", "fuelType", "generation"},
    "datl": {"publishTime", "startTime", "settlementPeriod", "quantity"},
    "ndf": {"publishTime", "startTime", "settlementPeriod", "boundary", "demand"},
}


def _params(dataset: str) -> tuple[str, dict[str, str]]:
    """Return the path and query parameters for one day of a dataset."""
    ep = CFG.endpoints[dataset]
    path = ep["path"].format(date=DAY)
    if ep["mode"] == "settlement":
        params = {"settlementDateFrom": DAY, "settlementDateTo": DAY}
    elif ep["mode"] == "publish":
        params = {"publishDateTimeFrom": f"{DAY}T00:00Z", "publishDateTimeTo": f"{DAY}T23:59Z"}
    else:
        params = {}
    return path, {**params, "format": "json"}


@pytest.mark.network
@pytest.mark.parametrize("dataset", CFG.datasets)
def test_endpoint_returns_expected_fields(dataset: str) -> None:
    """Each live endpoint returns rows with the expected fields."""
    path, params = _params(dataset)
    r = requests.get(
        CFG.api_base + path,
        params=params,
        headers={"User-Agent": CFG.user_agent},
        timeout=CFG.http_timeout_s,
    )
    assert r.status_code == 200
    data = r.json()["data"]
    assert len(data) > 0
    assert EXPECTED[dataset] <= set(data[0])
