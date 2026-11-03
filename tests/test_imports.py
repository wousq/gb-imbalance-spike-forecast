"""Smoke tests: every module imports and the config is frozen."""

import importlib

import pytest


@pytest.mark.parametrize(
    "mod", ["src", "src.config", "src.ingest", "src.features", "src.train_eval"]
)
def test_module_imports(mod: str) -> None:
    """Every module imports without side effects."""
    importlib.import_module(mod)


def test_config_frozen() -> None:
    """The config cannot be mutated."""
    from dataclasses import FrozenInstanceError

    from src.config import CFG

    with pytest.raises(FrozenInstanceError):
        CFG.price_lag_min = 1  # type: ignore[misc]
    assert CFG.kP == 4
