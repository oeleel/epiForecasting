"""Tests for scripts/comparison/heldout_rescore.py: TSci default-mode ensemble weights."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.comparison.heldout_rescore import ensemble_forecast, recover_ensemble_weights  # noqa: E402

INDIVIDUAL = {
    "XGBoost": [105.0, 114.0, 129.0, 131.0],
    "ARIMA": [112.0, 111.0, 112.0, 110.0],
    "Prophet": [38.0, 47.0, 67.0, 33.0],
}


def test_recover_ensemble_weights_reproduces_a_weighted_average():
    stored = ensemble_forecast(INDIVIDUAL, {"XGBoost": 0.5, "ARIMA": 0.3, "Prophet": 0.2})

    weights, unique = recover_ensemble_weights(INDIVIDUAL, stored)

    assert weights == pytest.approx({"XGBoost": 0.5, "ARIMA": 0.3, "Prophet": 0.2})
    assert unique is True


def test_recover_ensemble_weights_rejects_a_combination_that_is_not_a_weighted_average():
    median = [105.0, 111.0, 112.0, 110.0]

    with pytest.raises(ValueError, match="no weights reproduce"):
        recover_ensemble_weights(INDIVIDUAL, median)


def test_recover_ensemble_weights_flags_collinear_forecasts():
    twins = {"A": [1.0, 2.0, 3.0, 4.0], "B": [1.0, 2.0, 3.0, 4.0]}

    _, unique = recover_ensemble_weights(twins, [1.0, 2.0, 3.0, 4.0])

    assert unique is False


def test_ensemble_forecast_normalizes_the_weights():
    forecast = ensemble_forecast({"A": [10.0], "B": [20.0]}, {"A": 1.0, "B": 3.0})

    assert forecast == [17.5]
