"""Tests for pair screening and the Engle-Granger cointegration test."""

import numpy as np
import pandas as pd
import pytest
from statsmodels.tsa.stattools import adfuller

from src.data import generate_synthetic_pair, log_prices
from src.pairs import half_life, hedge_ratio, screen_pairs, spread_series
from src.pairs import test_pair as engle_granger_test


def test_hedge_ratio_recovers_known_beta():
    """OLS on a synthetic cointegrated pair recovers the true beta."""
    df = generate_synthetic_pair(n=1000, beta=1.5, seed=42)
    logs = log_prices(df)
    beta, alpha = hedge_ratio(logs["SYN_X"], logs["SYN_Y"])
    assert beta == pytest.approx(1.5, abs=0.05)
    assert abs(alpha) < 0.5


def test_adf_rejects_unit_root_on_stationary_spread():
    """ADF p-value is small for the residuals of a cointegrated pair."""
    df = generate_synthetic_pair(n=1000, beta=1.5, seed=42)
    logs = log_prices(df)
    beta, alpha = hedge_ratio(logs["SYN_X"], logs["SYN_Y"])
    spread = spread_series(logs["SYN_X"], logs["SYN_Y"], beta, alpha)
    _, pvalue, *_ = adfuller(spread.values, regression="c", autolag="AIC", result_object=False)
    assert pvalue < 0.05


def test_adf_fails_to_reject_random_walk():
    """ADF p-value is large for a plain random walk (no cointegration)."""
    rng = np.random.default_rng(7)
    walk = pd.Series(np.cumsum(rng.normal(0, 1, 1000)))
    _, pvalue, *_ = adfuller(walk.values, regression="c", autolag="AIC", result_object=False)
    assert pvalue > 0.05


def test_half_life_finite_on_mean_reverting_spread():
    """Half-life is a positive, finite number of days for a stationary spread."""
    df = generate_synthetic_pair(n=1000, beta=1.5, seed=42)
    logs = log_prices(df)
    beta, alpha = hedge_ratio(logs["SYN_X"], logs["SYN_Y"])
    spread = spread_series(logs["SYN_X"], logs["SYN_Y"], beta, alpha)
    hl = half_life(spread)
    assert np.isfinite(hl)
    assert 0 < hl < 500


def test_screen_pairs_finds_cointegrated_pair_first():
    """Screening ranks the truly cointegrated pair ahead of random walks."""
    pair = generate_synthetic_pair(n=800, beta=1.2, seed=3)
    rng = np.random.default_rng(11)
    dates = pair.index
    noise_walk = pd.Series(np.cumsum(rng.normal(0, 0.01, len(dates))), index=dates)
    frame = pd.DataFrame(
        {
            "A": pair["SYN_X"],
            "B": pair["SYN_Y"],
            "C": np.exp(noise_walk + 7.0),
        }
    )
    results = screen_pairs(log_prices(frame), min_correlation=0.0)
    results = [r for r in results if r.adf_pvalue <= 0.05]
    assert results, "expected at least the synthetic pair to pass"
    top = results[0]
    assert {top.ticker_x, top.ticker_y} == {"A", "B"}
    assert top.cointegrated
    assert top.adf_pvalue < 0.05


def test_test_pair_returns_none_for_short_history():
    """Pairs with too little overlapping data are skipped, not crashed on."""
    short = pd.DataFrame(
        {"A": [1.0, 2.0, 3.0], "B": [1.0, 2.0, 3.0]},
        index=pd.bdate_range("2024-01-01", periods=3),
    )
    assert engle_granger_test(log_prices(short), "A", "B") is None
