"""Tests for the backtest engine: PnL accounting, costs, timing."""

import numpy as np
import pandas as pd
import pytest

from src.backtest import backtest_pair

DATES = pd.bdate_range("2025-01-01", periods=10)


def _toy_prices():
    """X flat at 100, Y rising 100 -> 109. Spread rises 1/day, beta = 1."""
    return pd.DataFrame(
        {"X": np.full(10, 100.0), "Y": 100.0 + np.arange(10, dtype=float)},
        index=DATES,
    )


def test_backtest_zero_cost_toy_pnl():
    """With no costs, PnL equals units x spread change (entry-day move excluded)."""
    prices = _toy_prices()
    positions = pd.Series(np.ones(10, dtype=int), index=DATES)
    z = pd.Series(0.0, index=DATES)
    res = backtest_pair(prices, "X", "Y", beta=1.0, positions=positions, z=z,
                        capital=100_000.0, cost_bps=0.0)
    # Entry close day 0: notional 200 -> 500 units. 9 overnight moves of +1.
    assert res.metrics["total_return"] == pytest.approx(0.045)
    assert res.metrics["final_equity"] == pytest.approx(104_500.0)
    assert res.metrics["n_trades"] == 1
    assert res.metrics["win_rate"] == pytest.approx(1.0)
    assert res.trades.iloc[0]["net_pnl"] == pytest.approx(4_500.0)


def test_backtest_costs_charged_on_entry_and_exit():
    """Costs are charged once per leg: entry cost + exit cost, both on notional."""
    prices = _toy_prices()
    positions = pd.Series(np.ones(10, dtype=int), index=DATES)
    z = pd.Series(0.0, index=DATES)
    res = backtest_pair(prices, "X", "Y", beta=1.0, positions=positions, z=z,
                        capital=100_000.0, cost_bps=0.01)
    # Entry: 1% x 500 units x 200 notional = 1000.
    # Exit (day 9): 1% x 500 x 209 notional = 1045. Gross PnL 4500.
    assert res.metrics["total_costs"] == pytest.approx(2_045.0)
    assert res.trades.iloc[0]["net_pnl"] == pytest.approx(4_500.0 - 2_045.0)
    assert res.metrics["final_equity"] == pytest.approx(102_455.0)


def test_backtest_higher_costs_lower_net_pnl():
    """Same trades, higher cost_bps -> strictly lower net PnL."""
    prices = _toy_prices()
    positions = pd.Series(np.ones(10, dtype=int), index=DATES)
    z = pd.Series(0.0, index=DATES)
    cheap = backtest_pair(prices, "X", "Y", 1.0, positions, z, cost_bps=0.0)
    pricey = backtest_pair(prices, "X", "Y", 1.0, positions, z, cost_bps=0.005)
    assert pricey.metrics["final_equity"] < cheap.metrics["final_equity"]
    assert pricey.metrics["total_costs"] > 0


def test_backtest_flat_when_no_signals():
    """No positions -> equity never moves, zero trades."""
    prices = _toy_prices()
    positions = pd.Series(np.zeros(10, dtype=int), index=DATES)
    z = pd.Series(0.0, index=DATES)
    res = backtest_pair(prices, "X", "Y", beta=1.0, positions=positions, z=z,
                        capital=100_000.0, cost_bps=0.001)
    assert res.metrics["total_return"] == pytest.approx(0.0)
    assert res.metrics["n_trades"] == 0
    assert res.metrics["win_rate"] == pytest.approx(0.0)
    assert (res.equity == 100_000.0).all()


def test_backtest_short_spread_profits_when_spread_falls():
    """A short-spread position gains when the spread price falls."""
    prices = pd.DataFrame(
        {"X": np.full(10, 100.0), "Y": 110.0 - np.arange(10, dtype=float)},
        index=DATES,
    )
    positions = pd.Series(-np.ones(10, dtype=int), index=DATES)
    z = pd.Series(0.0, index=DATES)
    res = backtest_pair(prices, "X", "Y", beta=1.0, positions=positions, z=z,
                        capital=100_000.0, cost_bps=0.0)
    # Entry notional 210 -> 100000/210 units; spread falls 1/day;
    # short gains units/day x 9 nights.
    assert res.metrics["total_return"] == pytest.approx(9 * (100_000 / 210) / 100_000)
    assert res.trades.iloc[0]["direction"] == "short_spread"
