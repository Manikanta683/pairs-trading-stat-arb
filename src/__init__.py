"""Pairs trading / statistical arbitrage toolkit."""

from .backtest import backtest_pair
from .data import generate_synthetic_pair, load_prices, log_prices
from .pairs import PairResult, screen_pairs, test_pair
from .signals import generate_signals, spread_from_prices, zscore

__all__ = [
    "PairResult",
    "backtest_pair",
    "generate_signals",
    "generate_synthetic_pair",
    "load_prices",
    "log_prices",
    "screen_pairs",
    "spread_from_prices",
    "test_pair",
    "zscore",
]
