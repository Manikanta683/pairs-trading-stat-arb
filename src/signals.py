"""Z-score spread signals.

The spread is standardised with a trailing rolling mean / standard
deviation (only past data -- no look-ahead). A trade is opened when
the z-score crosses an entry threshold and closed when it reverts
inside the exit threshold:

* z <= -entry_z : spread unusually cheap -> LONG the spread
  (long Y, short beta * X).
* z >= +entry_z : spread unusually expensive -> SHORT the spread
  (short Y, long beta * X).
* |z| <= exit_z : exit, back to flat.

Positions are decided at the close of day ``t`` and executed at that
same close; the backtest applies them to the next day's returns.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def zscore(spread: pd.Series, window: int = 60) -> pd.Series:
    """Trailing z-score of the spread; NaN until ``window`` observations."""
    mean = spread.rolling(window).mean()
    std = spread.rolling(window).std(ddof=1)
    return (spread - mean) / std


def generate_signals(
    z: pd.Series,
    entry_z: float = 2.0,
    exit_z: float = 0.5,
) -> pd.Series:
    """Position state machine over the z-score series.

    Returns a Series of positions in {-1, 0, +1} indexed like ``z``:
    +1 = long spread, -1 = short spread, 0 = flat. NaN z-scores hold
    the previous position (flat at the start).
    """
    position = pd.Series(0, index=z.index, dtype=int)
    current = 0
    for t, value in z.items():
        if pd.isna(value):
            position[t] = current
            continue
        if current == 0:
            if value <= -entry_z:
                current = 1
            elif value >= entry_z:
                current = -1
        elif current == 1:
            if value >= -exit_z:
                current = 0
        elif current == -1:
            if value <= exit_z:
                current = 0
        position[t] = current
    return position


def spread_from_prices(
    prices: pd.DataFrame,
    ticker_x: str,
    ticker_y: str,
    beta: float,
    alpha: float,
) -> pd.Series:
    """Log spread ``log(P_y) - alpha - beta * log(P_x)`` from raw prices."""
    return np.log(prices[ticker_y]) - alpha - beta * np.log(prices[ticker_x])
