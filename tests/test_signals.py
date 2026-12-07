"""Tests for z-score computation and the signal state machine."""

import numpy as np
import pandas as pd
import pytest

from src.signals import generate_signals, zscore


def test_zscore_matches_manual_rolling_stats():
    """z-score equals (x - trailing mean) / trailing std, window by window."""
    s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
    z = zscore(s, window=3)
    assert z.iloc[:2].isna().all()  # warm-up
    mean = s.iloc[2:5].mean()
    std = s.iloc[2:5].std(ddof=1)
    assert z.iloc[4] == pytest.approx((5.0 - mean) / std)
    assert z.iloc[6] == pytest.approx(
        (7.0 - s.iloc[4:7].mean()) / s.iloc[4:7].std(ddof=1)
    )


def test_generate_signals_entry_and_exit():
    """Long on z <= -entry, short on z >= +entry, flat inside exit band."""
    z = pd.Series([0.0, -2.5, -1.0, 0.0, 2.5, 0.2, 0.0])
    pos = generate_signals(z, entry_z=2.0, exit_z=0.5)
    # day1 long entry, day2 still long (z=-1 not back to -0.5),
    # day3 exit, day4 short entry, day5 exit, day6 flat.
    assert list(pos) == [0, 1, 1, 0, -1, 0, 0]


def test_generate_signals_nan_holds_position():
    """NaN z-scores (warm-up) hold the current position instead of trading."""
    z = pd.Series([np.nan, np.nan, -3.0, np.nan, 0.0])
    pos = generate_signals(z, entry_z=2.0, exit_z=0.5)
    assert list(pos) == [0, 0, 1, 1, 0]


def test_generate_signals_no_trade_when_never_crosses():
    """A z-score that never reaches the entry threshold stays flat."""
    z = pd.Series(np.linspace(-1.0, 1.0, 50))
    pos = generate_signals(z, entry_z=2.0, exit_z=0.5)
    assert (pos == 0).all()
