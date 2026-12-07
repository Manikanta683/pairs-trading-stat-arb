"""Market data loading for the pairs-trading pipeline.

Primary source is Yahoo Finance (via yfinance) with a local CSV cache so
re-runs do not re-download. Stooq free daily CSVs are attempted as a
fallback. A synthetic cointegrated series generator is provided for
offline use and for the test suite -- it is never used silently in the
main pipeline.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

CACHE_DIR = Path(__file__).resolve().parent.parent / "data"


def _flatten_yfinance(df: pd.DataFrame) -> pd.DataFrame:
    """Reduce yfinance output to a plain ``Date x Ticker`` frame of prices."""
    if isinstance(df.columns, pd.MultiIndex):
        if "Adj Close" in df.columns.get_level_values(0):
            df = df["Adj Close"]
        elif "Close" in df.columns.get_level_values(0):
            df = df["Close"]
        else:  # pragma: no cover - defensive
            df = df.xs(df.columns.get_level_values(0)[0], level=0, axis=1)
    if isinstance(df, pd.Series):
        df = df.to_frame()
    df = df.dropna(how="all")
    df.index = pd.to_datetime(df.index)
    return df.sort_index()


def _download_yfinance(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    import yfinance as yf

    last_exc: Exception | None = None
    for attempt in range(3):
        try:
            raw = yf.download(
                tickers,
                start=start,
                end=end,
                progress=False,
                auto_adjust=False,
                group_by="column",
            )
            df = _flatten_yfinance(raw)
            if df.empty:
                raise ValueError("yfinance returned no rows")
            return df
        except Exception as exc:  # noqa: BLE001 - retry then surface
            last_exc = exc
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"yfinance download failed after 3 attempts: {last_exc}")


def _download_stooq(ticker: str, start: str, end: str) -> pd.Series:
    """Stooq free daily CSV for one ticker (e.g. ``hdfcbank.ns``)."""
    import requests

    url = f"https://stooq.com/q/d/l/?s={ticker.lower()}&i=d"
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    from io import StringIO

    df = pd.read_csv(StringIO(resp.text), parse_dates=["Date"], index_col="Date")
    df = df.sort_index()
    df = df[(df.index >= start) & (df.index <= end)]
    if df.empty or "Close" not in df.columns:
        raise ValueError(f"Stooq returned no usable data for {ticker}")
    return df["Close"].rename(ticker)


def load_prices(
    tickers: list[str],
    start: str = "2022-01-01",
    end: str = "2026-12-31",
    use_cache: bool = True,
    refresh: bool = False,
) -> pd.DataFrame:
    """Load adjusted daily closes for ``tickers``.

    Tries the local cache, then yfinance, then Stooq (per ticker).
    Returns a DataFrame indexed by date with one column per ticker,
    forward-filled at most 5 days and with rows that are entirely
    missing dropped.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / "prices.csv"

    if use_cache and cache_path.exists() and not refresh:
        cached = pd.read_csv(cache_path, parse_dates=["Date"], index_col="Date")
        have = [t for t in tickers if t in cached.columns]
        if len(have) == len(tickers):
            sub = cached[have]
            sub = sub[(sub.index >= start) & (sub.index <= end)]
            if not sub.empty:
                return sub
    try:
        df = _download_yfinance(tickers, start, end)
    except Exception:
        series = [_download_stooq(t, start, end) for t in tickers]
        df = pd.concat(series, axis=1)

    # Keep only what was asked for, align on a common calendar.
    df = df[[c for c in tickers if c in df.columns]]
    df = df.ffill(limit=5).dropna(how="all")
    if use_cache:
        if cache_path.exists():
            old = pd.read_csv(cache_path, parse_dates=["Date"], index_col="Date")
            merged = pd.concat([old, df]).groupby(level=0).last().sort_index()
            merged.to_csv(cache_path)
        else:
            df.to_csv(cache_path)
    return df


def log_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """Natural-log prices (pairs work is done in log space)."""
    return np.log(prices)


def generate_synthetic_pair(
    n: int = 1000,
    beta: float = 1.5,
    seed: int = 42,
    start: str = "2022-01-03",
) -> pd.DataFrame:
    """Generate a cointegrated pair with a known hedge ratio ``beta``.

    ``x`` is a random walk; ``y = beta * x + stationary noise`` in log
    space, so the spread ``log(y) - beta * log(x)`` is stationary.
    Clearly labelled synthetic data -- for tests and offline demos only.
    """
    rng = np.random.default_rng(seed)
    x = np.cumsum(rng.normal(0, 0.01, n)) + 7.0  # log price ~ e^7
    spread = rng.normal(0, 0.02, n)
    # AR(1) mean-reverting noise so the spread is stationary.
    noise = np.zeros(n)
    for t in range(1, n):
        noise[t] = 0.7 * noise[t - 1] + rng.normal(0, 0.02)
    y = beta * x + noise
    dates = pd.bdate_range(start=start, periods=n)
    return pd.DataFrame(
        {"SYN_X": np.exp(x), "SYN_Y": np.exp(y)}, index=dates
    )
