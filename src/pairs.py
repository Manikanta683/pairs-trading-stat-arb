"""Pair screening: correlation filter + Engle-Granger cointegration test.

Method (Engle-Granger two-step):
1. Regress log price of Y on log price of X by OLS -> hedge ratio ``beta``
   and intercept ``alpha``.
2. Run an Augmented Dickey-Fuller test on the residuals (the spread).
   A low p-value rejects the unit-root null, i.e. the spread is
   stationary / mean-reverting and the pair is a candidate for trading.

Also computes the half-life of mean reversion from an AR(1) fit on the
spread, a standard proxy for how long a trade is expected to take.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller


@dataclass
class PairResult:
    ticker_x: str
    ticker_y: str
    correlation: float  # correlation of daily log returns
    hedge_ratio: float  # beta from OLS log(y) ~ log(x)
    intercept: float
    adf_statistic: float
    adf_pvalue: float
    half_life: float  # days, inf if not mean-reverting
    spread_std: float
    n_obs: int

    @property
    def cointegrated(self) -> bool:
        return self.adf_pvalue < 0.05


def hedge_ratio(log_x: pd.Series, log_y: pd.Series) -> tuple[float, float]:
    """OLS hedge ratio: log(y) = alpha + beta * log(x) + eps."""
    x = sm.add_constant(log_x.values)
    model = sm.OLS(log_y.values, x).fit()
    return float(model.params[1]), float(model.params[0])


def spread_series(log_x: pd.Series, log_y: pd.Series, beta: float, alpha: float) -> pd.Series:
    """Cointegration spread (residuals of the OLS regression)."""
    return log_y - (alpha + beta * log_x)


def half_life(spread: pd.Series) -> float:
    """Half-life of mean reversion from an AR(1) fit on the spread.

    spread_t = a + b * spread_{t-1} + e ; half-life = -ln(2) / ln(b).
    Returns ``inf`` when the AR(1) coefficient implies no reversion.
    """
    lag = spread.shift(1).dropna()
    current = spread.loc[lag.index]
    x = sm.add_constant(lag.values)
    model = sm.OLS(current.values, x).fit()
    b = float(model.params[1])
    if b <= 0 or b >= 1:
        return float("inf")
    return -np.log(2) / np.log(b)


def test_pair(
    log_prices: pd.DataFrame,
    ticker_x: str,
    ticker_y: str,
    min_correlation: float = 0.0,
    min_beta: float = 0.2,
    max_beta: float = 5.0,
) -> PairResult | None:
    """Engle-Granger test for one ordered pair (x -> y).

    Returns ``None`` when the pair fails the correlation pre-filter, has
    too little overlapping data, or the OLS hedge ratio is degenerate
    (near zero / negative / implausibly large). A near-zero beta means
    the "spread" is just one stock's own price, not a pair
    relationship, so it is rejected even if its residuals look
    stationary.
    """
    pair = log_prices[[ticker_x, ticker_y]].dropna()
    if len(pair) < 120:
        return None
    rets = pair.pct_change().dropna()
    corr = float(rets[ticker_x].corr(rets[ticker_y]))
    if corr < min_correlation:
        return None
    log_x, log_y = pair[ticker_x], pair[ticker_y]
    beta, alpha = hedge_ratio(log_x, log_y)
    if not (min_beta <= beta <= max_beta):
        return None
    spread = spread_series(log_x, log_y, beta, alpha)
    adf_stat, adf_p, *_ = adfuller(
        spread.values, regression="c", autolag="AIC", result_object=False
    )
    return PairResult(
        ticker_x=ticker_x,
        ticker_y=ticker_y,
        correlation=corr,
        hedge_ratio=beta,
        intercept=alpha,
        adf_statistic=float(adf_stat),
        adf_pvalue=float(adf_p),
        half_life=half_life(spread),
        spread_std=float(spread.std()),
        n_obs=len(pair),
    )


def screen_pairs(
    log_prices: pd.DataFrame,
    min_correlation: float = 0.5,
    min_beta: float = 0.2,
    max_beta: float = 5.0,
) -> list[PairResult]:
    """Screen every ordered pair: correlation + hedge-ratio filters, then ADF.

    Returns every pair passing the filters, sorted by ADF p-value
    (best first). Callers decide the p-value cut-off for trading.
    """
    tickers = list(log_prices.columns)
    results: list[PairResult] = []
    for i, tx in enumerate(tickers):
        for ty in tickers[i + 1 :]:
            res = test_pair(
                log_prices, tx, ty,
                min_correlation=min_correlation, min_beta=min_beta, max_beta=max_beta,
            )
            if res is not None:
                results.append(res)
    results.sort(key=lambda r: r.adf_pvalue)
    return results
