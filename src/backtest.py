"""Backtest for a z-score pairs trade.

Mechanics (all decisions at the daily close, no look-ahead):
* One spread unit = long 1 share of Y, short ``beta`` shares of X.
  Its price is ``P_y - beta * P_x`` and its notional is
  ``P_y + beta * P_x``.
* When a position opens, units are sized so the spread notional equals
  ``capital`` (full capital per trade).
* The position decided at close ``t`` earns the spread's price change
  from ``t`` to ``t+1``.
* Every position change trades both legs: cost = ``cost_bps`` of the
  notional traded. Closing one position costs one notional, opening
  one costs one notional, a flip (+1 -> -1) costs two.
* Short-leg borrow costs are NOT modelled (see README limitations).

Positions come from :func:`signals.generate_signals` and are applied
exactly as given; this module does not second-guess them.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class BacktestResult:
    equity: pd.Series
    daily_returns: pd.Series
    trades: pd.DataFrame
    metrics: dict
    positions: pd.Series
    spread_price: pd.Series = field(repr=False)


def _max_drawdown(equity: pd.Series) -> float:
    running_max = equity.cummax()
    drawdown = (equity - running_max) / running_max
    return float(drawdown.min())


def compute_metrics(
    equity: pd.Series, daily_returns: pd.Series, trades: pd.DataFrame
) -> dict:
    """Summary statistics for a completed backtest."""
    n_days = len(daily_returns)
    years = n_days / 252
    total_return = float(equity.iloc[-1] / equity.iloc[0] - 1)
    cagr = float((1 + total_return) ** (1 / years) - 1) if years > 0 else 0.0
    vol = float(daily_returns.std(ddof=1))
    sharpe = float(daily_returns.mean() / vol * np.sqrt(252)) if vol > 0 else 0.0
    n_trades = len(trades)
    wins = trades[trades["net_pnl"] > 0] if n_trades else trades
    win_rate = float(len(wins) / n_trades) if n_trades else 0.0
    gross_win = float(wins["net_pnl"].sum()) if n_trades else 0.0
    gross_loss = float(trades[trades["net_pnl"] <= 0]["net_pnl"].sum()) if n_trades else 0.0
    profit_factor = (
        float(gross_win / abs(gross_loss))
        if gross_loss < 0
        else (float("inf") if n_trades else 0.0)
    )
    losing = trades[trades["net_pnl"] <= 0] if n_trades else trades
    return {
        "total_return": total_return,
        "cagr": cagr,
        "sharpe_ratio": sharpe,
        "max_drawdown": _max_drawdown(equity),
        "n_trades": n_trades,
        "win_rate": win_rate,
        "avg_trade_pnl": float(trades["net_pnl"].mean()) if n_trades else 0.0,
        "avg_win": float(wins["net_pnl"].mean()) if len(wins) else 0.0,
        "avg_loss": float(losing["net_pnl"].mean()) if len(losing) else 0.0,
        "profit_factor": profit_factor,
        "total_costs": float(trades["cost"].sum()) if n_trades else 0.0,
        "final_equity": float(equity.iloc[-1]),
        "n_days": n_days,
    }


def backtest_pair(
    prices: pd.DataFrame,
    ticker_x: str,
    ticker_y: str,
    beta: float,
    positions: pd.Series,
    z: pd.Series,
    capital: float = 100_000.0,
    cost_bps: float = 0.001,
) -> BacktestResult:
    """Run the backtest over ``prices`` (raw closes, same index as ``positions``).

    ``cost_bps`` is the fraction of traded notional charged per spread
    notional traded (0.001 = 10 bps).
    """
    prices = prices.sort_index()
    positions = positions.reindex(prices.index).fillna(0).astype(int)
    z = z.reindex(prices.index)

    px = prices[ticker_x].astype(float)
    py = prices[ticker_y].astype(float)
    spread_price = py - beta * px
    spread_notional = py + beta * px

    equity = pd.Series(index=prices.index, dtype=float)
    daily_ret = pd.Series(0.0, index=prices.index, dtype=float)

    trades: list[dict] = []
    open_trade: dict | None = None
    units = 0.0  # spread units of the currently open position
    running_equity = capital
    exposure_days = 0

    n = len(prices)
    for i in range(n):
        pos_today = int(positions.iloc[i])
        pos_prev = int(positions.iloc[i - 1]) if i > 0 else 0
        notional_today = float(spread_notional.iloc[i])

        # --- position change executed at today's close: pay costs ---
        if pos_today != pos_prev:
            close_cost = 0.0
            open_cost = 0.0
            if pos_prev != 0:  # closing the old leg at today's prices
                close_cost = cost_bps * units * notional_today
            if pos_today != 0:  # opening the new leg, sized to full capital
                units = capital / notional_today
                open_cost = cost_bps * units * notional_today
            running_equity -= close_cost + open_cost

            if open_trade is not None:  # close out the previous trade
                open_trade["exit_date"] = prices.index[i]
                open_trade["exit_z"] = float(z.iloc[i]) if pd.notna(z.iloc[i]) else np.nan
                open_trade["cost"] += close_cost
                open_trade["net_pnl"] = open_trade["gross_pnl"] - open_trade["cost"]
                trades.append(open_trade)
                open_trade = None
            if pos_today != 0:
                open_trade = {
                    "entry_date": prices.index[i],
                    "direction": "long_spread" if pos_today == 1 else "short_spread",
                    "entry_z": float(z.iloc[i]) if pd.notna(z.iloc[i]) else np.nan,
                    "gross_pnl": 0.0,
                    "cost": open_cost,
                    "exit_date": pd.NaT,
                    "exit_z": np.nan,
                    "net_pnl": np.nan,
                }
            else:
                units = 0.0

        # --- equity value at today's close (costs included) ---
        equity.iloc[i] = running_equity

        # --- overnight PnL on the position held from today's close ---
        if i + 1 < n and pos_today != 0:
            pnl = units * pos_today * (spread_price.iloc[i + 1] - spread_price.iloc[i])
            running_equity += pnl
            exposure_days += 1
            if open_trade is not None:
                open_trade["gross_pnl"] += pnl
            daily_ret.iloc[i + 1] = pnl / capital

    # Force-close any trade still open at the end of the sample, paying
    # the exit cost (liquidation at the final close).
    if open_trade is not None:
        exit_cost = cost_bps * units * float(spread_notional.iloc[-1])
        running_equity -= exit_cost
        equity.iloc[-1] = running_equity
        open_trade["cost"] += exit_cost
        open_trade["exit_date"] = prices.index[-1]
        open_trade["exit_z"] = float(z.iloc[-1]) if pd.notna(z.iloc[-1]) else np.nan
        open_trade["net_pnl"] = open_trade["gross_pnl"] - open_trade["cost"]
        trades.append(open_trade)

    trades_df = pd.DataFrame(trades)
    if not trades_df.empty:
        trades_df["holding_days"] = (
            pd.to_datetime(trades_df["exit_date"]) - pd.to_datetime(trades_df["entry_date"])
        ).dt.days
    metrics = compute_metrics(equity, daily_ret, trades_df)
    metrics["exposure"] = float(exposure_days / max(n - 1, 1))
    return BacktestResult(
        equity=equity,
        daily_returns=daily_ret,
        trades=trades_df,
        metrics=metrics,
        positions=positions,
        spread_price=spread_price,
    )
