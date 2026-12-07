"""End-to-end pairs-trading example.

1. Download NSE daily closes (yfinance, cached in ``data/``).
2. Screen all pairs on a formation window (correlation filter +
   Engle-Granger cointegration test) and pick the strongest pair.
3. Trade that pair on a later, out-of-sample window using the
   formation-period hedge ratio -- the hedge ratio is never refit on
   the trading window, so the backtest has no look-ahead on it.
4. Save spread / z-score and equity charts plus a JSON report to
   ``results/``.

Usage (from the repo root)::

    python examples/run_pairs.py
    python examples/run_pairs.py --tickers HDFCBANK.NS ICICIBANK.NS \\
        --entry-z 2.0 --exit-z 0.5 --cost-bps 0.001
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.backtest import backtest_pair  # noqa: E402
from src.data import load_prices, log_prices  # noqa: E402
from src.pairs import screen_pairs  # noqa: E402
from src.plotting import plot_equity, plot_spread_zscore  # noqa: E402
from src.signals import generate_signals, spread_from_prices, zscore  # noqa: E402

DEFAULT_TICKERS = [
    "HDFCBANK.NS",
    "ICICIBANK.NS",
    "KOTAKBANK.NS",
    "AXISBANK.NS",
    "SBIN.NS",
    "RELIANCE.NS",
    "TCS.NS",
    "INFY.NS",
    "HINDUNILVR.NS",
    "ITC.NS",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pairs trading / stat-arb example")
    p.add_argument("--tickers", nargs="+", default=DEFAULT_TICKERS)
    p.add_argument("--formation-start", default="2022-01-01")
    p.add_argument("--formation-end", default="2024-12-31")
    p.add_argument("--trade-start", default="2025-01-01")
    p.add_argument("--trade-end", default="2026-12-31")
    p.add_argument("--min-correlation", type=float, default=0.5)
    p.add_argument("--z-window", type=int, default=60)
    p.add_argument("--entry-z", type=float, default=2.0)
    p.add_argument("--exit-z", type=float, default=0.5)
    p.add_argument("--capital", type=float, default=100_000.0)
    p.add_argument("--cost-bps", type=float, default=0.001,
                   help="fraction of notional per trade (0.001 = 10 bps)")
    p.add_argument("--refresh", action="store_true", help="ignore the price cache")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    results_dir = ROOT / "results"
    results_dir.mkdir(exist_ok=True)

    print(f"Downloading prices for {len(args.tickers)} tickers ...")
    prices = load_prices(
        args.tickers,
        start=args.formation_start,
        end=args.trade_end,
        refresh=args.refresh,
    )
    print(f"  rows: {len(prices)}, {prices.index[0].date()} -> {prices.index[-1].date()}")

    formation = prices.loc[args.formation_start : args.formation_end]
    trading = prices.loc[args.trade_start : args.trade_end]
    print(f"Formation window: {len(formation)} days, trading window: {len(trading)} days")

    print("Screening pairs (correlation + hedge-ratio filter + Engle-Granger) ...")
    all_pairs = screen_pairs(
        log_prices(formation), min_correlation=args.min_correlation
    )
    import pandas as pd

    screening_df = pd.DataFrame(
        [
            {
                "ticker_x": r.ticker_x,
                "ticker_y": r.ticker_y,
                "correlation": round(r.correlation, 3),
                "hedge_ratio": round(r.hedge_ratio, 3),
                "adf_statistic": round(r.adf_statistic, 3),
                "adf_pvalue": round(r.adf_pvalue, 4),
                "half_life_days": round(r.half_life, 1) if r.half_life != float("inf") else None,
            }
            for r in all_pairs
        ]
    )
    screening_df.to_csv(results_dir / "screening.csv", index=False)
    candidates = [r for r in all_pairs if r.adf_pvalue <= 0.05]
    if not candidates:
        print("No cointegrated pair found in the formation window. "
              "Try a lower --min-correlation or a different universe.")
        return 1
    for c in candidates:
        print(f"  {c.ticker_y} vs {c.ticker_x}: corr={c.correlation:.2f} "
              f"beta={c.hedge_ratio:.3f} ADF p={c.adf_pvalue:.4f} "
              f"half-life={c.half_life:.0f}d")

    best = candidates[0]
    print(f"\nBest pair: {best.ticker_y} vs {best.ticker_x} "
          f"(beta={best.hedge_ratio:.4f}, ADF p={best.adf_pvalue:.4f})")

    spread = spread_from_prices(
        trading, best.ticker_x, best.ticker_y, best.hedge_ratio, best.intercept
    )
    z = zscore(spread, window=args.z_window)
    positions = generate_signals(z, entry_z=args.entry_z, exit_z=args.exit_z)
    result = backtest_pair(
        trading, best.ticker_x, best.ticker_y, best.hedge_ratio,
        positions, z, capital=args.capital, cost_bps=args.cost_bps,
    )
    m = result.metrics
    print("\nBacktest (out-of-sample, formation hedge ratio):")
    print(f"  Total return : {m['total_return'] * 100:7.2f}%")
    print(f"  CAGR         : {m['cagr'] * 100:7.2f}%")
    print(f"  Sharpe ratio : {m['sharpe_ratio']:7.2f}")
    print(f"  Max drawdown : {m['max_drawdown'] * 100:7.2f}%")
    print(f"  Trades       : {m['n_trades']}")
    print(f"  Win rate     : {m['win_rate'] * 100:7.1f}%")
    print(f"  Avg trade PnL: Rs {m['avg_trade_pnl']:,.0f}")
    print(f"  Profit factor: {m['profit_factor']:.2f}")
    print(f"  Costs paid   : Rs {m['total_costs']:,.0f}")
    print(f"  Exposure     : {m['exposure'] * 100:5.1f}% of days")
    print(f"  Final equity : Rs {m['final_equity']:,.0f}")

    title = f"{best.ticker_y} vs {best.ticker_x} spread (beta={best.hedge_ratio:.2f})"
    plot_spread_zscore(
        spread, z, positions, args.entry_z, args.exit_z, title,
        results_dir / "spread_zscore.png",
    )
    plot_equity(
        result.equity, f"Equity curve — {best.ticker_y} vs {best.ticker_x}",
        results_dir / "equity_curve.png",
    )
    result.trades.to_csv(results_dir / "trades.csv", index=False)
    report = {
        "pair": {"x": best.ticker_x, "y": best.ticker_y},
        "formation": [args.formation_start, args.formation_end],
        "trading": [args.trade_start, args.trade_end],
        "hedge_ratio": best.hedge_ratio,
        "intercept": best.intercept,
        "adf_statistic": best.adf_statistic,
        "adf_pvalue": best.adf_pvalue,
        "correlation": best.correlation,
        "half_life_days": best.half_life,
        "params": {
            "z_window": args.z_window,
            "entry_z": args.entry_z,
            "exit_z": args.exit_z,
            "capital": args.capital,
            "cost_bps": args.cost_bps,
        },
        "metrics": {k: (float(v) if v != float("inf") else None) for k, v in m.items()},
    }
    (results_dir / "report.json").write_text(json.dumps(report, indent=2))
    print("\nSaved: results/spread_zscore.png, results/equity_curve.png, "
          "results/trades.csv, results/report.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
