# Pairs Trading / Statistical Arbitrage

A from-scratch pairs-trading pipeline on NSE stocks: screen a universe for
cointegrated pairs (correlation filter + Engle–Granger two-step test),
trade the spread on z-score signals, and backtest with transaction costs.

## What it does

1. **Data** — downloads daily adjusted closes from Yahoo Finance (cached in
   `data/`), with a Stooq fallback.
2. **Screening** — for every pair in the universe:
   - correlation of daily log returns must clear a threshold (default 0.5);
   - OLS hedge ratio `log(P_y) = alpha + beta * log(P_x)` must be sane
     (0.2 – 5.0 — a near-zero beta is just one stock's own price, not a pair);
   - Augmented Dickey–Fuller test on the OLS residuals (the spread) must
     reject the unit-root null (p < 0.05).
3. **Signals** — trailing 60-day z-score of the spread. Enter long the spread
   (long Y, short `beta` × X) at z ≤ −2, short the spread at z ≥ +2, exit
   when |z| ≤ 0.5. Signals use only past data — no look-ahead.
4. **Backtest** — full capital per trade, spread-sized positions, 10 bps
   transaction cost per spread notional traded, positions decided at the
   close and applied to the next day's returns.

## Sample results (real data, run 7 Dec 2026)

Universe: 10 NSE large caps (HDFCBANK, ICICIBANK, KOTAKBANK, AXISBANK, SBIN,
RELIANCE, TCS, INFY, HINDUNILVR, ITC). Formation 2022–2024, trading
2025-01-01 → 2026-12-07 (478 trading days). Only 4 of 45 pairs passed the
correlation + hedge-ratio filters; only one passed the ADF test.

| | |
|---|---|
| **Pair** | SBIN (Y) vs ICICIBANK (X) |
| Return correlation | 0.574 |
| Hedge ratio (β) | 1.1014 |
| ADF statistic / p-value | −2.875 / **0.0483** |
| Half-life of mean reversion | ~24 days |
| **Total return** | **−8.00%** |
| CAGR | −4.30% |
| Sharpe ratio | −0.40 |
| Max drawdown | −13.51% |
| Trades / win rate | 7 / 57.1% |
| Avg trade PnL | −₹1,143 (avg win +₹1,496, avg loss −₹4,662) |
| Profit factor | 0.43 |
| Costs paid | ₹1,420 |
| Exposure | 44.4% of days |
| Final equity | ₹91,998 on ₹100,000 |

**Read this honestly: with default settings the strategy lost money
out of sample.** The cointegration was marginal (p = 0.048, barely under
0.05), and two short-spread trades ran 70 and 112 days against the position
(−₹5,446 and −₹5,978) with no stop-loss — the classic pairs-trading failure
mode when a "cointegrated" spread keeps trending. The 57% win rate did not
save it because the losers were ~3× the winners. Charts and the full trade
log are in `results/` (`spread_zscore.png`, `equity_curve.png`,
`trades.csv`, `report.json`).

Ideas that would need testing before trusting this live: a stop-loss on
adverse spread moves, a time-based exit, a Kalman-filter (time-varying)
hedge ratio instead of a fixed formation beta, a wider universe, and
re-screening the hedge ratio periodically.

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# full pipeline: screen -> pick best pair -> backtest -> charts + report
python examples/run_pairs.py

# custom universe / thresholds
python examples/run_pairs.py --tickers HDFCBANK.NS ICICIBANK.NS SBIN.NS \
    --entry-z 2.0 --exit-z 0.5 --cost-bps 0.001 --capital 100000

# tests
pytest tests/ -q
```

`run_pairs.py` writes `results/screening.csv` (every pair that passed the
filters, with ADF p-values), `results/trades.csv`, `results/report.json`,
and the two charts.

## Project layout

```
src/
  data.py       yfinance / Stooq loading + cache, synthetic pair generator
  pairs.py      correlation filter, Engle-Granger test, half-life
  signals.py    rolling z-score, entry/exit state machine
  backtest.py   close-based backtest with costs, performance metrics
  plotting.py   spread/z-score and equity-curve charts
examples/
  run_pairs.py  end-to-end example (screen -> trade -> report)
tests/
  test_pairs.py    hedge ratio recovery, ADF on stationary vs random walk,
                   half-life, screening order
  test_signals.py  z-score maths, entry/exit logic, NaN handling
  test_backtest.py PnL accounting, cost handling, no-look-ahead timing
results/
  spread_zscore.png, equity_curve.png, trades.csv, report.json, screening.csv
```

## Limitations (read before using)

- **Survivorship bias.** The universe is today's large caps. Stocks that
  were delisted or shrank out of the index are absent, which flatters
  historical screens.
- **Selection on the formation window.** The pair is picked as the lowest
  ADF p-value on 2022–2024 data. That is a mild form of selection bias:
  the winning pair's formation statistics are optimistic by construction.
  The trading window itself is clean (hedge ratio fixed from formation,
  signals trailing-only), but one out-of-sample window is not proof.
- **Cointegration breaks.** HDFC Bank / ICICI Bank — the textbook NSE pair
  — fails the screen here, likely because the July 2023 HDFC Ltd merger
  broke the price relationship. Corporate actions, regime changes and
  sector rotations kill pairs; nothing here detects that live.
- **No borrow costs.** Shorting the expensive leg costs borrow fees in
  India; the backtest charges only 10 bps per trade. Real costs are higher.
- **Daily closes only.** Execution is assumed at the close with no
  intraday slippage beyond the 10 bps cost. No stop-loss, no position
  limits beyond full-capital sizing.
- **Data quality.** Yahoo Finance adjusted closes are used; splits and
  dividends are handled by the adjustment, but the feed is not audited
  against exchange data.
- **Not investment advice.** This is a research/learning project. Past
  performance — here, negative — is not indicative of future results.
```

## Method notes

- Engle–Granger two-step: OLS in log space, ADF on residuals with
  `regression='c'`, lag chosen by AIC.
- Half-life from an AR(1) fit on the spread: `−ln(2)/ln(b)`.
- Z-score uses a trailing window (default 60 days) with sample std (ddof=1).
- Sharpe is annualised from daily returns (√252); drawdown is computed on
  the equity curve.
