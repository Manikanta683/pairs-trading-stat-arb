"""Charts for the pairs-trading pipeline (matplotlib, Agg backend)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402


def plot_spread_zscore(
    spread: pd.Series,
    z: pd.Series,
    positions: pd.Series,
    entry_z: float,
    exit_z: float,
    title: str,
    out_path: str | Path,
) -> Path:
    """Spread (top), z-score with entry/exit bands and trade markers (bottom)."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    spread.plot(ax=ax1, color="#1f77b4", lw=1)
    ax1.set_ylabel("Log spread")
    ax1.set_title(title)
    ax1.grid(alpha=0.3)

    z.plot(ax=ax2, color="#2ca02c", lw=1, label="z-score")
    ax2.axhline(entry_z, color="#d62728", ls="--", lw=1, label=f"entry +/-{entry_z}")
    ax2.axhline(-entry_z, color="#d62728", ls="--", lw=1)
    ax2.axhline(exit_z, color="#ff7f0e", ls=":", lw=1, label=f"exit +/-{exit_z}")
    ax2.axhline(-exit_z, color="#ff7f0e", ls=":", lw=1)
    ax2.axhline(0, color="grey", lw=0.7)

    entries = positions[(positions != 0) & (positions.shift(1).fillna(0) == 0)]
    for date, pos in entries.items():
        ax2.scatter(
            [date],
            [z.loc[date]],
            color="#1f77b4" if pos == 1 else "#d62728",
            marker="^" if pos == 1 else "v",
            s=45,
            zorder=5,
        )
    ax2.set_ylabel("z-score")
    ax2.set_xlabel("Date")
    ax2.legend(loc="upper left", fontsize=9)
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_equity(
    equity: pd.Series,
    title: str,
    out_path: str | Path,
) -> Path:
    """Equity curve with running maximum (drawdown context)."""
    fig, ax = plt.subplots(figsize=(12, 5))
    equity.plot(ax=ax, color="#1f77b4", lw=1.5, label="Strategy equity")
    equity.cummax().plot(ax=ax, color="#7f7f7f", lw=0.8, ls="--", label="Running max")
    ax.set_ylabel("Equity (Rs)")
    ax.set_title(title)
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out
