from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


PRICES_FILE = Path("data/processed/close_prices.csv")
SRI_FILE = Path("data/processed/systemic_risk_index.csv")

OUTDIR = Path("reports/figures")
OUTDIR.mkdir(parents=True, exist_ok=True)
OUTFILE = OUTDIR / "sri_vs_spy_drawdown.png"


def compute_drawdown(price: pd.Series) -> pd.Series:
    # drawdown in percent (negative values)
    running_max = price.cummax()
    dd = price / running_max - 1.0
    return dd.rename("spy_drawdown")


def main() -> None:
    prices = pd.read_csv(PRICES_FILE, index_col=0, parse_dates=True).sort_index()
    sri = pd.read_csv(SRI_FILE, index_col=0, parse_dates=True)["systemic_risk_index"].dropna()

    if "SPY" not in prices.columns:
        raise ValueError("SPY not found in close_prices.csv")

    spy = prices["SPY"].dropna()
    dd = compute_drawdown(spy)

    # align on common dates
    df = pd.concat([sri, dd], axis=1, join="inner").dropna()

    fig, ax1 = plt.subplots(figsize=(12, 5))

    # Left axis: SRI
    ax1.plot(df.index, df["systemic_risk_index"], linewidth=1.5)
    ax1.set_ylabel("SRI (avg z-score)")
    ax1.axhline(0.0, linewidth=1.0)
    ax1.grid(True, alpha=0.3)

    # Right axis: drawdown
    ax2 = ax1.twinx()
    ax2.plot(
    df.index,
    df["spy_drawdown"],
    linewidth=1.2,
    color="goldenrod")

    ax2.set_ylabel("SPY Drawdown (from running max)")
    ax2.axhline(0.0, linewidth=1.0)

    ax1.set_title("SRI vs SPY Drawdown")

    fig.tight_layout()
    fig.savefig(OUTFILE, dpi=200)
    print(f"Saved: {OUTFILE}")

    # Optional quick sanity print
    worst_dd = float(df["spy_drawdown"].min())
    print(f"Worst drawdown in sample: {worst_dd:.2%}")


if __name__ == "__main__":
    main()
