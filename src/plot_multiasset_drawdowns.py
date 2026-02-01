from __future__ import annotations

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


PRICES_FILE = Path("data/processed/close_prices.csv")
SRI_FILE = Path("data/processed/systemic_risk_index.csv")

OUTDIR = Path("reports/figures")
OUTDIR.mkdir(parents=True, exist_ok=True)

OUT_PNG = OUTDIR / "sri_vs_multiasset_drawdowns.png"

ASSETS = ["SPY", "TLT", "IEF", "LQD", "HYG", "GLD"]


def drawdown(price: pd.Series) -> pd.Series:
    return (price / price.cummax() - 1.0)


def main() -> None:
    prices = pd.read_csv(PRICES_FILE, index_col=0, parse_dates=True).sort_index()
    sri = pd.read_csv(SRI_FILE, index_col=0, parse_dates=True)["systemic_risk_index"].dropna()

    dd = pd.DataFrame({a: drawdown(prices[a].dropna()) for a in ASSETS})
    df = pd.concat([sri, dd], axis=1, join="inner").dropna()

    fig, ax1 = plt.subplots(figsize=(12, 5))
    ax1.plot(df.index, df["systemic_risk_index"], linewidth=1.8)
    ax1.axhline(0.0, linewidth=1.0)
    ax1.set_ylabel("SRI (avg z-score)")
    ax1.grid(True, alpha=0.3)
    ax1.set_title("SRI vs Multi-Asset Drawdowns")

    ax2 = ax1.twinx()
    for a in ASSETS:
        ax2.plot(df.index, df[a], linewidth=1.0)
    ax2.axhline(0.0, linewidth=1.0)
    ax2.set_ylabel("Drawdown (from running max)")

    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=200)
    print(f"Saved: {OUT_PNG}")


if __name__ == "__main__":
    main()
