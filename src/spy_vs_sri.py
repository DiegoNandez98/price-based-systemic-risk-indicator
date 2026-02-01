from __future__ import annotations

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


PRICES_FILE = Path("data/processed/close_prices.csv")
SRI_FILE = Path("data/processed/systemic_risk_index.csv")

OUTDIR = Path("reports/figures")
OUTDIR.mkdir(parents=True, exist_ok=True)
OUTFILE = OUTDIR / "sri_vs_spy_timeseries.png"


def load_sri() -> pd.Series:
    df = pd.read_csv(SRI_FILE)

    # detect colonna data
    date_col = None
    for c in df.columns:
        if c.lower() in {"date", "datetime", "time", "timestamp"}:
            date_col = c
            break
    if date_col is None:
        date_col = df.columns[0]  # fallback

    dates = pd.to_datetime(df[date_col], errors="coerce")
    df = df.drop(columns=[date_col])
    df.index = dates
    df = df.sort_index()
    df = df[~df.index.isna()]

    # detect colonna sri
    sri_col_candidates = [c for c in df.columns if "sri" in c.lower()]
    sri_col = sri_col_candidates[0] if sri_col_candidates else df.columns[0]

    sri = pd.to_numeric(df[sri_col], errors="coerce").dropna()
    sri.name = "SRI"
    return sri


def main() -> None:
    prices = pd.read_csv(PRICES_FILE, index_col=0, parse_dates=True).sort_index()
    if "SPY" not in prices.columns:
        raise ValueError("SPY not found in close_prices.csv")

    spy = prices["SPY"].dropna()
    spy.name = "SPY"

    sri = load_sri()

    # align dates
    df = pd.concat([sri, spy], axis=1, join="inner").dropna()

    fig, ax1 = plt.subplots(figsize=(12, 5))

    # SRI (left axis)
    ax1.plot(df.index, df["SRI"], color="black", linewidth=1.5)
    ax1.set_ylabel("Systemic Risk Index (SRI)")
    ax1.axhline(0.0, linewidth=1.0, alpha=0.7)
    ax1.grid(True, alpha=0.3)

    # SPY (right axis)
    ax2 = ax1.twinx()
    ax2.plot(df.index, df["SPY"], color="goldenrod", linewidth=1.2)
    ax2.set_ylabel("SPY Price")

    ax1.set_title("Systemic Risk Index and SPY Time Series")

    fig.tight_layout()
    fig.savefig(OUTFILE, dpi=200)
    print(f"Saved: {OUTFILE}")


if __name__ == "__main__":
    main()
