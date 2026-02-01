from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


PRICES_FILE = Path("data/processed/close_prices.csv")
SRI_FILE = Path("data/processed/systemic_risk_index.csv")

OUTDIR = Path("reports/figures")
OUTDIR.mkdir(parents=True, exist_ok=True)

OUT_PNG = OUTDIR / "rolling_corr_sri_future_ddchange.png"
OUT_CSV = Path("data/processed/rolling_corr_sri_future_ddchange.csv")

HORIZON_DAYS = 20     # forward horizon
ROLL_WINDOW = 120     # rolling corr window (~6 mesi trading)


def drawdown(price: pd.Series) -> pd.Series:
    return (price / price.cummax() - 1.0).rename("dd")


def rolling_corr(x: pd.Series, y: pd.Series, window: int) -> pd.Series:
    return x.rolling(window).corr(y)


def main() -> None:
    prices = pd.read_csv(PRICES_FILE, index_col=0, parse_dates=True).sort_index()
    sri = pd.read_csv(SRI_FILE, index_col=0, parse_dates=True)["systemic_risk_index"].dropna()

    spy = prices["SPY"].dropna()
    dd = drawdown(spy)

    df = pd.concat([sri, dd], axis=1, join="inner").dropna()
    df["dd_future"] = df["dd"].shift(-HORIZON_DAYS)
    df["dd_change_fwd"] = df["dd_future"] - df["dd"]
    df = df.dropna()

    rc = rolling_corr(df["systemic_risk_index"], df["dd_change_fwd"], ROLL_WINDOW).rename("rolling_corr")

    out = pd.concat([df["systemic_risk_index"], df["dd_change_fwd"], rc], axis=1)
    out.to_csv(OUT_CSV)
    print(f"Saved: {OUT_CSV} shape={out.shape}")

    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(rc.index, rc.values, linewidth=1.6)
    ax.axhline(0.0, linewidth=1.0)
    ax.set_title(f"Rolling Corr: SRI(t) vs Forward Drawdown Change (Δ={HORIZON_DAYS}d, window={ROLL_WINDOW}d)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Rolling correlation")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=200)
    print(f"Saved: {OUT_PNG}")


if __name__ == "__main__":
    main()
