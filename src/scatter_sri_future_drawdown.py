from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


PRICES_FILE = Path("data/processed/close_prices.csv")
SRI_FILE = Path("data/processed/systemic_risk_index.csv")

OUTDIR = Path("reports/figures")
OUTDIR.mkdir(parents=True, exist_ok=True)

OUT_PNG = OUTDIR / "scatter_sri_vs_future_ddchange.png"
OUT_CSV = Path("data/processed/scatter_sri_future_ddchange.csv")

HORIZON_DAYS = 20  # Δ (1 mese circa trading days)


def drawdown(price: pd.Series) -> pd.Series:
    return (price / price.cummax() - 1.0).rename("dd")


def main() -> None:
    prices = pd.read_csv(PRICES_FILE, index_col=0, parse_dates=True).sort_index()
    sri = pd.read_csv(SRI_FILE, index_col=0, parse_dates=True)["systemic_risk_index"].dropna()

    spy = prices["SPY"].dropna()
    dd = drawdown(spy)

    df = pd.concat([sri, dd], axis=1, join="inner").dropna()
    df["dd_future"] = df["dd"].shift(-HORIZON_DAYS)
    df["dd_change_fwd"] = df["dd_future"] - df["dd"]  # peggioramento (più negativo) = rischio
    df = df.dropna()

    # Save data for transparency
    df_out = df[["systemic_risk_index", "dd", "dd_future", "dd_change_fwd"]].copy()
    df_out.to_csv(OUT_CSV)
    print(f"Saved: {OUT_CSV} shape={df_out.shape}")

    x = df["systemic_risk_index"].values
    y = df["dd_change_fwd"].values

    # Correlazione semplice
    corr = np.corrcoef(x, y)[0, 1]
    print(f"Corr(SRI(t), ΔDD(t+{HORIZON_DAYS})) = {corr:.3f}")

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(x, y, s=14)
    ax.axhline(0.0, linewidth=1.0)
    ax.axvline(0.0, linewidth=1.0)
    ax.set_title(f"SRI(t) vs Forward Drawdown Change (Δ={HORIZON_DAYS}d)\nCorr={corr:.3f}")
    ax.set_xlabel("SRI(t)")
    ax.set_ylabel(f"DD(t+{HORIZON_DAYS}) - DD(t)")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=200)
    print(f"Saved: {OUT_PNG}")


if __name__ == "__main__":
    main()
