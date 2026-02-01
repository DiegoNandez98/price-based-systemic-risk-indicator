from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


PRICES_FILE = Path("data/processed/close_prices.csv")
SRI_FILE = Path("data/processed/systemic_risk_index.csv")

OUTDIR = Path("reports/figures")
OUTDIR.mkdir(parents=True, exist_ok=True)

OUT_METRICS = Path("data/processed/diversification_metrics.csv")
OUT_PNG1 = OUTDIR / "neff_vs_sri.png"
OUT_PNG2 = OUTDIR / "network_density_vs_sri.png"

ASSETS = ["SPY", "TLT", "IEF", "LQD", "HYG", "GLD"]
W = 60
EDGE_THR = 0.35  # threshold for network density


def participation_ratio(eigvals: np.ndarray) -> float:
    """
    Effective number of independent bets (participation ratio) computed from
    eigenvalues of the correlation matrix.
    """
    s1 = float(eigvals.sum())
    s2 = float((eigvals**2).sum())
    return (s1**2) / (s2 + 1e-12)


def main() -> None:
    # --- Load data ---
    prices = pd.read_csv(PRICES_FILE, index_col=0, parse_dates=True).sort_index()
    sri = pd.read_csv(SRI_FILE, index_col=0, parse_dates=True)["systemic_risk_index"].dropna()

    missing = [a for a in ASSETS if a not in prices.columns]
    if missing:
        raise ValueError(f"Missing assets in close_prices.csv: {missing}. Available: {list(prices.columns)}")

    # --- Returns ---
    rets = np.log(prices[ASSETS]).diff().dropna()

    # Align dates with SRI
    df = pd.concat([rets, sri.rename("SRI")], axis=1, join="inner").dropna()

    # --- Rolling metrics ---
    neff_list: list[float] = []
    avgabs_list: list[float] = []
    dens_list: list[float] = []
    dates: list[pd.Timestamp] = []

    for t in range(W - 1, len(df)):
        window = df.iloc[t - W + 1 : t + 1][ASSETS]
        corr = window.corr().values  # NxN

        eigvals = np.linalg.eigvalsh(corr)  # eigenvalues of correlation matrix
        neff = participation_ratio(eigvals)

        upper = corr[np.triu_indices_from(corr, k=1)]  # off-diagonal upper triangle
        avgabs = float(np.mean(np.abs(upper)))
        dens = float(np.mean(np.abs(upper) >= EDGE_THR))

        neff_list.append(neff)
        avgabs_list.append(avgabs)
        dens_list.append(dens)
        dates.append(df.index[t])

    out = pd.DataFrame(
        {
            "SRI": df.loc[dates, "SRI"].values,
            "N_eff": neff_list,
            "avg_abs_corr": avgabs_list,
            "network_density": dens_list,
        },
        index=pd.DatetimeIndex(dates, name="Date"),
    )

    out.to_csv(OUT_METRICS)
    print(f"Saved: {OUT_METRICS}  shape={out.shape}")

    # --- Plot 1: N_eff (green) and SRI (blue) over time ---
    fig, ax = plt.subplots(figsize=(12, 4.5))

    color_neff = "darkgreen"
    ax.plot(
        out.index,
        out["N_eff"],
        linewidth=1.8,
        color=color_neff,
        label=r"$N_{\mathrm{eff}}$",
    )
    ax.set_ylabel(r"$N_{\mathrm{eff}}$", color=color_neff)
    ax.tick_params(axis="y", labelcolor=color_neff)

    ax2 = ax.twinx()
    color_sri = "tab:blue"
    ax2.plot(
        out.index,
        out["SRI"],
        linewidth=1.2,
        color=color_sri,
        alpha=0.9,
        label="SRI",
    )
    ax2.set_ylabel("SRI", color=color_sri)
    ax2.tick_params(axis="y", labelcolor=color_sri)

    ax.set_title("Effective Number of Independent Bets vs Systemic Risk Indicator")
    ax.set_xlabel("Date")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(OUT_PNG1, dpi=220)
    plt.close(fig)
    print(f"Saved: {OUT_PNG1}")

    # --- Plot 2: network density vs SRI scatter + quadratic trend ---
    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    x = out["SRI"].values
    y = out["network_density"].values

    ax.scatter(x, y, s=14)

    # quadratic fit
    coef = np.polyfit(x, y, deg=2)          # [a, b, c]
    poly = np.poly1d(coef)

    xg = np.linspace(x.min(), x.max(), 200)
    yg = poly(xg)

    ax.plot(xg, yg, linewidth=2.0, linestyle="--", color="black", label="Quadratic trend")

    # optional R^2 (quick)
    yhat = poly(x)
    ss_res = np.sum((y - yhat)**2)
    ss_tot = np.sum((y - y.mean())**2) + 1e-12
    r2 = 1 - ss_res/ss_tot

    ax.set_title(f"Network Density vs SRI (|corr| >= {EDGE_THR})  |  $R^2$={r2:.2f}")
    ax.set_xlabel("SRI")
    ax.set_ylabel("Network density")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_PNG2, dpi=220)
    print(f"Saved: {OUT_PNG2}")

if __name__ == "__main__":
    main()