from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


PRICES_FILE = Path("data/processed/close_prices.csv")
SRI_FILE = Path("data/processed/systemic_risk_index.csv")

OUTDIR = Path("reports/figures")
OUTDIR.mkdir(parents=True, exist_ok=True)

OUT_HEAT = OUTDIR / "corr_heatmap_low_vs_high.png"
OUT_NET = OUTDIR / "corr_network_low_vs_high.png"

ASSETS = ["SPY", "TLT", "IEF", "LQD", "HYG", "GLD"]
W = 60
EDGE_THR = 0.35
Q = 0.20  # bottom/top 20%


def corr_from_dates(rets: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
    sub = rets.loc[dates, ASSETS].dropna()
    return sub.corr()


def plot_heatmaps(c_low: pd.DataFrame, c_high: pd.DataFrame) -> None:
    fig, axes = plt.subplots(
        1, 2, figsize=(10.8, 4.2), constrained_layout=True
    )

    titles = ["Low-SRI regime", "High-SRI regime"]

    for ax, C, title in zip(axes, [c_low, c_high], titles):
        im = ax.imshow(C.values, vmin=-1, vmax=1, cmap="viridis", aspect="equal")

        ax.set_xticks(range(len(ASSETS)))
        ax.set_yticks(range(len(ASSETS)))
        ax.set_xticklabels(ASSETS, rotation=45, ha="right", fontsize=9)
        ax.set_yticklabels(ASSETS, fontsize=9)

        ax.set_title(title, fontsize=12, fontweight="bold", pad=8)

    # colorbar “pulita” e non invasiva
    cbar = fig.colorbar(im, ax=axes, location="right", fraction=0.05, pad=0.03)
    cbar.set_label("Correlation", fontsize=10)
    cbar.ax.tick_params(labelsize=9)

    fig.savefig(OUT_HEAT, dpi=300, bbox_inches="tight")
    print(f"Saved: {OUT_HEAT}")




def plot_network(C: pd.DataFrame, ax, title: str) -> None:
    n = len(ASSETS)
    angles = np.linspace(0, 2*np.pi, n, endpoint=False)

    # raggio un po’ più grande per far respirare labels
    R = 1.15
    xy = np.c_[R*np.cos(angles), R*np.sin(angles)]

    ax.set_title(title, fontsize=12, fontweight="bold", pad=10)

    # edges (spessore proporzionale a |corr|)
    for i in range(n):
        for j in range(i+1, n):
            c = C.iloc[i, j]
            if abs(c) < EDGE_THR:
                continue

            x1, y1 = xy[i]
            x2, y2 = xy[j]

            color = "steelblue" if c > 0 else "darkred"
            lw = 0.8 + 2.5 * abs(c)  # scaling semplice e stabile

            ax.plot([x1, x2], [y1, y2], color=color, linewidth=lw, alpha=0.65)

            xm, ym = (x1+x2)/2, (y1+y2)/2
            ax.text(
                xm, ym, f"{c:.2f}",
                fontsize=8, ha="center", va="center",
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=1.2)
            )

    # nodes: più “paper”
    ax.scatter(xy[:, 0], xy[:, 1], s=220, facecolor="white", edgecolor="black", linewidth=1.2, zorder=3)

    for i, name in enumerate(ASSETS):
        ax.text(
            xy[i, 0]*1.12, xy[i, 1]*1.12,
            name, fontsize=10, fontweight="bold",
            ha="center", va="center"
        )

    ax.set_xlim(-1.6, 1.6)
    ax.set_ylim(-1.35, 1.35)
    ax.axis("off")
    ax.set_aspect("equal")




def main() -> None:
    prices = pd.read_csv(PRICES_FILE, index_col=0, parse_dates=True).sort_index()
    sri = pd.read_csv(SRI_FILE, index_col=0, parse_dates=True)["systemic_risk_index"].dropna()

    rets = np.log(prices[ASSETS]).diff().dropna()
    df = pd.concat([rets, sri.rename("SRI")], axis=1, join="inner").dropna()

    # define regimes by quantiles
    low_thr = df["SRI"].quantile(Q)
    high_thr = df["SRI"].quantile(1 - Q)

    low_dates = df.index[df["SRI"] <= low_thr]
    high_dates = df.index[df["SRI"] >= high_thr]

    c_low = df.loc[low_dates, ASSETS].corr()
    c_high = df.loc[high_dates, ASSETS].corr()

    plot_heatmaps(c_low, c_high)

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    plot_network(c_low, axes[0], f"Low-SRI network (|corr| >= {EDGE_THR})")
    plot_network(c_high, axes[1], f"High-SRI network (|corr| >= {EDGE_THR})")
    fig.tight_layout()
    fig.savefig(OUT_NET, dpi=220)
    print(f"Saved: {OUT_NET}")


if __name__ == "__main__":
    main()
