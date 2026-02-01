from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


PRICES_FILE = Path("data/processed/close_prices.csv")
OUTDIR = Path("reports/figures")
OUTDIR.mkdir(parents=True, exist_ok=True)

OUT_PNG = OUTDIR / "correlation_network_last_window.png"

ASSETS = ["SPY", "TLT", "IEF", "LQD", "HYG", "GLD"]
WINDOW = 60
EDGE_THR = 0.35  # mostra archi solo se |corr| >= soglia


def main() -> None:
    prices = pd.read_csv(PRICES_FILE, index_col=0, parse_dates=True).sort_index()
    rets = np.log(prices[ASSETS]).diff().dropna()

    w = rets.iloc[-WINDOW:]
    corr = w.corr()

    # posizioni dei nodi su cerchio
    n = len(ASSETS)
    angles = np.linspace(0, 2*np.pi, n, endpoint=False)
    xy = np.c_[np.cos(angles), np.sin(angles)]

    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    ax.set_title(f"Correlation Network (last {WINDOW} trading days, |corr| >= {EDGE_THR})")

    # edges
    for i in range(n):
        for j in range(i+1, n):
            c = corr.iloc[i, j]
            if abs(c) < EDGE_THR:
                continue
            x1, y1 = xy[i]
            x2, y2 = xy[j]
            ax.plot([x1, x2], [y1, y2], linewidth=1.0, alpha=0.6)
            # opzionale: etichetta corr a metà (commenta se troppo)
            xm, ym = (x1+x2)/2, (y1+y2)/2
            ax.text(xm, ym, f"{c:.2f}", fontsize=8, ha="center", va="center")

    # nodes + labels
    ax.scatter(xy[:, 0], xy[:, 1], s=250)
    for i, name in enumerate(ASSETS):
        ax.text(xy[i, 0]*1.12, xy[i, 1]*1.12, name, ha="center", va="center")

    ax.axis("off")
    ax.set_aspect("equal")

    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=200)
    print(f"Saved: {OUT_PNG}")


if __name__ == "__main__":
    main()
