from __future__ import annotations

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


SRI_FILE = Path("data/processed/systemic_risk_index.csv")
OUTDIR = Path("reports/figures")
OUTDIR.mkdir(parents=True, exist_ok=True)

OUTFILE = OUTDIR / "sri_shaded.png"

# scegli soglie “ragionevoli” per il tuo sample (dato che >1 non compare spesso)
THR_WARN = 0.5
THR_STRESS = 1.0


def shade_where(ax, x: pd.DatetimeIndex, cond: pd.Series, alpha: float = 0.12) -> None:
    # Riempie lo sfondo dove cond è True
    # convertiamo a blocchi continui
    cond = cond.fillna(False).astype(bool)
    if cond.sum() == 0:
        return
    start = None
    for i in range(len(cond)):
        if cond.iloc[i] and start is None:
            start = x[i]
        if (not cond.iloc[i]) and start is not None:
            ax.axvspan(start, x[i], alpha=alpha)
            start = None
    if start is not None:
        ax.axvspan(start, x[-1], alpha=alpha)


def main() -> None:
    sri = pd.read_csv(SRI_FILE, index_col=0, parse_dates=True)["systemic_risk_index"].dropna()

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(sri.index, sri.values, linewidth=1.7)
    ax.axhline(0.0, linewidth=1.0)

    # shading
    shade_where(ax, sri.index, sri > THR_WARN, alpha=0.10)
    shade_where(ax, sri.index, sri > THR_STRESS, alpha=0.18)

    ax.axhline(THR_WARN, linestyle="--", linewidth=1.0)
    ax.axhline(THR_STRESS, linestyle="--", linewidth=1.0)

    ax.set_title("SRI with Regime Shading (warning > 0.5, stress > 1.0)")
    ax.set_xlabel("Date")
    ax.set_ylabel("SRI (avg z-score of features)")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(OUTFILE, dpi=200)
    print(f"Saved: {OUTFILE}")


if __name__ == "__main__":
    main()
