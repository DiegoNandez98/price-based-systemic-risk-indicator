from __future__ import annotations

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


INFILE = Path("data/processed/systemic_risk_index.csv")
OUTDIR = Path("reports/figures")
OUTDIR.mkdir(parents=True, exist_ok=True)

OUTFILE = OUTDIR / "sri_timeseries.png"

# thresholds in z-score units (since SRI is avg z-score)
THRESHOLDS = [1.0, 2.0]


def main() -> None:
    sri = pd.read_csv(INFILE, index_col=0, parse_dates=True)["systemic_risk_index"].dropna()

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(sri.index, sri.values, linewidth=1.5)

    # 0 line
    ax.axhline(0.0, linewidth=1.0)

    # thresholds
    for thr in THRESHOLDS:
        ax.axhline(thr, linestyle="--", linewidth=1.0)
        ax.text(sri.index[0], thr, f"  threshold {thr:.1f}", va="bottom")

    ax.set_title("Price-Based Systemic Risk Indicator (SRI)")
    ax.set_xlabel("Date")
    ax.set_ylabel("SRI (average z-score of features)")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(OUTFILE, dpi=200)
    print(f"Saved: {OUTFILE}")


if __name__ == "__main__":
    main()

