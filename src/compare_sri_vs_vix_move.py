from __future__ import annotations

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

INFILE = Path("data/processed/benchmarks_yahoo.csv")
OUTDIR = Path("reports/figures")
OUTDIR.mkdir(parents=True, exist_ok=True)

OUT_OVERLAY = OUTDIR / "overlay_sri_vix_move_z.png"
OUT_ROLL = OUTDIR / "rollingcorr_sri_vix_move.png"

ROLL = 120  # ~6 mesi trading days

def zscore(s: pd.Series) -> pd.Series:
    return (s - s.mean()) / (s.std(ddof=0) + 1e-12)

def main() -> None:
    df = pd.read_csv(INFILE, index_col=0, parse_dates=True).dropna()

    # z-score per confrontare dinamiche
    z = df.apply(zscore)

    # 1) Overlay
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(z.index, z["SRI"], linewidth=1.8, label="SRI (z)")
    ax.plot(z.index, z["VIX"], linewidth=1.2, label="VIX (z)")
    ax.plot(z.index, z["MOVE"], linewidth=1.2, label="MOVE (z)")
    ax.axhline(0.0, linewidth=1.0)
    ax.set_title("Overlay (z-scores): SRI vs VIX vs MOVE")
    ax.set_xlabel("Date")
    ax.set_ylabel("z-score")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_OVERLAY, dpi=200)
    print(f"Saved: {OUT_OVERLAY}")

    # 2) Rolling correlations
    rc_vix = z["SRI"].rolling(ROLL).corr(z["VIX"]).rename("corr_SRI_VIX")
    rc_move = z["SRI"].rolling(ROLL).corr(z["MOVE"]).rename("corr_SRI_MOVE")

    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(rc_vix.index, rc_vix.values, linewidth=1.6, label="roll corr(SRI, VIX)")
    ax.plot(rc_move.index, rc_move.values, linewidth=1.6, label="roll corr(SRI, MOVE)")
    ax.axhline(0.0, linewidth=1.0)
    ax.set_title(f"Rolling correlation (window={ROLL}d): SRI vs VIX/MOVE")
    ax.set_xlabel("Date")
    ax.set_ylabel("Rolling correlation")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_ROLL, dpi=200)
    print(f"Saved: {OUT_ROLL}")

    print("\nLatest rolling correlations:")
    print(pd.concat([rc_vix, rc_move], axis=1).dropna().tail())

if __name__ == "__main__":
    main()
