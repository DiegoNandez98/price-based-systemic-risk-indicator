from __future__ import annotations

from pathlib import Path
import pandas as pd
import yfinance as yf

SRI_FILE = Path("data/processed/systemic_risk_index.csv")
OUTFILE = Path("data/processed/benchmarks_yahoo.csv")

TICKERS = {
    "VIX": "^VIX",
    "MOVE": "^MOVE",
}

def get_close_series(df: pd.DataFrame, name: str) -> pd.Series:
    """
    yfinance sometimes returns a DataFrame for df["Close"] (e.g. multi-index columns).
    This function robustly extracts the Close as a Series.
    """
    if df is None or df.empty:
        raise RuntimeError(f"Empty download for {name}")

    # Try direct "Close"
    if "Close" in df.columns:
        close = df["Close"]
        # If it's a DataFrame (multiple columns), take the first column
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]
        return close.rename(name)

    # Fallback: try adjusted close
    if "Adj Close" in df.columns:
        close = df["Adj Close"]
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]
        return close.rename(name)

    raise RuntimeError(f"Could not find Close/Adj Close columns for {name}. Columns={list(df.columns)}")

def main() -> None:
    sri = pd.read_csv(SRI_FILE, index_col=0, parse_dates=True)["systemic_risk_index"].dropna()
    start = sri.index.min().date().isoformat()
    end = sri.index.max().date().isoformat()

    series = [sri.rename("SRI")]

    for name, tkr in TICKERS.items():
        df = yf.download(tkr, start=start, end=end, auto_adjust=False, progress=False)
        s = get_close_series(df, name)
        series.append(s)

    bench = pd.concat(series, axis=1).dropna()
    bench.to_csv(OUTFILE)

    print(f"Saved: {OUTFILE} shape={bench.shape}")
    print("\nLast rows:")
    print(bench.tail())

if __name__ == "__main__":
    main()
