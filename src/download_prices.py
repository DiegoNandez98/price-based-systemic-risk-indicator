from __future__ import annotations

from pathlib import Path
import pandas as pd
import norgatedata


DATA_DIR = Path("data/processed")
DATA_DIR.mkdir(parents=True, exist_ok=True)

SYMBOLS = [
    # Cross-asset proxy set (ETF-based, easy & readable)
    "SPY",  # US equity
    "TLT",  # long treasury
    "IEF",  # intermediate treasury
    "LQD",  # investment grade credit
    "HYG",  # high yield credit
    "GLD",  # gold
]

START_DATE = "2015-01-01" 
OUTFILE = DATA_DIR / "close_prices.csv"


def fetch_close(symbol: str, start: str | None = None) -> pd.Series:
    df = norgatedata.price_timeseries(
        symbol,
        stock_price_adjustment_setting=norgatedata.StockPriceAdjustmentType.TOTALRETURN,
        timeseriesformat="pandas-dataframe",
    )
    df = df.sort_index()
    if start is not None:
        df = df[df.index >= pd.to_datetime(start)]
    return df["Close"].rename(symbol)


def main() -> None:
    closes = []
    missing = []

    for sym in SYMBOLS:
        try:
            s = fetch_close(sym, START_DATE)
            if s.empty:
                missing.append(sym)
            else:
                closes.append(s)
        except Exception as e:
            print(f"[WARN] Failed {sym}: {e}")
            missing.append(sym)

    close_matrix = pd.concat(closes, axis=1).sort_index()
    close_matrix.to_csv(OUTFILE)
    print(f"Saved: {OUTFILE}  shape={close_matrix.shape}")

    if missing:
        print("Missing symbols (not in your downloaded databases yet):")
        for m in missing:
            print(" -", m)


if __name__ == "__main__":
    main()
