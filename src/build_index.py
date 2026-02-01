from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA


INFILE = Path("data/processed/close_prices.csv")
OUT_FEATURES = Path("data/processed/features.csv")
OUT_INDEX = Path("data/processed/systemic_risk_index.csv")

WINDOW = 60  # ~ 3 months trading days


def zscore(s: pd.Series) -> pd.Series:
    return (s - s.mean()) / (s.std(ddof=0) + 1e-12)


def rolling_avg_correlation(returns: pd.DataFrame, window: int) -> pd.Series:
    # average pairwise correlation per day (computed over rolling window)
    out = []
    idx = returns.index
    cols = returns.columns

    for t in range(len(returns)):
        if t < window:
            out.append(np.nan)
            continue
        w = returns.iloc[t - window : t]
        corr = w.corr().values
        # average off-diagonal
        n = len(cols)
        off_diag = corr[~np.eye(n, dtype=bool)]
        out.append(np.nanmean(off_diag))

    return pd.Series(out, index=idx, name="avg_corr")


def rolling_pca_concentration(returns: pd.DataFrame, window: int) -> pd.Series:
    # fraction of variance explained by the first PC (computed over rolling window)
    out = []
    idx = returns.index

    for t in range(len(returns)):
        if t < window:
            out.append(np.nan)
            continue
        w = returns.iloc[t - window : t].dropna(axis=1, how="any")
        if w.shape[1] < 2:
            out.append(np.nan)
            continue

        X = w.values
        X = (X - X.mean(axis=0)) / (X.std(axis=0, ddof=0) + 1e-12)  # standardize
        pca = PCA(n_components=1)
        pca.fit(X)
        out.append(float(pca.explained_variance_ratio_[0]))

    return pd.Series(out, index=idx, name="pca1_share")


def main() -> None:
    prices = pd.read_csv(INFILE, index_col=0, parse_dates=True).sort_index()
    # log returns
    rets = np.log(prices).diff().dropna(how="all")

    # --- Features ---
    # 1) Market-wide volatility (cross-asset average)
    vol = rets.rolling(WINDOW).std(ddof=0).mean(axis=1).rename("avg_vol")

    # 2) Average correlation
    avg_corr = rolling_avg_correlation(rets, WINDOW)

    # 3) Cross-sectional dispersion (how spread out returns are across assets)
    dispersion = rets.std(axis=1, ddof=0).rolling(WINDOW).mean().rename("dispersion")

    # 4) PCA concentration (how “one-factor” the market becomes)
    pca1_share = rolling_pca_concentration(rets, WINDOW)

    features = pd.concat([vol, avg_corr, dispersion, pca1_share], axis=1)

    # --- Normalize & build index (v1 = equal weights) ---
    z = features.apply(zscore)
    sri = z.mean(axis=1).rename("systemic_risk_index")

    features.to_csv(OUT_FEATURES)
    sri.to_frame().to_csv(OUT_INDEX)

    print(f"Saved features: {OUT_FEATURES}  shape={features.shape}")
    print(f"Saved index:    {OUT_INDEX}  shape={sri.shape}")
    print("\nLast 5 SRI values:")
    print(sri.dropna().tail())


if __name__ == "__main__":
    main()

