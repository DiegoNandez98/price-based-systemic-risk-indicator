from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt


INFILE = Path("data/processed/close_prices.csv")

OUT_FEATURES = Path("data/processed/features_multiwindow.csv")
OUT_INDEX = Path("data/processed/systemic_risk_index_multiwindow.csv")

PLOT_DIR = Path("data/processed/plots")

WINDOWS = [20, 60, 120]  # ~1m, 3m, 6m trading days

GOLD_ALIASES = {
    "GLD"}


def zscore(s: pd.Series) -> pd.Series:
    return (s - s.mean()) / (s.std(ddof=0) + 1e-12)


def rolling_avg_correlation(returns: pd.DataFrame, window: int) -> pd.Series:
    out = []
    idx = returns.index
    cols = returns.columns

    for t in range(len(returns)):
        if t < window:
            out.append(np.nan)
            continue
        w = returns.iloc[t - window : t]
        corr = w.corr().values
        n = len(cols)
        if n < 2:
            out.append(np.nan)
            continue
        off_diag = corr[~np.eye(n, dtype=bool)]
        out.append(np.nanmean(off_diag))

    return pd.Series(out, index=idx, name=f"avg_corr_w{window}")


def rolling_pca_concentration(returns: pd.DataFrame, window: int) -> pd.Series:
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
        X = (X - X.mean(axis=0)) / (X.std(axis=0, ddof=0) + 1e-12)
        pca = PCA(n_components=1)
        pca.fit(X)
        out.append(float(pca.explained_variance_ratio_[0]))

    return pd.Series(out, index=idx, name=f"pca1_share_w{window}")


def drop_gold_columns(df: pd.DataFrame) -> pd.DataFrame:
    cols_to_drop = []
    for c in df.columns:
        if c in GOLD_ALIASES:
            cols_to_drop.append(c)

    for c in df.columns:
        cl = c.lower()
        if ("gold" in cl) or ("xau" in cl):
            cols_to_drop.append(c)

    cols_to_drop = sorted(set(cols_to_drop))
    if cols_to_drop:
        print(f"Dropping gold columns: {cols_to_drop}")
        return df.drop(columns=cols_to_drop)
    return df


def compute_features_for_window(rets: pd.DataFrame, window: int) -> pd.DataFrame:
    vol = rets.rolling(window).std(ddof=0).mean(axis=1).rename(f"avg_vol_w{window}")
    avg_corr = rolling_avg_correlation(rets, window)
    dispersion = rets.std(axis=1, ddof=0).rolling(window).mean().rename(f"dispersion_w{window}")
    pca1_share = rolling_pca_concentration(rets, window)
    return pd.concat([vol, avg_corr, dispersion, pca1_share], axis=1)


def save_lineplot(df: pd.DataFrame, title: str, ylabel: str, outpath: Path) -> None:
    plt.figure(figsize=(12, 5))
    df.plot()  # colori default
    plt.title(title)
    plt.xlabel("Date")
    plt.ylabel(ylabel)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    outpath.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(outpath, dpi=150)
    plt.close()


def plot_features_by_type(features: pd.DataFrame, windows: list[int]) -> None:
    # per ogni feature-type, metti insieme le colonne delle diverse finestre
    feature_types = ["avg_vol", "avg_corr", "dispersion", "pca1_share"]

    for ft in feature_types:
        cols = [f"{ft}_w{w}" for w in windows]
        existing = [c for c in cols if c in features.columns]
        if not existing:
            continue
        df = features[existing].copy()
        save_lineplot(
            df=df,
            title=f"{ft} (multi-window)",
            ylabel=ft,
            outpath=PLOT_DIR / f"features_{ft}.png",
        )


def main() -> None:
    prices = pd.read_csv(INFILE, index_col=0, parse_dates=True).sort_index()
    prices = drop_gold_columns(prices)

    rets = np.log(prices).diff().dropna(how="all")

    # --- Features multi-window ---
    features_list = [compute_features_for_window(rets, w) for w in WINDOWS]
    features = pd.concat(features_list, axis=1)

    # --- Indici ---
    z = features.apply(zscore)

    sri_by_window = {}
    for w in WINDOWS:
        cols_w = [f"avg_vol_w{w}", f"avg_corr_w{w}", f"dispersion_w{w}", f"pca1_share_w{w}"]
        cols_w = [c for c in cols_w if c in z.columns]
        sri_by_window[f"sri_w{w}"] = z[cols_w].mean(axis=1)

    sri_df = pd.DataFrame(sri_by_window)
    sri_df["sri_aggregate"] = sri_df.mean(axis=1)

    # --- Save CSV ---
    OUT_FEATURES.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(OUT_FEATURES)
    sri_df.to_csv(OUT_INDEX)

    print(f"Saved features: {OUT_FEATURES}  shape={features.shape}")
    print(f"Saved indices:  {OUT_INDEX}  shape={sri_df.shape}")

    # --- Plots ---
    # 1) indici SRI
    save_lineplot(
        df=sri_df,
        title="Systemic Risk Index (multi-window + aggregate)",
        ylabel="SRI (z-score units)",
        outpath=PLOT_DIR / "sri_indices.png",
    )

    # 2) features per tipo
    plot_features_by_type(features, WINDOWS)

    print(f"Saved plots to: {PLOT_DIR.resolve()}")
    print("\nLast 5 values (aggregate):")
    print(sri_df["sri_aggregate"].dropna().tail())


if __name__ == "__main__":
    main()
