# Price-Based Systemic Risk Indicator (SRI)

This repository develops a **price-based Systemic Risk Indicator (SRI)** designed to capture
**cross-asset fragility and common risk build-up** in financial markets.

Unlike traditional volatility indices (e.g. VIX, MOVE), the SRI focuses on
**co-movement, factor concentration, and loss of diversification** across asset classes.
It is intended as a **risk regime indicator**, not as a short-term trading signal.

---

## Motivation

Systemic risk often accumulates **without large contemporaneous losses**.
During these phases, diversification weakens and shocks are more likely to propagate
across markets.

The goal of this project is to provide a **transparent, fully price-based measure**
of such latent fragility using only observable market data.

---

## Asset Universe

The indicator is constructed using daily log-returns of six highly liquid ETFs,
representing key segments of the global financial system:

- **SPY** – U.S. equities  
- **TLT** – Long-term U.S. Treasuries  
- **IEF** – Medium-term U.S. Treasuries  
- **LQD** – Investment-grade credit  
- **HYG** – High-yield credit  
- **GLD** – Gold  

The asset universe is selected based on data availability and transparency, using freely accessible and widely adopted ETFs as proxies for major asset classes.
The methodology is fully extensible to alternative asset sets or portfolios.

---

## Methodology Overview

At each time \( t \), the SRI aggregates four cross-asset features computed on rolling windows:

1. **Average realized volatility**  
2. **Average pairwise correlation**  
3. **Cross-sectional dispersion of returns**  
4. **Common factor intensity**, measured via PCA
   
Each feature is standardized using only past information to avoid look-ahead bias.
The SRI is defined as the equally weighted average of the standardized features.

High SRI values correspond to regimes characterized by:
- elevated volatility,
- increased cross-asset synchronization,
- stronger dominance of common risk factors,
- reduced effective diversification.

---

## Interpretation

The SRI should be interpreted as a **classifier of market risk regimes** rather than
a predictor of returns or volatility levels.

Empirically, high-SRI regimes are associated with:
- apparent (rather than genuine) diversification,
- higher sensitivity to external shocks,
- fragility of negative-convexity payoff structures.

---

## Repository Structure
```
├── data/
│ └── processed/ # Final datasets used in the analysis
│
├── reports/
│ ├── DF_Systemic_Risk_Indicator.pdf
│ └── figures/ # Figures used in the paper
│
├── src/
│ ├── build_index.py # Core SRI construction
│ ├── download_prices.py # Data retrieval
│ ├── regime_diversification.py
│ └── analysis and plotting scripts
│
└── .gitignore
```
Provisional and exploratory results have been deliberately excluded to keep the archive concise and reproducible.
