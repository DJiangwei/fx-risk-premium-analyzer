# FX Risk Premium Analyzer — Design Spec

**Date:** 2026-05-09
**Status:** Approved
**Book:** *Foreign Exchange: Practical Asset Pricing and Macroeconomic Theory* (Iqbal, 2022)

## Overview

Python script to analyze FX risk premium across 27 currencies (DM + EM + Frontier) using Bloomberg data via xbbg. Produces CSV tables + HTML dashboard.

## Currency Universe

### DM (11)
EUR, JPY, GBP, AUD, NZD, CAD, CHF, NOK, SEK, SGD, ILS

### EM (12)
CNH, IDR, KRW, TWD, BRL, MXN, ZAR, TRY, CZK*, HUF*, PLN*, RON*

*CEE pairs quoted against EUR, synthetic USD derived via EURUSD cross.

### Frontier (4)
KZT, NGN, EGP, UZS

## Data Architecture (`data.py`)

Fetches via `xbbg`:

| Data Type | Bloomberg Pattern | Notes |
|-----------|------------------|-------|
| Spot FX | `{TICKER} Curncy` PX_LAST | Quote convention tracked per pair |
| 3M rate | `{CCY}003M Index` PX_LAST | NDF pairs: implied from forwards; Frontier: policy rate fallback |
| 1M ATM vol | `{TICKER}V1M Curncy` PX_LAST | Unavailable → NaN + quality flag |
| 1M forward | `{TICKER}1M Curncy` PX_LAST | For forward bias decomposition |

### Quote Convention Handling

| Convention | Pairs | Carry Sign |
|------------|-------|-----------|
| USD per foreign | EUR, GBP, AUD, NZD | carry = i_USD − i_foreign |
| Foreign per USD | All others | carry = i_foreign − i_USD |

### CEE Synthetic USD
```
USD{CCY} spot  = EURUSD × (1 / EUR{CCY})
USD{CCY} carry = EURUSD carry + EUR{CCY} carry
```

### NDF-Implied Yield
For KRW, TWD, IDR: `i_implied = (F/S − 1) × (360/days)`

### Data Quality Tiers
- **Tier 1** (9): EUR, JPY, GBP, AUD, NZD, CAD, CHF, MXN, ZAR — all fields liquid
- **Tier 2** (14): NOK, SEK, SGD, ILS, CNH, IDR, KRW, TWD, BRL, TRY, CZK, HUF, PLN — spot + rates ok, vol/forwards may gap
- **Tier 3** (4): RON, KZT, NGN, EGP, UZS — sparse, policy rate proxies

## Risk Premium Modules

### Module 1: Carry & Forward Bias (`carry.py`)

**Carry (annualized %):**
- Sign-adjusted by quote convention
- Output: current carry, z-score (vs 5Y), percentile, carry Sharpe (5Y rolling)

**Forward Bias Decomposition:**
```
Excess return = Δs + carry
Risk premium = (f − s) − E[Δs]
```
- Forward premium from 1M forward points
- Realized excess return: trailing 1M, 3M, 12M
- Forward bias gap: forward-implied minus realized

### Module 2: Variance Risk Premium (`variance_rp.py`)

```
VRP = IV² − RV²
```
- IV: 1M ATM implied vol (annualized)
- RV: realized vol from daily log returns, 21d rolling window (annualized)
- Positive VRP → investors pay premium for vol protection
- Output: VRP (vol points), z-score, percentile, IV/RV decomposition

### Module 3: Dollar Factor & Cross-Section (`dollar_factor.py`)

**Step 1:** PCA on 27-currency excess return panel → DOL factor (first PC)

**Step 2:** Sort currencies into 5 carry portfolios → HML-FX factor (P5 − P1)

**Step 3:** Cross-sectional regression:
```
E[RX_i] = α + β_DOL·λ_DOL + β_HML·λ_HML
```
- Output: dollar beta, carry beta per currency, fitted RP, R², current factor levels

## Dashboard (`dashboard.py`)

4-panel HTML with embedded Chart.js (single CDN `<script>`):

| Panel | Content |
|-------|---------|
| **Carry Rankings** | Horizontal bar: 27 currencies by carry, grouped DM/EM/Frontier color bands. Table below with z-scores and group labels. |
| **Variance RP** | IV vs RV scatter with 45° line. Above line = positive VRP. Tier 3 greyed out. Group: DM blue, EM orange, Frontier red. |
| **Dollar Factor** | DOL time series (12M), current level marker + z-score. Currency beta table sorted by dollar sensitivity, grouped. |
| **Cross-Section** | Actual vs fitted excess return scatter. Outlier labels. DM/EM/Frontier markers. |

## CLI (`main.py`)

```
python -m fx_risk_premium.main --frequency daily|weekly|both --output csv|dashboard|both
```

Flow:
1. `data.py`: Fetch all Bloomberg data, apply conventions, compute synthetic USD for CEE
2. `carry.py`: Compute carry + forward bias metrics
3. `variance_rp.py`: Compute VRP (skip Tier 3 vol)
4. `dollar_factor.py`: PCA + factor construction + cross-sectional regression
5. `dashboard.py`: Generate HTML from all results
6. Export CSVs to `output/`

## Output Files

```
output/
├── fx_carry_{date}.csv           # Carry rankings + metrics
├── fx_vrp_{date}.csv             # Variance RP + decomposition
├── fx_factors_{date}.csv         # Dollar factor, betas, fitted RP
├── fx_dashboard_{date}.html      # 4-panel dashboard
└── fx_data_quality_{date}.csv    # Data quality report
```

## Key Dependencies

- `xbbg` — Bloomberg data
- `pandas`, `numpy` — computation
- `scikit-learn` — PCA for dollar factor
- `statsmodels` — cross-sectional regression

## Verification

1. Run `python -m fx_risk_premium.main --frequency weekly --output both`
2. Check CSV carry signs: TRY, BRL should be highest carry; JPY, CHF lowest
3. Check VRP: should be positive for most pairs (vol sellers earn premium)
4. Check dollar factor: first PC should explain >50% of cross-sectional variance
5. Dashboard opens in browser, all 4 panels render

## Future Extensions (out of scope)

- Term structure of carry (1M/3M/6M/12M)
- Macro regime conditioning (Fed cycle, VIX regime)
- FX momentum + carry combo signals
- Automated PDF report generation
