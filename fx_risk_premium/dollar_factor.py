"""Dollar factor and cross-sectional FX risk premium analysis.

Extracts the first principal component from currency excess returns
as the 'dollar factor' (DOL), constructs carry-sorted HML-FX factor,
and runs cross-sectional regressions to decompose risk premia.

Framework from Lustig-Roussanov-Verdelhan (2011) and related literature.
"""

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression


def build_excess_return_panel(
    raw_spot: pd.DataFrame,
    carry_df: pd.DataFrame,
    frequency: str = "daily",
) -> pd.DataFrame:
    """Build panel of currency excess returns = spot return + carry.

    For each date and currency: excess_return = Δs + carry_annual / periods_per_year
    """
    spot = raw_spot
    if spot is None or spot.empty:
        return pd.DataFrame()

    periods = 252 if frequency == "daily" else 52

    rets = spot.pct_change().dropna(how="all")

    # Map carry to each currency column via ticker -> ccy -> carry
    ccy_by_ticker = {}
    from .data import CURRENCIES
    for c in CURRENCIES:
        ccy_by_ticker[c.spot_ticker] = c.ccy

    for col in rets.columns:
        ccy = ccy_by_ticker.get(col)
        if ccy and ccy in carry_df.index:
            carry_val = carry_df.loc[ccy, "carry"]
            if not np.isnan(carry_val):
                carry_daily = carry_val / 100.0 / periods
                rets[col] = rets[col] + carry_daily

    # Rename columns from tickers to ISO codes
    rets = rets.rename(columns=ccy_by_ticker)
    # Keep only columns that mapped to currencies
    ccy_cols = [c for c in rets.columns if c in ccy_by_ticker.values()]
    rets = rets[ccy_cols]

    # Remove columns with < 50% data
    rets = rets.dropna(axis=1, thresh=int(len(rets) * 0.5))
    return rets


def extract_dollar_factor(
    excess_returns: pd.DataFrame,
) -> tuple[pd.Series, pd.DataFrame, float]:
    """Extract dollar factor (DOL) as first PC of currency excess returns.

    Returns:
        dol: DOL factor time series (scaled to avg currency return)
        loadings: per-currency loading on DOL factor
        variance_explained: fraction of variance explained by first PC
    """
    rets = excess_returns.dropna(axis=0)

    if rets.empty or rets.shape[1] < 3:
        return pd.Series(dtype=float), pd.DataFrame(), 0.0

    pca = PCA(n_components=1)
    dol_raw = pca.fit_transform(rets.values).flatten()

    # Scale DOL to match average cross-sectional return magnitude
    cs_mean = rets.mean(axis=1)
    scale = cs_mean.std() / dol_raw.std() if dol_raw.std() > 0 else 1.0
    dol_scaled = dol_raw * scale

    dol = pd.Series(dol_scaled, index=rets.index, name="DOL")

    loadings = pd.DataFrame({
        "ccy": rets.columns,
        "dol_beta": pca.components_.flatten(),
    }).set_index("ccy")

    var_explained = float(pca.explained_variance_ratio_[0])
    return dol, loadings, var_explained


def build_hml_fx(
    excess_returns: pd.DataFrame,
    carry: pd.Series,
    n_portfolios: int = 5,
) -> pd.Series:
    """Build High-Minus-Low carry factor (HML-FX).

    At each date, sort currencies into n_portfolios by carry,
    compute equal-weighted excess return for each quintile,
    HML = P5 (highest carry) - P1 (lowest carry).
    """
    hml_vals = []
    dates = excess_returns.index

    for i, date in enumerate(dates):
        if i == 0:
            hml_vals.append(np.nan)
            continue

        rets_today = excess_returns.loc[date].dropna()
        common = rets_today.index.intersection(carry.dropna().index)

        if len(common) < n_portfolios:
            hml_vals.append(np.nan)
            continue

        carry_subset = carry.loc[common]
        ret_subset = rets_today.loc[common]

        try:
            quintiles = pd.qcut(carry_subset, n_portfolios, labels=False,
                                duplicates="drop")
        except ValueError:
            hml_vals.append(np.nan)
            continue

        if quintiles.nunique() < 2:
            hml_vals.append(np.nan)
            continue

        p1 = ret_subset[quintiles == quintiles.min()].mean()
        p5 = ret_subset[quintiles == quintiles.max()].mean()
        hml_vals.append(p5 - p1)

    return pd.Series(hml_vals, index=dates, name="HML_FX")


def cross_sectional_regression(
    excess_returns: pd.DataFrame,
    dol_factor: pd.Series,
    hml_factor: pd.Series,
) -> pd.DataFrame:
    """Two-stage cross-sectional regression.

    Stage 1: Time-series regressions for each currency → β_DOL, β_HML
    Stage 2: Cross-sectional: E[RX_i] = α + λ_DOL·β_DOL,i + λ_HML·β_HML,i
    """
    common_dates = excess_returns.index.intersection(dol_factor.index)
    common_dates = common_dates.intersection(hml_factor.dropna().index)

    if len(common_dates) < 60:
        return pd.DataFrame()

    rets = excess_returns.loc[common_dates]
    dol = dol_factor.loc[common_dates]
    hml = hml_factor.dropna().loc[common_dates]

    common_dates = rets.index.intersection(dol.index).intersection(hml.index)
    rets = rets.loc[common_dates]
    dol = dol.loc[common_dates]
    hml = hml.loc[common_dates]

    X_factors = np.column_stack([dol.values, hml.values])

    results = []
    for ccy in rets.columns:
        ccy_rets = rets[ccy].dropna()
        idx = ccy_rets.index
        if len(idx) < 30:
            continue

        y = ccy_rets.values
        X = X_factors[[list(common_dates).index(d) for d in idx]]

        reg = LinearRegression().fit(X, y)
        annualized = 252 if len(rets) > 252 else 52

        results.append({
            "ccy": ccy,
            "dol_beta": round(reg.coef_[0], 4),
            "hml_beta": round(reg.coef_[1], 4),
            "alpha_pct": round(reg.intercept_ * 100 * annualized, 3),
            "mean_excess_return": round(y.mean() * 100 * annualized, 3),
        })

    betas = pd.DataFrame(results).set_index("ccy")

    if len(betas) >= 5:
        X_cs = betas[["dol_beta", "hml_beta"]].values
        y_cs = betas["mean_excess_return"].values
        cs_reg = LinearRegression().fit(X_cs, y_cs)

        betas["fitted_rp"] = np.round(cs_reg.predict(X_cs), 3)
        betas["lambda_dol"] = round(cs_reg.coef_[0], 4)
        betas["lambda_hml"] = round(cs_reg.coef_[1], 4)
        betas["r_squared_cs"] = round(cs_reg.score(X_cs, y_cs), 4)
    else:
        betas["fitted_rp"] = np.nan
        betas["lambda_dol"] = np.nan
        betas["lambda_hml"] = np.nan
        betas["r_squared_cs"] = np.nan

    return betas
