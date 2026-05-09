"""Variance risk premium: difference between FX option-implied variance
and subsequent realized variance.

VRP = IV^2 - RV^2

Positive VRP means option buyers pay a premium above what is subsequently
realized — the compensation vol sellers earn for bearing variance risk.
"""

import numpy as np
import pandas as pd

from .data import QuoteConvention, currency_lookup


def compute_variance_rp(
    panel: pd.DataFrame,
    raw_spot: pd.DataFrame,
    raw_vol: pd.DataFrame,
    window: int = 21,
) -> pd.DataFrame:
    """Compute variance risk premium for all currencies with available vol data.

    Args:
        panel: normalized current-snapshot DataFrame
        raw_spot: historical spot DataFrame (dates x tickers)
        raw_vol: historical ATM implied vol DataFrame
        window: trading days for realized vol (21 = ~1 month)

    Returns DataFrame with: implied_vol_pct, realized_vol_pct,
    vrp_variance, vrp_vol_pts, vrp_zscore, vrp_percentile
    """
    results = []
    for ccy, row in panel.iterrows():
        iv = row.get("vol", np.nan)         # annualized implied vol %
        rv = _compute_realized_vol(ccy, raw_spot, window)

        if not np.isnan(iv) and not np.isnan(rv) and rv > 0:
            vrp_var = (iv / 100.0) ** 2 - (rv / 100.0) ** 2
            vrp_pts = iv - rv
        else:
            vrp_var = np.nan
            vrp_pts = np.nan

        hist_vrp = _compute_historical_vrp(ccy, raw_spot, raw_vol, window)
        vrp_z = np.nan
        vrp_pct = np.nan
        if hist_vrp is not None and len(hist_vrp) >= 20 and not np.isnan(vrp_pts):
            vrp_z = round((vrp_pts - hist_vrp.mean()) / hist_vrp.std(), 3)
            vrp_pct = round((hist_vrp < vrp_pts).mean() * 100.0, 1)

        results.append({
            "ccy": ccy,
            "implied_vol_pct": round(iv, 2) if not np.isnan(iv) else np.nan,
            "realized_vol_pct": round(rv, 2) if not np.isnan(rv) else np.nan,
            "vrp_variance": round(vrp_var, 6) if not np.isnan(vrp_var) else np.nan,
            "vrp_vol_pts": round(vrp_pts, 2) if not np.isnan(vrp_pts) else np.nan,
            "vrp_zscore": vrp_z,
            "vrp_percentile": vrp_pct,
            "group": row.get("group", ""),
            "tier": row.get("tier", 3),
        })

    return pd.DataFrame(results).set_index("ccy")


def _compute_realized_vol(
    ccy: str,
    raw_spot: pd.DataFrame,
    window: int = 21,
) -> float:
    """Compute annualized realized vol from daily log returns."""
    c = currency_lookup(ccy)
    if c is None or raw_spot.empty or c.spot_ticker not in raw_spot.columns:
        return np.nan

    col = raw_spot[c.spot_ticker].dropna()
    if len(col) < window:
        return np.nan

    log_rets = np.log(col / col.shift(1)).dropna().iloc[-window:]
    if len(log_rets) < 5:
        return np.nan

    annualized = log_rets.std() * np.sqrt(252) * 100.0
    return round(float(annualized), 2)


def _compute_historical_vrp(
    ccy: str,
    raw_spot: pd.DataFrame,
    raw_vol: pd.DataFrame,
    window: int = 21,
    lookback: int = 252 * 5,
) -> "pd.Series | None":
    """Compute historical VRP (vol points) time series using rolling windows."""
    c = currency_lookup(ccy)
    if (c is None or c.vol_ticker is None or raw_spot.empty or raw_vol.empty
            or c.spot_ticker not in raw_spot.columns
            or c.vol_ticker not in raw_vol.columns):
        return None

    spots = raw_spot[c.spot_ticker].dropna()
    vols = raw_vol[c.vol_ticker].dropna()

    common_idx = spots.index.intersection(vols.index)
    if len(common_idx) < window + 20:
        return None

    spots = spots[common_idx].iloc[-lookback:]
    vols = vols[common_idx].iloc[-lookback:]

    log_rets = np.log(spots / spots.shift(1))
    rv_rolling = log_rets.rolling(window).std() * np.sqrt(252) * 100.0

    vrp_series = vols - rv_rolling
    return vrp_series.dropna()
