"""Carry and forward bias computation for FX risk premium analysis.

Carry is the annualized interest rate differential, sign-adjusted for
quote convention. Forward bias decomposes the risk premium as the gap
between forward-implied return and realized spot return.
"""

import numpy as np
import pandas as pd

from .data import QuoteConvention, USD_RATE_TICKER, currency_lookup


def compute_carry(panel: pd.DataFrame) -> pd.DataFrame:
    """Compute annualized carry for all currencies.

    USD-per-foreign (EUR, GBP, AUD, NZD): carry = i_USD - i_foreign
    Foreign-per-USD (all others):       carry = i_foreign - i_USD

    Positive carry = long foreign currency earns positive interest differential.
    """
    usd_rate = _extract_usd_rate(panel)

    results = []
    for ccy, row in panel.iterrows():
        rate = row.get("rate", np.nan)
        quote = row.get("quote", "foreign_per_usd")
        carry_synthetic = row.get("carry_synthetic", np.nan)

        if not np.isnan(carry_synthetic):
            carry = float(carry_synthetic)
        elif not np.isnan(rate) and not np.isnan(usd_rate):
            if quote == QuoteConvention.USD_PER_FOREIGN.value:
                carry = float(usd_rate - rate)
            else:
                carry = float(rate - usd_rate)
        else:
            carry = np.nan

        results.append({
            "ccy": ccy,
            "carry": carry,
            "foreign_rate": rate,
            "usd_rate": usd_rate,
            "group": row.get("group", ""),
            "tier": row.get("tier", 3),
            "quote": quote,
        })

    return pd.DataFrame(results).set_index("ccy")


def compute_carry_statistics(
    carry_df: pd.DataFrame,
    raw_spot: pd.DataFrame,
    raw_rates: pd.DataFrame,
    lookback_years: int = 5,
) -> pd.DataFrame:
    """Compute carry z-score, percentile, and Sharpe ratio vs history.

    Z-score: (current carry - mean) / std over lookback
    Percentile: fraction of observations below current
    Sharpe: mean(carry) / std(carry changes) over lookback
    """
    df = carry_df.copy()
    z_scores = {}
    percentiles = {}
    sharpes = {}

    for ccy in df.index:
        hist = _compute_historical_carry(ccy, raw_spot, raw_rates, lookback_years)
        current = df.loc[ccy, "carry"]
        if hist is not None and len(hist) >= 20 and not np.isnan(current):
            hist_drop = hist.dropna()
            if len(hist_drop) >= 20:
                z_scores[ccy] = round(
                    (current - hist_drop.mean()) / hist_drop.std(), 3
                ) if hist_drop.std() > 0 else 0.0
                percentiles[ccy] = round((hist_drop < current).mean() * 100.0, 1)
                chg = hist_drop.diff().dropna()
                sharpes[ccy] = round(
                    float(hist_drop.mean() / chg.std()), 3
                ) if len(chg) > 0 and chg.std() > 0 else np.nan
        if ccy not in z_scores:
            z_scores[ccy] = np.nan
            percentiles[ccy] = np.nan
            sharpes[ccy] = np.nan

    df["carry_zscore"] = pd.Series(z_scores)
    df["carry_percentile"] = pd.Series(percentiles)
    df["carry_sharpe"] = pd.Series(sharpes)
    return df


def compute_forward_bias(
    panel: pd.DataFrame,
    raw_spot: pd.DataFrame,
    raw_forwards: pd.DataFrame,
) -> pd.DataFrame:
    """Decompose forward bias: risk premium = forward premium - realized spot change.

    Forward premium = (F - S) / S * 12 * 100 (annualized %)
    Realized return from spot history.
    Forward bias gap = forward premium - realized return (positive = premium exists).
    """
    results = []
    for ccy, row in panel.iterrows():
        fwd_pts = row.get("fwd_pts", np.nan)
        spot = row.get("spot", np.nan)

        if np.isnan(fwd_pts) or np.isnan(spot) or spot == 0:
            fwd_premium = np.nan
        else:
            fwd_premium = round((fwd_pts / spot) * 12.0 * 100.0, 2)

        realized_1m = _compute_realized_spot_return(ccy, raw_spot, months=1)
        realized_3m = _compute_realized_spot_return(ccy, raw_spot, months=3)
        realized_12m = _compute_realized_spot_return(ccy, raw_spot, months=12)

        fwd_bias_gap = (
            round(fwd_premium - realized_1m, 2)
            if not (np.isnan(fwd_premium) or np.isnan(realized_1m))
            else np.nan
        )

        results.append({
            "ccy": ccy,
            "fwd_premium_pct": fwd_premium,
            "realized_return_1m": realized_1m,
            "realized_return_3m": realized_3m,
            "realized_return_12m": realized_12m,
            "fwd_bias_gap": fwd_bias_gap,
        })

    return pd.DataFrame(results).set_index("ccy")


def build_carry_ranking(carry_df: pd.DataFrame) -> pd.DataFrame:
    """Build ranked carry table sorted highest to lowest, with group labels."""
    ranked = carry_df.dropna(subset=["carry"]).sort_values("carry", ascending=False)
    ranked["rank"] = range(1, len(ranked) + 1)
    ranked = ranked.reset_index()
    cols = ["rank", "ccy", "group", "carry", "carry_zscore",
            "carry_percentile", "carry_sharpe", "tier"]
    return ranked[[c for c in cols if c in ranked.columns]]


def _extract_usd_rate(panel: pd.DataFrame) -> float:
    """Extract USD rate from the panel or fall back to raw data."""
    usd_rate = np.nan
    if "USD" in panel.index:
        usd_rate = panel.loc["USD", "rate"]
    # If no USD row, look for the US0003M rate from any row that had it
    if np.isnan(usd_rate):
        # USD rate is fetched alongside all others
        pass
    return float(usd_rate) if not (isinstance(usd_rate, float) and np.isnan(usd_rate)) else np.nan


def _compute_historical_carry(
    ccy: str,
    raw_spot: pd.DataFrame,
    raw_rates: pd.DataFrame,
    lookback_years: int = 5,
) -> "pd.Series | None":
    """Compute historical carry time series for a currency.

    Maps the currency's spot and rate tickers to the raw DataFrames
    and computes the carry differential over time, sign-adjusted for
    quote convention.
    """
    c = currency_lookup(ccy)
    if c is None:
        return None

    spot_ticker = c.spot_ticker
    rate_ticker = c.rate_ticker

    if raw_spot.empty or spot_ticker not in raw_spot.columns:
        return None

    spots = raw_spot[spot_ticker].dropna()
    if spots.empty:
        return None

    foreign_rate = None
    if rate_ticker and not raw_rates.empty and rate_ticker in raw_rates.columns:
        foreign_rate = raw_rates[rate_ticker].dropna()

    usd_rate = None
    if USD_RATE_TICKER in raw_rates.columns:
        usd_rate = raw_rates[USD_RATE_TICKER].dropna()

    if foreign_rate is None or usd_rate is None:
        return None

    common_idx = foreign_rate.index.intersection(usd_rate.index)
    if len(common_idx) < 20:
        return None

    if c.quote == QuoteConvention.USD_PER_FOREIGN:
        carry = usd_rate.loc[common_idx] - foreign_rate.loc[common_idx]
    else:
        carry = foreign_rate.loc[common_idx] - usd_rate.loc[common_idx]

    start = pd.Timestamp.now() - pd.DateOffset(years=lookback_years)
    return carry[carry.index >= start].dropna()


def _compute_realized_spot_return(
    ccy: str,
    raw_spot: pd.DataFrame,
    months: int = 1,
) -> float:
    """Compute trailing realized spot return (annualized %) for given window."""
    c = currency_lookup(ccy)
    if c is None or raw_spot.empty or c.spot_ticker not in raw_spot.columns:
        return np.nan

    col = raw_spot[c.spot_ticker].dropna()
    if len(col) < max(months * 21, 5):
        return np.nan

    days = months * 21
    if c.quote == QuoteConvention.USD_PER_FOREIGN.value:
        ret = col.iloc[-1] / col.iloc[-min(days, len(col))] - 1.0
    else:
        ret = col.iloc[-min(days, len(col))] / col.iloc[-1] - 1.0

    return round(ret * (12.0 / months) * 100.0, 2)
