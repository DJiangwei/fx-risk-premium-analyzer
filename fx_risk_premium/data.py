"""Bloomberg data fetching for 27-currency FX risk premium analysis.

Covers DM (11), EM (12), Frontier (4) with quote conventions,
CEE synthetic-USD derivation, NDF-implied yields, and policy-rate fallbacks.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import pandas as pd
import numpy as np


class Group(Enum):
    DM = "DM"
    EM = "EM"
    FRONTIER = "Frontier"


class QuoteConvention(Enum):
    USD_PER_FOREIGN = "usd_per_foreign"
    FOREIGN_PER_USD = "foreign_per_usd"


class RateSource(Enum):
    INTERBANK = "interbank"
    NDF_IMPLIED = "ndf_implied"
    POLICY_RATE = "policy_rate"


class DataTier(Enum):
    TIER_1 = 1
    TIER_2 = 2
    TIER_3 = 3


@dataclass
class Currency:
    ccy: str
    group: Group
    spot_ticker: str
    rate_ticker: Optional[str] = None
    vol_ticker: Optional[str] = None
    fwd_ticker: Optional[str] = None
    quote: QuoteConvention = QuoteConvention.FOREIGN_PER_USD
    rate_source: RateSource = RateSource.INTERBANK
    tier: DataTier = DataTier.TIER_2
    synthetic_from: Optional[str] = None


USD_RATE_TICKER = "US0003M Index"
EURUSD_SPOT_TICKER = "EURUSD Curncy"
EUR_RATE_TICKER = "EUR003M Index"
EURUSD_FWD_TICKER = "EURUSD1M Curncy"
EURUSD_VOL_TICKER = "EURUSDV1M Curncy"

EUR_REFERENCE_TICKERS = [
    EURUSD_SPOT_TICKER, EUR_RATE_TICKER,
    EURUSD_FWD_TICKER, EURUSD_VOL_TICKER,
]

CURRENCIES: list[Currency] = [
    # ═══════════════ DM (11) ═══════════════
    Currency("EUR", Group.DM, EURUSD_SPOT_TICKER, EUR_RATE_TICKER,
             EURUSD_VOL_TICKER, EURUSD_FWD_TICKER,
             QuoteConvention.USD_PER_FOREIGN, RateSource.INTERBANK, DataTier.TIER_1),
    Currency("JPY", Group.DM, "USDJPY Curncy", "JY0003M Index",
             "USDJPYV1M Curncy", "USDJPY1M Curncy",
             QuoteConvention.FOREIGN_PER_USD, RateSource.INTERBANK, DataTier.TIER_1),
    Currency("GBP", Group.DM, "GBPUSD Curncy", "BP0003M Index",
             "GBPUSDV1M Curncy", "GBPUSD1M Curncy",
             QuoteConvention.USD_PER_FOREIGN, RateSource.INTERBANK, DataTier.TIER_1),
    Currency("AUD", Group.DM, "AUDUSD Curncy", "AD0003M Index",
             "AUDUSDV1M Curncy", "AUDUSD1M Curncy",
             QuoteConvention.USD_PER_FOREIGN, RateSource.INTERBANK, DataTier.TIER_1),
    Currency("NZD", Group.DM, "NZDUSD Curncy", "ND0003M Index",
             "NZDUSDV1M Curncy", "NZDUSD1M Curncy",
             QuoteConvention.USD_PER_FOREIGN, RateSource.INTERBANK, DataTier.TIER_1),
    Currency("CAD", Group.DM, "USDCAD Curncy", "CD0003M Index",
             "USDCADV1M Curncy", "USDCAD1M Curncy",
             QuoteConvention.FOREIGN_PER_USD, RateSource.INTERBANK, DataTier.TIER_1),
    Currency("CHF", Group.DM, "USDCHF Curncy", "SF0003M Index",
             "USDCHFV1M Curncy", "USDCHF1M Curncy",
             QuoteConvention.FOREIGN_PER_USD, RateSource.INTERBANK, DataTier.TIER_1),
    Currency("NOK", Group.DM, "USDNOK Curncy", "NK0003M Index",
             "USDNOKV1M Curncy", "USDNOK1M Curncy",
             QuoteConvention.FOREIGN_PER_USD, RateSource.INTERBANK, DataTier.TIER_2),
    Currency("SEK", Group.DM, "USDSEK Curncy", "SK0003M Index",
             "USDSEKV1M Curncy", "USDSEK1M Curncy",
             QuoteConvention.FOREIGN_PER_USD, RateSource.INTERBANK, DataTier.TIER_2),
    Currency("SGD", Group.DM, "USDSGD Curncy", "SD0003M Index",
             "USDSGDV1M Curncy", "USDSGD1M Curncy",
             QuoteConvention.FOREIGN_PER_USD, RateSource.INTERBANK, DataTier.TIER_2),
    Currency("ILS", Group.DM, "USDILS Curncy", "IS0003M Index",
             "USDILSV1M Curncy", "USDILS1M Curncy",
             QuoteConvention.FOREIGN_PER_USD, RateSource.INTERBANK, DataTier.TIER_2),

    # ═══════════════ EM (12) ═══════════════
    Currency("CNH", Group.EM, "USDCNH Curncy", "SH0003M Index",
             "USDCNHV1M Curncy", "USDCNH1M Curncy",
             QuoteConvention.FOREIGN_PER_USD, RateSource.INTERBANK, DataTier.TIER_2),
    Currency("IDR", Group.EM, "USDIDR Curncy", None,
             "USDIDRV1M Curncy", "USDIDR1M Curncy",
             QuoteConvention.FOREIGN_PER_USD, RateSource.NDF_IMPLIED, DataTier.TIER_2),
    Currency("KRW", Group.EM, "USDKRW Curncy", None,
             "USDKRWV1M Curncy", "USDKRW1M Curncy",
             QuoteConvention.FOREIGN_PER_USD, RateSource.NDF_IMPLIED, DataTier.TIER_2),
    Currency("TWD", Group.EM, "USDTWD Curncy", None,
             "USDTWDV1M Curncy", "USDTWD1M Curncy",
             QuoteConvention.FOREIGN_PER_USD, RateSource.NDF_IMPLIED, DataTier.TIER_2),
    Currency("BRL", Group.EM, "USDBRL Curncy", None,
             "USDBRLV1M Curncy", "USDBRL1M Curncy",
             QuoteConvention.FOREIGN_PER_USD, RateSource.NDF_IMPLIED, DataTier.TIER_2),
    Currency("MXN", Group.EM, "USDMXN Curncy", "MX0003M Index",
             "USDMXNV1M Curncy", "USDMXN1M Curncy",
             QuoteConvention.FOREIGN_PER_USD, RateSource.INTERBANK, DataTier.TIER_1),
    Currency("ZAR", Group.EM, "USDZAR Curncy", "SA0003M Index",
             "USDZARV1M Curncy", "USDZAR1M Curncy",
             QuoteConvention.FOREIGN_PER_USD, RateSource.INTERBANK, DataTier.TIER_1),
    Currency("TRY", Group.EM, "USDTRY Curncy", "TR0003M Index",
             "USDTRYV1M Curncy", "USDTRY1M Curncy",
             QuoteConvention.FOREIGN_PER_USD, RateSource.INTERBANK, DataTier.TIER_2),
    Currency("CZK", Group.EM, "EURCZK Curncy", "CK0003M Index",
             "EURCZKV1M Curncy", "EURCZK1M Curncy",
             QuoteConvention.FOREIGN_PER_USD, RateSource.INTERBANK, DataTier.TIER_2,
             synthetic_from="EUR"),
    Currency("HUF", Group.EM, "EURHUF Curncy", "H00003M Index",
             "EURHUFV1M Curncy", "EURHUF1M Curncy",
             QuoteConvention.FOREIGN_PER_USD, RateSource.INTERBANK, DataTier.TIER_2,
             synthetic_from="EUR"),
    Currency("PLN", Group.EM, "EURPLN Curncy", "PO0003M Index",
             "EURPLNV1M Curncy", "EURPLN1M Curncy",
             QuoteConvention.FOREIGN_PER_USD, RateSource.INTERBANK, DataTier.TIER_2,
             synthetic_from="EUR"),
    Currency("RON", Group.EM, "EURRON Curncy", "RO0003M Index",
             None, "EURRON1M Curncy",
             QuoteConvention.FOREIGN_PER_USD, RateSource.INTERBANK, DataTier.TIER_3,
             synthetic_from="EUR"),

    # ═══════════════ Frontier (4) ═══════════════
    Currency("KZT", Group.FRONTIER, "USDKZT Curncy", None,
             None, "USDKZT1M Curncy",
             QuoteConvention.FOREIGN_PER_USD, RateSource.POLICY_RATE, DataTier.TIER_3),
    Currency("NGN", Group.FRONTIER, "USDNGN Curncy", None,
             None, "USDNGN1M Curncy",
             QuoteConvention.FOREIGN_PER_USD, RateSource.POLICY_RATE, DataTier.TIER_3),
    Currency("EGP", Group.FRONTIER, "USDEGP Curncy", None,
             None, "USDEGP1M Curncy",
             QuoteConvention.FOREIGN_PER_USD, RateSource.POLICY_RATE, DataTier.TIER_3),
    Currency("UZS", Group.FRONTIER, "USDUZS Curncy", None,
             None, None,
             QuoteConvention.FOREIGN_PER_USD, RateSource.POLICY_RATE, DataTier.TIER_3),
]


def currency_lookup(ccy: str) -> Optional[Currency]:
    """Find a Currency by its ISO code."""
    for c in CURRENCIES:
        if c.ccy == ccy:
            return c
    return None


def fetch_bloomberg_data(
    start_date: str = "2016-01-01",
    end_date: str = "2026-05-09",
) -> dict[str, pd.DataFrame]:
    """Fetch spot, rates, vol, and forwards for all currencies via xbbg.

    Returns dict with keys: 'spot', 'rates', 'vol', 'forwards',
    each a DataFrame with dates as index, Bloomberg tickers as columns.
    """
    from xbbg import blp

    spot_tickers = [c.spot_ticker for c in CURRENCIES]
    rate_tickers = [c.rate_ticker for c in CURRENCIES if c.rate_ticker]
    vol_tickers = [c.vol_ticker for c in CURRENCIES if c.vol_ticker]
    fwd_tickers = [c.fwd_ticker for c in CURRENCIES if c.fwd_ticker]

    # Ensure USD rate and EUR reference data are included
    if USD_RATE_TICKER not in rate_tickers:
        rate_tickers = [USD_RATE_TICKER] + rate_tickers

    # Deduplicate
    spot_tickers = list(dict.fromkeys(spot_tickers))
    rate_tickers = list(dict.fromkeys(rate_tickers))
    vol_tickers = list(dict.fromkeys(vol_tickers))
    fwd_tickers = list(dict.fromkeys(fwd_tickers))

    def _safe_fetch(tickers, name):
        if not tickers:
            return pd.DataFrame()
        try:
            print(f"  Fetching {len(tickers)} {name} series...")
            df = blp.bdh(tickers, "PX_LAST", start_date, end_date)
            if df is None or df.empty:
                print(f"  Warning: no {name} data returned")
                return pd.DataFrame()
            return df
        except Exception as e:
            print(f"  Error fetching {name}: {e}")
            return pd.DataFrame()

    spot = _safe_fetch(spot_tickers, "spot")
    rates = _safe_fetch(rate_tickers, "rate")
    vol = _safe_fetch(vol_tickers, "vol")
    fwd = _safe_fetch(fwd_tickers, "forward")

    return {"spot": spot, "rates": rates, "vol": vol, "forwards": fwd}


def normalize_data(
    raw: dict[str, pd.DataFrame],
    frequency: str = "daily",
) -> pd.DataFrame:
    """Normalize raw Bloomberg data into a clean current-snapshot panel.

    Returns a DataFrame indexed by currency ISO code with columns:
    spot, rate, vol, fwd_pts, quote, group, tier, rate_source.
    """
    spot = raw["spot"].copy()
    rates = raw["rates"].copy()
    vol = raw["vol"].copy()
    fwd = raw["forwards"].copy()

    # Resample non-empty DataFrames to target frequency
    if frequency == "weekly":
        for df in [spot, rates, vol, fwd]:
            if not df.empty and isinstance(df.index, pd.DatetimeIndex):
                df = df.resample("W-FRI").last()

    def _latest(df, ticker):
        if df is None or df.empty or ticker not in df.columns:
            return np.nan
        col = df[ticker].dropna()
        if col.empty:
            return np.nan
        return float(col.iloc[-1])

    records = []
    for c in CURRENCIES:
        spot_val = _latest(spot, c.spot_ticker)
        rate_val = _latest(rates, c.rate_ticker) if c.rate_ticker else np.nan
        vol_val = _latest(vol, c.vol_ticker) if c.vol_ticker else np.nan

        fwd_val = np.nan
        if c.fwd_ticker and c.fwd_ticker in fwd.columns:
            fwd_outright = _latest(fwd, c.fwd_ticker)
            if not np.isnan(fwd_outright) and not np.isnan(spot_val):
                fwd_val = fwd_outright - spot_val  # forward points

        records.append({
            "ccy": c.ccy,
            "group": c.group.value,
            "tier": c.tier.value,
            "quote": c.quote.value,
            "rate_source": c.rate_source.value,
            "synthetic_from": c.synthetic_from or "",
            "spot": spot_val,
            "rate": rate_val,
            "vol": vol_val,
            "fwd_pts": fwd_val,
            "spot_ticker": c.spot_ticker,
            "rate_ticker": c.rate_ticker or "",
            "vol_ticker": c.vol_ticker or "",
            "fwd_ticker": c.fwd_ticker or "",
        })

    df = pd.DataFrame(records).set_index("ccy")
    return df


def derive_cee_synthetic_usd(df: pd.DataFrame, raw: dict) -> pd.DataFrame:
    """For CZK, HUF, PLN, RON: derive synthetic USD spot, carry, and forwards.

    USD{CCY} spot  = EURUSD spot / EUR{CCY} spot
    The EUR{CCY} spot ticker quotes CCY per EUR, so:
      USD{CCY} = EURUSD / EUR{CCY}
    """
    spot = raw["spot"]
    rates = raw["rates"]
    fwd = raw["forwards"]

    if spot.empty:
        return df

    eurusd_spot = np.nan
    if EURUSD_SPOT_TICKER in spot.columns:
        col = spot[EURUSD_SPOT_TICKER].dropna()
        if not col.empty:
            eurusd_spot = float(col.iloc[-1])

    eurusd_rate = np.nan
    if EUR_RATE_TICKER in rates.columns:
        col = rates[EUR_RATE_TICKER].dropna()
        if not col.empty:
            eurusd_rate = float(col.iloc[-1])

    eurusd_fwd = np.nan
    if EURUSD_FWD_TICKER in fwd.columns:
        col = fwd[EURUSD_FWD_TICKER].dropna()
        if not col.empty:
            eurusd_fwd = float(col.iloc[-1])

    usd_rate = np.nan
    if USD_RATE_TICKER in rates.columns:
        col = rates[USD_RATE_TICKER].dropna()
        if not col.empty:
            usd_rate = float(col.iloc[-1])

    # EURUSD carry: USD-per-EUR → carry = i_USD - i_EUR
    eurusd_carry = usd_rate - eurusd_rate

    cee_ccys = ["CZK", "HUF", "PLN", "RON"]
    for ccy in cee_ccys:
        if ccy not in df.index:
            continue

        eurccy_spot = df.loc[ccy, "spot"]
        eurccy_rate = df.loc[ccy, "rate"]
        eurccy_fwd = df.loc[ccy, "fwd_pts"]

        # EUR{CCY} spot = CCY per EUR.
        # USD{CCY} = EURUSD / EUR{CCY}
        if not np.isnan(eurusd_spot) and not np.isnan(eurccy_spot) and eurccy_spot > 0:
            df.loc[ccy, "spot"] = eurusd_spot / eurccy_spot

        # EUR{CCY} carry (CCY-per-EUR, long CCY vs EUR): i_CCY - i_EUR
        if not np.isnan(eurccy_rate) and not np.isnan(eurusd_rate):
            eurccy_carry = eurccy_rate - eurusd_rate
            df.loc[ccy, "carry_synthetic"] = eurusd_carry + eurccy_carry
        else:
            df.loc[ccy, "carry_synthetic"] = np.nan

        # Synthetic forward points: USD{CCY} fwd outright = EURUSD fwd / EUR{CCY} fwd
        if not np.isnan(eurusd_fwd) and not np.isnan(eurccy_fwd):
            df.loc[ccy, "fwd_pts"] = eurusd_fwd + eurccy_fwd

        df.loc[ccy, "quote"] = QuoteConvention.FOREIGN_PER_USD.value

    return df


def compute_ndf_implied_yields(df: pd.DataFrame) -> pd.DataFrame:
    """For NDF pairs (KRW, TWD, IDR, BRL): derive 3M yield from forward points.

    i_implied = (F/S - 1) * (360/30) * 100  (annualized from 1M forwards)
    """
    ndf_ccys = ["KRW", "TWD", "IDR", "BRL"]
    for ccy in ndf_ccys:
        if ccy not in df.index:
            continue
        spot = df.loc[ccy, "spot"]
        fwd_pts = df.loc[ccy, "fwd_pts"]
        if not np.isnan(spot) and not np.isnan(fwd_pts) and spot > 0:
            fwd_outright = spot + fwd_pts
            df.loc[ccy, "rate"] = round(
                (fwd_outright / spot - 1.0) * (360.0 / 30.0) * 100.0, 2
            )
            df.loc[ccy, "rate_source"] = RateSource.NDF_IMPLIED.value
    return df


def compute_policy_rate_proxies(df: pd.DataFrame) -> pd.DataFrame:
    """For Frontier currencies: flag policy rate source.

    Since policy/repo rates use different Bloomberg tickers and may not
    be available via xbbg bdh, we flag the source and leave rate as NaN
    (user fetches policy rates separately or provides them manually).
    """
    frontier = ["KZT", "NGN", "EGP", "UZS"]
    for ccy in frontier:
        if ccy in df.index:
            df.loc[ccy, "rate_source"] = RateSource.POLICY_RATE.value
    return df


def load_fx_data(
    start_date: str = "2016-01-01",
    end_date: str = "2026-05-09",
    frequency: str = "daily",
) -> tuple[pd.DataFrame, dict]:
    """Main entry point: fetch, normalize, derive synthetics, return clean panel.

    Returns:
        panel_df: normalized current-snapshot DataFrame (27 rows x fields)
        raw: dict of raw DataFrames (time series preserved for factor analysis)
    """
    raw = fetch_bloomberg_data(start_date, end_date)
    panel = normalize_data(raw, frequency)
    panel = derive_cee_synthetic_usd(panel, raw)
    panel = compute_ndf_implied_yields(panel)
    panel = compute_policy_rate_proxies(panel)
    return panel, raw
