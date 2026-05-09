"""FX Risk Premium Analyzer — CLI entry point.

Usage:
    python -m fx_risk_premium.main --frequency daily --output both
    python -m fx_risk_premium.main --frequency weekly --output csv
    python -m fx_risk_premium.main --frequency both --output dashboard
"""

import argparse
from datetime import datetime
from pathlib import Path

import pandas as pd
import numpy as np

from .data import load_fx_data, CURRENCIES, Group, DataTier
from .carry import compute_carry, compute_carry_statistics, compute_forward_bias, build_carry_ranking
from .variance_rp import compute_variance_rp
from .dollar_factor import build_excess_return_panel, extract_dollar_factor, build_hml_fx, cross_sectional_regression
from .dashboard import build_dashboard


def main() -> None:
    parser = argparse.ArgumentParser(
        description="FX Risk Premium Analyzer — Carry, VRP, Dollar Factor"
    )
    parser.add_argument(
        "--frequency", choices=["daily", "weekly", "both"],
        default="weekly", help="Data frequency (default: weekly)"
    )
    parser.add_argument(
        "--output", choices=["csv", "dashboard", "both"],
        default="both", help="Output format (default: both)"
    )
    parser.add_argument("--start", default="2016-01-01", help="Start date YYYY-MM-DD")
    parser.add_argument("--end", default=None, help="End date (default: today)")
    parser.add_argument("--output-dir", default="output", help="Output directory")
    args = parser.parse_args()

    end_date = args.end or datetime.now().strftime("%Y-%m-%d")
    frequencies = ["daily", "weekly"] if args.frequency == "both" else [args.frequency]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for freq in frequencies:
        print(f"\n{'=' * 60}")
        print(f"  FX Risk Premium Analyzer — {freq.upper()}")
        print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M')}")
        print(f"{'=' * 60}")

        # ── Step 1: Fetch and normalize data ──
        print("\n[1/5] Fetching Bloomberg data...")
        panel, raw = load_fx_data(args.start, end_date, freq)
        print(f"  Loaded {len(panel)} currencies")
        _print_group_summary(panel)

        # ── Step 2: Carry & Forward Bias ──
        print("\n[2/5] Computing carry & forward bias...")
        carry_df = compute_carry(panel)
        carry_df = compute_carry_statistics(carry_df, raw["spot"], raw["rates"])
        fwd_bias_df = compute_forward_bias(panel, raw["spot"], raw["forwards"])
        carry_ranking = build_carry_ranking(carry_df)

        top3 = carry_ranking.head(3)
        bot3 = carry_ranking.tail(3)
        print("  Top 3 carry:")
        for _, r in top3.iterrows():
            print(f"    {r['ccy']:4s}  {r['carry']:+.2f}%  (z={r.get('carry_zscore', '—')})")
        print("  Bottom 3 carry:")
        for _, r in bot3.iterrows():
            print(f"    {r['ccy']:4s}  {r['carry']:+.2f}%  (z={r.get('carry_zscore', '—')})")

        # ── Step 3: Variance Risk Premium ──
        print("\n[3/5] Computing variance risk premium...")
        vrp_df = compute_variance_rp(panel, raw["spot"], raw["vol"])
        vrp_avail = vrp_df.dropna(subset=["vrp_vol_pts"])
        if not vrp_avail.empty:
            avg_vrp = vrp_avail["vrp_vol_pts"].mean()
            print(f"  Average VRP: {avg_vrp:+.1f} vol pts ({len(vrp_avail)} currencies with vol data)")
        else:
            print("  No vol data available")

        # ── Step 4: Dollar Factor & Cross-Section ──
        print("\n[4/5] Extracting dollar factor & cross-sectional regression...")
        excess_rets = build_excess_return_panel(raw["spot"], carry_df, freq)

        if not excess_rets.empty and excess_rets.shape[1] >= 3:
            dol, loadings, var_explained = extract_dollar_factor(excess_rets)
            hml = build_hml_fx(excess_rets, carry_df["carry"])
            factors_df = cross_sectional_regression(excess_rets, dol, hml)

            print(f"  DOL first PC: {var_explained:.1%} of cross-sectional variance")
            r2_val = factors_df["r_squared_cs"].iloc[0] if not factors_df.empty else np.nan
            print(f"  Cross-sectional R²: {r2_val:.4f}" if not np.isnan(r2_val) else "  Cross-sectional R²: N/A")
        else:
            print("  Warning: insufficient data for factor analysis")
            dol = pd.Series(dtype=float)
            factors_df = pd.DataFrame()
            var_explained = 0.0

        # ── Step 5: Export ──
        date_str = datetime.now().strftime("%Y%m%d")

        if args.output in ("csv", "both"):
            print(f"\n[5/5] Exporting CSVs...")

            # Merge carry + forward bias into one table
            carry_export = carry_ranking.merge(
                fwd_bias_df, left_on="ccy", right_index=True, how="left"
            )
            carry_path = output_dir / f"fx_carry_{freq}_{date_str}.csv"
            carry_export.to_csv(carry_path, index=False)
            print(f"  → {carry_path}")

            vrp_path = output_dir / f"fx_vrp_{freq}_{date_str}.csv"
            vrp_df.to_csv(vrp_path)
            print(f"  → {vrp_path}")

            if not factors_df.empty:
                factors_path = output_dir / f"fx_factors_{freq}_{date_str}.csv"
                factors_df.to_csv(factors_path)
                print(f"  → {factors_path}")

            dq_path = output_dir / f"fx_data_quality_{freq}_{date_str}.csv"
            _export_data_quality(panel, dq_path)
            print(f"  → {dq_path}")

        if args.output in ("dashboard", "both"):
            print(f"\n[5/5] Generating dashboard...")
            dash_path = build_dashboard(
                carry_ranking, vrp_df, factors_df, dol, str(output_dir)
            )
            print(f"  → {dash_path}")

    print(f"\n{'=' * 60}")
    print(f"  Analysis complete.")
    print(f"{'=' * 60}\n")


def _print_group_summary(panel: pd.DataFrame) -> None:
    """Print a compact group-by-tier summary."""
    if "group" not in panel.columns:
        return
    for g in [Group.DM.value, Group.EM.value, Group.FRONTIER.value]:
        subset = panel[panel["group"] == g]
        if subset.empty:
            continue
        tier1 = len(subset[subset["tier"] == DataTier.TIER_1.value])
        tier2 = len(subset[subset["tier"] == DataTier.TIER_2.value])
        tier3 = len(subset[subset["tier"] == DataTier.TIER_3.value])
        parts = []
        if tier1:
            parts.append(f"T1={tier1}")
        if tier2:
            parts.append(f"T2={tier2}")
        if tier3:
            parts.append(f"T3={tier3}")
        print(f"  {g:10s} {len(subset)} ccys  ({', '.join(parts)})")


def _export_data_quality(panel: pd.DataFrame, path: Path) -> None:
    """Export data quality report with ticker-level detail."""
    q_cols = ["group", "tier", "rate_source", "quote",
              "spot_ticker", "rate_ticker", "vol_ticker", "fwd_ticker"]
    available = [c for c in q_cols if c in panel.columns]
    panel[available].to_csv(path)


if __name__ == "__main__":
    main()
