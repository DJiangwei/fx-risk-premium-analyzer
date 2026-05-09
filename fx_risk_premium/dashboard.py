"""4-panel HTML dashboard for FX risk premium visualization.

Panels:
  1. Carry Rankings — horizontal bar chart sorted by carry, grouped DM/EM/Frontier
  2. Variance Risk Premium — IV vs RV scatter with 45° line
  3. Dollar Factor — DOL time series + currency beta table
  4. Cross-Sectional Fit — actual vs fitted excess return scatter

Uses Chart.js from CDN (single <script> tag), no other dependencies.
"""

from pathlib import Path
from datetime import datetime

import pandas as pd
import numpy as np


def build_dashboard(
    carry_ranking: pd.DataFrame,
    vrp_df: pd.DataFrame,
    factors_df: pd.DataFrame,
    dol_series: "pd.Series | None" = None,
    output_dir: str = "output",
) -> str:
    """Generate HTML dashboard and return the file path."""
    date_str = datetime.now().strftime("%Y%m%d")

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>FX Risk Premium Dashboard — {date_str}</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js">
</script>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', system-ui, sans-serif;
    background: #0d1117; color: #c9d1d9; padding: 20px;
  }}
  h1 {{ text-align: center; color: #58a6ff; margin-bottom: 24px; font-size: 22px; }}
  .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 20px;
           max-width: 1400px; margin: 0 auto; }}
  .panel {{
    background: #161b22; border: 1px solid #30363d; border-radius: 8px;
    padding: 16px;
  }}
  .panel h2 {{
    font-size: 14px; color: #8b949e; margin-bottom: 12px;
    text-transform: uppercase; letter-spacing: 0.5px;
  }}
  .panel.full {{ grid-column: 1 / -1; }}
  canvas {{ width: 100%; max-height: 360px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 11px; margin-top: 10px; }}
  th, td {{ padding: 4px 8px; text-align: right; border-bottom: 1px solid #21262d; }}
  th {{ color: #8b949e; font-weight: 500; background: #161b22; }}
  td:first-child, th:first-child {{ text-align: left; }}
  .dm {{ color: #58a6ff; }} .em {{ color: #d29922; }} .frontier {{ color: #f85149; }}
  .positive {{ color: #3fb950; }} .negative {{ color: #f85149; }}
  .legend {{ display: flex; gap: 16px; margin-bottom: 10px; font-size: 11px; }}
  .legend span {{ display: inline-block; width: 10px; height: 10px;
                  border-radius: 50%; margin-right: 4px; }}
  .metric-row {{
    display: flex; gap: 24px; margin: 8px 0; font-size: 12px;
  }}
  .metric {{ color: #8b949e; }}
  .metric strong {{ color: #c9d1d9; }}
</style>
</head>
<body>
<h1>FX Risk Premium Dashboard — {date_str}</h1>
<div class="grid">

<!-- Panel 1: Carry Rankings -->
<div class="panel full">
  <h2>Carry Rankings (annualized %)</h2>
  <div class="legend">
    <span style="background:#58a6ff;"></span> DM
    <span style="background:#d29922;"></span> EM
    <span style="background:#f85149;"></span> Frontier
  </div>
  <div style="height:420px;"><canvas id="carryChart"></canvas></div>
  {_build_carry_table(carry_ranking)}
</div>

<!-- Panel 2: Variance Risk Premium -->
<div class="panel">
  <h2>Variance Risk Premium — IV vs Realized Vol</h2>
  <div class="legend">
    <span style="background:#58a6ff;"></span> DM
    <span style="background:#d29922;"></span> EM
    <span style="background:#f85149;"></span> Frontier
  </div>
  <canvas id="vrpChart" style="max-height:320px;"></canvas>
  {_build_vrp_table(vrp_df)}
</div>

<!-- Panel 3: Dollar Factor -->
<div class="panel">
  <h2>Dollar Factor &amp; Currency Betas</h2>
  <canvas id="dolChart" style="max-height:280px;"></canvas>
  {_build_factor_table(factors_df)}
</div>

<!-- Panel 4: Cross-Sectional Fit -->
<div class="panel full">
  <h2>Cross-Sectional Fit — Actual vs Fitted Excess Return</h2>
  <canvas id="crossSectionChart" style="max-height:320px;"></canvas>
  <div class="metric-row">
    <div class="metric">DOL λ: <strong>{_lambda_str(factors_df, 'dol_beta')}</strong></div>
    <div class="metric">HML λ: <strong>{_lambda_str(factors_df, 'hml_beta')}</strong></div>
    <div class="metric">R²: <strong>{_r2_str(factors_df)}</strong></div>
  </div>
</div>

</div>

<script>
{_build_carry_chart_js(carry_ranking)}
{_build_vrp_chart_js(vrp_df)}
{_build_dol_chart_js(dol_series)}
{_build_cross_section_chart_js(factors_df)}
</script>
</body>
</html>"""

    path = Path(output_dir) / f"fx_dashboard_{date_str}.html"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html)
    return str(path)


def _build_carry_table(df: pd.DataFrame) -> str:
    """Build HTML table for carry rankings."""
    if df is None or df.empty:
        return '<p style="color:#8b949e;font-size:12px;">No carry data available</p>'

    rows = ""
    for _, r in df.head(27).iterrows():
        ccy = str(r.get("ccy", ""))
        group = str(r.get("group", "")).lower()
        carry = r.get("carry", np.nan)
        zscore = r.get("carry_zscore", np.nan)
        percentile = r.get("carry_percentile", np.nan)
        sharpe = r.get("carry_sharpe", np.nan)
        rank = r.get("rank", "")

        carry_s = f"{carry:.2f}%" if not np.isnan(carry) else "—"
        z_s = f"{zscore:.2f}" if not np.isnan(zscore) else "—"
        p_s = f"{percentile:.0f}" if not np.isnan(percentile) else "—"
        sh_s = f"{sharpe:.2f}" if not np.isnan(sharpe) else "—"
        cls = "positive" if carry > 0 else "negative" if carry < 0 else ""

        rows += (f'<tr><td>{rank}</td><td class="{group}">{ccy}</td>'
                 f'<td class="{cls}">{carry_s}</td>'
                 f'<td>{z_s}</td><td>{p_s}</td><td>{sh_s}</td></tr>\n')

    return f"""<table>
  <thead><tr><th>#</th><th>CCY</th><th>Carry</th><th>Z</th><th>%ile</th><th>Sharpe</th></tr></thead>
  <tbody>{rows}</tbody></table>"""


def _build_vrp_table(df: pd.DataFrame) -> str:
    """Build compact VRP summary table."""
    if df is None or df.empty:
        return ""

    avail = df.dropna(subset=["vrp_vol_pts"])
    if avail.empty:
        return '<p style="color:#8b949e;font-size:11px;">No vol data available</p>'

    top = avail.nlargest(5, "vrp_vol_pts")
    bottom = avail.nsmallest(5, "vrp_vol_pts")

    rows = '<tr><td colspan="3" style="color:#8b949e;">Top 5 VRP</td></tr>'
    for ccy, r in top.iterrows():
        rows += (f'<tr><td>{ccy}</td>'
                 f'<td class="positive">{r["vrp_vol_pts"]:.1f} pts</td>'
                 f'<td>IV {r["implied_vol_pct"]:.1f}% / RV {r["realized_vol_pct"]:.1f}%</td></tr>')
    rows += '<tr><td colspan="3" style="color:#8b949e;">Bottom 5 VRP</td></tr>'
    for ccy, r in bottom.iterrows():
        cls = "positive" if r["vrp_vol_pts"] > 0 else "negative"
        rows += (f'<tr><td>{ccy}</td>'
                 f'<td class="{cls}">{r["vrp_vol_pts"]:.1f} pts</td>'
                 f'<td>IV {r["implied_vol_pct"]:.1f}% / RV {r["realized_vol_pct"]:.1f}%</td></tr>')

    return f'<table><tbody>{rows}</tbody></table>'


def _build_factor_table(df: pd.DataFrame) -> str:
    """Build HTML table for dollar/carry betas, sorted by |dol_beta|."""
    if df is None or df.empty or "dol_beta" not in df.columns:
        return ""

    sdf = df.dropna(subset=["dol_beta"])
    sdf = sdf.reindex(sdf["dol_beta"].abs().sort_values(ascending=False).index).head(15)

    rows = ""
    for ccy, r in sdf.iterrows():
        dol_b = r.get("dol_beta", np.nan)
        hml_b = r.get("hml_beta", np.nan)
        rows += (f'<tr><td>{ccy}</td>'
                 f'<td>{dol_b:.3f}</td><td>{hml_b:.3f}</td></tr>\n')

    return f"""<table>
  <thead><tr><th>CCY</th><th>DOL Beta</th><th>HML Beta</th></tr></thead>
  <tbody>{rows}</tbody></table>"""


def _lambda_str(df: pd.DataFrame, col: str) -> str:
    if df is None or df.empty or "dol_beta" not in df.columns:
        return "—"
    # lambda is same for all rows (cross-sectional regression output)
    lam = df.get("lambda_dol" if "dol" in col else "lambda_hml", [np.nan])
    val = lam.iloc[0] if hasattr(lam, "iloc") else lam
    return f"{val:.4f}" if not np.isnan(val) else "—"


def _r2_str(df: pd.DataFrame) -> str:
    if df is None or df.empty:
        return "—"
    r2 = df.get("r_squared_cs", [np.nan])
    val = r2.iloc[0] if hasattr(r2, "iloc") else r2
    return f"{val:.3f}" if not np.isnan(val) else "—"


def _build_carry_chart_js(df: pd.DataFrame) -> str:
    """Chart.js horizontal bar config for carry rankings."""
    if df is None or df.empty:
        return ""

    labels = df["ccy"].tolist()
    values = [float(v) if not np.isnan(v) else None for v in df["carry"].tolist()]
    colors = _chart_colors(df)

    return f"""
new Chart(document.getElementById('carryChart'), {{
  type: 'bar',
  data: {{
    labels: {labels},
    datasets: [{{
      data: {values},
      backgroundColor: {colors},
      borderWidth: 0,
      borderRadius: 2,
    }}]
  }},
  options: {{
    indexAxis: 'y',
    responsive: true,
    maintainAspectRatio: false,
    plugins: {{ legend: {{ display: false }}, tooltip: {{ callbacks: {{ label: ctx => ctx.raw.toFixed(2) + '%' }} }} }},
    scales: {{
      x: {{ grid: {{ color: '#21262d' }}, ticks: {{ color: '#8b949e', callback: v => v + '%' }} }},
      y: {{ grid: {{ display: false }}, ticks: {{ color: '#c9d1d9', font: {{ size: 10 }} }} }}
    }}
  }}
}});
"""


def _build_vrp_chart_js(df: pd.DataFrame) -> str:
    """IV vs RV scatter with 45-degree line."""
    if df is None or df.empty:
        return ""

    points = []
    for _, r in df.iterrows():
        iv = r.get("implied_vol_pct", np.nan)
        rv = r.get("realized_vol_pct", np.nan)
        tier = r.get("tier", 3)
        if not np.isnan(iv) and not np.isnan(rv) and tier != 3:
            points.append(f"{{x: {rv:.2f}, y: {iv:.2f}}}")

    if not points:
        return ""

    max_val = max(df["implied_vol_pct"].max(), df["realized_vol_pct"].max()) * 1.15

    return f"""
new Chart(document.getElementById('vrpChart'), {{
  type: 'scatter',
  data: {{
    datasets: [{{
      label: 'Currencies',
      data: [{','.join(points)}],
      backgroundColor: '#58a6ff',
      pointRadius: 4,
      pointHoverRadius: 6,
    }},
    {{
      type: 'line',
      data: [{{x: 0, y: 0}}, {{x: {max_val}, y: {max_val}}}],
      borderColor: '#30363d',
      borderDash: [4, 4],
      pointRadius: 0,
      fill: false,
      label: 'IV = RV',
    }}]
  }},
  options: {{
    responsive: true,
    maintainAspectRatio: true,
    plugins: {{ legend: {{ display: false }} }},
    scales: {{
      x: {{ title: {{ text: 'Realized Vol %', display: true, color: '#8b949e' }},
           grid: {{ color: '#21262d' }}, ticks: {{ color: '#8b949e' }} }},
      y: {{ title: {{ text: 'Implied Vol %', display: true, color: '#8b949e' }},
           grid: {{ color: '#21262d' }}, ticks: {{ color: '#8b949e' }} }}
    }}
  }}
}});
"""


def _build_dol_chart_js(dol: "pd.Series | None") -> str:
    """DOL factor time series line chart."""
    if dol is None or len(dol) == 0:
        return ""

    n = min(len(dol), 252)
    labels = dol.index.strftime("%Y-%m-%d").tolist()[-n:]
    values = [float(v) if not np.isnan(v) else None for v in dol.values[-n:]]

    return f"""
new Chart(document.getElementById('dolChart'), {{
  type: 'line',
  data: {{
    labels: {labels},
    datasets: [{{
      data: {values},
      borderColor: '#58a6ff',
      borderWidth: 1.5,
      pointRadius: 0,
      fill: false,
      tension: 0.1,
    }}]
  }},
  options: {{
    responsive: true,
    maintainAspectRatio: true,
    plugins: {{ legend: {{ display: false }} }},
    scales: {{
      x: {{ grid: {{ color: '#21262d' }}, ticks: {{ color: '#8b949e', maxTicksLimit: 8 }} }},
      y: {{ grid: {{ color: '#21262d' }}, ticks: {{ color: '#8b949e' }} }}
    }}
  }}
}});
"""


def _build_cross_section_chart_js(df: pd.DataFrame) -> str:
    """Actual vs fitted excess return scatter with 45-degree line."""
    if df is None or df.empty or "fitted_rp" not in df.columns:
        return ""

    points = []
    for ccy, r in df.iterrows():
        actual = r.get("mean_excess_return", np.nan)
        fitted = r.get("fitted_rp", np.nan)
        if not np.isnan(actual) and not np.isnan(fitted):
            points.append(f"{{x: {fitted:.2f}, y: {actual:.2f}}}")

    if not points:
        return ""

    vals = df["mean_excess_return"].dropna()
    mx = max(abs(vals.min()), abs(vals.max())) * 1.3

    return f"""
new Chart(document.getElementById('crossSectionChart'), {{
  type: 'scatter',
  data: {{
    datasets: [{{
      label: 'Currencies',
      data: [{','.join(points)}],
      backgroundColor: '#d29922',
      pointRadius: 5,
      pointHoverRadius: 7,
    }},
    {{
      type: 'line',
      data: [{{x: {-mx}, y: {-mx}}}, {{x: {mx}, y: {mx}}}],
      borderColor: '#30363d',
      borderDash: [4, 4],
      pointRadius: 0,
      fill: false,
      label: 'Perfect fit',
    }}]
  }},
  options: {{
    responsive: true,
    maintainAspectRatio: true,
    plugins: {{ legend: {{ display: false }} }},
    scales: {{
      x: {{ title: {{ text: 'Fitted RP (ann. %)', display: true, color: '#8b949e' }},
           grid: {{ color: '#21262d' }}, ticks: {{ color: '#8b949e' }} }},
      y: {{ title: {{ text: 'Actual Mean Excess Return (ann. %)', display: true, color: '#8b949e' }},
           grid: {{ color: '#21262d' }}, ticks: {{ color: '#8b949e' }} }}
    }}
  }}
}});
"""


def _chart_colors(df: pd.DataFrame) -> list[str]:
    """Map each currency's group to a chart color."""
    color_map = {"DM": "#58a6ff", "EM": "#d29922", "Frontier": "#f85149"}
    return [color_map.get(str(g), "#8b949e") for g in df.get("group", [])]
