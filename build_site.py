"""
Build script that runs the quantitative engine and exports a self-contained
dark-mode HTML dashboard to docs/index.html for GitHub Pages.
"""

import os
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime

from src.curves import DiscountCurve, bootstrap_hazard_rates
from src.cds_pricer import CDSPricer
from src.bond_basis import BondPricer
from src.data_loader import generate_market_data


def compute_analytics(data: dict, issuer: str = "IG") -> dict:
    """Compute full analytics for a given issuer type."""
    rf = data["rf_zeros"]
    cds = data["ig_cds"] if issuer == "IG" else data["hy_cds"]
    bond = data["ig_bond"] if issuer == "IG" else data["hy_bond"]
    coupon = 0.01 if issuer == "IG" else 0.05  # 100 bps or 500 bps

    tenors = np.array([1.0, 3.0, 5.0, 7.0, 10.0])
    latest_rf = rf.iloc[-1].values
    latest_cds = cds.iloc[-1].values
    latest_bond = bond.iloc[-1]

    discount = DiscountCurve(tenors, latest_rf)
    survival = bootstrap_hazard_rates(tenors, latest_cds, discount, recovery=0.40)
    pricer = CDSPricer(discount, recovery=0.40)
    bond_pricer = BondPricer(discount)

    # Current 5Y metrics
    metrics_5y = pricer.price(survival, 5.0, coupon, notional=10_000_000)
    z_spread = bond_pricer.z_spread(
        latest_bond["dirty_price"], latest_bond["coupon"], 5.0
    )
    basis_info = bond_pricer.cds_bond_basis(metrics_5y["par_spread"], z_spread)

    # Key-rate CS01
    kr_cs01 = pricer.compute_key_rate_cs01(
        tenors, latest_cds, 5.0, coupon, notional=10_000_000
    )

    # Historical basis and Z-scores
    hist_basis = []
    hist_cds_5y = []
    hist_z = []
    for i in range(len(data["dates"])):
        d_rf = rf.iloc[i].values
        d_cds = cds.iloc[i].values
        d_bond = bond.iloc[i]
        try:
            disc = DiscountCurve(tenors, d_rf)
            surv = bootstrap_hazard_rates(tenors, d_cds, disc, recovery=0.40)
            m = pricer.price(surv, 5.0, coupon)
            zs = bond_pricer.z_spread(d_bond["dirty_price"], d_bond["coupon"], 5.0)
            basis = m["par_spread"] - zs
            hist_basis.append(basis)
            hist_cds_5y.append(m["par_spread"])
            hist_z.append(zs)
        except Exception:
            hist_basis.append(np.nan)
            hist_cds_5y.append(np.nan)
            hist_z.append(np.nan)

    hist_basis = pd.Series(hist_basis, index=data["dates"])
    hist_cds_5y = pd.Series(hist_cds_5y, index=data["dates"])
    hist_z = pd.Series(hist_z, index=data["dates"])

    # Rolling Z-scores
    basis_z_20 = (hist_basis - hist_basis.rolling(20).mean()) / hist_basis.rolling(20).std()
    basis_z_60 = (hist_basis - hist_basis.rolling(60).mean()) / hist_basis.rolling(60).std()

    # Curve slopes
    slope_3s5s = (cds["5Y"] - cds["3Y"]) * 10000
    slope_5s10s = (cds["10Y"] - cds["5Y"]) * 10000
    slope_3s5s_z20 = (slope_3s5s - slope_3s5s.rolling(20).mean()) / slope_3s5s.rolling(20).std()
    slope_5s10s_z20 = (slope_5s10s - slope_5s10s.rolling(20).mean()) / slope_5s10s.rolling(20).std()

    # Survival and hazard for chart
    t_grid = np.linspace(0.1, 10.0, 100)
    q_grid = [survival.survival(t) for t in t_grid]
    h_grid = [survival.hazard_at(t) for t in t_grid]

    return {
        "issuer": issuer,
        "coupon_bps": coupon * 10000,
        "metrics": metrics_5y,
        "z_spread": z_spread,
        "basis": basis_info,
        "kr_cs01": kr_cs01,
        "hist_basis": hist_basis,
        "hist_cds_5y": hist_cds_5y,
        "hist_z": hist_z,
        "basis_z_20": basis_z_20,
        "basis_z_60": basis_z_60,
        "slope_3s5s": slope_3s5s,
        "slope_5s10s": slope_5s10s,
        "slope_3s5s_z20": slope_3s5s_z20,
        "slope_5s10s_z20": slope_5s10s_z20,
        "tenors": tenors,
        "latest_cds_bps": latest_cds * 10000,
        "t_grid": t_grid,
        "q_grid": q_grid,
        "h_grid": h_grid,
        "dates": data["dates"],
    }


def build_dashboard(ig: dict, hy: dict) -> str:
    """Generate the full HTML dashboard."""
    # Use Plotly to create figures, then embed
    # For simplicity and self-containment, we build a single HTML with JS toggle

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Credit RV Engine | CDS Pricer & Basis Monitor</title>
<script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
<style>
:root {{
  --bg: #0a0e17;
  --card: #111827;
  --border: #1f2937;
  --text: #e5e7eb;
  --muted: #9ca3af;
  --accent: #3b82f6;
  --green: #10b981;
  --red: #ef4444;
  --yellow: #f59e0b;
}}
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
body {{
  font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
  background: var(--bg);
  color: var(--text);
  line-height: 1.5;
  padding: 20px;
}}
.header {{
  display: flex; justify-content: space-between; align-items: center;
  margin-bottom: 24px; padding-bottom: 16px; border-bottom: 1px solid var(--border);
}}
.header h1 {{ font-size: 1.5rem; font-weight: 600; }}
.header .credit {{ font-size: 0.85rem; color: var(--muted); }}
.header a {{ color: var(--accent); text-decoration: none; }}
.header a:hover {{ text-decoration: underline; }}
.tabs {{ display: flex; gap: 8px; margin-bottom: 20px; }}
.tab {{
  padding: 8px 20px; background: var(--card); border: 1px solid var(--border);
  border-radius: 6px; cursor: pointer; font-weight: 500;
}}
.tab.active {{ background: var(--accent); border-color: var(--accent); }}
.kpi-grid {{
  display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
  gap: 12px; margin-bottom: 24px;
}}
.kpi {{
  background: var(--card); border: 1px solid var(--border); border-radius: 8px;
  padding: 14px;
}}
.kpi .label {{ font-size: 0.75rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.5px; }}
.kpi .value {{ font-size: 1.4rem; font-weight: 600; margin-top: 4px; }}
.kpi .value.pos {{ color: var(--green); }}
.kpi .value.neg {{ color: var(--red); }}
.panel {{
  background: var(--card); border: 1px solid var(--border); border-radius: 8px;
  padding: 16px; margin-bottom: 20px;
}}
.panel h2 {{ font-size: 1rem; margin-bottom: 12px; color: var(--muted); }}
.chart {{ width: 100%; height: 380px; }}
table {{ width: 100%; border-collapse: collapse; font-size: 0.9rem; }}
th, td {{ padding: 8px 12px; text-align: right; border-bottom: 1px solid var(--border); }}
th {{ text-align: left; color: var(--muted); font-weight: 500; }}
td:first-child, th:first-child {{ text-align: left; }}
.footer {{
  margin-top: 32px; padding-top: 16px; border-top: 1px solid var(--border);
  font-size: 0.8rem; color: var(--muted); text-align: center;
}}
.footer a {{ color: var(--accent); }}
</style>
</head>
<body>
<div class="header">
  <div>
    <h1>Credit RV Engine</h1>
    <div style="font-size:0.9rem;color:var(--muted);">CDS Pricer & Relative-Value Basis Monitor</div>
  </div>
  <div class="credit">
    Built by <a href="https://www.linkedin.com/in/prakhar-gupta-5b7250372/" target="_blank">Prakhar Gupta</a>
    | <a href="https://x.com/PrakharQuant" target="_blank">@PrakharQuant</a>
    | <a href="mailto:bestofprakhar@gmail.com">bestofprakhar@gmail.com</a>
  </div>
</div>

<div class="tabs">
  <div class="tab active" onclick="switchIssuer('IG')">Investment Grade (100 bps)</div>
  <div class="tab" onclick="switchIssuer('HY')">High Yield (500 bps)</div>
</div>

<div id="content-IG" class="issuer-content">
  {render_issuer_section(ig)}
</div>
<div id="content-HY" class="issuer-content" style="display:none;">
  {render_issuer_section(hy)}
</div>

<div class="footer">
  credit-rv-engine &middot; Open-source quantitative toolkit &middot;
  <a href="https://github.com/PrakharQuant/credit-rv-engine" target="_blank">GitHub</a> &middot;
  Conventions: ACT/360 quarterly, R=40%, mid-period default approximation
</div>

<script>
function switchIssuer(type) {{
  document.querySelectorAll('.issuer-content').forEach(el => el.style.display = 'none');
  document.getElementById('content-' + type).style.display = 'block';
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  event.target.classList.add('active');
}}
</script>
</body>
</html>
"""
    return html


def render_issuer_section(d: dict) -> str:
    """Render KPI cards, charts, and table for one issuer."""
    m = d["metrics"]
    basis = d["basis"]["basis_bps"]
    basis_class = "neg" if basis < 0 else "pos"
    zscore = d["basis_z_20"].iloc[-1] if not np.isnan(d["basis_z_20"].iloc[-1]) else 0.0

    # KPI cards
    kpis = f"""
<div class="kpi-grid">
  <div class="kpi"><div class="label">5Y Par Spread</div><div class="value">{m['par_spread']:.1f} bps</div></div>
  <div class="kpi"><div class="label">Upfront Points</div><div class="value">{m['upfront_points']:.3f}%</div></div>
  <div class="kpi"><div class="label">CS01 ($/10M)</div><div class="value">{m['cs01']:,.0f}</div></div>
  <div class="kpi"><div class="label">Bond Z-Spread</div><div class="value">{d['z_spread']:.1f} bps</div></div>
  <div class="kpi"><div class="label">CDS–Bond Basis</div><div class="value {basis_class}">{basis:.1f} bps</div></div>
  <div class="kpi"><div class="label">Basis Z-Score (20D)</div><div class="value">{zscore:.2f}σ</div></div>
</div>
"""

    # Panel 1: Term structure
    fig1 = make_subplots(specs=[[{{"secondary_y": True}}]])
    fig1.add_trace(
        go.Scatter(x=d["tenors"], y=d["latest_cds_bps"], name="CDS Par Spread (bps)",
                   mode="lines+markers", line=dict(color="#3b82f6", width=2)),
        secondary_y=False,
    )
    fig1.add_trace(
        go.Scatter(x=d["t_grid"], y=d["q_grid"], name="Survival Q(t)",
                   mode="lines", line=dict(color="#10b981", width=2)),
        secondary_y=True,
    )
    fig1.add_trace(
        go.Scatter(x=d["t_grid"], y=np.array(d["h_grid"]) * 10000, name="Hazard Rate (bps)",
                   mode="lines", line=dict(color="#f59e0b", width=1, dash="dot")),
        secondary_y=False,
    )
    fig1.update_layout(
        template="plotly_dark", paper_bgcolor="#111827", plot_bgcolor="#111827",
        height=360, margin=dict(l=40, r=40, t=30, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig1.update_xaxes(title_text="Tenor (Years)")
    fig1.update_yaxes(title_text="Spread / Hazard (bps)", secondary_y=False)
    fig1.update_yaxes(title_text="Survival Probability", secondary_y=True, range=[0, 1])
    chart1 = fig1.to_html(full_html=False, include_plotlyjs=False, div_id=f"chart1-{d['issuer']}")

    # Panel 2: Basis time series
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=d["dates"], y=d["hist_cds_5y"], name="5Y CDS Spread",
                              line=dict(color="#3b82f6")))
    fig2.add_trace(go.Scatter(x=d["dates"], y=d["hist_z"], name="Bond Z-Spread",
                              line=dict(color="#f59e0b")))
    fig2.add_trace(go.Scatter(x=d["dates"], y=d["hist_basis"], name="Basis",
                              line=dict(color="#10b981"), fill="tozeroy"))
    fig2.update_layout(
        template="plotly_dark", paper_bgcolor="#111827", plot_bgcolor="#111827",
        height=360, margin=dict(l=40, r=40, t=30, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig2.update_xaxes(title_text="Date")
    fig2.update_yaxes(title_text="Spread (bps)")
    chart2 = fig2.to_html(full_html=False, include_plotlyjs=False, div_id=f"chart2-{d['issuer']}")

    # Panel 3: Z-scores
    fig3 = go.Figure()
    fig3.add_trace(go.Scatter(x=d["dates"], y=d["basis_z_20"], name="Basis Z (20D)",
                              line=dict(color="#3b82f6")))
    fig3.add_trace(go.Scatter(x=d["dates"], y=d["basis_z_60"], name="Basis Z (60D)",
                              line=dict(color="#8b5cf6")))
    fig3.add_trace(go.Scatter(x=d["dates"], y=d["slope_3s5s_z20"], name="3s5s Z (20D)",
                              line=dict(color="#f59e0b", dash="dot")))
    fig3.add_hline(y=2, line_dash="dash", line_color="#ef4444", annotation_text="+2σ")
    fig3.add_hline(y=-2, line_dash="dash", line_color="#ef4444", annotation_text="-2σ")
    fig3.update_layout(
        template="plotly_dark", paper_bgcolor="#111827", plot_bgcolor="#111827",
        height=360, margin=dict(l=40, r=40, t=30, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig3.update_xaxes(title_text="Date")
    fig3.update_yaxes(title_text="Z-Score")
    chart3 = fig3.to_html(full_html=False, include_plotlyjs=False, div_id=f"chart3-{d['issuer']}")

    # Panel 4: CS01 table
    rows = ""
    for tenor, cs01 in d["kr_cs01"].items():
        rows += f"<tr><td>{tenor:.0f}Y</td><td>{cs01:,.0f}</td></tr>"
    table = f"""
<table>
<thead><tr><th>Tenor</th><th>Key-Rate CS01 ($ per $10M)</th></tr></thead>
<tbody>{rows}</tbody>
</table>
"""

    section = f"""
{kpis}
<div class="panel">
  <h2>Panel 1 — Term Structure & Survival Curve</h2>
  {chart1}
</div>
<div class="panel">
  <h2>Panel 2 — CDS–Bond Basis Time Series</h2>
  {chart2}
</div>
<div class="panel">
  <h2>Panel 3 — Relative-Value Dislocation Monitor (Rolling Z-Scores)</h2>
  {chart3}
</div>
<div class="panel">
  <h2>Panel 4 — Sensitivity & Risk Table (Key-Rate CS01)</h2>
  {table}
</div>
"""
    return section


def main():
    print("Generating synthetic market data...")
    data = generate_market_data(n_days=252, seed=42)

    print("Computing IG analytics...")
    ig = compute_analytics(data, "IG")

    print("Computing HY analytics...")
    hy = compute_analytics(data, "HY")

    print("Building dashboard HTML...")
    html = build_dashboard(ig, hy)

    os.makedirs("docs", exist_ok=True)
    with open("docs/index.html", "w", encoding="utf-8") as f:
        f.write(html)

    print("Dashboard written to docs/index.html")
    print(f"IG 5Y Par Spread: {ig['metrics']['par_spread']:.1f} bps | Basis: {ig['basis']['basis_bps']:.1f} bps")
    print(f"HY 5Y Par Spread: {hy['metrics']['par_spread']:.1f} bps | Basis: {hy['basis']['basis_bps']:.1f} bps")


if __name__ == "__main__":
    main()
