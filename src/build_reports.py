from __future__ import annotations

import base64
import json
import subprocess
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = BASE_DIR / "outputs"
REPORTS_DIR = BASE_DIR / "reports"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def img_b64(name: str) -> str:
    return base64.b64encode((OUT_DIR / name).read_bytes()).decode("ascii")


def build_html() -> str:
    stats = json.loads((OUT_DIR / "summary_stats.json").read_text(encoding="utf-8"))
    pf = stats["portfolio"]
    cis = stats["group_confidence_intervals"]
    ol = stats["ols_listing_price"]
    ao = stats["apartment_vs_office"]
    tp = stats["temporal_2024_vs_2025"]
    ab = stats["ablation"]

    fig_ablation = img_b64("04_feature_ablation_and_r2.png")
    fig_portfolio = img_b64("08_property_portfolio_analysis.png")

    g_rows = "".join(
        f"<tr><td><strong>{name}</strong></td><td>{r['n']:,}</td>"
        f"<td>${r['mean_spend']:,.0f}</td><td>${r['median_spend']:,.0f}</td>"
        f"<td>{r['loan_pct']:.1f}% ({r['loan_count']})</td>"
        f"<td>{r['corporate_pct']:.1f}% ({r['corporate_count']})</td></tr>"
        for name, r in cis.items()
    )
    a_rows = "".join(
        f"<tr><td><strong>{r['specification']}</strong></td><td>{r['n_features']}</td>"
        f"<td>{r['silhouette']:.3f}</td><td>{r['pca_2d_var_pct']:.1f}%</td>"
        f"<td>{r['ari_vs_full_kmeans']:.4f}</td><td><strong>{r['spend_r2_pct']:.2f}%</strong></td>"
        f"<td>{r['stability_median_ari']:.3f}</td></tr>"
        for r in ab
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Executive Summary — Real Estate Buyer Segmentation</title>
<style>
  @page {{
    size: letter;
    margin: 0.38in 0.5in 0.38in 0.5in;
  }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Helvetica Neue", Arial, sans-serif;
    color: #0F172A;
    font-size: 8.3pt;
    line-height: 1.38;
    margin: 0;
  }}
  .banner {{
    border-bottom: 2.5px solid #2563EB;
    padding-bottom: 8pt;
    margin-bottom: 11pt;
  }}
  .eyebrow {{
    font-size: 7.4pt;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #2563EB;
    margin: 0 0 3pt 0;
  }}
  h1 {{
    font-size: 17pt;
    font-weight: 800;
    margin: 0 0 3pt 0;
    letter-spacing: -0.02em;
    color: #0F172A;
  }}
  .meta {{
    font-size: 8.2pt;
    color: #475569;
    margin: 0;
  }}
  .kpi-row {{
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 7pt;
    margin: 10pt 0 11pt 0;
  }}
  .kpi {{
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-top: 2.5px solid #2563EB;
    border-radius: 5px;
    padding: 6.5pt 8pt;
  }}
  .kpi.teal {{ border-top-color: #0D9488; }}
  .kpi.amber {{ border-top-color: #D97706; }}
  .kpi strong {{
    display: block;
    font-size: 12.2pt;
    font-weight: 800;
    color: #0F172A;
  }}
  .kpi span {{
    font-size: 7pt;
    color: #475569;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    font-weight: 600;
  }}
  h2 {{
    font-size: 10.6pt;
    font-weight: 750;
    color: #0F172A;
    margin: 11pt 0 4.5pt 0;
    border-bottom: 1px solid #E2E8F0;
    padding-bottom: 2.5pt;
    page-break-after: avoid;
  }}
  p {{
    margin: 0 0 6pt 0;
  }}
  ul {{
    margin: 3pt 0 7pt 0;
    padding-left: 15pt;
  }}
  li {{
    margin-bottom: 2.8pt;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 8pt;
    margin: 5pt 0 8pt 0;
    page-break-inside: avoid;
  }}
  th {{
    background: #0F172A;
    color: #FFFFFF;
    text-align: left;
    padding: 4.5pt 6pt;
    font-weight: 600;
  }}
  td {{
    padding: 4pt 6pt;
    border-bottom: 1px solid #E2E8F0;
  }}
  tr:nth-child(even) td {{
    background: #F8FAFC;
  }}
  .fig {{
    margin: 5pt 0 6pt 0;
    page-break-inside: avoid;
    text-align: center;
  }}
  .fig img {{
    width: 92%;
    height: auto;
    display: block;
    margin: 0 auto;
    border: 1px solid #E2E8F0;
    border-radius: 4px;
  }}
  .fig .cap {{
    text-align: left;
  }}
  .cap {{
    font-size: 7.5pt;
    color: #475569;
    margin-top: 2.5pt;
  }}
  .callout {{
    background: #EFF6FF;
    border-left: 3px solid #2563EB;
    padding: 6.5pt 9pt;
    border-radius: 3px;
    font-size: 8.3pt;
    margin: 7pt 0 9pt 0;
  }}
  .page-break {{
    page-break-before: always;
  }}
</style>
</head>
<body>

<div class="banner">
  <p class="eyebrow">Executive Summary &nbsp;&middot;&nbsp; Stakeholder Brief</p>
  <h1>Real Estate Buyer Segmentation &amp; Portfolio Audit</h1>
  <p class="meta">Aryan Desai &nbsp;&middot;&nbsp; Unified Mentor Data Science Internship (Parcl Co. Limited) &nbsp;&middot;&nbsp; 10,000 Listings &middot; 2,000 Buyers &middot; 2024–2025</p>
</div>

<div class="kpi-row">
  <div class="kpi"><strong>${pf['total_sales_volume_usd']/1e9:.2f}B</strong><span>Sold Volume</span></div>
  <div class="kpi teal"><strong>{pf['sell_through_pct']:.1f}%</strong><span>Sell-Through ({pf['sold_units']:,} Sold)</span></div>
  <div class="kpi"><strong>{pf['unique_buyers']:,}</strong><span>Unique Buyers</span></div>
  <div class="kpi amber"><strong>0.28%</strong><span>Full Model Spend R&sup2;</span></div>
  <div class="kpi teal"><strong>58.99%</strong><span>Purchase-Only Spend R&sup2;</span></div>
</div>

<h2>Key Findings in Plain Language</h2>
<ul>
  <li><strong>The original four buyer groups reflect geography, not spending power.</strong> Every country lands in exactly one cluster (Cram&eacute;r&rsquo;s V = 1.000). Across those four groups, average spend, unit counts, office mix, financing, age, and satisfaction show no statistically significant differences (all p &ge; 0.104).</li>
  <li><strong>Legacy persona labels overstate the data.</strong> The Mexico group (n = 40) contains only 3 registered companies (7.5%), yet was previously labeled &ldquo;Corporate Buyers.&rdquo; Its 40.0% loan rate reflects 16 buyers (95% CI: 26.4%–55.4%).</li>
  <li><strong>Removing geography transforms segment usefulness.</strong> Fitting K-Means on the five purchase measures alone yields nearly identical resampling stability (median ARI 0.984 vs. 0.937), boosts PCA clarity from 19.9% to 79.0%, and lifts spend variance explained from 0.28% to 58.99%.</li>
  <li><strong>A date-parsing bug distorted monthly timelines.</strong> All 24 raw listing dates use <code>MM-DD-YYYY</code> monthly stamps (Jan 2024–Dec 2025). Legacy day-first parsing compressed them into Jan 1–12 of each year. After correction, pricing is stable year-over-year (2024 mean ${tp['mean_price_2024']:,.0f} vs. 2025 ${tp['mean_price_2025']:,.0f}, p = 0.695).</li>
  <li><strong>Size and asset class drive unit pricing.</strong> An OLS model explains 92.4% of listing price variation: floor area accounts for 91.4%, and commercial offices command a +${ol['office_premium_usd']:,.0f} premium over comparable apartments (mean ${ao['office_mean_ppsf']:.0f} vs. ${ao['apartment_mean_ppsf']:.0f}/sqft, p &lt; 0.0001).</li>
</ul>

<div class="callout">
  <strong>Bottom Line for Leadership:</strong> Keep geographic reporting separate from behavioral clustering. Use purchase-only segments to differentiate high-volume versus low-volume buyers, and report country origin alongside them as a transparent descriptive column.
</div>

<h2>Original Four-Group Summary (Full 33-Feature Model)</h2>
<table>
  <thead>
    <tr><th>Group (Country Composition)</th><th>Buyers</th><th>Mean Spend</th><th>Median Spend</th><th>Loan Applied (n)</th><th>Corporate (n)</th></tr>
  </thead>
  <tbody>
    {g_rows}
  </tbody>
</table>

<div class="fig">
  <img src="data:image/png;base64,{fig_ablation}" alt="Feature ablation chart">
  <div class="cap">Figure 1. Removing geographic indicators drops agreement with the original model to chance (ARI &approx; 0) while raising in-sample spend R&sup2; from 0.28% to 58.99%.</div>
</div>

<div class="page-break"></div>

<h2>Feature-Set Comparison (K-Means, K = 4)</h2>
<table>
  <thead>
    <tr><th>Specification</th><th>Inputs</th><th>Silhouette</th><th>PCA 2D Var.</th><th>ARI vs. Full</th><th>Spend R&sup2;</th><th>Stability ARI</th></tr>
  </thead>
  <tbody>
    {a_rows}
  </tbody>
</table>

<h2>Property Portfolio Snapshot (20 Towers, 10,000 Units)</h2>
<div class="fig">
  <img src="data:image/png;base64,{fig_portfolio}" alt="Property portfolio analysis">
  <div class="cap">Figure 2. Sell-through ranges from 68.5% to 80.0% across towers; average price per square foot sits tightly between $300 and $305 across all 20 towers.</div>
</div>

<h2>Recommended Action Plan</h2>
<table>
  <thead>
    <tr><th>Priority</th><th>Action</th><th>Evidence &amp; Expected Benefit</th></tr>
  </thead>
  <tbody>
    <tr><td><strong>1. Immediate</strong></td><td>Separate behavioral segmentation from geography</td><td>Cluster on 5 purchase metrics (or 13 non-geographic features); cross-tabulate country afterward. Raises spend R&sup2; to 39.6%–59.0%.</td></tr>
    <tr><td><strong>2. Immediate</strong></td><td>Fix ingestion date format to <code>%m-%d-%Y</code></td><td>Prevents 24 monthly cohorts from collapsing into Jan 1–12 artifacts during reporting and forecasting.</td></tr>
    <tr><td><strong>3. Governance</strong></td><td>Retire unsupported persona names &amp; protect PII</td><td>Replace &ldquo;Corporate Buyers&rdquo; / &ldquo;First-Time Buyers&rdquo; with factual descriptors; exclude names and birth dates from analytics outputs.</td></tr>
    <tr><td><strong>4. Analytics</strong></td><td>Report confidence intervals for small cohorts</td><td>Flag small groups (e.g., Mexico n = 40) where one buyer shifts percentages by 2.5 points to avoid noisy decisions.</td></tr>
    <tr><td><strong>5. Next Phase</strong></td><td>Collect ownership history, CAC &amp; realized returns</td><td>Enables true investment-persona modeling, out-of-sample cohort testing, and causal marketing lift measurement.</td></tr>
  </tbody>
</table>

<h2>Reproducible Deliverables in This Repository</h2>
<ul>
  <li><strong>Interactive Dashboard:</strong> <code>dashboard.py</code> (6-tab Streamlit app with live feature-set switcher, K = 2–8, ablation &amp; stability charts, choropleth, tower diagnostics, and CSV exports).</li>
  <li><strong>Academic Research Paper:</strong> <code>Real_Estate_Buyer_Segmentation_Paper.pdf</code> and editable <code>.docx</code>.</li>
  <li><strong>Data &amp; Audit Outputs:</strong> <code>data/</code> (14 clean CSV tables including raw inputs) and <code>outputs/</code> (9 high-DPI figures, 4 monochrome paper figures, <code>data_audit.json</code>, and <code>summary_stats.json</code>).</li>
</ul>

</body>
</html>
"""


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    html_path = BASE_DIR / "_exec_summary.tmp.html"
    pdf_path = REPORTS_DIR / "Executive_Summary.pdf"
    docx_path = REPORTS_DIR / "Executive_Summary.docx"

    html_path.write_text(build_html(), encoding="utf-8")
    try:
        subprocess.run(
            [
                CHROME,
                "--headless=new",
                "--disable-gpu",
                "--no-sandbox",
                "--no-pdf-header-footer",
                f"--print-to-pdf={pdf_path}",
                html_path.as_uri(),
            ],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        subprocess.run(
            [
                "pandoc",
                html_path.name,
                "-o",
                str(docx_path),
                "--from=html",
                "--to=docx",
                "--standalone",
            ],
            cwd=str(BASE_DIR),
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    finally:
        if html_path.exists():
            html_path.unlink()

    print(
        f"Saved {pdf_path.name} ({pdf_path.stat().st_size // 1024} KB) and "
        f"{docx_path.name} ({docx_path.stat().st_size // 1024} KB)"
    )


if __name__ == "__main__":
    main()
