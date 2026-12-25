from __future__ import annotations

import base64
import json
import subprocess
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUT_DIR = BASE_DIR / "outputs"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def img_b64(name: str) -> str:
    return base64.b64encode((OUT_DIR / name).read_bytes()).decode("ascii")


def fmt_p(p: float) -> str:
    if p < 1e-4:
        return "&lt; 0.0001"
    return f"{p:.4f}"


def build_html() -> str:
    audit = json.loads((OUT_DIR / "data_audit.json").read_text(encoding="utf-8"))
    stats = json.loads((OUT_DIR / "summary_stats.json").read_text(encoding="utf-8"))
    extra = json.loads((OUT_DIR / "paper_extra_stats.json").read_text(encoding="utf-8"))
    model_comp = pd.read_csv(DATA_DIR / "model_comparison.csv")
    ablation = pd.read_csv(DATA_DIR / "feature_ablation_metrics.csv")

    fig1 = img_b64("paper_bw_fig1_model_selection.png")
    fig2 = img_b64("paper_bw_fig2_spend_iqr.png")
    fig3 = img_b64("paper_bw_fig3_ablation_stability.png")
    fig4 = img_b64("paper_bw_fig4_pca_comparison.png")

    t1_rows = []
    for ck in range(2, 9):
        km = model_comp[(model_comp["k"] == ck) & (model_comp["algorithm"] == "K-Means")].iloc[0]
        wd = model_comp[(model_comp["k"] == ck) & (model_comp["algorithm"] == "Ward")].iloc[0]
        cls = ' class="alt"' if ck % 2 == 1 else ""
        t1_rows.append(
            f"<tr{cls}><td>{ck}</td><td>{km['silhouette']:.3f}</td><td>{wd['silhouette']:.3f}</td>"
            f"<td>{km['davies_bouldin']:.3f}</td><td>{wd['davies_bouldin']:.3f}</td>"
            f"<td>{km['inertia']:,.0f}</td></tr>"
        )

    cis = stats["group_confidence_intervals"]
    t2_rows = []
    for idx, (label, row) in enumerate(cis.items()):
        cls = ' class="alt"' if idx % 2 == 1 else ""
        t2_rows.append(
            f"<tr{cls}><td>{label}</td><td>{row['n']:,}</td>"
            f"<td>${row['mean_spend']:,.0f}</td>"
            f"<td>${row['median_spend']:,.0f}</td>"
            f"<td>[{row['median_spend_ci95'][0]/1e6:.2f}M, {row['median_spend_ci95'][1]/1e6:.2f}M]</td>"
            f"<td>{row['loan_pct']:.1f}% ({row['loan_count']})</td>"
            f"<td>{row['corporate_count']} ({row['corporate_pct']:.1f}%)</td></tr>"
        )

    ht = stats["group_hypothesis_tests"]
    ct = stats["group_categorical_tests"]
    t3_rows = []
    num_items = [
        ("Total spend (USD)", "total_investment"),
        ("Mean unit price (USD)", "avg_price_per_unit"),
        ("Units purchased", "units_purchased"),
        ("Mean floor area (sqft)", "avg_sqft"),
        ("Office ratio", "office_ratio"),
        ("Buyer age (years)", "age"),
        ("Satisfaction (1–5)", "satisfaction_score"),
    ]
    for i, (label, key) in enumerate(num_items):
        r = ht[key]
        cls = ' class="alt"' if i % 2 == 1 else ""
        t3_rows.append(
            f"<tr{cls}><td>{label}</td><td>F = {r['anova_f']:.3f}</td><td>{fmt_p(r['anova_p'])}</td>"
            f"<td>H = {r['kruskal_h']:.3f}</td><td>{fmt_p(r['kruskal_p'])}</td><td>{r['eta_sq']*100:.2f}%</td></tr>"
        )

    cat_rows = []
    cat_items = [
        ("Country", "country"),
        ("Client type (Corp. vs. Ind.)", "client_type"),
        ("Acquisition purpose", "acquisition_purpose"),
        ("Loan applied", "loan_applied"),
        ("Referral channel", "referral_channel"),
        ("Gender", "gender"),
    ]
    for i, (label, key) in enumerate(cat_items):
        r = ct[key]
        cls = ' class="alt"' if i % 2 == 1 else ""
        cat_rows.append(
            f"<tr{cls}><td>{label}</td><td>{r['chi2']:.2f}</td><td>{r['dof']}</td>"
            f"<td>{fmt_p(r['p_value'])}</td><td>{r['cramers_v']:.3f}</td></tr>"
        )

    ab_rows = []
    for i, r in ablation.iterrows():
        cls = ' class="alt"' if i % 2 == 1 else ""
        ab_rows.append(
            f"<tr{cls}><td>{r['specification']}</td><td>{int(r['n_features'])}</td>"
            f"<td>{r['silhouette']:.3f}</td><td>{r['davies_bouldin']:.3f}</td>"
            f"<td>{r['pca_2d_var_pct']:.1f}%</td><td>{r['ari_vs_full_kmeans']:.4f}</td>"
            f"<td>{r['spend_r2_pct']:.2f}%</td>"
            f"<td>{r['stability_median_ari']:.3f} ({r['stability_q25_ari']:.3f}–{r['stability_q75_ari']:.3f})</td></tr>"
        )

    ol = stats["ols_listing_price"]
    ob = stats["ols_buyer_spend_no_volume"]
    ao = stats["apartment_vs_office"]
    tp = stats["temporal_2024_vs_2025"]
    pf = stats["portfolio"]
    ver = extra["versions"]

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>What Do Real Estate Buyer Segments Measure?</title>
<style>
  @page {{
    size: letter;
    margin: 0.72in 0.8in 0.72in 0.8in;
    @bottom-right {{
      content: "Aryan Desai  ·  " counter(page);
      font-family: Georgia, "Times New Roman", serif;
      font-size: 9pt;
      color: #333333;
    }}
  }}
  body {{
    font-family: Georgia, "Times New Roman", serif;
    font-size: 10pt;
    line-height: 1.48;
    color: #111111;
    margin: 0;
  }}
  .title-block {{
    margin-bottom: 14pt;
    padding-bottom: 10pt;
    border-bottom: 1.2pt solid #111111;
  }}
  h1.title {{
    font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
    font-size: 21pt;
    font-weight: 700;
    line-height: 1.18;
    margin: 0 0 6pt 0;
    color: #111111;
    letter-spacing: -0.015em;
  }}
  .subtitle {{
    font-family: Georgia, serif;
    font-size: 10.5pt;
    color: #333333;
    margin: 0 0 7pt 0;
    font-style: italic;
  }}
  .author {{
    font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
    font-size: 9.2pt;
    color: #333333;
    margin: 0;
  }}
  h2 {{
    font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
    font-size: 12pt;
    font-weight: 700;
    margin: 15pt 0 6pt 0;
    color: #111111;
    page-break-after: avoid;
  }}
  h3 {{
    font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
    font-size: 9.8pt;
    font-weight: 700;
    margin: 10pt 0 3pt 0;
    color: #111111;
    page-break-after: avoid;
  }}
  p {{
    margin: 0 0 7pt 0;
    text-align: justify;
  }}
  .keywords {{
    font-size: 9.2pt;
    margin: 6pt 0 10pt 0;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 7pt 0 9pt 0;
    font-size: 8.4pt;
    page-break-inside: avoid;
  }}
  th {{
    font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
    font-weight: 700;
    text-align: left;
    padding: 4.5pt 5pt;
    border-top: 1.1pt solid #111111;
    border-bottom: 0.8pt solid #111111;
    background: #FFFFFF;
    color: #111111;
  }}
  td {{
    padding: 3.8pt 5pt;
    border-bottom: 0.4pt solid #CCCCCC;
    color: #111111;
    vertical-align: top;
  }}
  tr.alt td {{
    background: #F4F4F4;
  }}
  tr:last-child td {{
    border-bottom: 1pt solid #111111;
  }}
  .caption {{
    font-size: 8.7pt;
    color: #222222;
    margin: 4pt 0 3pt 0;
    page-break-after: avoid;
  }}
  .fig {{
    margin: 9pt 0 10pt 0;
    text-align: center;
    page-break-inside: avoid;
  }}
  .fig img {{
    width: 100%;
    height: auto;
    display: block;
    margin: 0 auto;
  }}
  .fig .caption {{
    text-align: left;
    margin-top: 4pt;
  }}
  .footnote {{
    font-size: 8pt;
    color: #333333;
    line-height: 1.38;
    margin: 2pt 0 8pt 0;
  }}
  .ref {{
    font-size: 8.7pt;
    line-height: 1.38;
    margin: 0 0 4pt 16pt;
    text-indent: -16pt;
    text-align: left;
  }}
  .kv-box {{
    border-top: 0.7pt solid #333333;
    border-bottom: 0.7pt solid #333333;
    padding: 6pt 0;
    margin: 7pt 0 10pt 0;
    display: flex;
    justify-content: space-between;
    font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
    font-size: 8.4pt;
  }}
  .kv-box div strong {{
    display: block;
    font-size: 11.5pt;
    color: #111111;
  }}
  .page-break {{
    page-break-before: always;
  }}
</style>
</head>
<body>

<div class="title-block">
  <h1 class="title">What Do Real Estate Buyer Segments Measure?</h1>
  <p class="subtitle">A hypothesis-testing, feature-ablation, and resampling audit of 10,000 listings and 2,000 buyers</p>
  <p class="author">Aryan Desai &nbsp;|&nbsp; Data Science Internship, Unified Mentor (in collaboration with Parcl Co. Limited) &nbsp;|&nbsp; October 2026</p>
</div>

<h3>Abstract</h3>
<p>We evaluate whether a four-cluster unsupervised segmentation of real estate buyers captures purchasing behavior when residence indicators enter the feature matrix. Integrating {pf['total_listings']:,} listings ({pf['sold_units']:,} sold totaling ${pf['total_sales_volume_usd']/1e9:.2f}B, {pf['available_units']:,} available) aggregated to {pf['unique_buyers']:,} unique buyers, we audit data integrity, reconstruct 24 monthly transaction cohorts inverted by legacy day-first parsing, test every numeric and categorical variable across clusters, and benchmark three feature specifications under 30-seed resampling. In the full 33-feature K-Means model, country maps perfectly onto a single cluster (&chi;&sup2; = {ct['country']['chi2']:,.0f}, dof = {ct['country']['dof']}, Cram&eacute;r&rsquo;s V = {ct['country']['cramers_v']:.3f}), whereas every purchase and behavioral test is statistically indistinguishable from chance (spend ANOVA F = {ht['total_investment']['anova_f']:.2f}, p = {ht['total_investment']['anova_p']:.3f}, &eta;&sup2; = {ht['total_investment']['eta_sq']*100:.2f}%; loan &chi;&sup2; = {ct['loan_applied']['chi2']:.2f}, p = {ct['loan_applied']['p_value']:.3f}). Removing 20 geographic indicators collapses agreement with the original partition to chance (ARI = &minus;0.0045) while raising in-sample spend R&sup2; from 0.28% to 39.60%; restricting inputs to five purchase measures raises spend R&sup2; to 58.99%, two-axis PCA variance to 79.0%, and median stability ARI to 0.984. By contrast, a listing-level Type-II OLS model explains 92.4% of sale-price variance, led by floor area (91.42%) and a significant office premium (+${ol['office_premium_usd']:,.0f}, p &lt; 0.0001). Thus the original four segments accurately classify residence, not investment personas, and future analytics should separate behavioral clustering from geographic reporting.</p>
<p class="keywords"><strong>Keywords:</strong> buyer segmentation, K-Means, Ward clustering, feature ablation, resampling stability, ANOVA, Type-II OLS, real estate analytics</p>

<div class="kv-box">
  <div><strong>{pf['total_listings']:,}</strong>Listings (20 towers)</div>
  <div><strong>{pf['sold_units']:,}</strong>Sold (${pf['total_sales_volume_usd']/1e9:.2f}B)</div>
  <div><strong>{pf['unique_buyers']:,}</strong>Unique buyers</div>
  <div><strong>0.28% &rarr; 58.99%</strong>Spend R&sup2; after ablation</div>
  <div><strong>0.924</strong>Listing price OLS R&sup2;</div>
</div>

<h2>1. Research Questions and Study Scope</h2>
<p>Real estate brokerage and PropTech teams frequently segment buyers using combined demographic, geographic, and transactional tables. When high-dimensional distance-based clustering mixes redundant location encodings with continuous spend variables, resulting clusters can appear crisp internally yet merely reproduce countries of residence. Naming such geographic clusters after behavioral archetypes (&ldquo;Luxury Investors,&rdquo; &ldquo;Corporate Buyers,&rdquo; &ldquo;First-Time Buyers&rdquo;) risks misallocating sales capacity and marketing budgets.</p>
<p>This study answers four empirical questions on the supplied portfolio [1]: (1) Do data-quality artifacts distort downstream temporal or buyer-level analyses? (2) Across K = 2 to 8, how do K-Means and Ward agglomerative clustering compare on internal validity? (3) Do the four reported segments differ significantly on spending, unit volume, commercial mix, financing, age, or satisfaction? (4) How strongly do cluster memberships and explanatory power depend on feature selection versus random resampling of buyers?</p>

<h2>2. Data Audit, Reconciliation, and Methodology</h2>
<h3>2.1 Relational Integrity and Forensic Date Audit</h3>
<p>Two raw tables feed the pipeline: <code>raw_listings.csv</code> ({audit['raw_listings_rows']:,} rows &times; {audit['raw_listings_columns']} columns) and <code>raw_clients.csv</code> ({audit['raw_clients_rows']:,} rows &times; {audit['raw_clients_columns']} columns). Referential checks confirm zero duplicate identifiers, zero missing client fields, zero sold listings lacking a buyer reference, zero orphan buyer keys, and zero clients with zero purchases. The {audit['available_inventory_rows']:,} null <code>client_ref</code> entries correspond exclusively to unsold inventory. Aggregating sold listings to the buyer level reconciles identically to raw sales totals (spend discrepancy = ${audit['reconciled_spend_diff_usd']:.2f}; unit discrepancy = {audit['reconciled_unit_count_diff']}).</p>
<p>Raw listing prices carry literal currency symbols and commas on all {audit['currency_formatted_prices']:,} rows (range ${audit['price_min']:,.2f}–${audit['price_max']:,.2f}; floor area {audit['floor_area_min']:.1f}–{audit['floor_area_max']:.1f} sqft). Label harmonization standardizes <code>Company</code> &rarr; <code>Corporate</code> ({audit['label_normalizations']['client_type_Company_to_Corporate']:,} records), <code>Home</code> &rarr; <code>Personal use</code> ({audit['label_normalizations']['acquisition_purpose_Home_to_Personal_use']:,}), and gender codes <code>M</code>/<code>F</code> ({audit['label_normalizations']['gender_M_to_Male']:,}/{audit['label_normalizations']['gender_F_to_Female']:,}). Raw client records contain PII (<code>first_name</code>, <code>last_name</code>, <code>date_of_birth</code>), all excluded from modeling and public dashboard views.</p>
<p>A critical parsing audit flags <code>transaction_date</code>. All 24 unique raw values span <code>01-01-2024</code> through <code>12-01-2025</code>, matching the month-first (<code>MM-DD-YYYY</code>) convention observed in client birth dates ({audit['date_format_audit']['dob_slash_mmddyyyy_count']:,} slash-delimited, {audit['date_format_audit']['dob_dash_mmddyyyy_count']:,} dash-delimited). Legacy ingestion invoked <code>dayfirst=True</code>, inverting those 24 monthly cohorts into January 1–12 of 2024 and 2025 ({audit['date_format_audit']['archived_unique_months']} unique months instead of {audit['date_format_audit']['reconstructed_unique_months']}). Correcting to <code>MM-DD-YYYY</code> recovers the true two-year monthly series ({tp['sold_2024_n']:,} sold in 2024; {tp['sold_2025_n']:,} in 2025) stored in <code>data/monthly_sales_metrics.csv</code>.</p>

<h3>2.2 Feature Representation, Algorithms, and Statistical Tests</h3>
<p>Aggregating sold units yields five purchase measures per buyer: cumulative spend, mean unit price, unit count ({pf['units_min']}–{pf['units_max']}; mean {pf['mean_units_per_buyer']:.2f}), mean floor area, and commercial office ratio. Joining demographics, channel indicators, and binary geographic encodings produces a 33-feature standardized matrix (<code>StandardScaler</code>). Note that geography enters redundantly through <code>country_*</code> (9–10 levels), <code>region_*</code> (10 macro-zones), and <code>is_international</code> (20 columns total), giving rare national categories large variance weight after z-scoring.</p>
<p>K-Means (<code>n_init=25, random_state=42</code>) and Ward agglomerative clustering are fitted for K = 2–8 under full-matrix inputs and evaluated by mean Silhouette score [2], Davies–Bouldin index (DBI), and K-Means inertia (WCSS). Group differences across the four reported K-Means clusters are tested using one-way ANOVA, Kruskal–Wallis H-tests, Pearson &chi;&sup2; tests with Cram&eacute;r&rsquo;s V, bootstrap 95% confidence intervals (2,000 resamples) for spend, and Wilson 95% intervals for binary loan shares. To separate pricing mechanics from buyer residence, Type-II OLS models are fitted on listing <code>sale_price</code> and buyer <code>total_investment</code> (excluding unit count/price). Finally, feature ablation compares three specifications—Full (33 inputs), No Geography (13 inputs), and Purchases Only (5 inputs)—using ARI against the original K-Means partition, in-sample spend R&sup2; (SSB/SST), and 30 refits on 80% buyer subsamples without replacement (refitting both scaler and model each seed).</p>

<h2>3. Results</h2>
<h3>3.1 Model Selection Across Group Counts (K = 2–8)</h3>
<p>Table 1 and Figure 1 summarize internal validation scores for the full 33-feature matrix. Mean Silhouette peaks at K = 7 for both algorithms (K-Means 0.383, Ward 0.390), then collapses sharply at K = 8 (0.215 and 0.189). By contrast, DBI continues falling through K = 8 for K-Means (1.265), illustrating how different internal criteria favor different resolutions. At K = 4—the original reporting specification—K-Means slightly outperforms Ward on both Silhouette (0.357 vs. 0.344) and DBI (1.824 vs. 2.028).</p>

<p class="caption"><strong>Table 1.</strong> Internal validation metrics across K = 2–8 on the standardized 33-feature buyer matrix [1].</p>
<table>
  <thead>
    <tr><th>K</th><th>K-Means Silhouette</th><th>Ward Silhouette</th><th>K-Means DBI</th><th>Ward DBI</th><th>K-Means Inertia</th></tr>
  </thead>
  <tbody>
    {"".join(t1_rows)}
  </tbody>
</table>

<div class="fig">
  <img src="data:image/png;base64,{fig1}" alt="Model selection curves">
  <p class="caption"><strong>Figure 1.</strong> Mean Silhouette coefficient (left) and Davies–Bouldin index (right) for K-Means and Ward clustering on the full 33-feature matrix. Vertical dotted line marks the reported K = 4 specification.</p>
</div>

<h3>3.2 Four-Group Buyer Profiles and Confidence Intervals</h3>
<p>In the reported K = 4 K-Means solution, every buyer&rsquo;s country maps to exactly one group: USA alone forms Group 1 (76.9%), Mexico forms Group 2 (2.0%), Canada forms Group 3 (4.3%), and Australia plus six European nations combine into Group 4 (16.9%). Table 2 reports central tendencies alongside bootstrap 95% intervals for median spend and exact loan/corporate counts. Mexico&rsquo;s headline 40.0% loan share corresponds to 16 of 40 buyers (Wilson 95% CI: 26.4%–55.4%); shifting a single buyer moves that rate by 2.5 percentage points. Similarly, only 3 of 40 buyers in the Mexico group (7.5%) are recorded as corporate entities, contradicting the legacy CSV label &ldquo;Corporate Buyers.&rdquo;</p>

<p class="caption"><strong>Table 2.</strong> Purchase, financing, and entity composition across the four original K-Means groups (bootstrap 95% CI for median spend).</p>
<table>
  <thead>
    <tr><th>Residence Group</th><th>Buyers</th><th>Mean Spend</th><th>Median Spend</th><th>Median 95% CI</th><th>Loan Applied (n)</th><th>Corporate (n)</th></tr>
  </thead>
  <tbody>
    {"".join(t2_rows)}
  </tbody>
</table>

<div class="fig">
  <img src="data:image/png;base64,{fig2}" alt="Total spend IQR by group">
  <p class="caption"><strong>Figure 2.</strong> Total spend per buyer within the four original groups. Dots indicate medians, dark bars span the interquartile range (P25–P75), and thin whiskers span P10–P90. All four intervals overlap heavily.</p>
</div>

<h3>3.3 Formal Hypothesis Tests Across Clusters</h3>
<p>Table 3 evaluates whether the four residence-based clusters exhibit statistically meaningful differences on non-geographic variables. None of the seven numeric attributes reaches statistical significance at &alpha; = 0.05 under either parametric ANOVA or non-parametric Kruskal–Wallis tests, and every effect size (&eta;&sup2;) sits below 0.31%. Among categorical variables, country achieves perfect separation (&chi;&sup2; = 6,000.0, Cram&eacute;r&rsquo;s V = 1.000), while client type, acquisition purpose, loan application, referral channel, and gender all show negligible association (Cram&eacute;r&rsquo;s V &le; 0.047, all p &ge; 0.180).</p>

<p class="caption"><strong>Table 3.</strong> Parametric and non-parametric tests across the four original K-Means clusters (N = 2,000).</p>
<table>
  <thead>
    <tr><th>Numeric Variable</th><th>ANOVA</th><th>p-value</th><th>Kruskal–Wallis</th><th>p-value</th><th>&eta;&sup2;</th></tr>
  </thead>
  <tbody>
    {"".join(t3_rows)}
  </tbody>
</table>

<table>
  <thead>
    <tr><th>Categorical Variable</th><th>Pearson &chi;&sup2;</th><th>dof</th><th>p-value</th><th>Cram&eacute;r&rsquo;s V</th></tr>
  </thead>
  <tbody>
    {"".join(cat_rows)}
  </tbody>
</table>

<h3>3.4 Feature-Set Ablation and Resampling Stability</h3>
<p>Table 4 and Figures 3–4 contrast the full 33-feature specification against removing all 20 geographic columns (13 inputs) and retaining only five purchase measures. Dropping geography produces near-chance agreement with the original partition (ARI = &minus;0.0045), confirming that geography—not purchasing behavior—determined cluster membership. Simultaneously, in-sample spend R&sup2; rises over 140-fold from 0.28% to 39.60% (No Geography) and 58.99% (Purchases Only). Visual interpretability improves dramatically: two-axis PCA captures just 19.85% of total variance in the full matrix, versus 30.75% without geography and 78.97% with purchase measures alone. All three specifications remain stable under 30-seed 80% subsampling, though Purchases Only achieves both the highest median stability (0.984) and the tightest IQR (0.975–0.988), along with the lowest Davies–Bouldin index (1.097).</p>

<p class="caption"><strong>Table 4.</strong> Four-group K-Means fit, variance explained, agreement with original labels, and 30-seed resampling stability.</p>
<table>
  <thead>
    <tr><th>Feature Set</th><th>Cols</th><th>Sil.</th><th>DBI</th><th>PCA 2D</th><th>ARI vs. Full</th><th>Spend R&sup2;</th><th>Stability ARI (IQR)</th></tr>
  </thead>
  <tbody>
    {"".join(ab_rows)}
  </tbody>
</table>

<div class="fig">
  <img src="data:image/png;base64,{fig3}" alt="Ablation and stability">
  <p class="caption"><strong>Figure 3.</strong> Spend variance explained (left) and ARI stability across 30 refits on 80% subsamples without replacement (right) for K-Means at K = 4.</p>
</div>

<div class="fig">
  <img src="data:image/png;base64,{fig4}" alt="PCA projection comparison">
  <p class="caption"><strong>Figure 4.</strong> Two-axis PCA projections by feature specification (K = 4). Removing redundant geographic indicators increases captured variance from 19.9% to 79.0%.</p>
</div>

<div class="page-break"></div>

<h3>3.5 Property Pricing Drivers and Temporal Cohort Check (2024 vs. 2025)</h3>
<p>To test whether price dynamics or asset mix shifted over time—or varied by tower—we estimate a listing-level Type-II OLS regression of <code>sale_price</code> on <code>floor_area_sqft</code>, <code>unit_category</code>, and <code>tower_number</code> across all {pf['sold_units']:,} sold units. The model accounts for <strong>R&sup2; = {ol['r_squared']:.3f}</strong> (adjusted R&sup2; = {ol['adj_r_squared']:.3f}) of price variation. Floor area alone explains <strong>{ol['variance_share_pct']['floor_area_sqft']:.2f}%</strong> (${ol['sqft_coef_usd']:.2f}/sqft). Controlling for size and tower, commercial offices carry a statistically significant <strong>+${ol['office_premium_usd']:,.0f}</strong> premium (p {fmt_p(ol['office_premium_p'])}; mean ${ao['office_mean_ppsf']:.2f}/sqft vs. ${ao['apartment_mean_ppsf']:.2f}/sqft for apartments, Welch t = {ao['ppsf_welch_t']:.2f}, p {fmt_p(ao['ppsf_welch_p'])}; Mann–Whitney U = {ao['ppsf_mannwhitney_u']:,.0f}). Tower fixed effects contribute just {ol['variance_share_pct']['C(tower_number)']:.2f}% of variance, confirming uniform pricing across the 20 towers (mean ${stats['tower_range']['min_ppsf']:.0f}–${stats['tower_range']['max_ppsf']:.0f}/sqft; sell-through {stats['tower_range']['min_sell_through_pct']:.1f}%–{stats['tower_range']['max_sell_through_pct']:.1f}%).</p>
<p>By contrast, a buyer-level Type-II OLS model predicting <code>total_investment</code> solely from demographics, country, financing, channel, age, and satisfaction (excluding unit count/price) achieves just <strong>R&sup2; = {ob['r_squared']:.3f}</strong> (adjusted R&sup2; = {ob['adj_r_squared']:.3f}, F = {ob['f_stat']:.2f}, p = {ob['f_pvalue']:.3f}), leaving {ob['variance_share_pct']['Residual']:.1f}% residual variance. Country accounts for only {ob['variance_share_pct']['C(country)']:.2f}%.</p>
<p>Comparing the reconstructed 2024 cohort ({tp['sold_2024_n']:,} sales, ${tp['volume_2024_usd']/1e9:.2f}B) against 2025 ({tp['sold_2025_n']:,} sales, ${tp['volume_2025_usd']/1e9:.2f}B) reveals no statistically meaningful shift in either unit price (${tp['mean_price_2024']:,.0f} vs. ${tp['mean_price_2025']:,.0f}, Welch t = {tp['price_welch_t']:.2f}, p = {tp['price_welch_p']:.3f}) or price per square foot (${tp['mean_ppsf_2024']:.2f} vs. ${tp['mean_ppsf_2025']:.2f}, t = {tp['ppsf_welch_t']:.2f}, p = {tp['ppsf_welch_p']:.3f}), and office share stayed stable ({tp['office_share_2024_pct']:.1f}% vs. {tp['office_share_2025_pct']:.1f}%).</p>

<h2>4. Discussion and Limitations</h2>
<h3>4.1 Why Unsupervised Labels Must Match Empirical Inputs</h3>
<p>Redundant geographic encoding explains why the original four-cluster model appears tidy in internal validation while carrying near-zero behavioral separation. Because 20 of 33 standardized dimensions represent country, macro-region, or international status—and small nations such as Mexico (n = 40) generate steep z-scores on their indicator columns—Euclidean distance cleanly isolates nations before purchase behavior exerts meaningful pull. Consequently, personas implying ownership history (&ldquo;First-Time Buyers&rdquo;), wealth tier (&ldquo;Luxury Investors&rdquo;), or entity status (&ldquo;Corporate Buyers&rdquo;) overstate what the observed table supports.</p>

<h3>4.2 Practical Recommendations</h3>
<p>First, <strong>decouple clustering from geography</strong>: fit behavioral clusters on the five purchase measures (or 13 non-geographic features), then cross-tabulate geographic origin <em>ex post</em>. That approach increases spend R&sup2; from 0.28% to 58.99% and improves resampling stability (0.984 median ARI). Second, <strong>fix date ingestion explicitly</strong> by parsing <code>transaction_date</code> with <code>format="%m-%d-%Y"</code> rather than <code>dayfirst=True</code>. Third, <strong>report uncertainty intervals</strong> alongside percentages for small segments such as Mexico (n = 40), where one observation shifts loan share by 2.5 percentage points. Fourth, <strong>protect client PII</strong> by stripping names and exact birth dates from analytical artifacts and public dashboards.</p>

<h3>4.3 Limitations</h3>
<p>The dataset documents a single 20-tower portfolio without sampling frame metadata, realized returns, prior ownership histories, campaign exposure, or conversion costs. In-sample Silhouette, DBI, and R&sup2; metrics evaluate the fitted matrix and cannot establish causal marketing lift. Although 2024 and 2025 pricing remained stationary, future cohorts should be scored out-of-sample before operational deployment. Finally, buyer spend mathematically depends on unit count and average unit price, so high R&sup2; in the five-feature specification reflects geometric alignment with its own inputs rather than external predictive power.</p>

<h2>5. Conclusion</h2>
<p>Across 10,000 property listings and 2,000 buyers, the archived four-group K-Means segmentation provides a reliable geographic partition (Cram&eacute;r&rsquo;s V = 1.000) but shows zero statistically significant separation on spend, unit count, office mix, age, satisfaction, financing, or corporate status. Re-specifying K-Means on non-geographic or purchase-only features alters memberships completely (ARI &approx; 0), dramatically raises explained spend variance (up to 58.99%) and PCA fidelity (79.0%), and increases resampling stability (median ARI 0.984). Pairing rigorous diagnostics with explicit date auditing and uncertainty intervals yields far more defensible intelligence than persona naming alone.</p>

<h2>6. References and Reproducibility</h2>
<p class="ref">[1] Desai, A. (2026). <em>Real Estate Buyer Segmentation Project</em>. Reproducible pipeline: <code>src/data_pipeline.py</code>, <code>src/analysis_and_charts.py</code>, <code>src/build_academic_paper.py</code>, <code>src/export_academic_pdf.py</code>, and interactive dashboard <code>dashboard.py</code>. Executed with Python {ver['python']}, pandas {ver['pandas']}, NumPy {ver['numpy']}, SciPy {ver['scipy']}, statsmodels {ver['statsmodels']}, and scikit-learn {ver['scikit_learn']}.</p>
<p class="ref">[2] Rousseeuw, P. J. (1987). Silhouettes: A graphical aid to the interpretation and validation of cluster analysis. <em>Journal of Computational and Applied Mathematics</em>, 20, 53&ndash;65. doi:10.1016/0377-0427(87)90125-7.</p>
<p class="ref">[3] Ward, J. H., Jr. (1963). Hierarchical grouping to optimize an objective function. <em>Journal of the American Statistical Association</em>, 58(301), 236&ndash;244. doi:10.1080/01621459.1963.10500845.</p>
<p class="ref">[4] Hubert, L., &amp; Arabie, P. (1985). Comparing partitions. <em>Journal of Classification</em>, 2(1), 193&ndash;218. doi:10.1007/BF01908075.</p>
<p class="ref">[5] Davies, D. L., &amp; Bouldin, D. W. (1979). A cluster separation measure. <em>IEEE Transactions on Pattern Analysis and Machine Intelligence</em>, PAMI-1(2), 224&ndash;227. doi:10.1109/TPAMI.1979.4766909.</p>
<p class="ref">[6] Welch, B. L. (1947). The generalization of &ldquo;Student&rsquo;s&rdquo; problem when several different population variances are involved. <em>Biometrika</em>, 34(1/2), 28&ndash;35. doi:10.2307/2332510.</p>

</body>
</html>
"""


def main() -> None:
    html_path = BASE_DIR / "_academic_paper.tmp.html"
    pdf_path = BASE_DIR / "Real_Estate_Buyer_Segmentation_Paper.pdf"
    docx_path = BASE_DIR / "Real_Estate_Buyer_Segmentation_Paper.docx"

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
                docx_path.name,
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
