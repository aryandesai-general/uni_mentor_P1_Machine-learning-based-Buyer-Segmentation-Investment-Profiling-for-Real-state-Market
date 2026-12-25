# Real Estate Buyer Segmentation & Portfolio Analytics

**Data Science Internship Project | Unified Mentor (in collaboration with Parcl Co. Limited)**  
Author: **Aryan Desai**

An end-to-end unsupervised learning, statistical testing, and data-quality audit evaluating **10,000 property listings** (**7,305 sold totaling $2.52B**, **2,695 available**), **20 towers**, **2,000 unique buyers**, and **10 countries / 57 regions** (2024–2025).

## Key Highlights

- **Geography vs. Purchasing Behavior:** In the original 33-feature K-Means model (`K = 4`), country maps perfectly onto a single cluster (`χ² = 6,000.0`, Cramér's `V = 1.000`), while every non-geographic test is statistically non-significant (spend ANOVA `F = 1.85, p = 0.137, η² = 0.28%`; loan `χ² = 0.35, p = 0.950`; corporate `χ² = 0.93, p = 0.819`).
- **Feature Ablation & Resampling Stability:** Removing 20 redundant geographic columns drops agreement with the original partition to chance (`ARI = -0.0045`) while lifting in-sample spend `R²` from **0.28%** to **39.60%**. Restricting inputs to 5 purchase measures raises spend `R²` to **58.99%**, two-axis PCA variance from **19.9%** to **79.0%**, and 30-seed resampling stability median ARI to **0.984** (`IQR: 0.975–0.988`).
- **Forensic Date Audit:** Identified a `dayfirst=True` parsing inversion in `transaction_date` that compressed 24 `MM-DD-YYYY` monthly cohorts (Jan 2024–Dec 2025) into Jan 1–12 artifacts. Once reconstructed, 2024 vs. 2025 unit prices show zero drift (`$344,581` vs. `$345,821`, `p = 0.695`).
- **Listing Pricing Drivers:** A Type-II OLS model explains **92.4%** of listing sale-price variance, led by floor area (**91.42%**, `+$302.21/sqft`) and a statistically significant commercial office premium (`+$16,441`, `p < 0.0001`). Tower effects account for only **0.02%**.

## Repository Structure

```text
.
├── Real_Estate_Buyer_Segmentation_Paper.pdf   # Monochrome academic research paper (7 pages)
├── Real_Estate_Buyer_Segmentation_Paper.docx  # Editable Word / Google Docs version
├── dashboard.py                               # Interactive 6-tab Streamlit analytics dashboard
├── .streamlit/config.toml                     # Streamlit theme & browser configuration
├── data/
│   ├── raw_listings.csv                       # Original raw listings (10,000 rows, untouched)
│   ├── raw_clients.csv                        # Original raw clients (2,000 rows, untouched)
│   ├── cleaned_listings.csv                   # Cleaned listings (10,000 rows)
│   ├── cleaned_clients.csv                    # Cleaned clients with derived age (2,000 rows)
│   ├── encoded_buyer_features.csv             # Encoded buyer-level matrix (2,000 × 34)
│   ├── scaled_features.csv                    # Standardized matrix (2,000 × 33 features)
│   ├── clustered_buyer_profiles.csv           # Original K=4 assignments + PCA coordinates
│   ├── model_comparison.csv                   # K=2–8 K-Means & Ward validation metrics
│   ├── feature_ablation_metrics.csv           # Full vs. No-Geo vs. Purchases-Only + stability
│   ├── segment_summary_stats.csv              # Group KPIs across all 3 feature specs
│   ├── country_metrics.csv                    # Country-level spend, loan & mix KPIs
│   ├── region_metrics.csv                     # Sub-national region KPIs (57 regions)
│   ├── tower_metrics.csv                      # Tower 1–20 sell-through & $/sqft KPIs
│   └── monthly_sales_metrics.csv              # Reconstructed 24-month cohort series
├── reports/
│   ├── Executive_Summary.pdf                  # 2-page plain-language stakeholder brief
│   └── Executive_Summary.docx                 # Editable Word version
├── outputs/                                   # 9 color 300-DPI PNGs, 4 BW paper figs & JSON audits
├── notebooks/
│   └── Machine_Learning_Buyer_Segmentation_End_to_End.ipynb
├── src/
│   ├── data_pipeline.py                       # Enriched tables, ablation & data_audit.json
│   ├── analysis_and_charts.py                 # ANOVA, Kruskal, Chi-sq, OLS, CIs & 9 PNG charts
│   ├── build_academic_paper.py                # 4 monochrome academic figures & extra stats
│   ├── export_academic_pdf.py                 # Academic PDF & DOCX exporter
│   ├── build_reports.py                       # 2-page Executive Summary PDF & DOCX exporter
│   └── (step1–step6 & original helper scripts)
├── requirements.txt
└── README.md
```

## Dashboard Tabs (`dashboard.py`)

1. **Overview** — PCA projection with centroids, buyer share donut, spend IQR (P10–P90), buyer vs. spend share, spend vs. units bubble, and z-score radar.
2. **Sensitivity & Stability** — Live feature-set ablation table (33 / 13 / 5 inputs), spend `R²` vs. ARI bars, 30-seed resampling boxplot, contingency overlap heatmap, PCA loadings, and centroid z-score heatmap.
3. **Buyer Behavior** — Purchase purpose, referral channel, client type, loan application rate, spend/age violins, satisfaction distribution, and Pearson correlation matrix.
4. **Geography** — Natural Earth choropleth, countries by total spend, mean vs. median dumbbell/bar, top 12 regions, and Country × Group matrix.
5. **Property Portfolio** — Tower sell-through, avg `$/sqft` by tower, category mix, price vs. floor area with OLS fit, price histogram, and office ratio by group.
6. **Model Diagnostics & Data** — `K = 2–8` Silhouette, Davies–Bouldin, Inertia curves, per-sample Silhouette blade profile, segment profile table, and PII-free buyer directory with CSV exports.

## Deploy on Streamlit Community Cloud

1. Connect this GitHub repository in [share.streamlit.io](https://share.streamlit.io).
2. Set **Branch** to `main` and **Main file path** to `dashboard.py`.
3. Click **Deploy** — dependencies install automatically from `requirements.txt` and theme settings load from `.streamlit/config.toml`.

## Run Locally

```bash
pip install -r requirements.txt
streamlit run dashboard.py
```

To rebuild all enriched tables, statistical audits, figures, and PDF/DOCX deliverables from scratch:

```bash
python3 src/data_pipeline.py
python3 src/analysis_and_charts.py
python3 src/build_academic_paper.py
python3 src/export_academic_pdf.py
python3 src/build_reports.py
```

> **Privacy Note:** `raw_clients.csv` and `cleaned_clients.csv` contain synthetic/source names and birth dates. Those PII columns are excluded from modeling, reports, and `dashboard.py`.
