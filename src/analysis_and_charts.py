from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUT_DIR = BASE_DIR / "outputs"

PALETTE = ["#2563EB", "#0D9488", "#D97706", "#7C3AED"]
SLATE = "#0F172A"
MUTED = "#64748B"
GRID = "#E2E8F0"

PURCHASE_COLS = [
    "total_investment",
    "avg_price_per_unit",
    "units_purchased",
    "avg_sqft",
    "office_ratio",
]

plt.rcParams.update(
    {
        "figure.dpi": 160,
        "savefig.dpi": 300,
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.8,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "grid.color": GRID,
        "grid.linewidth": 0.7,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)


def wilson_ci(successes: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    p = successes / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    margin = z * np.sqrt((p * (1 - p) + z**2 / (4 * n)) / n) / denom
    return float(max(0.0, center - margin)), float(min(1.0, center + margin))


def bootstrap_ci(arr: np.ndarray, fn, n_boot: int = 2000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    vals = np.array([fn(arr[row]) for row in idx])
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def cramers_v(table: np.ndarray) -> float:
    chi2 = stats.chi2_contingency(table, correction=False)[0]
    n = table.sum()
    r, k = table.shape
    denom = min(r - 1, k - 1)
    return float(np.sqrt(chi2 / (n * denom))) if denom > 0 and n > 0 else 0.0


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    raw_listings = pd.read_csv(DATA_DIR / "raw_listings.csv")
    listings = pd.read_csv(DATA_DIR / "cleaned_listings.csv")
    clients = pd.read_csv(DATA_DIR / "cleaned_clients.csv").set_index("client_id")
    encoded = pd.read_csv(DATA_DIR / "encoded_buyer_features.csv").set_index("client_id")
    scaled = pd.read_csv(DATA_DIR / "scaled_features.csv").set_index("client_id").loc[
        encoded.index
    ]
    clustered = pd.read_csv(DATA_DIR / "clustered_buyer_profiles.csv").set_index("client_id").loc[
        encoded.index
    ]
    model_comp = pd.read_csv(DATA_DIR / "model_comparison.csv")
    ablation_df = pd.read_csv(DATA_DIR / "feature_ablation_metrics.csv")
    tower_df = pd.read_csv(DATA_DIR / "tower_metrics.csv")
    monthly_df = pd.read_csv(DATA_DIR / "monthly_sales_metrics.csv")
    country_df = pd.read_csv(DATA_DIR / "country_metrics.csv")
    region_df = pd.read_csv(DATA_DIR / "region_metrics.csv")

    raw_dt = pd.to_datetime(raw_listings["transaction_date"].astype(str).str.strip(), format="%m-%d-%Y")
    listings["reconstructed_date"] = raw_dt
    listings["year"] = raw_dt.dt.year
    listings["month"] = raw_dt.dt.month
    listings["price_per_sqft"] = listings["sale_price"] / listings["floor_area_sqft"]
    sold = listings[listings["listing_status"] == "Sold"].copy()

    client_cols = [
        "country",
        "region",
        "client_type",
        "acquisition_purpose",
        "referral_channel",
        "loan_applied",
        "gender",
    ]
    buyers = clustered.join(clients[client_cols], validate="one_to_one")
    group_names = {0: "USA (G1)", 1: "Mexico (G2)", 2: "Canada (G3)", 3: "Other 7 (G4)"}
    buyers["res_group"] = buyers["kmeans_cluster"].map(group_names)

    num_metrics = [
        "total_investment",
        "avg_price_per_unit",
        "units_purchased",
        "avg_sqft",
        "office_ratio",
        "age",
        "satisfaction_score",
    ]
    group_tests = {}
    for col in num_metrics:
        groups = [buyers.loc[buyers["kmeans_cluster"] == g, col].to_numpy() for g in range(4)]
        f_stat, f_p = stats.f_oneway(*groups)
        kw_stat, kw_p = stats.kruskal(*groups)
        grand_mean = buyers[col].mean()
        sst = float(((buyers[col] - grand_mean) ** 2).sum())
        ssb = float(sum(len(g) * (g.mean() - grand_mean) ** 2 for g in groups))
        group_tests[col] = {
            "anova_f": round(float(f_stat), 4),
            "anova_p": float(f_p),
            "kruskal_h": round(float(kw_stat), 4),
            "kruskal_p": float(kw_p),
            "eta_sq": round(ssb / sst, 6),
        }

    chi_tests = {}
    for col in ["country", "client_type", "acquisition_purpose", "loan_applied", "referral_channel", "gender"]:
        ct = pd.crosstab(buyers["kmeans_cluster"], buyers[col])
        chi2, p, dof, _ = stats.chi2_contingency(ct)
        chi_tests[col] = {
            "chi2": round(float(chi2), 4),
            "dof": int(dof),
            "p_value": float(p),
            "cramers_v": round(cramers_v(ct.to_numpy()), 4),
        }

    apt = sold[sold["unit_category"] == "Apartment"]
    off = sold[sold["unit_category"] == "Office"]
    t_price, p_price = stats.ttest_ind(off["sale_price"], apt["sale_price"], equal_var=False)
    t_ppsf, p_ppsf = stats.ttest_ind(off["price_per_sqft"], apt["price_per_sqft"], equal_var=False)
    u_ppsf, up_ppsf = stats.mannwhitneyu(off["price_per_sqft"], apt["price_per_sqft"], alternative="two-sided")

    ols_listing = smf.ols(
        "sale_price ~ floor_area_sqft + C(unit_category) + C(tower_number)", data=sold
    ).fit()
    anova_listing = sm.stats.anova_lm(ols_listing, typ=2)
    ss_total_l = float(anova_listing["sum_sq"].sum())
    listing_var_share = {
        k: round(float(v / ss_total_l * 100), 4)
        for k, v in anova_listing["sum_sq"].items()
    }

    ols_buyer = smf.ols(
        "total_investment ~ C(country) + C(client_type) + C(acquisition_purpose) + C(loan_applied) + C(referral_channel) + age + satisfaction_score",
        data=buyers,
    ).fit()
    anova_buyer = sm.stats.anova_lm(ols_buyer, typ=2)
    ss_total_b = float(anova_buyer["sum_sq"].sum())
    buyer_var_share = {
        k: round(float(v / ss_total_b * 100), 4)
        for k, v in anova_buyer["sum_sq"].items()
    }

    sold_24 = sold[sold["year"] == 2024]
    sold_25 = sold[sold["year"] == 2025]
    t_yoy_price, p_yoy_price = stats.ttest_ind(
        sold_25["sale_price"], sold_24["sale_price"], equal_var=False
    )
    t_yoy_ppsf, p_yoy_ppsf = stats.ttest_ind(
        sold_25["price_per_sqft"], sold_24["price_per_sqft"], equal_var=False
    )

    group_cis = {}
    for g in range(4):
        sub = buyers[buyers["kmeans_cluster"] == g]
        s_arr = sub["total_investment"].to_numpy()
        mean_lo, mean_hi = bootstrap_ci(s_arr, np.mean)
        med_lo, med_hi = bootstrap_ci(s_arr, np.median)
        loan_n = int(sub["loan_applied_encoded"].sum())
        w_lo, w_hi = wilson_ci(loan_n, len(sub))
        group_cis[group_names[g]] = {
            "n": int(len(sub)),
            "mean_spend": round(float(s_arr.mean()), 2),
            "mean_spend_ci95": [round(mean_lo, 2), round(mean_hi, 2)],
            "median_spend": round(float(np.median(s_arr)), 2),
            "median_spend_ci95": [round(med_lo, 2), round(med_hi, 2)],
            "loan_count": loan_n,
            "loan_pct": round(float(loan_n / len(sub) * 100), 2),
            "loan_wilson_ci95_pct": [round(w_lo * 100, 2), round(w_hi * 100, 2)],
            "corporate_count": int(sub["client_type_encoded"].sum()),
            "corporate_pct": round(float(sub["client_type_encoded"].mean() * 100), 2),
        }

    geo_cols = [
        c
        for c in scaled.columns
        if c.startswith(("country_", "region_")) or c == "is_international"
    ]
    specs = {
        "Full (33 features)": list(scaled.columns),
        "No Geography (13 features)": [c for c in scaled.columns if c not in geo_cols],
        "Purchases Only (5 features)": PURCHASE_COLS,
    }

    stability_records = []
    pca_results = {}
    k_sweeps_by_spec = {}

    with threadpool_limits(limits=1):
        for spec_name, cols in specs.items():
            x_std = scaled[cols].to_numpy()
            x_raw = encoded[cols].to_numpy()
            km = KMeans(n_clusters=4, random_state=42, n_init=25)
            lbls = km.fit_predict(x_std)
            pca = PCA(n_components=2, svd_solver="full")
            coords = pca.fit_transform(x_std)
            pca_results[spec_name] = {
                "coords": coords,
                "labels": lbls,
                "var_ratio": pca.explained_variance_ratio_,
            }
            for seed in range(30):
                rng = np.random.default_rng(seed)
                idx = rng.choice(len(x_raw), size=int(0.8 * len(x_raw)), replace=False)
                sc = StandardScaler().fit(x_raw[idx])
                sub_km = KMeans(n_clusters=4, random_state=42, n_init=25).fit(
                    sc.transform(x_raw[idx])
                )
                pred = sub_km.predict(sc.transform(x_raw))
                stability_records.append(
                    {
                        "Specification": spec_name,
                        "Seed": seed,
                        "ARI": float(adjusted_rand_score(lbls, pred)),
                    }
                )
            rows = []
            for ck in range(2, 9):
                km_k = KMeans(n_clusters=ck, random_state=42, n_init=25)
                lk = km_k.fit_predict(x_std)
                w_k = AgglomerativeClustering(n_clusters=ck, linkage="ward")
                lw = w_k.fit_predict(x_std)
                rows.append(
                    {
                        "k": ck,
                        "km_sil": float(silhouette_score(x_std, lk)),
                        "ward_sil": float(silhouette_score(x_std, lw)),
                        "km_dbi": float(davies_bouldin_score(x_std, lk)),
                        "ward_dbi": float(davies_bouldin_score(x_std, lw)),
                        "km_inertia": float(km_k.inertia_),
                    }
                )
            k_sweeps_by_spec[spec_name] = pd.DataFrame(rows)

    stability_df = pd.DataFrame(stability_records)

    summary_stats = {
        "portfolio": {
            "total_listings": int(len(listings)),
            "sold_units": int(len(sold)),
            "available_units": int((listings["listing_status"] == "Available").sum()),
            "sell_through_pct": round(float(len(sold) / len(listings) * 100), 2),
            "unique_buyers": int(len(buyers)),
            "total_sales_volume_usd": round(float(sold["sale_price"].sum()), 2),
            "mean_sale_price_usd": round(float(sold["sale_price"].mean()), 2),
            "median_sale_price_usd": round(float(sold["sale_price"].median()), 2),
            "mean_price_per_sqft": round(float(sold["price_per_sqft"].mean()), 2),
            "mean_spend_per_buyer": round(float(buyers["total_investment"].mean()), 2),
            "median_spend_per_buyer": round(float(buyers["total_investment"].median()), 2),
            "mean_units_per_buyer": round(float(buyers["units_purchased"].mean()), 3),
            "units_min": int(buyers["units_purchased"].min()),
            "units_max": int(buyers["units_purchased"].max()),
            "loan_applied_pct": round(float(buyers["loan_applied_encoded"].mean() * 100), 2),
            "corporate_pct": round(float(buyers["client_type_encoded"].mean() * 100), 2),
            "investment_pct": round(float(buyers["acquisition_purpose_encoded"].mean() * 100), 2),
            "mean_satisfaction": round(float(buyers["satisfaction_score"].mean()), 3),
        },
        "group_hypothesis_tests": group_tests,
        "group_categorical_tests": chi_tests,
        "group_confidence_intervals": group_cis,
        "apartment_vs_office": {
            "apartment_n": int(len(apt)),
            "office_n": int(len(off)),
            "apartment_mean_price": round(float(apt["sale_price"].mean()), 2),
            "office_mean_price": round(float(off["sale_price"].mean()), 2),
            "price_welch_t": round(float(t_price), 4),
            "price_welch_p": float(p_price),
            "apartment_mean_ppsf": round(float(apt["price_per_sqft"].mean()), 2),
            "office_mean_ppsf": round(float(off["price_per_sqft"].mean()), 2),
            "ppsf_welch_t": round(float(t_ppsf), 4),
            "ppsf_welch_p": float(p_ppsf),
            "ppsf_mannwhitney_u": round(float(u_ppsf), 2),
            "ppsf_mannwhitney_p": float(up_ppsf),
        },
        "ols_listing_price": {
            "r_squared": round(float(ols_listing.rsquared), 4),
            "adj_r_squared": round(float(ols_listing.rsquared_adj), 4),
            "sqft_coef_usd": round(float(ols_listing.params["floor_area_sqft"]), 2),
            "office_premium_usd": round(float(ols_listing.params["C(unit_category)[T.Office]"]), 2),
            "office_premium_p": float(ols_listing.pvalues["C(unit_category)[T.Office]"]),
            "variance_share_pct": listing_var_share,
        },
        "ols_buyer_spend_no_volume": {
            "r_squared": round(float(ols_buyer.rsquared), 4),
            "adj_r_squared": round(float(ols_buyer.rsquared_adj), 4),
            "f_stat": round(float(ols_buyer.fvalue), 4),
            "f_pvalue": float(ols_buyer.f_pvalue),
            "variance_share_pct": buyer_var_share,
        },
        "temporal_2024_vs_2025": {
            "sold_2024_n": int(len(sold_24)),
            "sold_2025_n": int(len(sold_25)),
            "volume_2024_usd": round(float(sold_24["sale_price"].sum()), 2),
            "volume_2025_usd": round(float(sold_25["sale_price"].sum()), 2),
            "mean_price_2024": round(float(sold_24["sale_price"].mean()), 2),
            "mean_price_2025": round(float(sold_25["sale_price"].mean()), 2),
            "mean_ppsf_2024": round(float(sold_24["price_per_sqft"].mean()), 2),
            "mean_ppsf_2025": round(float(sold_25["price_per_sqft"].mean()), 2),
            "price_welch_t": round(float(t_yoy_price), 4),
            "price_welch_p": float(p_yoy_price),
            "ppsf_welch_t": round(float(t_yoy_ppsf), 4),
            "ppsf_welch_p": float(p_yoy_ppsf),
            "office_share_2024_pct": round(float((sold_24["unit_category"] == "Office").mean() * 100), 2),
            "office_share_2025_pct": round(float((sold_25["unit_category"] == "Office").mean() * 100), 2),
        },
        "tower_range": {
            "min_sell_through_pct": round(float(tower_df["sell_through_pct"].min()), 2),
            "max_sell_through_pct": round(float(tower_df["sell_through_pct"].max()), 2),
            "min_ppsf": round(float(tower_df["mean_price_per_sqft"].min()), 2),
            "max_ppsf": round(float(tower_df["mean_price_per_sqft"].max()), 2),
        },
        "ablation": ablation_df.to_dict(orient="records"),
    }
    (OUT_DIR / "summary_stats.json").write_text(
        json.dumps(summary_stats, indent=2), encoding="utf-8"
    )

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    monthly_df["dt"] = pd.to_datetime(monthly_df["year_month"] + "-01")
    axes[0].plot(monthly_df["dt"], monthly_df["sold_units"], marker="o", color=PALETTE[0], linewidth=2, markersize=4.5, label="Sold Units")
    axes[0].plot(monthly_df["dt"], monthly_df["available_units"], marker="s", color="#94A3B8", linewidth=1.6, markersize=3.8, label="Available Units")
    axes[0].set_title("Reconstructed Monthly Cadence (MM-DD-YYYY)")
    axes[0].set_ylabel("Listing Count")
    axes[0].grid(axis="y")
    axes[0].legend(frameon=False, fontsize=8.5)
    axes[0].tick_params(axis="x", rotation=30)

    arch_dt = pd.to_datetime(listings["transaction_date"]).dt.strftime("%Y-%m-%d").value_counts().sort_index()
    x_pos = np.arange(len(arch_dt))
    axes[1].bar(x_pos, arch_dt.values, color=["#D97706" if "2024" in d else "#7C3AED" for d in arch_dt.index], alpha=0.85)
    axes[1].set_title("Archived dayfirst=True Inversion (Jan 1–12 Artifact)")
    axes[1].set_ylabel("Listing Count")
    axes[1].set_xticks([0, 5, 11, 12, 17, 23])
    axes[1].set_xticklabels([arch_dt.index[i] for i in [0, 5, 11, 12, 17, 23]], rotation=30, ha="right")
    axes[1].grid(axis="y")
    sns.despine(fig=fig)
    fig.suptitle("Listing Date-Parsing Audit: True Monthly Series vs. Inverted Archived Dates", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "01_data_quality_date_audit.png", bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    spec_colors = ["#2563EB", "#0D9488", "#7C3AED"]
    for (sname, sdf), col in zip(k_sweeps_by_spec.items(), spec_colors):
        short = sname.split(" (")[0]
        axes[0].plot(sdf["k"], sdf["km_sil"], marker="o", color=col, linewidth=2, label=short)
        axes[1].plot(sdf["k"], sdf["km_dbi"], marker="o", color=col, linewidth=2, label=short)
        axes[2].plot(sdf["k"], sdf["km_inertia"] / sdf["km_inertia"].iloc[0] * 100, marker="o", color=col, linewidth=2, label=short)
    for ax, title, yl in [
        (axes[0], "Silhouette Score (Higher Better)", "Mean Silhouette"),
        (axes[1], "Davies–Bouldin Index (Lower Better)", "DBI"),
        (axes[2], "Normalized Inertia (% of K=2)", "Relative WCSS (%)"),
    ]:
        ax.axvline(4, color="#DC2626", linestyle="--", linewidth=1, alpha=0.7)
        ax.set_title(title)
        ax.set_xlabel("Clusters (K)")
        ax.set_ylabel(yl)
        ax.set_xticks(range(2, 9))
        ax.grid(axis="y")
    axes[0].legend(frameon=False, fontsize=8.5)
    sns.despine(fig=fig)
    fig.suptitle("K-Means Model Selection Across Three Feature Specifications (K = 2–8)", fontsize=12.5, fontweight="bold", y=1.03)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "02_model_selection_curves.png", bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
    for ax, (sname, res) in zip(axes, pca_results.items()):
        coords = res["coords"]
        lbls = res["labels"]
        vr = res["var_ratio"] * 100
        for g in range(4):
            m = lbls == g
            ax.scatter(coords[m, 0], coords[m, 1], s=14, alpha=0.55, color=PALETTE[g], label=f"Group {g+1} (n={m.sum()})")
        ax.set_title(f"{sname}\n2D Variance: {vr.sum():.1f}%")
        ax.set_xlabel(f"PC1 ({vr[0]:.1f}%)")
        ax.set_ylabel(f"PC2 ({vr[1]:.1f}%)")
        ax.grid(True, alpha=0.5)
        ax.legend(frameon=False, fontsize=7.5, loc="best")
    sns.despine(fig=fig)
    fig.suptitle("PCA 2D Projections by Feature Specification (K-Means, K = 4)", fontsize=12.5, fontweight="bold", y=1.04)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "03_pca_projection_comparison.png", bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    short_names = [s.replace(" (", "\n(") for s in ablation_df["specification"]]
    x = np.arange(len(short_names))
    b1 = axes[0].bar(x, ablation_df["spend_r2_pct"], width=0.52, color=spec_colors, alpha=0.9)
    axes[0].bar_label(b1, fmt="%.2f%%", padding=3, fontsize=8.5, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short_names)
    axes[0].set_ylim(0, 72)
    axes[0].set_ylabel("In-Sample Spend R² (%)")
    axes[0].set_title("Total Spend Variance Explained by Groups")
    axes[0].grid(axis="y")

    b2 = axes[1].bar(x, ablation_df["ari_vs_full_kmeans"], width=0.52, color=spec_colors, alpha=0.9)
    axes[1].bar_label(b2, fmt="%.4f", padding=3, fontsize=8.5, fontweight="bold")
    axes[1].axhline(0, color=SLATE, linewidth=0.9)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(short_names)
    axes[1].set_ylim(-0.15, 1.18)
    axes[1].set_ylabel("Adjusted Rand Index (ARI)")
    axes[1].set_title("Membership Agreement vs. Original Full Model")
    axes[1].grid(axis="y")
    sns.despine(fig=fig)
    fig.suptitle("Feature Ablation: Spend Explanatory Power vs. Structural Agreement", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "04_feature_ablation_and_r2.png", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    sns.boxplot(
        data=stability_df,
        x="Specification",
        y="ARI",
        hue="Specification",
        palette=spec_colors,
        width=0.45,
        showfliers=False,
        legend=False,
        ax=ax,
    )
    sns.stripplot(
        data=stability_df,
        x="Specification",
        y="ARI",
        color=SLATE,
        alpha=0.55,
        size=4.5,
        jitter=0.16,
        ax=ax,
    )
    for i, row in ablation_df.iterrows():
        ax.text(
            i,
            row["stability_max_ari"] + 0.012,
            f"Med {row['stability_median_ari']:.3f}\nIQR {row['stability_q25_ari']:.3f}–{row['stability_q75_ari']:.3f}",
            ha="center",
            va="bottom",
            fontsize=8,
            color=SLATE,
        )
    ax.set_ylim(0.72, 1.06)
    ax.set_ylabel("Adjusted Rand Index vs. Full-Sample Fit")
    ax.set_xlabel("")
    ax.set_title("Resampling Stability Across 30 Subsamples (80% Without Replacement, K = 4)")
    ax.grid(axis="y")
    sns.despine(fig=fig)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "05_resampling_stability.png", bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    order = ["USA (G1)", "Mexico (G2)", "Canada (G3)", "Other 7 (G4)"]
    for i, grp in enumerate(order):
        vals = buyers.loc[buyers["res_group"] == grp, "total_investment"].to_numpy() / 1e6
        q10, q25, q50, q75, q90 = np.percentile(vals, [10, 25, 50, 75, 90])
        axes[0].plot([q10, q90], [i, i], color=PALETTE[i], linewidth=2, alpha=0.45)
        axes[0].plot([q25, q75], [i, i], color=PALETTE[i], linewidth=11, alpha=0.85)
        axes[0].scatter([q50], [i], color="white", edgecolor=PALETTE[i], linewidth=2.2, s=60, zorder=4)
    axes[0].set_yticks(range(4))
    axes[0].set_yticklabels(order)
    axes[0].invert_yaxis()
    axes[0].xaxis.set_major_formatter(mtick.StrMethodFormatter("${x:.1f}M"))
    axes[0].set_xlabel("Total Spend per Buyer (P10–P90 Whisker, P25–P75 Bar, Median Dot)")
    axes[0].set_title("Total Spend Overlap Across Original Four Groups")
    axes[0].grid(axis="x")

    unit_pct = pd.crosstab(buyers["res_group"], buyers["units_purchased"].clip(upper=7), normalize="index").reindex(order) * 100
    unit_pct.columns = [str(c) if c < 7 else "7+" for c in unit_pct.columns]
    unit_pct.plot(kind="bar", stacked=True, colormap="Blues", ax=axes[1], width=0.65)
    axes[1].set_title("Units Purchased Distribution by Group")
    axes[1].set_ylabel("Share of Buyers (%)")
    axes[1].set_xlabel("")
    axes[1].tick_params(axis="x", rotation=12)
    axes[1].legend(title="Units", fontsize=7.5, title_fontsize=8, bbox_to_anchor=(1.01, 1), loc="upper left", frameon=False)
    axes[1].grid(axis="y")
    sns.despine(fig=fig)
    fig.suptitle("Purchase Volume & Spend Distributions Within the Four Original Groups", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "06_spend_and_unit_distributions.png", bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7))
    csort = country_df.sort_values("mean_spend", ascending=True)
    y_idx = np.arange(len(csort))
    axes[0].hlines(y_idx, csort["median_spend"] / 1e6, csort["mean_spend"] / 1e6, color="#94A3B8", linewidth=2)
    axes[0].scatter(csort["median_spend"] / 1e6, y_idx, color=PALETTE[1], s=48, label="Median Spend", zorder=3)
    axes[0].scatter(csort["mean_spend"] / 1e6, y_idx, color=PALETTE[0], s=48, label="Mean Spend", zorder=3)
    axes[0].set_yticks(y_idx)
    axes[0].set_yticklabels([f"{r.country} (n={int(r.buyers)})" for r in csort.itertuples()])
    axes[0].xaxis.set_major_formatter(mtick.StrMethodFormatter("${x:.2f}M"))
    axes[0].set_title("Mean vs. Median Spend by Country")
    axes[0].set_xlabel("Spend per Buyer ($ Millions)")
    axes[0].grid(axis="x")
    axes[0].legend(frameon=False, fontsize=8.5, loc="lower right")

    top_reg = region_df.head(12).sort_values("total_spend", ascending=True)
    axes[1].barh(top_reg["region"] + " (" + top_reg["country"] + ")", top_reg["total_spend"] / 1e6, color=PALETTE[0], alpha=0.88)
    axes[1].xaxis.set_major_formatter(mtick.StrMethodFormatter("${x:.0f}M"))
    axes[1].set_title("Top 12 Sub-National Regions by Total Spend")
    axes[1].set_xlabel("Total Sales Volume ($ Millions)")
    axes[1].grid(axis="x")
    sns.despine(fig=fig)
    fig.suptitle("Geographic Concentration of Buyer Spend (10 Countries, 57 Regions)", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "07_geographic_concentration.png", bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3))
    axes[0].bar(tower_df["tower_number"], tower_df["sold_units"], color=PALETTE[0], label="Sold")
    axes[0].bar(tower_df["tower_number"], tower_df["available_units"], bottom=tower_df["sold_units"], color="#CBD5E1", label="Available")
    axes[0].set_title("Units by Tower (Sold vs. Available)")
    axes[0].set_xlabel("Tower")
    axes[0].set_ylabel("Units")
    axes[0].set_xticks([1, 5, 10, 15, 20])
    axes[0].legend(frameon=False, fontsize=8.5)
    axes[0].grid(axis="y")

    mean_ppsf = sold["price_per_sqft"].mean()
    axes[1].bar(tower_df["tower_number"], tower_df["mean_price_per_sqft"], color=PALETTE[1], alpha=0.9)
    axes[1].axhline(mean_ppsf, color="#D97706", linestyle="--", linewidth=1.3, label=f"Mean ${mean_ppsf:.0f}")
    axes[1].set_title("Avg Price / SqFt by Tower")
    axes[1].set_xlabel("Tower")
    axes[1].set_ylabel("Price per SqFt ($)")
    axes[1].set_xticks([1, 5, 10, 15, 20])
    axes[1].set_ylim(280, max(tower_df["mean_price_per_sqft"].max() + 8, 320))
    axes[1].legend(frameon=False, fontsize=8.5)
    axes[1].grid(axis="y")

    sample = sold.sample(1500, random_state=42)
    for cat, col in [("Apartment", PALETTE[0]), ("Office", PALETTE[1])]:
        sub_s = sample[sample["unit_category"] == cat]
        axes[2].scatter(sub_s["floor_area_sqft"], sub_s["sale_price"] / 1e3, s=11, alpha=0.35, color=col, label=cat)
        sub_all = sold[sold["unit_category"] == cat]
        m, b = np.polyfit(sub_all["floor_area_sqft"], sub_all["sale_price"] / 1e3, 1)
        xs = np.linspace(sub_all["floor_area_sqft"].min(), sub_all["floor_area_sqft"].max(), 50)
        axes[2].plot(xs, m * xs + b, color=col, linewidth=2.2)
    axes[2].yaxis.set_major_formatter(mtick.StrMethodFormatter("${x:.0f}K"))
    axes[2].set_title(f"Sale Price vs. Floor Area (OLS R² = {ols_listing.rsquared:.3f})")
    axes[2].set_xlabel("Floor Area (sqft)")
    axes[2].set_ylabel("Sale Price")
    axes[2].legend(frameon=False, fontsize=8.5)
    axes[2].grid(True, alpha=0.5)
    sns.despine(fig=fig)
    fig.suptitle("Property Portfolio Diagnostics (10,000 Listings, 20 Towers)", fontsize=12.5, fontweight="bold", y=1.03)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "08_property_portfolio_analysis.png", bbox_inches="tight")
    plt.close(fig)

    pcols = [
        "total_investment",
        "avg_price_per_unit",
        "units_purchased",
        "avg_sqft",
        "office_ratio",
        "age",
        "satisfaction_score",
        "loan_applied_encoded",
        "client_type_encoded",
        "acquisition_purpose_encoded",
    ]
    plabels = [
        "Total Spend",
        "Unit Price",
        "Units",
        "Floor Area",
        "Office %",
        "Age",
        "Satisfaction",
        "Loan",
        "Corporate",
        "Investment",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0))
    corr = buyers[pcols].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
        center=0,
        xticklabels=plabels,
        yticklabels=plabels,
        annot_kws={"size": 7.2},
        cbar_kws={"shrink": 0.75},
        ax=axes[0],
    )
    axes[0].set_title("Buyer Feature Correlation Matrix (Pearson r)")

    zmean = scaled[pcols].copy()
    zmean["res_group"] = buyers["res_group"].values
    ztable = zmean.groupby("res_group").mean().reindex(order)
    ztable.columns = plabels
    sns.heatmap(
        ztable,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-0.5,
        vmax=0.5,
        annot_kws={"size": 8},
        cbar_kws={"shrink": 0.75},
        ax=axes[1],
    )
    axes[1].set_title("Standardized Mean Profile (Z-Score) — Original 4 Groups")
    axes[1].set_ylabel("")
    axes[1].tick_params(axis="x", rotation=35)
    fig.suptitle("Numeric Feature Relationships & Standardized Segment Profiles", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "09_correlation_and_centroids.png", bbox_inches="tight")
    plt.close(fig)

    print(f"Saved summary_stats.json and 9 PNG figures to {OUT_DIR}")


if __name__ == "__main__":
    main()
