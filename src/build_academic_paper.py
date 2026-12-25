from __future__ import annotations

import json
import platform
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import scipy
import sklearn
import statsmodels
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUT_DIR = BASE_DIR / "outputs"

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
        "font.family": "DejaVu Serif",
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.8,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "grid.color": "#D4D4D4",
        "grid.linewidth": 0.6,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    clients = pd.read_csv(DATA_DIR / "cleaned_clients.csv").set_index("client_id")
    encoded = pd.read_csv(DATA_DIR / "encoded_buyer_features.csv").set_index("client_id")
    scaled = pd.read_csv(DATA_DIR / "scaled_features.csv").set_index("client_id").loc[
        encoded.index
    ]
    clustered = pd.read_csv(DATA_DIR / "clustered_buyer_profiles.csv").set_index("client_id").loc[
        encoded.index
    ]
    model_comp = pd.read_csv(DATA_DIR / "model_comparison.csv")
    ablation = pd.read_csv(DATA_DIR / "feature_ablation_metrics.csv")

    buyers = clustered.join(
        clients[["country", "region", "client_type", "acquisition_purpose", "referral_channel", "loan_applied"]],
        validate="one_to_one",
    )

    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.85))
    km_c = model_comp[model_comp["algorithm"] == "K-Means"]
    wd_c = model_comp[model_comp["algorithm"] == "Ward"]

    axes[0].plot(km_c["k"], km_c["silhouette"], marker="o", markersize=4.5, color="#111111", linewidth=1.4, label="K-Means")
    axes[0].plot(wd_c["k"], wd_c["silhouette"], marker="s", markersize=4, color="#666666", linestyle="--", linewidth=1.2, label="Ward")
    axes[0].axvline(4, color="#888888", linestyle=":", linewidth=1)
    axes[0].set_title("Mean Silhouette (Full 33 Inputs)")
    axes[0].set_xlabel("Number of groups (K)")
    axes[0].set_ylabel("Silhouette coefficient")
    axes[0].set_xticks(range(2, 9))
    axes[0].grid(axis="y")
    axes[0].legend(frameon=False, fontsize=7.5)

    axes[1].plot(km_c["k"], km_c["davies_bouldin"], marker="o", markersize=4.5, color="#111111", linewidth=1.4, label="K-Means")
    axes[1].plot(wd_c["k"], wd_c["davies_bouldin"], marker="s", markersize=4, color="#666666", linestyle="--", linewidth=1.2, label="Ward")
    axes[1].axvline(4, color="#888888", linestyle=":", linewidth=1)
    axes[1].set_title("Davies–Bouldin Index (Lower Better)")
    axes[1].set_xlabel("Number of groups (K)")
    axes[1].set_ylabel("Index value")
    axes[1].set_xticks(range(2, 9))
    axes[1].grid(axis="y")
    axes[1].legend(frameon=False, fontsize=7.5)

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.tight_layout(w_pad=2.0)
    fig.savefig(OUT_DIR / "paper_bw_fig1_model_selection.png", bbox_inches="tight")
    plt.close(fig)

    order = [0, 1, 2, 3]
    names = ["USA (n=1,538)", "Mexico (n=40)", "Canada (n=85)", "Other 7 (n=337)"]
    fig, ax = plt.subplots(figsize=(7.0, 2.5))
    for i, g in enumerate(order):
        vals = buyers.loc[buyers["kmeans_cluster"] == g, "total_investment"].to_numpy() / 1e6
        q10, q25, q50, q75, q90 = np.percentile(vals, [10, 25, 50, 75, 90])
        ax.plot([q10, q90], [i, i], color="#888888", linewidth=1.1, zorder=1)
        ax.plot([q25, q75], [i, i], color="#555555", linewidth=6.5, solid_capstyle="butt", zorder=2)
        ax.scatter([q50], [i], color="#111111", s=28, zorder=3)
    ax.set_yticks(range(4))
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(mtick.StrMethodFormatter("${x:.1f}M"))
    ax.set_xlabel("Total spend per buyer (median dot, IQR bar, P10–P90 whisker)")
    ax.grid(axis="x")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "paper_bw_fig2_spend_iqr.png", bbox_inches="tight")
    plt.close(fig)

    geo_cols = [
        c for c in scaled.columns if c.startswith(("country_", "region_")) or c == "is_international"
    ]
    specs = {
        "Full\n(33 cols)": list(scaled.columns),
        "No Geo\n(13 cols)": [c for c in scaled.columns if c not in geo_cols],
        "Purchases\n(5 cols)": PURCHASE_COLS,
    }
    stab_lists = []
    pca_pairs = {}
    with threadpool_limits(limits=1):
        for sname, cols in specs.items():
            x_std = scaled[cols].to_numpy()
            x_raw = encoded[cols].to_numpy()
            lbls = KMeans(n_clusters=4, random_state=42, n_init=25).fit_predict(x_std)
            aris = []
            for seed in range(30):
                rng = np.random.default_rng(seed)
                idx = rng.choice(len(x_raw), size=int(0.8 * len(x_raw)), replace=False)
                sc = StandardScaler().fit(x_raw[idx])
                sub_km = KMeans(n_clusters=4, random_state=42, n_init=25).fit(sc.transform(x_raw[idx]))
                aris.append(float(adjusted_rand_score(lbls, sub_km.predict(sc.transform(x_raw)))))
            stab_lists.append(aris)
            pca = PCA(n_components=2, svd_solver="full")
            pca_pairs[sname.replace("\n", " ")] = (pca.fit_transform(x_std), lbls, pca.explained_variance_ratio_ * 100)

    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.75))
    x = np.arange(3)
    axes[0].bar(x, ablation["spend_r2_pct"], width=0.48, color=["#B0B0B0", "#666666", "#222222"], edgecolor="#111111", linewidth=0.6)
    for i, val in enumerate(ablation["spend_r2_pct"]):
        axes[0].text(i, val + 1.5, f"{val:.2f}%", ha="center", va="bottom", fontsize=7.8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(list(specs.keys()))
    axes[0].set_ylim(0, 72)
    axes[0].set_ylabel("In-sample spend R² (%)")
    axes[0].set_title("Spend Variance Explained")
    axes[0].grid(axis="y")

    bp = axes[1].boxplot(
        stab_lists,
        patch_artist=True,
        widths=0.42,
        medianprops=dict(color="#111111", linewidth=1.6),
        whiskerprops=dict(color="#555555", linewidth=1),
        capprops=dict(color="#555555", linewidth=1),
        flierprops=dict(marker="o", markersize=2.5, markeredgecolor="#444444", markerfacecolor="none"),
    )
    for patch, shade in zip(bp["boxes"], ["#DCDCDC", "#A8A8A8", "#707070"]):
        patch.set_facecolor(shade)
        patch.set_edgecolor("#222222")
        patch.set_linewidth(0.8)
    axes[1].set_xticks([1, 2, 3])
    axes[1].set_xticklabels(list(specs.keys()))
    axes[1].set_ylim(0.72, 1.03)
    axes[1].set_ylabel("ARI vs. full-sample fit")
    axes[1].set_title("30-Subsample Stability (80%)")
    axes[1].grid(axis="y")

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.tight_layout(w_pad=2.0)
    fig.savefig(OUT_DIR / "paper_bw_fig3_ablation_stability.png", bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(7.8, 2.55))
    markers = ["o", "^", "s", "x"]
    grays = ["#111111", "#555555", "#8A8A8A", "#333333"]
    for ax, (sname, (coords, lbls, vr)) in zip(axes, pca_pairs.items()):
        for g in range(4):
            m = lbls == g
            ax.scatter(
                coords[m, 0],
                coords[m, 1],
                s=5.5,
                alpha=0.55,
                color=grays[g],
                marker=markers[g],
                linewidths=0.5 if markers[g] == "x" else 0.0,
            )
        ax.set_title(f"{sname}\n({vr.sum():.1f}% var.)", fontsize=8.5)
        ax.set_xlabel(f"PC1 ({vr[0]:.1f}%)", fontsize=7.5)
        ax.set_ylabel(f"PC2 ({vr[1]:.1f}%)", fontsize=7.5)
        ax.tick_params(labelsize=7)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, alpha=0.45)
    fig.tight_layout(w_pad=1.2)
    fig.savefig(OUT_DIR / "paper_bw_fig4_pca_comparison.png", bbox_inches="tight")
    plt.close(fig)

    full_vs_other = pd.crosstab(
        buyers["kmeans_cluster"].map({0: "USA", 1: "Mexico", 2: "Canada", 3: "Other 7"}),
        buyers["referral_channel"],
    )
    extra = {
        "versions": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "statsmodels": statsmodels.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "channel_by_group": full_vs_other.to_dict(orient="index"),
        "mexico_corporate_count": int(
            buyers.loc[buyers["kmeans_cluster"] == 1, "client_type_encoded"].sum()
        ),
        "mexico_total": int((buyers["kmeans_cluster"] == 1).sum()),
        "mexico_loan_count": int(
            buyers.loc[buyers["kmeans_cluster"] == 1, "loan_applied_encoded"].sum()
        ),
        "usa_share_pct": round(float((buyers["kmeans_cluster"] == 0).mean() * 100), 2),
        "pca_var_summary": {
            k: [round(float(v), 2) for v in vr] for k, (_, _, vr) in pca_pairs.items()
        },
    }
    (OUT_DIR / "paper_extra_stats.json").write_text(json.dumps(extra, indent=2), encoding="utf-8")
    print("Generated 4 monochrome academic figures and paper_extra_stats.json")


if __name__ == "__main__":
    main()
