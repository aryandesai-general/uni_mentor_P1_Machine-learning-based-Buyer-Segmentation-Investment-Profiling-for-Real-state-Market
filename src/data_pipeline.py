from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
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

PURCHASE_COLS = [
    "total_investment",
    "avg_price_per_unit",
    "units_purchased",
    "avg_sqft",
    "office_ratio",
]


def spend_r2(spend: np.ndarray, labels: np.ndarray) -> float:
    total = float(((spend - spend.mean()) ** 2).sum())
    if total == 0.0:
        return 0.0
    between = 0.0
    for grp in np.unique(labels):
        vals = spend[labels == grp]
        between += float(len(vals) * (vals.mean() - spend.mean()) ** 2)
    return between / total


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    raw_listings = pd.read_csv(DATA_DIR / "raw_listings.csv")
    raw_clients = pd.read_csv(DATA_DIR / "raw_clients.csv")
    cleaned_listings = pd.read_csv(DATA_DIR / "cleaned_listings.csv")
    cleaned_clients = pd.read_csv(DATA_DIR / "cleaned_clients.csv")
    encoded = pd.read_csv(DATA_DIR / "encoded_buyer_features.csv").set_index("client_id")
    scaled = pd.read_csv(DATA_DIR / "scaled_features.csv").set_index("client_id").loc[
        encoded.index
    ]
    clustered = pd.read_csv(DATA_DIR / "clustered_buyer_profiles.csv").set_index("client_id").loc[
        encoded.index
    ]

    sold_raw = raw_listings[raw_listings["listing_status"] == "Sold"]
    sold_refs = set(sold_raw["client_ref"].dropna())
    all_cids = set(raw_clients["client_id"])

    raw_date_str = raw_listings["transaction_date"].astype(str).str.strip()
    dt_mmdd = pd.to_datetime(raw_date_str, format="%m-%d-%Y")
    dt_archived = pd.to_datetime(cleaned_listings["transaction_date"])

    dob_str = raw_clients["date_of_birth"].astype(str).str.strip()
    dob_slash = int(dob_str.str.contains("/", regex=False).sum())
    dob_dash = int(dob_str.str.contains("-", regex=False).sum())

    listings_work = cleaned_listings.copy()
    listings_work["reconstructed_date"] = dt_mmdd.dt.strftime("%Y-%m-%d")
    listings_work["year_month"] = dt_mmdd.dt.to_period("M").astype(str)
    listings_work["year"] = dt_mmdd.dt.year
    listings_work["month"] = dt_mmdd.dt.month
    listings_work["price_per_sqft"] = (
        listings_work["sale_price"] / listings_work["floor_area_sqft"]
    )
    listings_work["archived_date"] = dt_archived.dt.strftime("%Y-%m-%d")

    sold_units = listings_work[listings_work["listing_status"] == "Sold"].copy()
    avail_units = listings_work[listings_work["listing_status"] == "Available"].copy()

    client_cols = [
        "country",
        "region",
        "client_type",
        "acquisition_purpose",
        "referral_channel",
        "loan_applied",
        "gender",
    ]
    buyers = clustered.join(
        cleaned_clients.set_index("client_id")[client_cols], validate="one_to_one"
    )

    country_metrics = (
        buyers.groupby("country")
        .agg(
            buyers=("total_investment", "size"),
            total_spend=("total_investment", "sum"),
            mean_spend=("total_investment", "mean"),
            median_spend=("total_investment", "median"),
            std_spend=("total_investment", "std"),
            total_units=("units_purchased", "sum"),
            mean_units=("units_purchased", "mean"),
            mean_price_per_unit=("avg_price_per_unit", "mean"),
            mean_sqft=("avg_sqft", "mean"),
            office_ratio_pct=("office_ratio", lambda s: s.mean() * 100),
            loan_applied_count=("loan_applied_encoded", "sum"),
            loan_applied_pct=("loan_applied_encoded", lambda s: s.mean() * 100),
            corporate_pct=("client_type_encoded", lambda s: s.mean() * 100),
            investment_pct=("acquisition_purpose_encoded", lambda s: s.mean() * 100),
            mean_age=("age", "mean"),
            mean_satisfaction=("satisfaction_score", "mean"),
            assigned_kmeans_group=("kmeans_cluster", lambda s: int(s.mode().iloc[0]) + 1),
        )
        .reset_index()
        .sort_values("total_spend", ascending=False)
    )
    country_metrics["buyer_share_pct"] = (
        country_metrics["buyers"] / len(buyers) * 100
    )
    country_metrics["spend_share_pct"] = (
        country_metrics["total_spend"] / buyers["total_investment"].sum() * 100
    )
    country_metrics.round(4).to_csv(DATA_DIR / "country_metrics.csv", index=False)

    region_metrics = (
        buyers.groupby(["country", "region"])
        .agg(
            buyers=("total_investment", "size"),
            total_spend=("total_investment", "sum"),
            mean_spend=("total_investment", "mean"),
            median_spend=("total_investment", "median"),
            mean_units=("units_purchased", "mean"),
            loan_applied_pct=("loan_applied_encoded", lambda s: s.mean() * 100),
            mean_satisfaction=("satisfaction_score", "mean"),
        )
        .reset_index()
        .sort_values("total_spend", ascending=False)
    )
    region_metrics.round(4).to_csv(DATA_DIR / "region_metrics.csv", index=False)

    tower_total = listings_work.groupby("tower_number").size().rename("total_units")
    tower_sold = sold_units.groupby("tower_number").agg(
        sold_units=("listing_id", "size"),
        sales_volume=("sale_price", "sum"),
        mean_sale_price=("sale_price", "mean"),
        median_sale_price=("sale_price", "median"),
        mean_sqft=("floor_area_sqft", "mean"),
        mean_price_per_sqft=("price_per_sqft", "mean"),
        office_units=("unit_category", lambda s: int((s == "Office").sum())),
        unique_buyers=("client_ref", "nunique"),
    )
    tower_avail = avail_units.groupby("tower_number").size().rename("available_units")
    tower_metrics = (
        pd.concat([tower_total, tower_sold, tower_avail], axis=1)
        .fillna(0)
        .reset_index()
    )
    for col in ["total_units", "sold_units", "available_units", "office_units", "unique_buyers"]:
        tower_metrics[col] = tower_metrics[col].astype(int)
    tower_metrics["sell_through_pct"] = (
        tower_metrics["sold_units"] / tower_metrics["total_units"] * 100
    )
    tower_metrics["office_share_pct"] = (
        tower_metrics["office_units"] / tower_metrics["sold_units"].clip(lower=1) * 100
    )
    tower_metrics.round(4).to_csv(DATA_DIR / "tower_metrics.csv", index=False)

    monthly_all = listings_work.groupby("year_month").size().rename("total_listings")
    monthly_sold = sold_units.groupby("year_month").agg(
        sold_units=("listing_id", "size"),
        sales_volume=("sale_price", "sum"),
        mean_sale_price=("sale_price", "mean"),
        mean_price_per_sqft=("price_per_sqft", "mean"),
        office_units=("unit_category", lambda s: int((s == "Office").sum())),
        unique_buyers=("client_ref", "nunique"),
    )
    monthly_avail = avail_units.groupby("year_month").size().rename("available_units")
    monthly_metrics = (
        pd.concat([monthly_all, monthly_sold, monthly_avail], axis=1)
        .fillna(0)
        .reset_index()
        .sort_values("year_month")
    )
    for col in ["total_listings", "sold_units", "available_units", "office_units", "unique_buyers"]:
        monthly_metrics[col] = monthly_metrics[col].astype(int)
    monthly_metrics["sell_through_pct"] = (
        monthly_metrics["sold_units"] / monthly_metrics["total_listings"] * 100
    )
    monthly_metrics["office_share_pct"] = (
        monthly_metrics["office_units"] / monthly_metrics["sold_units"].clip(lower=1) * 100
    )
    monthly_metrics.round(4).to_csv(DATA_DIR / "monthly_sales_metrics.csv", index=False)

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

    spend_arr = encoded["total_investment"].to_numpy()
    ablation_rows = []
    seg_rows = []

    with threadpool_limits(limits=1):
        base_labels = KMeans(n_clusters=4, random_state=42, n_init=25).fit_predict(
            scaled.to_numpy()
        )
        for spec_name, cols in specs.items():
            x_std = scaled[cols].to_numpy()
            x_raw = encoded[cols].to_numpy()
            km = KMeans(n_clusters=4, random_state=42, n_init=25)
            labels = km.fit_predict(x_std)
            pca = PCA(n_components=2, svd_solver="full").fit(x_std)

            aris = []
            for seed in range(30):
                rng = np.random.default_rng(seed)
                idx = rng.choice(len(x_raw), size=int(0.8 * len(x_raw)), replace=False)
                sc = StandardScaler().fit(x_raw[idx])
                sub_km = KMeans(n_clusters=4, random_state=42, n_init=25).fit(
                    sc.transform(x_raw[idx])
                )
                pred = sub_km.predict(sc.transform(x_raw))
                aris.append(float(adjusted_rand_score(labels, pred)))

            q25, q75 = np.percentile(aris, [25, 75])
            ablation_rows.append(
                {
                    "specification": spec_name,
                    "n_features": len(cols),
                    "silhouette": float(silhouette_score(x_std, labels)),
                    "davies_bouldin": float(davies_bouldin_score(x_std, labels)),
                    "inertia": float(km.inertia_),
                    "pca_pc1_var_pct": float(pca.explained_variance_ratio_[0] * 100),
                    "pca_pc2_var_pct": float(pca.explained_variance_ratio_[1] * 100),
                    "pca_2d_var_pct": float(pca.explained_variance_ratio_.sum() * 100),
                    "ari_vs_full_kmeans": float(adjusted_rand_score(base_labels, labels)),
                    "spend_r2_pct": spend_r2(spend_arr, labels) * 100,
                    "stability_median_ari": float(np.median(aris)),
                    "stability_q25_ari": float(q25),
                    "stability_q75_ari": float(q75),
                    "stability_min_ari": float(np.min(aris)),
                    "stability_max_ari": float(np.max(aris)),
                }
            )

            tmp = buyers.copy()
            tmp["grp"] = labels
            for gid in sorted(tmp["grp"].unique()):
                sub = tmp[tmp["grp"] == gid]
                seg_rows.append(
                    {
                        "specification": spec_name,
                        "cluster_id": int(gid),
                        "group_label": f"Group {int(gid) + 1}",
                        "buyers": int(len(sub)),
                        "buyer_share_pct": float(len(sub) / len(tmp) * 100),
                        "dominant_country": str(sub["country"].value_counts().index[0]),
                        "dominant_country_pct": float(
                            sub["country"].value_counts().iloc[0] / len(sub) * 100
                        ),
                        "total_spend": float(sub["total_investment"].sum()),
                        "mean_spend": float(sub["total_investment"].mean()),
                        "median_spend": float(sub["total_investment"].median()),
                        "p25_spend": float(np.percentile(sub["total_investment"], 25)),
                        "p75_spend": float(np.percentile(sub["total_investment"], 75)),
                        "mean_units": float(sub["units_purchased"].mean()),
                        "mean_price_per_unit": float(sub["avg_price_per_unit"].mean()),
                        "mean_sqft": float(sub["avg_sqft"].mean()),
                        "office_ratio_pct": float(sub["office_ratio"].mean() * 100),
                        "loan_applied_pct": float(sub["loan_applied_encoded"].mean() * 100),
                        "loan_applied_count": int(sub["loan_applied_encoded"].sum()),
                        "corporate_pct": float(sub["client_type_encoded"].mean() * 100),
                        "corporate_count": int(sub["client_type_encoded"].sum()),
                        "investment_pct": float(
                            sub["acquisition_purpose_encoded"].mean() * 100
                        ),
                        "mean_age": float(sub["age"].mean()),
                        "mean_satisfaction": float(sub["satisfaction_score"].mean()),
                    }
                )

    pd.DataFrame(ablation_rows).round(6).to_csv(
        DATA_DIR / "feature_ablation_metrics.csv", index=False
    )
    pd.DataFrame(seg_rows).round(4).to_csv(
        DATA_DIR / "segment_summary_stats.csv", index=False
    )

    reconciled_sales_diff = float(
        abs(sold_units["sale_price"].sum() - buyers["total_investment"].sum())
    )
    reconciled_units_diff = int(
        abs(len(sold_units) - int(buyers["units_purchased"].sum()))
    )

    price_raw = (
        raw_listings["sale_price"]
        .astype(str)
        .str.replace("$", "", regex=False)
        .str.replace(",", "", regex=False)
        .astype(float)
    )

    audit = {
        "raw_listings_rows": int(len(raw_listings)),
        "raw_listings_columns": int(raw_listings.shape[1]),
        "raw_clients_rows": int(len(raw_clients)),
        "raw_clients_columns": int(raw_clients.shape[1]),
        "duplicate_listing_ids": int(raw_listings["listing_id"].duplicated().sum()),
        "duplicate_client_ids": int(raw_clients["client_id"].duplicated().sum()),
        "raw_client_nulls_total": int(raw_clients.isna().sum().sum()),
        "raw_listing_nulls_client_ref": int(raw_listings["client_ref"].isna().sum()),
        "available_inventory_rows": int(len(avail_units)),
        "sold_rows": int(len(sold_units)),
        "sold_rows_missing_client_ref": int(sold_raw["client_ref"].isna().sum()),
        "orphan_client_refs": int(len(sold_refs - all_cids)),
        "clients_with_zero_purchases": int(len(all_cids - sold_refs)),
        "reconciled_spend_diff_usd": reconciled_sales_diff,
        "reconciled_unit_count_diff": reconciled_units_diff,
        "currency_formatted_prices": int(
            raw_listings["sale_price"].astype(str).str.contains(r"[$,]", regex=True).sum()
        ),
        "price_min": round(float(price_raw.min()), 2),
        "price_mean": round(float(price_raw.mean()), 2),
        "price_max": round(float(price_raw.max()), 2),
        "floor_area_min": round(float(raw_listings["floor_area_sqft"].min()), 2),
        "floor_area_max": round(float(raw_listings["floor_area_sqft"].max()), 2),
        "date_format_audit": {
            "unique_raw_transaction_dates": int(raw_date_str.nunique()),
            "raw_date_examples": sorted(raw_date_str.unique().tolist())[:6],
            "archived_date_min": str(dt_archived.min().date()),
            "archived_date_max": str(dt_archived.max().date()),
            "archived_unique_months": int(dt_archived.dt.to_period("M").nunique()),
            "reconstructed_mmdd_min": str(dt_mmdd.min().date()),
            "reconstructed_mmdd_max": str(dt_mmdd.max().date()),
            "reconstructed_unique_months": int(dt_mmdd.dt.to_period("M").nunique()),
            "dob_slash_mmddyyyy_count": dob_slash,
            "dob_dash_mmddyyyy_count": dob_dash,
            "diagnosis": (
                "Raw transaction_date values (01-01-2024 through 12-01-2025, 24 values) "
                "follow MM-DD-YYYY monthly cadence matching client DOB format. "
                "Archived dayfirst parsing inverted them into Jan 1-12 of 2024 and 2025."
            ),
        },
        "pii_columns_in_raw_clients": [
            "first_name",
            "last_name",
            "date_of_birth",
        ],
        "pii_excluded_from_model_and_dashboard": True,
        "label_normalizations": {
            "client_type_Company_to_Corporate": int(
                (raw_clients["client_type"] == "Company").sum()
            ),
            "acquisition_purpose_Home_to_Personal_use": int(
                (raw_clients["acquisition_purpose"] == "Home").sum()
            ),
            "gender_M_to_Male": int((raw_clients["gender"] == "M").sum()),
            "gender_F_to_Female": int((raw_clients["gender"] == "F").sum()),
        },
        "age_min": int(cleaned_clients["age"].min()),
        "age_median": float(cleaned_clients["age"].median()),
        "age_max": int(cleaned_clients["age"].max()),
        "towers": int(listings_work["tower_number"].nunique()),
        "countries": int(cleaned_clients["country"].nunique()),
        "regions": int(cleaned_clients["region"].nunique()),
        "encoded_feature_count": int(scaled.shape[1]),
        "geographic_feature_count": int(len(geo_cols)),
    }

    (OUT_DIR / "data_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"Wrote enriched CSVs to {DATA_DIR} and data_audit.json to {OUT_DIR}")


if __name__ == "__main__":
    main()
