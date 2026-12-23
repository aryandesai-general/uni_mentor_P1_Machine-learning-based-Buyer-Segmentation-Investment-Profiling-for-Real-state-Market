from pathlib import Path

import numpy as np # type: ignore
import pandas as pd # type: ignore
import plotly.express as px # type: ignore
import plotly.graph_objects as go # type: ignore
import streamlit as st # type: ignore
from sklearn.cluster import AgglomerativeClustering, KMeans # type: ignore
from sklearn.decomposition import PCA # type: ignore
from sklearn.metrics import ( # type: ignore
    adjusted_rand_score,
    davies_bouldin_score,
    silhouette_samples,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler # type: ignore
from threadpoolctl import threadpool_limits # type: ignore

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = (
    BASE_DIR / "data"
    if (BASE_DIR / "data").exists()
    else BASE_DIR / "buyer-segmentation" / "data"
)

PALETTE = [
    "#2563EB",
    "#0D9488",
    "#D97706",
    "#7C3AED",
    "#DC2626",
    "#0891B2",
    "#4F46E5",
    "#059669",
]

ISO_MAP = {
    "Australia": "AUS",
    "Belgium": "BEL",
    "Canada": "CAN",
    "Denmark": "DNK",
    "France": "FRA",
    "Germany": "DEU",
    "Mexico": "MEX",
    "Russia": "RUS",
    "UK": "GBR",
    "USA": "USA",
}

PURCHASE_COLS = [
    "total_investment",
    "avg_price_per_unit",
    "units_purchased",
    "avg_sqft",
    "office_ratio",
]

PROFILE_COLS = [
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

FEATURE_LABELS = {
    "total_investment": "Total Spend",
    "avg_price_per_unit": "Avg Unit Price",
    "units_purchased": "Units Purchased",
    "avg_sqft": "Avg Floor Area",
    "office_ratio": "Office Ratio",
    "age": "Age",
    "satisfaction_score": "Satisfaction",
    "loan_applied_encoded": "Loan Applied",
    "client_type_encoded": "Corporate",
    "acquisition_purpose_encoded": "Investment Intent",
    "gender_encoded": "Gender",
    "is_international": "International",
    "channel_Client": "Channel: Client",
    "channel_Website": "Channel: Website",
}

PLOT_CONFIG = {"displayModeBar": False}

st.set_page_config(
    page_title="Real Estate Buyer Segmentation & Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        .block-container {
            padding-top: 1.45rem;
            padding-bottom: 2.2rem;
            max-width: 1480px;
        }
        .dash-header {
            display: flex;
            align-items: baseline;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 0.6rem;
            padding-bottom: 0.85rem;
            margin-bottom: 1.15rem;
            border-bottom: 1px solid rgba(148, 163, 184, 0.28);
        }
        .dash-title {
            font-size: 1.8rem;
            font-weight: 700;
            letter-spacing: -0.025em;
            margin: 0;
            line-height: 1.2;
        }
        .dash-meta {
            font-size: 0.86rem;
            opacity: 0.72;
            font-weight: 500;
        }
        div[data-testid="stMetric"] {
            background: rgba(148, 163, 184, 0.06);
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 10px;
            padding: 0.82rem 0.95rem;
        }
        div[data-testid="stMetricLabel"] {
            font-size: 0.72rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.045em;
            opacity: 0.72;
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.42rem;
            font-weight: 700;
            letter-spacing: -0.02em;
        }
        div[data-testid="stMetricDelta"] {
            font-size: 0.76rem;
        }
        div[data-testid="stTabs"] button[data-baseweb="tab"] {
            font-size: 0.9rem;
            font-weight: 600;
            padding: 0.52rem 0.95rem;
        }
        .chart-title {
            font-size: 0.96rem;
            font-weight: 650;
            margin: 0.35rem 0 0.45rem 0;
            letter-spacing: -0.01em;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def fmt_currency(value: float) -> str:
    if value >= 1_000_000_000:
        return f"${value / 1_000_000_000:.2f}B"
    if value >= 1_000_000:
        return f"${value / 1_000_000:.2f}M"
    if value >= 1_000:
        return f"${value / 1_000:.0f}K"
    return f"${value:,.0f}"


def pretty_feature(name: str) -> str:
    if name in FEATURE_LABELS:
        return FEATURE_LABELS[name]
    if name.startswith("country_"):
        return f"Country: {name[8:]}"
    if name.startswith("region_"):
        return f"Region: {name[7:]}"
    return name.replace("_", " ").title()


def style_fig(fig: go.Figure, height: int = 340, legend_top: bool = True) -> go.Figure:
    layout = dict(
        height=height,
        margin=dict(l=10, r=12, t=34 if legend_top else 20, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(size=12),
        hoverlabel=dict(font_size=12),
    )
    if legend_top:
        layout["legend"] = dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            title_text="",
        )
    fig.update_layout(**layout)
    fig.update_xaxes(showgrid=False, zeroline=False)
    fig.update_yaxes(gridcolor="rgba(148, 163, 184, 0.18)", zeroline=False)
    return fig


def spend_r2(spend: np.ndarray, labels: np.ndarray) -> float:
    total = ((spend - spend.mean()) ** 2).sum()
    if total == 0:
        return 0.0
    between = 0.0
    for grp in np.unique(labels):
        vals = spend[labels == grp]
        between += len(vals) * (vals.mean() - spend.mean()) ** 2
    return float(between / total)


@st.cache_data
def load_datasets():
    profiles = pd.read_csv(DATA_DIR / "clustered_buyer_profiles.csv").set_index("client_id")
    clients = pd.read_csv(DATA_DIR / "cleaned_clients.csv", index_col="client_id")
    encoded = pd.read_csv(DATA_DIR / "encoded_buyer_features.csv", index_col="client_id").loc[
        profiles.index
    ]
    scaled = pd.read_csv(DATA_DIR / "scaled_features.csv", index_col="client_id").loc[
        profiles.index
    ]
    listings = pd.read_csv(DATA_DIR / "cleaned_listings.csv")
    listings["price_per_sqft"] = listings["sale_price"] / listings["floor_area_sqft"]
    client_cols = [
        "country",
        "region",
        "client_type",
        "acquisition_purpose",
        "referral_channel",
        "loan_applied",
        "gender",
    ]
    buyers = profiles.join(clients[client_cols], validate="one_to_one")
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
    return buyers, encoded, scaled, listings, specs


@st.cache_data
def fit_single_model(scaled: pd.DataFrame, cols: tuple, k: int, algorithm: str):
    x = scaled[list(cols)].to_numpy()
    with threadpool_limits(limits=1):
        model = (
            KMeans(n_clusters=k, random_state=42, n_init=25)
            if algorithm == "K-Means"
            else AgglomerativeClustering(n_clusters=k, linkage="ward")
        )
        labels = model.fit_predict(x)
        sil = float(silhouette_score(x, labels))
        dbi = float(davies_bouldin_score(x, labels))
        sample_sil = silhouette_samples(x, labels)
        pca = PCA(n_components=2, svd_solver="full")
        coords = pca.fit_transform(x)
    loadings = pd.DataFrame(
        pca.components_.T,
        index=list(cols),
        columns=["PC1", "PC2"],
    )
    return labels, coords, pca.explained_variance_ratio_, loadings, sil, dbi, sample_sil


@st.cache_data
def compute_k_sweep(scaled: pd.DataFrame, cols: tuple):
    x = scaled[list(cols)].to_numpy()
    rows = []
    with threadpool_limits(limits=1):
        for candidate_k in range(2, 9):
            for algo in ["K-Means", "Ward"]:
                model = (
                    KMeans(n_clusters=candidate_k, random_state=42, n_init=25)
                    if algo == "K-Means"
                    else AgglomerativeClustering(n_clusters=candidate_k, linkage="ward")
                )
                lbls = model.fit_predict(x)
                rows.append(
                    {
                        "k": candidate_k,
                        "algorithm": algo,
                        "silhouette": float(silhouette_score(x, lbls)),
                        "davies_bouldin": float(davies_bouldin_score(x, lbls)),
                        "inertia": float(model.inertia_) if algo == "K-Means" else np.nan,
                    }
                )
    return pd.DataFrame(rows)


@st.cache_data
def compute_sensitivity_study(
    encoded: pd.DataFrame, scaled: pd.DataFrame, specs: dict, k: int, algorithm: str
):
    full_cols = specs["Full (33 features)"]
    full_x = scaled[full_cols].to_numpy()
    spend = encoded["total_investment"].to_numpy()
    with threadpool_limits(limits=1):
        base_labels = KMeans(n_clusters=k, random_state=42, n_init=25).fit_predict(full_x)
        summary_rows = []
        stability_rows = []
        for spec_name, cols in specs.items():
            x = scaled[cols].to_numpy()
            x_raw = encoded[cols].to_numpy()
            model = (
                KMeans(n_clusters=k, random_state=42, n_init=25)
                if algorithm == "K-Means"
                else AgglomerativeClustering(n_clusters=k, linkage="ward")
            )
            labels = model.fit_predict(x)
            pca = PCA(n_components=2, svd_solver="full").fit(x)
            aris = []
            for seed in range(30):
                rng = np.random.default_rng(seed)
                idx = rng.choice(len(x_raw), size=int(0.8 * len(x_raw)), replace=False)
                scaler = StandardScaler().fit(x_raw[idx])
                sub_km = KMeans(n_clusters=k, random_state=42, n_init=25).fit(
                    scaler.transform(x_raw[idx])
                )
                pred = sub_km.predict(scaler.transform(x_raw))
                ari_val = float(adjusted_rand_score(labels, pred))
                aris.append(ari_val)
                stability_rows.append({"Specification": spec_name, "Seed": seed, "ARI": ari_val})
            q25, q75 = np.percentile(aris, [25, 75])
            summary_rows.append(
                {
                    "Specification": spec_name,
                    "Features": len(cols),
                    "Silhouette": float(silhouette_score(x, labels)),
                    "Davies_Bouldin": float(davies_bouldin_score(x, labels)),
                    "PCA_2D_Var": float(pca.explained_variance_ratio_.sum() * 100),
                    "ARI_vs_Full": float(adjusted_rand_score(base_labels, labels)),
                    "Spend_R2": spend_r2(spend, labels) * 100,
                    "Stability_Median": float(np.median(aris)),
                    "Stability_IQR": f"{q25:.3f}–{q75:.3f}",
                }
            )
    return pd.DataFrame(summary_rows), pd.DataFrame(stability_rows), base_labels


buyers_raw, encoded_df, scaled_df, listings_raw, FEATURE_SPECS = load_datasets()

with st.sidebar:
    st.markdown("### Model Configuration")
    selected_spec = st.selectbox(
        "Feature Specification",
        list(FEATURE_SPECS.keys()),
        index=0,
    )
    algorithm = st.selectbox("Clustering Algorithm", ["K-Means", "Ward"], index=0)
    k = st.slider("Number of Groups (K)", min_value=2, max_value=8, value=4)
    st.divider()
    st.markdown("### Filters")
    all_countries = sorted(buyers_raw["country"].unique())
    sel_countries = st.multiselect("Country", all_countries, default=all_countries)
    all_types = sorted(buyers_raw["client_type"].unique())
    sel_types = st.multiselect("Client Type", all_types, default=all_types)
    all_purposes = sorted(buyers_raw["acquisition_purpose"].unique())
    sel_purposes = st.multiselect("Purchase Purpose", all_purposes, default=all_purposes)
    all_channels = sorted(buyers_raw["referral_channel"].unique())
    sel_channels = st.multiselect("Referral Channel", all_channels, default=all_channels)
    all_loans = sorted(buyers_raw["loan_applied"].unique())
    sel_loans = st.multiselect("Loan Applied", all_loans, default=all_loans)
    min_age, max_age = int(buyers_raw["age"].min()), int(buyers_raw["age"].max())
    age_range = st.slider("Buyer Age Range", min_age, max_age, (min_age, max_age))

active_cols = tuple(FEATURE_SPECS[selected_spec])
labels, pca_coords, pca_var, pca_loadings, model_sil, model_dbi, sample_sil = fit_single_model(
    scaled_df, active_cols, k, algorithm
)
k_sweep = compute_k_sweep(scaled_df, active_cols)

frame = buyers_raw.copy()
frame["Group"] = [f"Group {lbl + 1}" for lbl in labels]
frame["model_label"] = labels
frame["model_pca1"] = pca_coords[:, 0]
frame["model_pca2"] = pca_coords[:, 1]
frame["sample_silhouette"] = sample_sil
frame["base_group"] = [f"Full {lbl + 1}" for lbl in frame["kmeans_cluster"].to_numpy()]

group_order = [f"Group {i + 1}" for i in range(k)]
color_map = {g: PALETTE[i % len(PALETTE)] for i, g in enumerate(group_order)}

filtered = frame[
    frame["country"].isin(sel_countries)
    & frame["client_type"].isin(sel_types)
    & frame["acquisition_purpose"].isin(sel_purposes)
    & frame["referral_channel"].isin(sel_channels)
    & frame["loan_applied"].isin(sel_loans)
    & frame["age"].between(age_range[0], age_range[1])
].copy()

active_groups = [g for g in group_order if g in filtered["Group"].unique()]
total_pca_pct = pca_var.sum() * 100

st.markdown(
    f"""
    <div class="dash-header">
        <div class="dash-title">Real Estate Buyer Segmentation &amp; Analytics</div>
        <div class="dash-meta">{selected_spec} &middot; {algorithm} (K={k}) &middot; PCA 2D: {total_pca_pct:.1f}% variance &middot; {len(filtered):,} / {len(frame):,} buyers</div>
    </div>
    """,
    unsafe_allow_html=True,
)

if filtered.empty:
    st.warning("No buyers match the current filter selection.")
    st.stop()

active_spend_r2 = spend_r2(
    filtered["total_investment"].to_numpy(),
    filtered["model_label"].to_numpy(),
) * 100

k1, k2, k3, k4, k5, k6 = st.columns(6)
k1.metric("Active Buyers", f"{len(filtered):,}", f"{len(filtered) / len(frame) * 100:.1f}% of total")
k2.metric("Total Spend", fmt_currency(filtered["total_investment"].sum()))
k3.metric("Median Spend", fmt_currency(filtered["total_investment"].median()))
k4.metric("Avg Units / Buyer", f"{filtered['units_purchased'].mean():.2f}")
k5.metric("Spend R² (Groups)", f"{active_spend_r2:.2f}%")
k6.metric("Silhouette Score", f"{model_sil:.3f}", f"DBI {model_dbi:.2f}", delta_color="off")

tab_overview, tab_sensitivity, tab_behavior, tab_geo, tab_portfolio, tab_model = st.tabs(
    [
        "Overview",
        "Sensitivity & Stability",
        "Buyer Behavior",
        "Geography",
        "Property Portfolio",
        "Model Diagnostics & Data",
    ]
)

group_agg = (
    filtered.groupby("Group", observed=True)
    .agg(
        buyers=("country", "size"),
        top_country=("country", lambda s: s.value_counts().index[0]),
        total_spend=("total_investment", "sum"),
        mean_spend=("total_investment", "mean"),
        median_spend=("total_investment", "median"),
        q25_spend=("total_investment", lambda s: np.percentile(s, 25)),
        q75_spend=("total_investment", lambda s: np.percentile(s, 75)),
        p10_spend=("total_investment", lambda s: np.percentile(s, 10)),
        p90_spend=("total_investment", lambda s: np.percentile(s, 90)),
        avg_price=("avg_price_per_unit", "mean"),
        avg_units=("units_purchased", "mean"),
        avg_sqft=("avg_sqft", "mean"),
        office_pct=("office_ratio", lambda s: s.mean() * 100),
        loan_pct=("loan_applied_encoded", lambda s: s.mean() * 100),
        corp_pct=("client_type_encoded", lambda s: s.mean() * 100),
        inv_pct=("acquisition_purpose_encoded", lambda s: s.mean() * 100),
        avg_age=("age", "mean"),
        avg_sat=("satisfaction_score", "mean"),
    )
    .reindex(active_groups)
    .reset_index()
)
group_agg["buyer_share"] = group_agg["buyers"] / len(filtered) * 100
group_agg["spend_share"] = group_agg["total_spend"] / filtered["total_investment"].sum() * 100

with tab_overview:
    ov1, ov2 = st.columns([1.65, 1])
    with ov1:
        st.markdown('<div class="chart-title">PCA Projection &amp; Cluster Centroids</div>', unsafe_allow_html=True)
        fig_pca = px.scatter(
            filtered.reset_index(),
            x="model_pca1",
            y="model_pca2",
            color="Group",
            category_orders={"Group": active_groups},
            color_discrete_map=color_map,
            opacity=0.68,
            hover_data={
                "client_id": True,
                "country": True,
                "region": True,
                "units_purchased": True,
                "total_investment": ":$,.0f",
                "satisfaction_score": True,
                "model_pca1": ":.2f",
                "model_pca2": ":.2f",
            },
            labels={
                "model_pca1": f"PC1 ({pca_var[0] * 100:.1f}%)",
                "model_pca2": f"PC2 ({pca_var[1] * 100:.1f}%)",
            },
        )
        fig_pca.update_traces(marker=dict(size=6.5, line=dict(width=0.35, color="rgba(255,255,255,0.45)")))
        centroids = (
            filtered.groupby("Group")[["model_pca1", "model_pca2"]]
            .mean()
            .reindex(active_groups)
            .reset_index()
        )
        fig_pca.add_trace(
            go.Scatter(
                x=centroids["model_pca1"],
                y=centroids["model_pca2"],
                mode="markers+text",
                text=centroids["Group"],
                textposition="top center",
                textfont=dict(size=10),
                marker=dict(symbol="diamond", size=12, color="#0F172A", line=dict(width=1.5, color="#FFFFFF")),
                name="Centroid",
                hovertemplate="<b>%{text} Centroid</b><br>PC1: %{x:.2f}<br>PC2: %{y:.2f}<extra></extra>",
            )
        )
        style_fig(fig_pca, height=390)
        st.plotly_chart(fig_pca, width="stretch", config=PLOT_CONFIG)

    with ov2:
        st.markdown('<div class="chart-title">Buyer Share by Group</div>', unsafe_allow_html=True)
        fig_donut = px.pie(
            group_agg,
            names="Group",
            values="buyers",
            color="Group",
            category_orders={"Group": active_groups},
            color_discrete_map=color_map,
            hole=0.6,
        )
        fig_donut.update_traces(
            textposition="outside",
            textinfo="percent",
            hovertemplate="<b>%{label}</b><br>Buyers: %{value:,}<br>Share: %{percent}<extra></extra>",
        )
        fig_donut.add_annotation(
            text=f"<b>{len(filtered):,}</b><br><span style='font-size:11px'>Buyers</span>",
            showarrow=False,
            font=dict(size=16),
        )
        style_fig(fig_donut, height=390, legend_top=False)
        fig_donut.update_layout(legend=dict(orientation="h", y=-0.08, x=0.5, xanchor="center", title_text=""))
        st.plotly_chart(fig_donut, width="stretch", config=PLOT_CONFIG)

    ov3, ov4 = st.columns(2)
    with ov3:
        st.markdown('<div class="chart-title">Total Spend Median &amp; Interquartile Range (P25–P75)</div>', unsafe_allow_html=True)
        fig_iqr = go.Figure()
        for _, row in group_agg.iterrows():
            col = color_map[row["Group"]]
            fig_iqr.add_trace(
                go.Scatter(
                    x=[row["p10_spend"], row["p90_spend"]],
                    y=[row["Group"], row["Group"]],
                    mode="lines",
                    line=dict(color=col, width=2),
                    opacity=0.4,
                    showlegend=False,
                    hoverinfo="skip",
                )
            )
            fig_iqr.add_trace(
                go.Scatter(
                    x=[row["q25_spend"], row["q75_spend"]],
                    y=[row["Group"], row["Group"]],
                    mode="lines",
                    line=dict(color=col, width=14),
                    opacity=0.82,
                    showlegend=False,
                    hovertemplate=(
                        f"<b>{row['Group']}</b><br>"
                        f"P10: ${row['p10_spend']:,.0f}<br>"
                        f"P25: ${row['q25_spend']:,.0f}<br>"
                        f"Median: ${row['median_spend']:,.0f}<br>"
                        f"P75: ${row['q75_spend']:,.0f}<br>"
                        f"P90: ${row['p90_spend']:,.0f}<extra></extra>"
                    ),
                )
            )
            fig_iqr.add_trace(
                go.Scatter(
                    x=[row["median_spend"]],
                    y=[row["Group"]],
                    mode="markers",
                    marker=dict(size=10, color="#FFFFFF", line=dict(color=col, width=2.5)),
                    showlegend=False,
                    hovertemplate=f"<b>{row['Group']} Median</b>: ${row['median_spend']:,.0f}<extra></extra>",
                )
            )
        fig_iqr.update_xaxes(tickprefix="$", tickformat="~s", showgrid=True, gridcolor="rgba(148, 163, 184, 0.18)")
        fig_iqr.update_yaxes(categoryorder="array", categoryarray=active_groups[::-1], showgrid=False)
        style_fig(fig_iqr, height=340, legend_top=False)
        st.plotly_chart(fig_iqr, width="stretch", config=PLOT_CONFIG)

    with ov4:
        st.markdown('<div class="chart-title">Buyer Share vs. Spend Share</div>', unsafe_allow_html=True)
        share_long = group_agg.melt(
            id_vars="Group",
            value_vars=["buyer_share", "spend_share"],
            var_name="Metric",
            value_name="Percent",
        )
        share_long["Metric"] = share_long["Metric"].map(
            {"buyer_share": "Buyer Share (%)", "spend_share": "Spend Share (%)"}
        )
        fig_share = px.bar(
            share_long,
            x="Group",
            y="Percent",
            color="Metric",
            barmode="group",
            color_discrete_sequence=["#2563EB", "#0D9488"],
            text=share_long["Percent"].map(lambda v: f"{v:.1f}%"),
            labels={"Percent": "Share (%)", "Group": ""},
        )
        fig_share.update_traces(textposition="outside", cliponaxis=False)
        fig_share.update_yaxes(range=[0, share_long["Percent"].max() * 1.2], ticksuffix="%")
        style_fig(fig_share, height=340)
        st.plotly_chart(fig_share, width="stretch", config=PLOT_CONFIG)

    ov5, ov6 = st.columns(2)
    with ov5:
        st.markdown('<div class="chart-title">Average Spend vs. Units Purchased</div>', unsafe_allow_html=True)
        fig_bubble = px.scatter(
            group_agg,
            x="avg_units",
            y="mean_spend",
            size="total_spend",
            color="Group",
            text="Group",
            color_discrete_map=color_map,
            size_max=56,
            custom_data=["buyers", "top_country", "total_spend"],
            labels={"avg_units": "Avg Units / Buyer", "mean_spend": "Avg Spend / Buyer ($)"},
        )
        fig_bubble.update_traces(
            textposition="top center",
            showlegend=False,
            hovertemplate=(
                "<b>%{text}</b> (%{customdata[1]})<br>"
                "Buyers: %{customdata[0]:,}<br>"
                "Total Spend: $%{customdata[2]:,.0f}<br>"
                "Avg Units: %{x:.2f}<br>"
                "Avg Spend: $%{y:,.0f}<extra></extra>"
            ),
        )
        fig_bubble.update_yaxes(tickprefix="$", tickformat="~s")
        style_fig(fig_bubble, height=350, legend_top=False)
        st.plotly_chart(fig_bubble, width="stretch", config=PLOT_CONFIG)

    with ov6:
        st.markdown('<div class="chart-title">Standardized Group Profile (Z-Score Radar)</div>', unsafe_allow_html=True)
        radar_cols = [
            "total_investment",
            "avg_price_per_unit",
            "units_purchased",
            "avg_sqft",
            "office_ratio",
            "age",
            "satisfaction_score",
            "loan_applied_encoded",
        ]
        radar_labels = [pretty_feature(c) for c in radar_cols]
        z_df = scaled_df.loc[filtered.index, radar_cols].copy()
        z_df["Group"] = filtered["Group"].values
        z_means = z_df.groupby("Group").mean().reindex(active_groups)
        fig_radar = go.Figure()
        for grp in active_groups:
            vals = z_means.loc[grp].tolist()
            fig_radar.add_trace(
                go.Scatterpolar(
                    r=vals + [vals[0]],
                    theta=radar_labels + [radar_labels[0]],
                    name=grp,
                    line=dict(color=color_map[grp], width=2),
                    fill="toself",
                    opacity=0.28,
                )
            )
        fig_radar.update_layout(
            height=350,
            margin=dict(l=38, r=38, t=34, b=18),
            paper_bgcolor="rgba(0,0,0,0)",
            polar=dict(
                bgcolor="rgba(0,0,0,0)",
                radialaxis=dict(visible=True, gridcolor="rgba(148, 163, 184, 0.25)", showline=False),
                angularaxis=dict(gridcolor="rgba(148, 163, 184, 0.25)"),
            ),
            legend=dict(orientation="h", yanchor="bottom", y=1.06, xanchor="center", x=0.5, title_text=""),
            font=dict(size=11),
        )
        st.plotly_chart(fig_radar, width="stretch", config=PLOT_CONFIG)

with tab_sensitivity:
    spec_summary, stability_df, base_labels = compute_sensitivity_study(
        encoded_df, scaled_df, FEATURE_SPECS, k, algorithm
    )
    st.markdown('<div class="chart-title">Feature-Set Ablation &amp; Resampling Summary (30 Subsamples at 80%)</div>', unsafe_allow_html=True)
    st.dataframe(
        spec_summary,
        hide_index=True,
        width="stretch",
        column_config={
            "Specification": "Feature Set",
            "Features": st.column_config.NumberColumn("Cols", format="%d"),
            "Silhouette": st.column_config.NumberColumn("Silhouette", format="%.4f"),
            "Davies_Bouldin": st.column_config.NumberColumn("Davies–Bouldin", format="%.4f"),
            "PCA_2D_Var": st.column_config.NumberColumn("PCA 2D Var", format="%.1f%%"),
            "ARI_vs_Full": st.column_config.NumberColumn("ARI vs Full K-Means", format="%.4f"),
            "Spend_R2": st.column_config.NumberColumn("Spend R²", format="%.2f%%"),
            "Stability_Median": st.column_config.NumberColumn("Median Stability ARI", format="%.3f"),
            "Stability_IQR": "Stability IQR",
        },
    )

    s1, s2 = st.columns(2)
    with s1:
        st.markdown('<div class="chart-title">Spend Variance Explained (R²) vs. Agreement with Full Model</div>', unsafe_allow_html=True)
        comp_melt = pd.DataFrame(
            {
                "Specification": list(spec_summary["Specification"]) * 2,
                "Metric": ["Spend R² (%)"] * len(spec_summary)
                + ["ARI vs Full (×100)"] * len(spec_summary),
                "Value": list(spec_summary["Spend_R2"])
                + list(spec_summary["ARI_vs_Full"] * 100),
            }
        )
        fig_abl = px.bar(
            comp_melt,
            x="Specification",
            y="Value",
            color="Metric",
            barmode="group",
            color_discrete_sequence=["#2563EB", "#D97706"],
            text=comp_melt["Value"].map(lambda v: f"{v:.1f}"),
            labels={"Value": "Score", "Specification": ""},
        )
        fig_abl.update_traces(textposition="outside", cliponaxis=False)
        fig_abl.update_yaxes(range=[-12, max(comp_melt["Value"].max() * 1.2, 65)])
        fig_abl.add_hline(y=0, line_color="rgba(148, 163, 184, 0.5)")
        style_fig(fig_abl, height=340)
        st.plotly_chart(fig_abl, width="stretch", config=PLOT_CONFIG)

    with s2:
        st.markdown('<div class="chart-title">Subsample Resampling Stability (ARI Distribution)</div>', unsafe_allow_html=True)
        fig_stab = px.box(
            stability_df,
            x="Specification",
            y="ARI",
            color="Specification",
            points="all",
            color_discrete_sequence=["#2563EB", "#0D9488", "#7C3AED"],
            labels={"ARI": "Adjusted Rand Index", "Specification": ""},
        )
        fig_stab.update_traces(showlegend=False, jitter=0.25, marker=dict(size=5, opacity=0.65))
        style_fig(fig_stab, height=340, legend_top=False)
        st.plotly_chart(fig_stab, width="stretch", config=PLOT_CONFIG)

    s3, s4 = st.columns(2)
    with s3:
        st.markdown('<div class="chart-title">Cluster Overlap: Original Full K-Means (K=4) vs. Active Model</div>', unsafe_allow_html=True)
        cross_df = pd.crosstab(frame["base_group"], frame["Group"]).reindex(columns=group_order, fill_value=0)
        fig_cross = px.imshow(
            cross_df,
            text_auto=True,
            aspect="auto",
            color_continuous_scale="Blues",
            labels={"x": f"{selected_spec} ({algorithm}, K={k})", "y": "Original Full K-Means (K=4)", "color": "Buyers"},
        )
        fig_cross.update_layout(
            height=360,
            margin=dict(l=10, r=10, t=16, b=10),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            coloraxis_showscale=False,
        )
        st.plotly_chart(fig_cross, width="stretch", config=PLOT_CONFIG)

    with s4:
        st.markdown('<div class="chart-title">Top PCA Feature Loadings (PC1 &amp; PC2)</div>', unsafe_allow_html=True)
        load_df = pca_loadings.copy()
        load_df["mag"] = load_df["PC1"].abs() + load_df["PC2"].abs()
        top_load = load_df.nlargest(min(12, len(load_df)), "mag").drop(columns="mag").reset_index()
        top_load["Feature"] = top_load["index"].map(pretty_feature)
        load_long = top_load.melt(id_vars="Feature", value_vars=["PC1", "PC2"], var_name="Component", value_name="Loading")
        fig_load = px.bar(
            load_long,
            x="Loading",
            y="Feature",
            color="Component",
            barmode="group",
            orientation="h",
            color_discrete_sequence=["#2563EB", "#0D9488"],
            labels={"Loading": "PCA Loading", "Feature": ""},
        )
        fig_load.add_vline(x=0, line_color="rgba(148, 163, 184, 0.55)")
        fig_load.update_xaxes(showgrid=True, gridcolor="rgba(148, 163, 184, 0.18)")
        fig_load.update_yaxes(categoryorder="array", categoryarray=top_load["Feature"].tolist()[::-1], showgrid=False)
        style_fig(fig_load, height=360)
        st.plotly_chart(fig_load, width="stretch", config=PLOT_CONFIG)

    st.markdown('<div class="chart-title">Standardized Cluster Centroid Heatmap (Z-Score)</div>', unsafe_allow_html=True)
    heat_z = scaled_df.loc[filtered.index, PROFILE_COLS].copy()
    heat_z["Group"] = filtered["Group"].values
    heat_mean = heat_z.groupby("Group").mean().reindex(active_groups)
    heat_mean.columns = [pretty_feature(c) for c in heat_mean.columns]
    fig_zheat = px.imshow(
        heat_mean.round(2),
        text_auto=".2f",
        aspect="auto",
        color_continuous_scale="RdBu_r",
        color_continuous_midpoint=0,
        labels={"x": "", "y": "", "color": "Z-Score"},
    )
    fig_zheat.update_layout(
        height=310,
        margin=dict(l=10, r=10, t=14, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig_zheat, width="stretch", config=PLOT_CONFIG)

with tab_behavior:
    b1, b2 = st.columns(2)
    with b1:
        st.markdown('<div class="chart-title">Purchase Purpose Share</div>', unsafe_allow_html=True)
        purpose_pct = (
            pd.crosstab(filtered["Group"], filtered["acquisition_purpose"], normalize="index")
            .reindex(active_groups)
            .mul(100)
            .reset_index()
            .melt(id_vars="Group", var_name="Purpose", value_name="Share")
        )
        fig_purp = px.bar(
            purpose_pct,
            x="Group",
            y="Share",
            color="Purpose",
            barmode="stack",
            color_discrete_sequence=["#2563EB", "#0D9488"],
            text=purpose_pct["Share"].map(lambda v: f"{v:.1f}%" if v >= 8 else ""),
            labels={"Share": "Share (%)", "Group": ""},
        )
        fig_purp.update_yaxes(range=[0, 100], ticksuffix="%")
        fig_purp.update_traces(textposition="inside", insidetextanchor="middle")
        style_fig(fig_purp, height=330)
        st.plotly_chart(fig_purp, width="stretch", config=PLOT_CONFIG)

    with b2:
        st.markdown('<div class="chart-title">Referral Channel Mix</div>', unsafe_allow_html=True)
        channel_pct = (
            pd.crosstab(filtered["Group"], filtered["referral_channel"], normalize="index")
            .reindex(active_groups)
            .mul(100)
            .reset_index()
            .melt(id_vars="Group", var_name="Channel", value_name="Share")
        )
        fig_chan = px.bar(
            channel_pct,
            x="Group",
            y="Share",
            color="Channel",
            barmode="stack",
            color_discrete_sequence=["#1D4ED8", "#0D9488", "#D97706"],
            text=channel_pct["Share"].map(lambda v: f"{v:.1f}%" if v >= 8 else ""),
            labels={"Share": "Share (%)", "Group": ""},
        )
        fig_chan.update_yaxes(range=[0, 100], ticksuffix="%")
        fig_chan.update_traces(textposition="inside", insidetextanchor="middle")
        style_fig(fig_chan, height=330)
        st.plotly_chart(fig_chan, width="stretch", config=PLOT_CONFIG)

    b3, b4 = st.columns(2)
    with b3:
        st.markdown('<div class="chart-title">Client Type Mix (Individual vs. Corporate)</div>', unsafe_allow_html=True)
        type_pct = (
            pd.crosstab(filtered["Group"], filtered["client_type"], normalize="index")
            .reindex(active_groups)
            .mul(100)
            .reset_index()
            .melt(id_vars="Group", var_name="Type", value_name="Share")
        )
        fig_type = px.bar(
            type_pct,
            x="Group",
            y="Share",
            color="Type",
            barmode="stack",
            color_discrete_sequence=["#7C3AED", "#94A3B8"],
            text=type_pct["Share"].map(lambda v: f"{v:.1f}%" if v >= 5 else ""),
            labels={"Share": "Share (%)", "Group": ""},
        )
        fig_type.update_yaxes(range=[0, 100], ticksuffix="%")
        fig_type.update_traces(textposition="inside", insidetextanchor="middle")
        style_fig(fig_type, height=330)
        st.plotly_chart(fig_type, width="stretch", config=PLOT_CONFIG)

    with b4:
        st.markdown('<div class="chart-title">Loan Application Rate</div>', unsafe_allow_html=True)
        loan_stats = (
            filtered.groupby("Group")["loan_applied_encoded"]
            .agg(applied="sum", total="size", rate=lambda s: s.mean() * 100)
            .reindex(active_groups)
            .reset_index()
        )
        fig_loan = px.bar(
            loan_stats,
            x="Group",
            y="rate",
            color="Group",
            color_discrete_map=color_map,
            text=loan_stats["rate"].map(lambda v: f"{v:.1f}%"),
            custom_data=["applied", "total"],
            labels={"rate": "Loan Applied (%)", "Group": ""},
        )
        fig_loan.update_traces(
            textposition="outside",
            showlegend=False,
            cliponaxis=False,
            hovertemplate="<b>%{x}</b><br>Rate: %{y:.1f}%<br>Applicants: %{customdata[0]} / %{customdata[1]}<extra></extra>",
        )
        fig_loan.update_yaxes(range=[0, max(55, loan_stats["rate"].max() * 1.24)], ticksuffix="%")
        style_fig(fig_loan, height=330, legend_top=False)
        st.plotly_chart(fig_loan, width="stretch", config=PLOT_CONFIG)

    b5, b6 = st.columns(2)
    with b5:
        st.markdown('<div class="chart-title">Total Spend Distribution</div>', unsafe_allow_html=True)
        fig_spend_v = px.violin(
            filtered,
            x="Group",
            y="total_investment",
            color="Group",
            category_orders={"Group": active_groups},
            color_discrete_map=color_map,
            box=True,
            points=False,
            labels={"total_investment": "Total Investment ($)", "Group": ""},
        )
        fig_spend_v.update_traces(showlegend=False)
        fig_spend_v.update_yaxes(tickprefix="$", tickformat="~s")
        style_fig(fig_spend_v, height=340, legend_top=False)
        st.plotly_chart(fig_spend_v, width="stretch", config=PLOT_CONFIG)

    with b6:
        st.markdown('<div class="chart-title">Buyer Age Distribution</div>', unsafe_allow_html=True)
        fig_age_v = px.violin(
            filtered,
            x="Group",
            y="age",
            color="Group",
            category_orders={"Group": active_groups},
            color_discrete_map=color_map,
            box=True,
            points=False,
            labels={"age": "Age (Years)", "Group": ""},
        )
        fig_age_v.update_traces(showlegend=False)
        style_fig(fig_age_v, height=340, legend_top=False)
        st.plotly_chart(fig_age_v, width="stretch", config=PLOT_CONFIG)

    b7, b8 = st.columns(2)
    with b7:
        st.markdown('<div class="chart-title">Satisfaction Score Distribution (1–5)</div>', unsafe_allow_html=True)
        sat_ct = (
            pd.crosstab(filtered["Group"], filtered["satisfaction_score"], normalize="index")
            .reindex(active_groups)
            .mul(100)
            .reset_index()
            .melt(id_vars="Group", var_name="Score", value_name="Share")
        )
        sat_ct["Score"] = sat_ct["Score"].astype(str)
        fig_sat_d = px.bar(
            sat_ct,
            x="Group",
            y="Share",
            color="Score",
            barmode="stack",
            color_discrete_sequence=["#DC2626", "#F97316", "#FACC15", "#0D9488", "#2563EB"],
            labels={"Share": "Share (%)", "Group": ""},
        )
        fig_sat_d.update_yaxes(range=[0, 100], ticksuffix="%")
        style_fig(fig_sat_d, height=350)
        st.plotly_chart(fig_sat_d, width="stretch", config=PLOT_CONFIG)

    with b8:
        st.markdown('<div class="chart-title">Feature Correlation Matrix (Pearson r)</div>', unsafe_allow_html=True)
        corr_df = filtered[PROFILE_COLS].corr()
        mask = np.triu(np.ones_like(corr_df, dtype=bool), k=1)
        corr_masked = corr_df.mask(mask)
        nice_names = [pretty_feature(c) for c in PROFILE_COLS]
        corr_masked.index = nice_names
        corr_masked.columns = nice_names
        fig_corr = px.imshow(
            corr_masked,
            text_auto=".2f",
            aspect="auto",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            labels={"x": "", "y": "", "color": "r"},
        )
        fig_corr.update_layout(
            height=350,
            margin=dict(l=10, r=10, t=14, b=10),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_corr, width="stretch", config=PLOT_CONFIG)

with tab_geo:
    gtl, gtr = st.columns([2.2, 1.3])
    with gtl:
        st.markdown('<div class="chart-title">Global Market Footprint</div>', unsafe_allow_html=True)
    with gtr:
        map_metric = (
            st.segmented_control(
                "Map Metric",
                ["Total Spend", "Buyers", "Avg Spend", "Loan Rate"],
                default="Total Spend",
                label_visibility="collapsed",
            )
            or "Total Spend"
        )

    country_stats = (
        filtered.groupby("country")
        .agg(
            buyers=("total_investment", "size"),
            total_spend=("total_investment", "sum"),
            mean_spend=("total_investment", "mean"),
            median_spend=("total_investment", "median"),
            loan_rate=("loan_applied_encoded", lambda s: s.mean() * 100),
            avg_units=("units_purchased", "mean"),
        )
        .reset_index()
    )
    country_stats["iso"] = country_stats["country"].map(ISO_MAP)
    metric_col_map = {
        "Total Spend": "total_spend",
        "Buyers": "buyers",
        "Avg Spend": "mean_spend",
        "Loan Rate": "loan_rate",
    }
    fig_map = px.choropleth(
        country_stats,
        locations="iso",
        color=metric_col_map[map_metric],
        hover_name="country",
        hover_data={
            "iso": False,
            "buyers": ":,",
            "total_spend": ":$,.0f",
            "mean_spend": ":$,.0f",
            "loan_rate": ":.1f",
            "avg_units": ":.2f",
        },
        color_continuous_scale="Blues",
        labels={
            "total_spend": "Total Spend",
            "buyers": "Buyers",
            "mean_spend": "Avg Spend",
            "loan_rate": "Loan Rate (%)",
            "avg_units": "Avg Units",
        },
    )
    fig_map.update_geos(
        projection_type="natural earth",
        showframe=False,
        showcoastlines=True,
        coastlinecolor="rgba(148, 163, 184, 0.45)",
        bgcolor="rgba(0,0,0,0)",
        landcolor="rgba(148, 163, 184, 0.14)",
    )
    fig_map.update_layout(
        height=390,
        margin=dict(l=0, r=0, t=8, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        coloraxis_colorbar=dict(title=map_metric, thickness=12, len=0.72),
    )
    st.plotly_chart(fig_map, width="stretch", config=PLOT_CONFIG)

    gc1, gc2 = st.columns(2)
    with gc1:
        st.markdown('<div class="chart-title">Countries by Total Spend</div>', unsafe_allow_html=True)
        top_c = country_stats.sort_values("total_spend", ascending=True)
        fig_c = px.bar(
            top_c,
            x="total_spend",
            y="country",
            orientation="h",
            text=top_c["total_spend"].map(fmt_currency),
            color_discrete_sequence=["#2563EB"],
            labels={"total_spend": "Total Spend ($)", "country": ""},
        )
        fig_c.update_traces(textposition="outside", cliponaxis=False)
        fig_c.update_xaxes(
            tickprefix="$",
            tickformat="~s",
            range=[0, top_c["total_spend"].max() * 1.18],
            showgrid=True,
            gridcolor="rgba(148, 163, 184, 0.18)",
        )
        fig_c.update_yaxes(showgrid=False)
        style_fig(fig_c, height=360, legend_top=False)
        st.plotly_chart(fig_c, width="stretch", config=PLOT_CONFIG)

    with gc2:
        st.markdown('<div class="chart-title">Mean vs. Median Spend by Country</div>', unsafe_allow_html=True)
        mm = country_stats.sort_values("mean_spend", ascending=False).melt(
            id_vars="country",
            value_vars=["mean_spend", "median_spend"],
            var_name="Statistic",
            value_name="Spend",
        )
        mm["Statistic"] = mm["Statistic"].map({"mean_spend": "Mean", "median_spend": "Median"})
        fig_mm = px.bar(
            mm,
            x="country",
            y="Spend",
            color="Statistic",
            barmode="group",
            color_discrete_sequence=["#2563EB", "#0D9488"],
            labels={"Spend": "Spend / Buyer ($)", "country": ""},
        )
        fig_mm.update_yaxes(tickprefix="$", tickformat="~s")
        style_fig(fig_mm, height=360)
        st.plotly_chart(fig_mm, width="stretch", config=PLOT_CONFIG)

    gc3, gc4 = st.columns(2)
    with gc3:
        st.markdown('<div class="chart-title">Top 12 Regions by Total Spend</div>', unsafe_allow_html=True)
        top_r = (
            filtered.groupby("region")["total_investment"]
            .sum()
            .nlargest(12)
            .sort_values(ascending=True)
            .reset_index()
        )
        fig_r = px.bar(
            top_r,
            x="total_investment",
            y="region",
            orientation="h",
            text=top_r["total_investment"].map(fmt_currency),
            color_discrete_sequence=["#0D9488"],
            labels={"total_investment": "Total Spend ($)", "region": ""},
        )
        fig_r.update_traces(textposition="outside", cliponaxis=False)
        fig_r.update_xaxes(
            tickprefix="$",
            tickformat="~s",
            range=[0, top_r["total_investment"].max() * 1.18],
            showgrid=True,
            gridcolor="rgba(148, 163, 184, 0.18)",
        )
        fig_r.update_yaxes(showgrid=False)
        style_fig(fig_r, height=370, legend_top=False)
        st.plotly_chart(fig_r, width="stretch", config=PLOT_CONFIG)

    with gc4:
        st.markdown('<div class="chart-title">Buyer Count Matrix (Country × Group)</div>', unsafe_allow_html=True)
        matrix_ct = pd.crosstab(filtered["country"], filtered["Group"]).reindex(
            columns=active_groups, fill_value=0
        )
        fig_heat = px.imshow(
            matrix_ct,
            text_auto=True,
            aspect="auto",
            color_continuous_scale="Blues",
            labels={"x": "", "y": "", "color": "Buyers"},
        )
        fig_heat.update_layout(
            height=370,
            margin=dict(l=10, r=10, t=16, b=10),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            coloraxis_showscale=False,
        )
        st.plotly_chart(fig_heat, width="stretch", config=PLOT_CONFIG)

with tab_portfolio:
    sold_filtered = listings_raw[
        (listings_raw["listing_status"] == "Sold")
        & (listings_raw["client_ref"].isin(filtered.index))
    ].copy()
    available_listings = listings_raw[listings_raw["listing_status"] == "Available"]

    p1, p2, p3, p4, p5 = st.columns(5)
    p1.metric("Sold Units", f"{len(sold_filtered):,}")
    p2.metric("Available Units", f"{len(available_listings):,}")
    p3.metric("Sales Volume", fmt_currency(sold_filtered["sale_price"].sum()))
    p4.metric(
        "Avg Sale Price",
        fmt_currency(sold_filtered["sale_price"].mean()) if len(sold_filtered) else "$0",
    )
    p5.metric(
        "Avg Price / SqFt",
        f"${sold_filtered['price_per_sqft'].mean():,.0f}" if len(sold_filtered) else "$0",
    )

    pr1, pr2 = st.columns([1.45, 1])
    with pr1:
        st.markdown('<div class="chart-title">Units by Tower (Sold vs. Available)</div>', unsafe_allow_html=True)
        t_sold = sold_filtered.groupby("tower_number").size().rename("Sold")
        t_avail = available_listings.groupby("tower_number").size().rename("Available")
        tower_df = (
            pd.concat([t_sold, t_avail], axis=1)
            .fillna(0)
            .astype(int)
            .reset_index()
            .melt(id_vars="tower_number", var_name="Status", value_name="Units")
        )
        fig_tower = px.bar(
            tower_df,
            x="tower_number",
            y="Units",
            color="Status",
            barmode="stack",
            color_discrete_map={"Sold": "#2563EB", "Available": "#94A3B8"},
            labels={"tower_number": "Tower", "Units": "Units"},
        )
        fig_tower.update_xaxes(dtick=1)
        style_fig(fig_tower, height=340)
        st.plotly_chart(fig_tower, width="stretch", config=PLOT_CONFIG)

    with pr2:
        st.markdown('<div class="chart-title">Sold Category Mix</div>', unsafe_allow_html=True)
        cat_df = sold_filtered["unit_category"].value_counts().reset_index()
        cat_df.columns = ["Category", "Units"]
        fig_cat = px.pie(
            cat_df,
            names="Category",
            values="Units",
            color="Category",
            color_discrete_map={"Apartment": "#2563EB", "Office": "#0D9488"},
            hole=0.58,
        )
        fig_cat.update_traces(textinfo="percent+label")
        style_fig(fig_cat, height=340, legend_top=False)
        fig_cat.update_layout(showlegend=False)
        st.plotly_chart(fig_cat, width="stretch", config=PLOT_CONFIG)

    pr3, pr4 = st.columns(2)
    with pr3:
        st.markdown('<div class="chart-title">Average Price per SqFt by Tower</div>', unsafe_allow_html=True)
        if len(sold_filtered):
            tower_ppsf = (
                sold_filtered.groupby("tower_number")["price_per_sqft"].mean().reset_index()
            )
            overall_ppsf = sold_filtered["price_per_sqft"].mean()
            fig_ppsf = px.bar(
                tower_ppsf,
                x="tower_number",
                y="price_per_sqft",
                color_discrete_sequence=["#0D9488"],
                labels={"tower_number": "Tower", "price_per_sqft": "Avg $ / SqFt"},
            )
            fig_ppsf.add_hline(
                y=overall_ppsf,
                line_dash="dash",
                line_color="#D97706",
                annotation_text=f"Mean ${overall_ppsf:.0f}",
                annotation_position="top right",
            )
            fig_ppsf.update_xaxes(dtick=1)
            fig_ppsf.update_yaxes(tickprefix="$")
            style_fig(fig_ppsf, height=340, legend_top=False)
            st.plotly_chart(fig_ppsf, width="stretch", config=PLOT_CONFIG)

    with pr4:
        st.markdown('<div class="chart-title">Office Unit Ratio by Buyer Group</div>', unsafe_allow_html=True)
        fig_off = px.bar(
            group_agg,
            x="Group",
            y="office_pct",
            color="Group",
            color_discrete_map=color_map,
            text=group_agg["office_pct"].map(lambda v: f"{v:.1f}%"),
            labels={"office_pct": "Office Share (%)", "Group": ""},
        )
        fig_off.update_traces(textposition="outside", showlegend=False, cliponaxis=False)
        fig_off.update_yaxes(range=[0, max(25, group_agg["office_pct"].max() * 1.25)], ticksuffix="%")
        style_fig(fig_off, height=340, legend_top=False)
        st.plotly_chart(fig_off, width="stretch", config=PLOT_CONFIG)

    pr5, pr6 = st.columns(2)
    with pr5:
        st.markdown('<div class="chart-title">Sale Price vs. Floor Area</div>', unsafe_allow_html=True)
        sample_df = (
            sold_filtered.sample(min(1600, len(sold_filtered)), random_state=42)
            if len(sold_filtered) > 0
            else sold_filtered
        )
        cat_colors = {"Apartment": "#2563EB", "Office": "#0D9488"}
        fig_sf = px.scatter(
            sample_df,
            x="floor_area_sqft",
            y="sale_price",
            color="unit_category",
            opacity=0.52,
            color_discrete_map=cat_colors,
            labels={"floor_area_sqft": "Floor Area (sqft)", "sale_price": "Sale Price ($)", "unit_category": ""},
        )
        for cat in ["Apartment", "Office"]:
            sub = sold_filtered[sold_filtered["unit_category"] == cat]
            if len(sub) >= 2:
                slope, intercept = np.polyfit(sub["floor_area_sqft"], sub["sale_price"], 1)
                xs = np.linspace(sub["floor_area_sqft"].min(), sub["floor_area_sqft"].max(), 50)
                fig_sf.add_trace(
                    go.Scatter(
                        x=xs,
                        y=slope * xs + intercept,
                        mode="lines",
                        line=dict(color=cat_colors[cat], width=2.4),
                        showlegend=False,
                        hovertemplate=f"{cat} Trend: ${slope:.0f}/sqft<extra></extra>",
                    )
                )
        fig_sf.update_yaxes(tickprefix="$", tickformat="~s")
        style_fig(fig_sf, height=340)
        st.plotly_chart(fig_sf, width="stretch", config=PLOT_CONFIG)

    with pr6:
        st.markdown('<div class="chart-title">Sale Price Distribution by Category</div>', unsafe_allow_html=True)
        fig_hist = px.histogram(
            sold_filtered,
            x="sale_price",
            color="unit_category",
            nbins=34,
            barmode="overlay",
            opacity=0.62,
            color_discrete_map={"Apartment": "#2563EB", "Office": "#0D9488"},
            labels={"sale_price": "Sale Price ($)", "count": "Units", "unit_category": ""},
        )
        fig_hist.update_xaxes(tickprefix="$", tickformat="~s")
        style_fig(fig_hist, height=340)
        st.plotly_chart(fig_hist, width="stretch", config=PLOT_CONFIG)

with tab_model:
    md1, md2 = st.columns(2)
    with md1:
        st.markdown('<div class="chart-title">Silhouette Score (K = 2–8)</div>', unsafe_allow_html=True)
        fig_sil = px.line(
            k_sweep,
            x="k",
            y="silhouette",
            color="algorithm",
            markers=True,
            color_discrete_map={"K-Means": "#2563EB", "Ward": "#0D9488"},
            labels={"k": "Number of Groups (K)", "silhouette": "Silhouette Score", "algorithm": ""},
        )
        fig_sil.add_vline(x=k, line_dash="dash", line_color="rgba(148, 163, 184, 0.75)")
        fig_sil.update_xaxes(dtick=1)
        style_fig(fig_sil, height=320)
        st.plotly_chart(fig_sil, width="stretch", config=PLOT_CONFIG)

    with md2:
        st.markdown('<div class="chart-title">Davies–Bouldin Index (Lower Is Better)</div>', unsafe_allow_html=True)
        fig_dbi = px.line(
            k_sweep,
            x="k",
            y="davies_bouldin",
            color="algorithm",
            markers=True,
            color_discrete_map={"K-Means": "#2563EB", "Ward": "#0D9488"},
            labels={"k": "Number of Groups (K)", "davies_bouldin": "Davies–Bouldin Index", "algorithm": ""},
        )
        fig_dbi.add_vline(x=k, line_dash="dash", line_color="rgba(148, 163, 184, 0.75)")
        fig_dbi.update_xaxes(dtick=1)
        style_fig(fig_dbi, height=320)
        st.plotly_chart(fig_dbi, width="stretch", config=PLOT_CONFIG)

    md3, md4 = st.columns(2)
    with md3:
        st.markdown('<div class="chart-title">K-Means Inertia (Elbow Curve)</div>', unsafe_allow_html=True)
        km_only = k_sweep[k_sweep["algorithm"] == "K-Means"]
        fig_elbow = px.line(
            km_only,
            x="k",
            y="inertia",
            markers=True,
            color_discrete_sequence=["#7C3AED"],
            labels={"k": "Number of Groups (K)", "inertia": "Inertia (WCSS)"},
        )
        fig_elbow.add_vline(x=k, line_dash="dash", line_color="rgba(148, 163, 184, 0.75)")
        fig_elbow.update_xaxes(dtick=1)
        style_fig(fig_elbow, height=330, legend_top=False)
        st.plotly_chart(fig_elbow, width="stretch", config=PLOT_CONFIG)

    with md4:
        st.markdown('<div class="chart-title">Per-Sample Silhouette Profile</div>', unsafe_allow_html=True)
        fig_sp = go.Figure()
        y_cursor = 0
        tick_pos = []
        tick_lbl = []
        for grp in group_order:
            vals = np.sort(frame.loc[frame["Group"] == grp, "sample_silhouette"].to_numpy())
            y_end = y_cursor + len(vals)
            fig_sp.add_trace(
                go.Scatter(
                    x=np.concatenate([[0], vals, [0]]),
                    y=np.concatenate([[y_cursor], np.arange(y_cursor, y_end), [y_end - 1]]),
                    fill="toself",
                    mode="lines",
                    line=dict(width=0.5, color=color_map[grp]),
                    fillcolor=color_map[grp],
                    opacity=0.82,
                    name=grp,
                    hoverinfo="name+x",
                )
            )
            tick_pos.append((y_cursor + y_end) / 2)
            tick_lbl.append(grp)
            y_cursor = y_end + 35
        fig_sp.add_vline(
            x=model_sil,
            line_dash="dash",
            line_color="#DC2626",
            annotation_text=f"Mean {model_sil:.3f}",
            annotation_position="top",
        )
        fig_sp.update_layout(
            height=330,
            margin=dict(l=10, r=12, t=28, b=10),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            showlegend=False,
            xaxis=dict(title="Silhouette Coefficient", gridcolor="rgba(148, 163, 184, 0.18)", zeroline=False),
            yaxis=dict(tickmode="array", tickvals=tick_pos, ticktext=tick_lbl, showgrid=False, zeroline=False),
        )
        st.plotly_chart(fig_sp, width="stretch", config=PLOT_CONFIG)

    st.markdown('<div class="chart-title">Segment Profile Summary</div>', unsafe_allow_html=True)
    prof_table = group_agg[
        [
            "Group",
            "buyers",
            "buyer_share",
            "top_country",
            "mean_spend",
            "median_spend",
            "avg_units",
            "avg_price",
            "avg_sqft",
            "office_pct",
            "loan_pct",
            "corp_pct",
            "inv_pct",
            "avg_age",
            "avg_sat",
        ]
    ]
    st.dataframe(
        prof_table,
        hide_index=True,
        width="stretch",
        column_config={
            "buyers": st.column_config.NumberColumn("Buyers", format="%d"),
            "buyer_share": st.column_config.ProgressColumn("Share", format="%.1f%%", min_value=0, max_value=100),
            "top_country": "Top Country",
            "mean_spend": st.column_config.NumberColumn("Mean Spend", format="$%,.0f"),
            "median_spend": st.column_config.NumberColumn("Median Spend", format="$%,.0f"),
            "avg_units": st.column_config.NumberColumn("Avg Units", format="%.2f"),
            "avg_price": st.column_config.NumberColumn("Avg Unit Price", format="$%,.0f"),
            "avg_sqft": st.column_config.NumberColumn("Avg SqFt", format="%,.0f"),
            "office_pct": st.column_config.NumberColumn("Office %", format="%.1f%%"),
            "loan_pct": st.column_config.NumberColumn("Loan %", format="%.1f%%"),
            "corp_pct": st.column_config.NumberColumn("Corporate %", format="%.1f%%"),
            "inv_pct": st.column_config.NumberColumn("Investment %", format="%.1f%%"),
            "avg_age": st.column_config.NumberColumn("Avg Age", format="%.1f"),
            "avg_sat": st.column_config.NumberColumn("Satisfaction", format="%.2f"),
        },
    )

    dl1, dl2, dl3 = st.columns([2.6, 1, 1])
    with dl1:
        st.markdown('<div class="chart-title">Buyer Directory</div>', unsafe_allow_html=True)
    directory = (
        filtered.reset_index()[
            [
                "client_id",
                "Group",
                "country",
                "region",
                "client_type",
                "acquisition_purpose",
                "referral_channel",
                "loan_applied",
                "age",
                "units_purchased",
                "total_investment",
                "avg_price_per_unit",
                "satisfaction_score",
            ]
        ]
        .sort_values("total_investment", ascending=False)
    )
    with dl2:
        st.download_button(
            "Export Buyers CSV",
            data=directory.to_csv(index=False).encode("utf-8"),
            file_name=f"buyer_segments_{algorithm.lower()}_k{k}.csv",
            mime="text/csv",
            width="stretch",
        )
    with dl3:
        st.download_button(
            "Export Metrics CSV",
            data=k_sweep.to_csv(index=False).encode("utf-8"),
            file_name=f"model_metrics_{algorithm.lower()}.csv",
            mime="text/csv",
            width="stretch",
        )
    st.dataframe(
        directory,
        hide_index=True,
        width="stretch",
        height=340,
        column_config={
            "client_id": "Client ID",
            "country": "Country",
            "region": "Region",
            "client_type": "Type",
            "acquisition_purpose": "Purpose",
            "referral_channel": "Channel",
            "loan_applied": "Loan",
            "age": st.column_config.NumberColumn("Age", format="%d"),
            "units_purchased": st.column_config.NumberColumn("Units", format="%d"),
            "total_investment": st.column_config.NumberColumn("Total Spend", format="$%,.0f"),
            "avg_price_per_unit": st.column_config.NumberColumn("Avg Unit Price", format="$%,.0f"),
            "satisfaction_score": st.column_config.NumberColumn("Satisfaction", format="%d / 5"),
        },
    )
