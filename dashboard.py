from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = (
    BASE_DIR / "data"
    if (BASE_DIR / "data").exists()
    else BASE_DIR / "buyer-segmentation" / "data"
)

BG = "#0B0F14"
CARD = "#111820"
BORDER = "#1E293B"
TEXT = "#F1F5F9"
MUTED = "#94A3B8"
GRID = "#1A2433"

CYAN = "#22D3EE"
AMBER = "#F59E0B"
VIOLET = "#A78BFA"
ROSE = "#FB7185"
PALETTE = [CYAN, AMBER, VIOLET, ROSE]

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

PLOT_CFG = {"displayModeBar": False}

st.set_page_config(
    page_title="Parcl · Market View",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        header[data-testid="stHeader"] {background: rgba(11, 15, 20, 0.9);}
        .stApp {
            background: #0B0F14;
            color: #F1F5F9;
        }
        .block-container {
            padding-top: 3.3rem;
            padding-bottom: 2.5rem;
            max-width: 1280px;
        }
        .brand {
            display: flex;
            align-items: center;
            gap: 0.55rem;
            font-size: 1.28rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: #F8FAFC;
            padding-top: 0.25rem;
        }
        .brand-dot {
            width: 10px;
            height: 10px;
            border-radius: 999px;
            background: #22D3EE;
            box-shadow: 0 0 12px #22D3EE;
            display: inline-block;
        }
        .hero-card {
            background: linear-gradient(135deg, #111820 0%, #0F1C26 100%);
            border: 1px solid #1E293B;
            border-radius: 14px;
            padding: 1rem 1.2rem;
            height: 100%;
        }
        .hc-lbl {
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #94A3B8;
            font-weight: 600;
        }
        .hc-val {
            font-size: clamp(1.9rem, 3.2vw, 2.5rem);
            font-weight: 800;
            color: #F8FAFC;
            letter-spacing: -0.03em;
            line-height: 1.15;
            margin-top: 0.15rem;
        }
        .hc-sub {
            font-size: 0.82rem;
            color: #22D3EE;
            margin-top: 0.18rem;
            font-weight: 600;
        }
        .mini-grid {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 0.65rem;
        }
        .mini-card {
            background: #111820;
            border: 1px solid #1E293B;
            border-radius: 12px;
            padding: 0.78rem 0.95rem;
        }
        .mc-lbl {
            font-size: 0.69rem;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            color: #94A3B8;
            font-weight: 600;
        }
        .mc-val {
            font-size: clamp(1.2rem, 2vw, 1.55rem);
            font-weight: 750;
            color: #F8FAFC;
            letter-spacing: -0.02em;
            white-space: nowrap;
            margin-top: 0.12rem;
        }
        .sec-lbl {
            font-size: 0.9rem;
            font-weight: 650;
            color: #E2E8F0;
            margin: 0.15rem 0 0.35rem 0;
            letter-spacing: -0.01em;
        }
        .split-card {
            background: #111820;
            border: 1px solid #1E293B;
            border-radius: 12px;
            padding: 0.85rem 1rem;
        }
        .split-title {
            font-size: 0.74rem;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            color: #94A3B8;
            font-weight: 650;
            margin-bottom: 0.5rem;
        }
        .split-row {
            margin-bottom: 0.48rem;
        }
        .split-meta {
            display: flex;
            justify-content: space-between;
            font-size: 0.82rem;
            color: #E2E8F0;
            margin-bottom: 0.2rem;
        }
        .split-meta span:last-child {
            color: #94A3B8;
            font-weight: 600;
        }
        .split-track {
            height: 6px;
            background: #1E293B;
            border-radius: 999px;
            overflow: hidden;
        }
        .split-fill {
            height: 100%;
            border-radius: 999px;
        }
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background: #111820;
            border: 1px solid #1E293B !important;
            border-radius: 14px !important;
            padding: 0.85rem 1rem !important;
        }
        div[data-testid="stTabs"] [data-baseweb="tab-list"] {
            gap: 0.35rem;
            border-bottom: 1px solid #1E293B;
            margin: 0.6rem 0 0.9rem 0;
            padding-bottom: 0.35rem;
        }
        div[data-testid="stTabs"] button[data-baseweb="tab"] {
            padding: 0.36rem 0.82rem;
            font-size: 0.85rem;
            font-weight: 600;
            color: #94A3B8;
            border-radius: 8px;
            background: transparent;
        }
        div[data-testid="stTabs"] button[aria-selected="true"] {
            color: #0B0F14;
            background: #22D3EE;
        }
        div[data-testid="stExpander"] {
            background: #111820;
            border: 1px solid #1E293B;
            border-radius: 10px;
            margin-bottom: 0.7rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def fmt_money(val: float) -> str:
    if val >= 1_000_000_000:
        return f"${val / 1_000_000_000:.2f}B"
    if val >= 1_000_000:
        return f"${val / 1_000_000:.2f}M"
    if val >= 1_000:
        return f"${val / 1_000:.0f}K"
    return f"${val:,.0f}"


def dark_plot(fig: go.Figure, height: int = 290, legend: bool = False) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=18, t=26 if legend else 10, b=8),
        paper_bgcolor=CARD,
        plot_bgcolor=CARD,
        font=dict(color=TEXT, size=12),
        showlegend=legend,
        hoverlabel=dict(bgcolor="#0B0F14", bordercolor=BORDER, font_color=TEXT, font_size=12),
    )
    if legend:
        fig.update_layout(
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="left",
                x=0,
                title_text="",
                font=dict(color=MUTED, size=11),
            )
        )
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor=BORDER, tickfont=dict(color=MUTED))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, tickfont=dict(color=MUTED))
    return fig


def split_card_html(title: str, series: pd.Series, total: int, colors: list[str]) -> str:
    rows = ""
    for i, (name, cnt) in enumerate(series.items()):
        pct = cnt / total * 100 if total else 0
        col = colors[i % len(colors)]
        rows += (
            f'<div class="split-row">'
            f'<div class="split-meta"><span>{name}</span><span>{pct:.0f}% · {int(cnt):,}</span></div>'
            f'<div class="split-track"><div class="split-fill" style="width:{pct:.1f}%;background:{col};"></div></div>'
            f"</div>"
        )
    return f'<div class="split-card"><div class="split-title">{title}</div>{rows}</div>'


@st.cache_data
def load_all():
    profiles = pd.read_csv(DATA_DIR / "clustered_buyer_profiles.csv").set_index("client_id")
    clients = pd.read_csv(DATA_DIR / "cleaned_clients.csv", index_col="client_id")
    scaled = pd.read_csv(DATA_DIR / "scaled_features.csv", index_col="client_id").loc[
        profiles.index
    ]
    listings = pd.read_csv(DATA_DIR / "cleaned_listings.csv")
    listings["price_per_sqft"] = listings["sale_price"] / listings["floor_area_sqft"]
    ablation = pd.read_csv(DATA_DIR / "feature_ablation_metrics.csv")
    monthly = pd.read_csv(DATA_DIR / "monthly_sales_metrics.csv")

    cols = [
        "country",
        "region",
        "client_type",
        "acquisition_purpose",
        "referral_channel",
        "loan_applied",
    ]
    buyers = profiles.join(clients[cols], validate="one_to_one")
    buyers["Geography"] = buyers["kmeans_cluster"].map(
        {0: "USA", 1: "Mexico", 2: "Canada", 3: "Europe & Aus."}
    )

    with threadpool_limits(limits=1):
        lbl = KMeans(n_clusters=4, random_state=42, n_init=25).fit_predict(
            scaled[PURCHASE_COLS].to_numpy()
        )
    order = (
        pd.DataFrame({"l": lbl, "s": buyers["total_investment"].values})
        .groupby("l")["s"]
        .mean()
        .sort_values()
        .index
    )
    tiers = ["Low", "Mid", "High", "Top"]
    tmap = {int(old): tiers[i] for i, old in enumerate(order)}
    buyers["Spending"] = [tmap[int(v)] for v in lbl]

    return buyers, listings, ablation, monthly


buyers_all, listings_all, ablation_df, monthly_df = load_all()

top_l, top_r = st.columns([2.1, 1])
with top_l:
    st.markdown(
        '<div class="brand"><span class="brand-dot"></span>Parcl Analytics</div>',
        unsafe_allow_html=True,
    )
with top_r:
    mode = (
        st.segmented_control(
            "Mode",
            ["Geography", "Spending"],
            default="Geography",
            label_visibility="collapsed",
        )
        or "Geography"
    )

with st.expander("Filters", expanded=False):
    fc1, fc2 = st.columns(2)
    with fc1:
        all_c = sorted(buyers_all["country"].unique())
        sel_c = st.multiselect("Country", all_c, default=all_c)
        all_t = sorted(buyers_all["client_type"].unique())
        sel_t = st.multiselect("Buyer type", all_t, default=all_t)
        all_l = sorted(buyers_all["loan_applied"].unique())
        sel_l = st.multiselect("Loan applied", all_l, default=all_l)
    with fc2:
        all_p = sorted(buyers_all["acquisition_purpose"].unique())
        sel_p = st.multiselect("Purpose", all_p, default=all_p)
        all_ch = sorted(buyers_all["referral_channel"].unique())
        sel_ch = st.multiselect("Channel", all_ch, default=all_ch)

group_order = (
    ["USA", "Europe & Aus.", "Canada", "Mexico"]
    if mode == "Geography"
    else ["Top", "High", "Mid", "Low"]
)
color_map = {g: PALETTE[i] for i, g in enumerate(group_order)}

df = buyers_all[
    buyers_all["country"].isin(sel_c)
    & buyers_all["client_type"].isin(sel_t)
    & buyers_all["acquisition_purpose"].isin(sel_p)
    & buyers_all["referral_channel"].isin(sel_ch)
    & buyers_all["loan_applied"].isin(sel_l)
].copy()

if df.empty:
    st.warning("No matching records.")
    st.stop()

active_groups = [g for g in group_order if g in df[mode].unique()]

hero_l, hero_r = st.columns([1.25, 1], gap="medium")
with hero_l:
    with st.container(border=True):
        st.markdown(
            f'<div class="hc-lbl">Total sales volume</div>'
            f'<div class="hc-val">{fmt_money(df["total_investment"].sum())}</div>'
            f'<div class="hc-sub">{int(df["units_purchased"].sum()):,} units across 20 towers</div>',
            unsafe_allow_html=True,
        )
        mdf = monthly_df.copy()
        mdf["date"] = pd.to_datetime(mdf["year_month"] + "-01")
        fig_spark = go.Figure(
            go.Scatter(
                x=mdf["date"],
                y=mdf["sales_volume"],
                mode="lines",
                line=dict(color=CYAN, width=2.2),
                fill="tozeroy",
                fillcolor="rgba(34, 211, 238, 0.14)",
                hovertemplate="%{x|%b %Y}: $%{y:,.0f}<extra></extra>",
            )
        )
        fig_spark.update_layout(
            height=78,
            margin=dict(l=0, r=0, t=8, b=0),
            paper_bgcolor=CARD,
            plot_bgcolor=CARD,
            showlegend=False,
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
        )
        st.plotly_chart(fig_spark, width="stretch", config=PLOT_CFG)

with hero_r:
    st.markdown(
        f"""
        <div class="mini-grid">
            <div class="mini-card">
                <div class="mc-lbl">Buyers</div>
                <div class="mc-val">{len(df):,}</div>
            </div>
            <div class="mini-card">
                <div class="mc-lbl">Median spend</div>
                <div class="mc-val">{fmt_money(df['total_investment'].median())}</div>
            </div>
            <div class="mini-card">
                <div class="mc-lbl">Avg units</div>
                <div class="mc-val">{df['units_purchased'].mean():.2f}</div>
            </div>
            <div class="mini-card">
                <div class="mc-lbl">Loan rate</div>
                <div class="mc-val">{df['loan_applied_encoded'].mean()*100:.1f}%</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

t_snap, t_reg, t_tow, t_buy = st.tabs(["Snapshot", "Regions", "Towers", "Buyers"])

with t_snap:
    s1, s2 = st.columns([1.25, 1], gap="medium")
    with s1:
        with st.container(border=True):
            st.markdown('<div class="sec-lbl">Spend range by group</div>', unsafe_allow_html=True)
            gstat = (
                df.groupby(mode)["total_investment"]
                .agg(
                    q25=lambda s: np.percentile(s, 25),
                    med="median",
                    q75=lambda s: np.percentile(s, 75),
                )
                .reindex(active_groups)
            )
            fig_r = go.Figure()
            for grp in active_groups[::-1]:
                r = gstat.loc[grp]
                col = color_map[grp]
                fig_r.add_trace(
                    go.Scatter(
                        x=[r["q25"], r["q75"]],
                        y=[grp, grp],
                        mode="lines",
                        line=dict(color=col, width=10),
                        opacity=0.45,
                        hovertemplate=(
                            f"<b>{grp}</b><br>P25: ${r['q25']:,.0f}<br>"
                            f"Median: ${r['med']:,.0f}<br>P75: ${r['q75']:,.0f}<extra></extra>"
                        ),
                    )
                )
                fig_r.add_trace(
                    go.Scatter(
                        x=[r["med"]],
                        y=[grp],
                        mode="markers+text",
                        text=[fmt_money(r["med"])],
                        textposition="top center",
                        textfont=dict(color=TEXT, size=11),
                        marker=dict(size=10, color=col, line=dict(color=CARD, width=2)),
                        hovertemplate=f"<b>{grp}</b>: ${r['med']:,.0f}<extra></extra>",
                    )
                )
            fig_r.update_xaxes(tickprefix="$", tickformat="~s", showgrid=True, gridcolor=GRID)
            fig_r.update_yaxes(showgrid=False)
            dark_plot(fig_r, height=275)
            st.plotly_chart(fig_r, width="stretch", config=PLOT_CFG)

    with s2:
        with st.container(border=True):
            st.markdown('<div class="sec-lbl">Buyers by group</div>', unsafe_allow_html=True)
            cnt = df[mode].value_counts().reindex(active_groups).reset_index()
            cnt.columns = ["Group", "Buyers"]
            fig_d = px.pie(
                cnt,
                names="Group",
                values="Buyers",
                hole=0.68,
                color="Group",
                color_discrete_map=color_map,
            )
            fig_d.update_traces(
                textposition="inside",
                textinfo="percent",
                textfont=dict(color="#0B0F14", size=11),
                marker=dict(line=dict(color=CARD, width=2)),
                hovertemplate="<b>%{label}</b><br>%{value:,} (%{percent})<extra></extra>",
            )
            fig_d.add_annotation(
                text=f"<b>{len(df):,}</b><br><span style='font-size:10px;color:{MUTED}'>buyers</span>",
                showarrow=False,
                font=dict(size=16, color=TEXT),
            )
            dark_plot(fig_d, height=275, legend=True)
            fig_d.update_layout(legend=dict(orientation="h", y=-0.1, x=0.5, xanchor="center", title_text=""))
            st.plotly_chart(fig_d, width="stretch", config=PLOT_CFG)

    with st.container(border=True):
        st.markdown('<div class="sec-lbl">Spend variance explained by model</div>', unsafe_allow_html=True)
        ab_rows = [
            ("With country (33 inputs)", float(ablation_df.iloc[0]["spend_r2_pct"]), "#475569"),
            ("No country (13 inputs)", float(ablation_df.iloc[1]["spend_r2_pct"]), AMBER),
            ("Purchases only (5 inputs)", float(ablation_df.iloc[2]["spend_r2_pct"]), CYAN),
        ]
        html_ab = "".join(
            f'<div class="split-row">'
            f'<div class="split-meta"><span>{lbl}</span><span>{val:.1f}%</span></div>'
            f'<div class="split-track" style="height:9px;"><div class="split-fill" style="width:{val:.1f}%;background:{col};"></div></div>'
            f"</div>"
            for lbl, val, col in ab_rows
        )
        st.markdown(html_ab, unsafe_allow_html=True)

    q1, q2, q3, q4 = st.columns(4, gap="small")
    with q1:
        st.markdown(
            split_card_html("Channel", df["referral_channel"].value_counts(), len(df), [CYAN, AMBER, ROSE]),
            unsafe_allow_html=True,
        )
    with q2:
        st.markdown(
            split_card_html("Loan", df["loan_applied"].value_counts(), len(df), [VIOLET, AMBER]),
            unsafe_allow_html=True,
        )
    with q3:
        st.markdown(
            split_card_html("Purpose", df["acquisition_purpose"].value_counts(), len(df), [CYAN, VIOLET]),
            unsafe_allow_html=True,
        )
    with q4:
        st.markdown(
            split_card_html("Type", df["client_type"].value_counts(), len(df), [MUTED, ROSE]),
            unsafe_allow_html=True,
        )

with t_reg:
    with st.container(border=True):
        rh1, rh2 = st.columns([2.2, 1])
        with rh1:
            st.markdown('<div class="sec-lbl">World footprint</div>', unsafe_allow_html=True)
        with rh2:
            rmap = (
                st.segmented_control(
                    "Map",
                    ["Buyers", "Volume"],
                    default="Buyers",
                    label_visibility="collapsed",
                )
                or "Buyers"
            )
        cdf = (
            df.groupby("country")
            .agg(Buyers=("total_investment", "size"), Volume=("total_investment", "sum"))
            .reset_index()
        )
        cdf["iso"] = cdf["country"].map(ISO_MAP)
        fig_m = px.choropleth(
            cdf,
            locations="iso",
            color=rmap,
            hover_name="country",
            hover_data={"iso": False, "Buyers": ":,", "Volume": ":$,.0f"},
            color_continuous_scale=[[0, "#164E63"], [0.5, "#06B6D4"], [1, AMBER]],
        )
        fig_m.update_geos(
            projection_type="natural earth",
            showframe=False,
            showcoastlines=True,
            coastlinecolor="#334155",
            landcolor="#1A2433",
            bgcolor=CARD,
        )
        fig_m.update_layout(
            height=330,
            margin=dict(l=0, r=0, t=4, b=0),
            paper_bgcolor=CARD,
            coloraxis_colorbar=dict(title=dict(text=rmap, font=dict(color=MUTED)), tickfont=dict(color=MUTED), thickness=10, len=0.7),
        )
        st.plotly_chart(fig_m, width="stretch", config=PLOT_CFG)

    r1, r2 = st.columns(2, gap="medium")
    with r1:
        with st.container(border=True):
            st.markdown('<div class="sec-lbl">Buyers by country</div>', unsafe_allow_html=True)
            cs = cdf.sort_values("Buyers", ascending=True)
            fig_c = px.bar(
                cs,
                x="Buyers",
                y="country",
                orientation="h",
                text=cs["Buyers"].map(lambda v: f"{v:,} ({v/len(df)*100:.1f}%)"),
                color_discrete_sequence=[CYAN],
            )
            fig_c.update_traces(textposition="outside", cliponaxis=False, textfont=dict(color=TEXT, size=10.5))
            fig_c.update_xaxes(range=[0, cs["Buyers"].max() * 1.42], showgrid=True, gridcolor=GRID, title="")
            fig_c.update_yaxes(showgrid=False, title="")
            dark_plot(fig_c, height=310)
            fig_c.update_layout(margin=dict(l=6, r=36, t=8, b=6))
            st.plotly_chart(fig_c, width="stretch", config=PLOT_CFG)

    with r2:
        with st.container(border=True):
            st.markdown('<div class="sec-lbl">Top 10 regions by volume</div>', unsafe_allow_html=True)
            rg = (
                df.groupby("region")["total_investment"]
                .sum()
                .nlargest(10)
                .sort_values(ascending=True)
                .reset_index()
            )
            fig_rg = px.bar(
                rg,
                x="total_investment",
                y="region",
                orientation="h",
                text=rg["total_investment"].map(fmt_money),
                color_discrete_sequence=[AMBER],
            )
            fig_rg.update_traces(textposition="outside", cliponaxis=False, textfont=dict(color=TEXT, size=10.5))
            fig_rg.update_xaxes(range=[0, rg["total_investment"].max() * 1.26], tickprefix="$", tickformat="~s", showgrid=True, gridcolor=GRID, title="")
            fig_rg.update_yaxes(showgrid=False, title="")
            dark_plot(fig_rg, height=310)
            fig_rg.update_layout(margin=dict(l=6, r=30, t=8, b=6))
            st.plotly_chart(fig_rg, width="stretch", config=PLOT_CFG)

with t_tow:
    sold = listings_all[
        (listings_all["listing_status"] == "Sold")
        & (listings_all["client_ref"].isin(df.index))
    ].copy()
    avail = listings_all[listings_all["listing_status"] == "Available"]

    st.markdown(
        f"""
        <div class="mini-grid" style="grid-template-columns:repeat(auto-fit,minmax(140px,1fr));margin-bottom:0.85rem;">
            <div class="mini-card"><div class="mc-lbl">Sold</div><div class="mc-val">{len(sold):,}</div></div>
            <div class="mini-card"><div class="mc-lbl">Available</div><div class="mc-val">{len(avail):,}</div></div>
            <div class="mini-card"><div class="mc-lbl">Avg price</div><div class="mc-val">{fmt_money(sold['sale_price'].mean()) if len(sold) else '$0'}</div></div>
            <div class="mini-card"><div class="mc-lbl">Avg $/sqft</div><div class="mc-val">${sold['price_per_sqft'].mean():,.0f}</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        st.markdown('<div class="sec-lbl">Monthly sales volume (2024–2025)</div>', unsafe_allow_html=True)
        mdf = monthly_df.copy()
        mdf["date"] = pd.to_datetime(mdf["year_month"] + "-01")
        fig_mo = go.Figure(
            go.Scatter(
                x=mdf["date"],
                y=mdf["sales_volume"],
                mode="lines+markers",
                line=dict(color=CYAN, width=2.4),
                marker=dict(size=5.5, color=CYAN),
                fill="tozeroy",
                fillcolor="rgba(34, 211, 238, 0.12)",
                hovertemplate="%{x|%b %Y}: $%{y:,.0f}<extra></extra>",
            )
        )
        fig_mo.update_yaxes(tickprefix="$", tickformat="~s", title="")
        fig_mo.update_xaxes(title="", showgrid=False)
        dark_plot(fig_mo, height=235)
        st.plotly_chart(fig_mo, width="stretch", config=PLOT_CFG)

    tw1, tw2 = st.columns([1, 1.35], gap="medium")
    with tw1:
        with st.container(border=True):
            st.markdown('<div class="sec-lbl">Price per sqft</div>', unsafe_allow_html=True)
            if len(sold):
                pp = (
                    sold.groupby("unit_category")["price_per_sqft"]
                    .mean()
                    .reindex(["Apartment", "Office"])
                    .dropna()
                    .reset_index()
                )
                fig_pp = px.bar(
                    pp,
                    x="unit_category",
                    y="price_per_sqft",
                    color="unit_category",
                    color_discrete_map={"Apartment": CYAN, "Office": AMBER},
                    text=pp["price_per_sqft"].map(lambda v: f"${v:,.0f}"),
                )
                fig_pp.update_traces(textposition="outside", cliponaxis=False, width=0.45, textfont=dict(color=TEXT))
                fig_pp.update_yaxes(range=[0, pp["price_per_sqft"].max() * 1.25], tickprefix="$", title="")
                fig_pp.update_xaxes(title="")
                dark_plot(fig_pp, height=265)
                st.plotly_chart(fig_pp, width="stretch", config=PLOT_CFG)

    with tw2:
        with st.container(border=True):
            st.markdown('<div class="sec-lbl">Size vs. sale price</div>', unsafe_allow_html=True)
            samp = sold.sample(min(1000, len(sold)), random_state=42) if len(sold) else sold
            cmap_u = {"Apartment": CYAN, "Office": AMBER}
            fig_sz = px.scatter(
                samp,
                x="floor_area_sqft",
                y="sale_price",
                color="unit_category",
                color_discrete_map=cmap_u,
                opacity=0.45,
                labels={"floor_area_sqft": "Sqft", "sale_price": "Price", "unit_category": ""},
            )
            for ucat in ["Apartment", "Office"]:
                sub = sold[sold["unit_category"] == ucat]
                if len(sub) >= 2:
                    sl, ic = np.polyfit(sub["floor_area_sqft"], sub["sale_price"], 1)
                    xs = np.linspace(sub["floor_area_sqft"].min(), sub["floor_area_sqft"].max(), 20)
                    fig_sz.add_trace(
                        go.Scatter(
                            x=xs,
                            y=sl * xs + ic,
                            mode="lines",
                            line=dict(color=cmap_u[ucat], width=2.3),
                            showlegend=False,
                            hovertemplate=f"{ucat}: +${sl:.0f}/sqft<extra></extra>",
                        )
                    )
            fig_sz.update_yaxes(tickprefix="$", tickformat="~s", title="")
            fig_sz.update_xaxes(title="Sqft")
            dark_plot(fig_sz, height=265, legend=True)
            st.plotly_chart(fig_sz, width="stretch", config=PLOT_CFG)

    with st.container(border=True):
        st.markdown('<div class="sec-lbl">Units by tower</div>', unsafe_allow_html=True)
        ts = sold.groupby("tower_number").size().rename("Sold")
        ta = avail.groupby("tower_number").size().rename("Available")
        tdf = (
            pd.concat([ts, ta], axis=1)
            .fillna(0)
            .astype(int)
            .reset_index()
            .melt(id_vars="tower_number", var_name="Status", value_name="Units")
        )
        fig_tw = px.bar(
            tdf,
            x="tower_number",
            y="Units",
            color="Status",
            barmode="stack",
            color_discrete_map={"Sold": CYAN, "Available": "#263244"},
            labels={"tower_number": "Tower", "Units": "", "Status": ""},
        )
        fig_tw.update_xaxes(dtick=1, title="Tower")
        fig_tw.update_yaxes(title="")
        dark_plot(fig_tw, height=245, legend=True)
        st.plotly_chart(fig_tw, width="stretch", config=PLOT_CFG)

with t_buy:
    b1, b2 = st.columns(2, gap="medium")
    with b1:
        with st.container(border=True):
            st.markdown('<div class="sec-lbl">Spend distribution</div>', unsafe_allow_html=True)
            fig_h = px.histogram(df, x="total_investment", nbins=26, color_discrete_sequence=[CYAN])
            fig_h.update_traces(marker_line_color=CARD, marker_line_width=0.6)
            fig_h.update_xaxes(tickprefix="$", tickformat="~s", title="")
            fig_h.update_yaxes(title="")
            dark_plot(fig_h, height=235)
            st.plotly_chart(fig_h, width="stretch", config=PLOT_CFG)

    with b2:
        with st.container(border=True):
            st.markdown('<div class="sec-lbl">Satisfaction (1–5)</div>', unsafe_allow_html=True)
            sat = df["satisfaction_score"].value_counts().sort_index().reset_index()
            sat.columns = ["Rating", "Buyers"]
            sat["Rating"] = sat["Rating"].astype(str)
            fig_s = px.bar(
                sat,
                x="Rating",
                y="Buyers",
                text=sat["Buyers"].map(lambda v: f"{v:,}"),
                color_discrete_sequence=[VIOLET],
            )
            fig_s.update_traces(textposition="outside", cliponaxis=False, width=0.46, textfont=dict(color=TEXT))
            fig_s.update_yaxes(range=[0, sat["Buyers"].max() * 1.24], title="")
            fig_s.update_xaxes(title="")
            dark_plot(fig_s, height=235)
            st.plotly_chart(fig_s, width="stretch", config=PLOT_CFG)

    with st.container(border=True):
        st.markdown('<div class="sec-lbl">Group summary</div>', unsafe_allow_html=True)
        summ = (
            df.groupby(mode)
            .agg(
                Buyers=("country", "size"),
                Country=("country", lambda s: s.value_counts().index[0]),
                Median_Spend=("total_investment", "median"),
                Avg_Units=("units_purchased", "mean"),
                Loan_Pct=("loan_applied_encoded", lambda s: s.mean() * 100),
                Rating=("satisfaction_score", "mean"),
            )
            .reindex(active_groups)
            .reset_index()
        )
        st.dataframe(
            summ,
            hide_index=True,
            width="stretch",
            column_config={
                mode: "Group",
                "Buyers": st.column_config.NumberColumn("Buyers", format="%d"),
                "Country": "Main country",
                "Median_Spend": st.column_config.NumberColumn("Median spend", format="$%,.0f"),
                "Avg_Units": st.column_config.NumberColumn("Avg units", format="%.2f"),
                "Loan_Pct": st.column_config.NumberColumn("Loan %", format="%.1f%%"),
                "Rating": st.column_config.NumberColumn("Rating", format="%.2f"),
            },
        )

    with st.container(border=True):
        q1, q2 = st.columns([3, 1])
        with q1:
            query = st.text_input("Search", placeholder="Search buyer ID or country", label_visibility="collapsed")
        tdf = (
            df.reset_index()[
                [
                    "client_id",
                    mode,
                    "country",
                    "client_type",
                    "acquisition_purpose",
                    "referral_channel",
                    "loan_applied",
                    "units_purchased",
                    "total_investment",
                    "satisfaction_score",
                ]
            ]
            .sort_values("total_investment", ascending=False)
        )
        if query.strip():
            q = query.strip().lower()
            tdf = tdf[
                tdf["client_id"].str.lower().str.contains(q, na=False)
                | tdf["country"].str.lower().str.contains(q, na=False)
            ]
        with q2:
            st.download_button(
                "Export CSV",
                data=tdf.to_csv(index=False).encode("utf-8"),
                file_name="buyers.csv",
                mime="text/csv",
                width="stretch",
            )
        st.dataframe(
            tdf,
            hide_index=True,
            width="stretch",
            height=290,
            column_config={
                "client_id": "ID",
                mode: "Group",
                "country": "Country",
                "client_type": "Type",
                "acquisition_purpose": "Purpose",
                "referral_channel": "Channel",
                "loan_applied": "Loan",
                "units_purchased": st.column_config.NumberColumn("Units", format="%d"),
                "total_investment": st.column_config.NumberColumn("Spend", format="$%,.0f"),
                "satisfaction_score": st.column_config.NumberColumn("Rating", format="%d"),
            },
        )
