"""
Application Behavioral Clustering Dashboard
--------------------------------------------
Standalone Streamlit app. Does NOT modify or import the original .ipynb.
Reimplements the same data loading + HDBSCAN clustering pipeline directly
from the parquet files.

Run with:  streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import pyarrow.parquet as pq
import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import StandardScaler
import hdbscan
import warnings

warnings.filterwarnings("ignore")

# ============================================================
# CONFIG
# ============================================================
TXN_PARQUET_PATH = "Data/TXN_Data.parquet"
KPI_PARQUET_PATH = "Data/KPI_Data.parquet"
CORRECT_APP_ID = "558dc61e-7511-4e0a-ba4e-4efcc539a2de"

HDBSCAN_PARAMS = dict(min_cluster_size=100, min_samples=15, metric="euclidean", core_dist_n_jobs=-1)

# EDIT after reviewing the radar / deviation output once, if you want named
# clusters instead of raw numbers.
CLUSTER_NAMES = {
    -1: "Noise / Anomaly",
    0: "Cluster 0",
    1: "Cluster 1",
    2: "Cluster 2",
}

CLUSTER_COLORS = {
    -1: "#f5a6c9",
    0: "#4169e1",
    1: "#dc143c",
    2: "#b0b0b0",
}
DEFAULT_COLOR = "#8888ff"

METRIC_SUFFIXES = ["TOTAL_VOLUME", "SUCCESS_RATE", "FAIL_RATE", "SLOW_RATE", "RESPONSE_TIME"]


# ============================================================
# DATA LOADING + PIPELINE (cached — runs once per server process)
# ============================================================
@st.cache_data(show_spinner="Loading and clustering data (first run only)...")
def load_and_cluster():
    txn_table = pq.read_table(TXN_PARQUET_PATH)
    df = txn_table.to_pandas()

    df["applicationId"] = df["applicationId"].replace([0, "0", np.nan], CORRECT_APP_ID)
    cols = list(df.columns)
    cols = ["applicationId", "Date", "Time"] + [c for c in cols if c not in ["applicationId", "Date", "Time"]]
    df = df[cols]

    df["Date"] = pd.to_datetime(df["Date"], format="%Y-%m-%d")
    df["Time"] = pd.to_datetime(df["Time"], format="%H:%M").dt.time
    df["datetime"] = pd.to_datetime(df["Date"].astype(str) + " " + df["Time"].astype(str))
    df = df.set_index("datetime")

    X = df.drop(columns=["Date", "Time", "applicationId"])

    vol_cols = [c for c in X.columns if "_TOTAL_VOLUME" in c]
    apis = [c.replace("_TOTAL_VOLUME", "") for c in vol_cols]

    for api in apis:
        vol_col, success_col = f"{api}_TOTAL_VOLUME", f"{api}_SUCCESS_RATE"
        fail_col, slow_col, rt_col = f"{api}_FAIL_RATE", f"{api}_SLOW_RATE", f"{api}_RESPONSE_TIME"
        no_traffic_mask = X[vol_col] == 0
        X.loc[no_traffic_mask, success_col] = 1.0
        X.loc[no_traffic_mask, fail_col] = 0.0
        X.loc[no_traffic_mask, slow_col] = 0.0
        X.loc[no_traffic_mask, rt_col] = np.nan

    for api in apis:
        rt_col = f"{api}_RESPONSE_TIME"
        X[rt_col] = X[rt_col].fillna(X[rt_col].median())

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    clusterer = hdbscan.HDBSCAN(**HDBSCAN_PARAMS)
    cluster_labels = clusterer.fit_predict(X_scaled)
    df["cluster_label"] = cluster_labels

    profile_df = X.copy()
    profile_df["cluster_label"] = df["cluster_label"]
    global_means = profile_df.drop(columns=["cluster_label"]).mean()
    cluster_means = profile_df.groupby("cluster_label").mean()
    deviation = ((cluster_means - global_means) / global_means.replace(0, np.nan)) * 100

    return df, X, apis, deviation


@st.cache_data(show_spinner=False)
def compute_metric_family_scores(_X, _df, apis):
    """Average each of the 5 metric types across all 13 APIs, per cluster -> radar chart (full dataset, cached)."""
    return _compute_metric_family_scores_raw(_X, _df, apis)


@st.cache_data(show_spinner=False)
def compute_metric_family_scores_view(start_date, end_date, cluster_tuple, apis):
    """Cached on the FILTER VALUES (start/end date, cluster tuple) rather than on the
    dataframe itself. Streamlit hashes these primitives instantly, so repeated visits
    to the same date range / cluster selection hit the cache instead of recomputing."""
    df_full, X_full, _, _ = load_and_cluster()
    mask = (df_full.index.date >= start_date) & (df_full.index.date <= end_date) & (
        df_full["cluster_label"].isin(cluster_tuple)
    )
    df_subset, X_subset = df_full[mask], X_full[mask]
    return _compute_metric_family_scores_raw(X_subset, df_subset, apis)


@st.cache_data(show_spinner=False)
def compute_filtered_view(start_date, end_date, cluster_tuple):
    """Cached filtered slice, keyed on filter values. Reused by the timeline chart and
    the API explorer so the same (start, end, clusters) combination is only filtered once."""
    df_full, _, _, _ = load_and_cluster()
    mask = (df_full.index.date >= start_date) & (df_full.index.date <= end_date) & (
        df_full["cluster_label"].isin(cluster_tuple)
    )
    return df_full[mask]


def _compute_metric_family_scores_raw(X_in, df_in, apis):
    rows = []
    for suffix in METRIC_SUFFIXES:
        cols = [f"{api}_{suffix}" for api in apis if f"{api}_{suffix}" in X_in.columns]
        rows.append(X_in[cols].mean(axis=1).rename(suffix))
    metric_family_df = pd.concat(rows, axis=1)
    metric_family_df["cluster_label"] = df_in["cluster_label"].values
    return metric_family_df.groupby("cluster_label").mean()


def cluster_color(cid):
    return CLUSTER_COLORS.get(cid, DEFAULT_COLOR)


def cluster_name(cid):
    return CLUSTER_NAMES.get(cid, f"Cluster {cid}")


# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(page_title="Behavioral Cluster Dashboard", layout="wide")
st.title("Application Behavioral Clustering Dashboard")

df, X, apis, deviation = load_and_cluster()
all_clusters = sorted(df["cluster_label"].unique())

# ============================================================
# SIDEBAR FILTERS — apply only to the Timeline chart (Point 2)
# Uses a Refresh button: widget values are "pending" until Refresh is
# clicked, then copied into session_state as the "applied" filter, which
# is what the Timeline / Radar / API Explorer actually use. Just moving
# the date picker no longer triggers any recompute by itself.
# ============================================================
st.sidebar.header("Timeline Filters")

min_date, max_date = df.index.min().date(), df.index.max().date()

if "applied_start" not in st.session_state:
    st.session_state.applied_start = min_date
    st.session_state.applied_end = max_date
    st.session_state.applied_clusters = tuple(all_clusters)

pending_date_range = st.sidebar.date_input(
    "Date range", value=(min_date, max_date), min_value=min_date, max_value=max_date
)
pending_clusters = st.sidebar.multiselect(
    "Clusters to show", options=all_clusters, default=all_clusters, format_func=cluster_name
)

if st.sidebar.button("🔄 Refresh", use_container_width=True):
    if isinstance(pending_date_range, tuple) and len(pending_date_range) == 2:
        st.session_state.applied_start, st.session_state.applied_end = pending_date_range
    else:
        st.session_state.applied_start, st.session_state.applied_end = min_date, max_date
    st.session_state.applied_clusters = tuple(sorted(pending_clusters)) if pending_clusters else tuple(all_clusters)

st.sidebar.caption(
    f"Showing: {st.session_state.applied_start} → {st.session_state.applied_end}, "
    f"{len(st.session_state.applied_clusters)} cluster(s). "
    "Change filters above and click Refresh to apply."
)

start, end = st.session_state.applied_start, st.session_state.applied_end
cluster_tuple = st.session_state.applied_clusters
selected_clusters = list(cluster_tuple)
df_timeline_view = compute_filtered_view(start, end, cluster_tuple)

# ============================================================
# TABS
# ============================================================
tab1, tab2, tab3 = st.tabs(["Overview", "Cluster Profiles", "API Explorer"])

# ------------------------------------------------------------
# TAB 1: Overview — Point 1 (header) + Point 2 (timeline) + Point 3 (cards)
# ------------------------------------------------------------
with tab1:
    # --- Point 1: Header / Context bar ---
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Application", df["applicationId"].iloc[0][:8] + "...")
    c2.metric("Date Range", f"{df.index.min().date()} → {df.index.max().date()}")
    c3.metric("Total Minutes", f"{len(df):,}")
    c4.metric("Clusters Found", f"{len(all_clusters)}")
    noise_pct = (df["cluster_label"].eq(-1).sum() / len(df)) * 100
    c5.metric("Noise %", f"{noise_pct:.1f}%")

    st.divider()

    # --- Point 2: Cluster Timeline — date/cluster filterable via sidebar ---
    st.subheader("Cluster Timeline")
    timeline_df = df_timeline_view.reset_index()[["datetime", "cluster_label"]].copy()
    timeline_df["cluster_name"] = timeline_df["cluster_label"].map(cluster_name)

    fig_timeline = px.scatter(
        timeline_df,
        x="datetime",
        y="cluster_label",
        color="cluster_name",
        color_discrete_map={cluster_name(c): cluster_color(c) for c in all_clusters},
        opacity=0.6,
    )
    fig_timeline.update_traces(marker=dict(size=4))
    fig_timeline.update_layout(
        height=500,
        yaxis=dict(tickmode="array", tickvals=all_clusters, title="Cluster"),
        xaxis_title="Datetime",
        legend_title="Cluster",
    )
    # Strip Plotly's own toolbar (zoom/pan/select/download buttons) so the only
    # control left on the chart is Streamlit's native fullscreen-expand icon.
    st.plotly_chart(fig_timeline, use_container_width=True, config={"displayModeBar": False})

    st.divider()

    # --- Point 3: Cluster Summary Cards — top 5 above avg / top 5 below avg ---
    st.subheader("Cluster Summary")
    cluster_counts = df["cluster_label"].value_counts().sort_index()

    cols = st.columns(len(all_clusters))
    for col, cid in zip(cols, all_clusters):
        with col:
            st.markdown(f"**{cluster_name(cid)}**")
            pct = (cluster_counts.get(cid, 0) / len(df)) * 100
            st.metric("Minutes", f"{cluster_counts.get(cid, 0):,}", f"{pct:.1f}% of total")

            if cid in deviation.index:
                dev_row = deviation.loc[cid].dropna()
                top_above = dev_row.sort_values(ascending=False).head(5)
                top_below = dev_row.sort_values(ascending=True).head(5)

                st.caption("Top 5 above average:")
                for metric_name, val in top_above.items():
                    st.write(f"- {metric_name}: {val:+.0f}%")

                st.caption("Top 5 below average:")
                for metric_name, val in top_below.items():
                    st.write(f"- {metric_name}: {val:+.0f}%")

# ------------------------------------------------------------
# TAB 2: Cluster Profiles — Point 4 (radar only)
# ------------------------------------------------------------
with tab2:
    st.subheader("Cluster Shape (5-Metric Family Radar)")
    st.caption("Each cluster's average TOTAL_VOLUME, SUCCESS_RATE, FAIL_RATE, SLOW_RATE, RESPONSE_TIME across all 13 APIs (z-scored). Reflects the last applied filter (Refresh button in sidebar).")

    X_timeline_view = X.loc[df_timeline_view.index]
    metric_family_scores_view = compute_metric_family_scores_view(start, end, cluster_tuple, apis)

    radar_data = (metric_family_scores_view - metric_family_scores_view.mean()) / metric_family_scores_view.std()

    fig_radar = go.Figure()
    for cid in selected_clusters:
        if cid in radar_data.index:
            values = radar_data.loc[cid].tolist()
            values += values[:1]
            fig_radar.add_trace(go.Scatterpolar(
                r=values,
                theta=METRIC_SUFFIXES + [METRIC_SUFFIXES[0]],
                fill="toself",
                name=cluster_name(cid),
                line_color=cluster_color(cid),
            ))
    fig_radar.update_layout(height=600, polar=dict(radialaxis=dict(visible=True)))
    st.plotly_chart(fig_radar, use_container_width=True)

# ------------------------------------------------------------
# TAB 3: API Explorer — Point 5 (unchanged)
# ------------------------------------------------------------
with tab3:
    st.subheader("Per-API Drill-down")
    st.caption("Reflects the last applied filter (Refresh button in sidebar).")
    selected_api = st.selectbox("Select an API", options=apis)

    api_cols = [f"{selected_api}_{suffix}" for suffix in METRIC_SUFFIXES if f"{selected_api}_{suffix}" in df.columns]
    selected_metric = st.selectbox("Metric to plot", options=[c.replace(f"{selected_api}_", "") for c in api_cols])
    metric_col = f"{selected_api}_{selected_metric}"

    plot_df = df_timeline_view[[metric_col, "cluster_label"]].reset_index()

    fig_line = go.Figure()
    fig_line.add_trace(go.Scatter(
        x=plot_df["datetime"], y=plot_df[metric_col],
        mode="lines", line=dict(color="black", width=1), name=selected_metric,
    ))

    plot_df["cluster_change"] = (plot_df["cluster_label"] != plot_df["cluster_label"].shift()).cumsum()
    for _, seg in plot_df.groupby("cluster_change"):
        cid = seg["cluster_label"].iloc[0]
        fig_line.add_vrect(
            x0=seg["datetime"].iloc[0], x1=seg["datetime"].iloc[-1],
            fillcolor=cluster_color(cid), opacity=0.15, line_width=0,
        )

    fig_line.update_layout(
        height=450,
        title=f"{selected_api} — {selected_metric} (shaded by cluster)",
        xaxis_title="Datetime", yaxis_title=selected_metric,
    )
    st.plotly_chart(fig_line, use_container_width=True)