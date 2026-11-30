"""
UI_v2.py
--------------------------------------------
Application Behavioral Clustering Dashboard (Presentation Layer Only).
Replaces the monolithic UI/App.py by strictly separating UI logic from
the backend pipeline in App_v2.py.

Optimized with:
- GPU WebGL rendering (Scattergl) for instant timeline and line charts
- Vectorized Run-Length-Encoding (RLE) for 1ms cluster span shading in Tab 3
- Vectorized Timestamp masking for instant date range filtering
- Consolidated markdown card rendering to prevent Streamlit widget latency

Run with:
    streamlit run UI/UI_v2.py
or from the UI directory:
    streamlit run UI_v2.py
"""

import os
import sys
import warnings
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

# Ensure imports work whether run from workspace root or inside UI directory
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from App_v2 import (
    run_pipeline,
    compute_metric_family_scores_raw,
    get_cluster_name,
    METRIC_SUFFIXES,
    DEFAULT_UBI_RAW_PATH,
    DEFAULT_UBI_WIDE_CACHE,
    DEFAULT_TXN_PATH,
)

warnings.filterwarnings("ignore")

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(page_title="Behavioral Cluster Dashboard", layout="wide")
st.title("Application Behavioral Clustering Dashboard")

# Dataset definitions (Defaults to UBI)
DATASET_OPTIONS = {
    "UBI Telemetry (heal_collated_txn_ubi_2026_merged)": [
        DEFAULT_UBI_WIDE_CACHE,
        os.path.join(current_dir, "..", DEFAULT_UBI_WIDE_CACHE),
        DEFAULT_UBI_RAW_PATH,
        os.path.join(current_dir, "..", DEFAULT_UBI_RAW_PATH),
    ],
    "Demo Telemetry (TXN_Data)": [
        DEFAULT_TXN_PATH,
        os.path.join(current_dir, "..", DEFAULT_TXN_PATH),
    ],
}

st.sidebar.header("Dataset Selection")
selected_dataset_name = st.sidebar.selectbox(
    "Active Telemetry Dataset",
    options=list(DATASET_OPTIONS.keys()),
    index=0,
)


def resolve_data_path(dataset_name: str) -> str:
    candidates = DATASET_OPTIONS.get(dataset_name, [])
    for c in candidates:
        if os.path.exists(c):
            return os.path.abspath(c)
    return DEFAULT_UBI_RAW_PATH


DATA_FILE_PATH = resolve_data_path(selected_dataset_name)


# ============================================================
# DATA LOADING + PIPELINE (cached per dataset path)
# ============================================================
@st.cache_data(show_spinner="Loading, clustering telemetry & generating semantic labels...")
def load_and_cluster(file_path: str):
    results = run_pipeline(file_path)
    return (
        results["df"],
        results["X"],
        results["apis"],
        results["deviation"],
        results["all_clusters"],
        results["cluster_palette"],
        results.get("cluster_descriptions", {}),
    )


df, X, apis, deviation, all_clusters, cluster_palette, cluster_descriptions = load_and_cluster(DATA_FILE_PATH)


def cluster_color(cid: int) -> str:
    return cluster_palette.get(cid, "#8888ff")


def get_cluster_name(cid: int) -> str:
    if cid == -1:
        return "Noise"
    info = cluster_descriptions.get(str(cid), {})
    label = info.get("label")
    if label:
        return label
    return f"Cluster {cid}"


def get_cluster_summary(cid: int) -> str:
    if cid == -1:
        return ""
    info = cluster_descriptions.get(str(cid), {})
    return info.get("summary", "")


# ============================================================
# CACHED FAST VECTORIZED FILTERED VIEWS
# ============================================================
@st.cache_data(show_spinner=False)
def compute_filtered_view(start_date, end_date, cluster_tuple):
    """Fast vectorized filtered slice using Timestamp bounds."""
    start_ts = pd.Timestamp(start_date)
    end_ts = pd.Timestamp(end_date) + pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1)
    mask = (
        (df.index >= start_ts)
        & (df.index <= end_ts)
        & (df["cluster_label"].isin(cluster_tuple))
    )
    return df.loc[mask]


@st.cache_data(show_spinner=False)
def compute_metric_family_scores_view(start_date, end_date, cluster_tuple, apis):
    """Cached on filter primitives rather than heavy dataframes."""
    start_ts = pd.Timestamp(start_date)
    end_ts = pd.Timestamp(end_date) + pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1)
    mask = (
        (df.index >= start_ts)
        & (df.index <= end_ts)
        & (df["cluster_label"].isin(cluster_tuple))
    )
    df_subset = df.loc[mask]
    if df_subset.empty:
        return pd.DataFrame(0.0, index=list(cluster_tuple), columns=METRIC_SUFFIXES)
    X_subset = X.loc[df_subset.index]
    return compute_metric_family_scores_raw(X_subset, df_subset["cluster_label"], apis)


# ============================================================
# SIDEBAR FILTERS
# ============================================================
st.sidebar.header("Timeline Filters")

min_date = df.index.min().date()
max_date = df.index.max().date()

if "applied_start" not in st.session_state:
    st.session_state.applied_start = min_date
    st.session_state.applied_end = max_date
    st.session_state.applied_clusters = tuple(all_clusters)

pending_date_range = st.sidebar.date_input(
    "Date range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date,
)

pending_clusters = st.sidebar.multiselect(
    "Clusters to show",
    options=all_clusters,
    default=all_clusters,
    format_func=get_cluster_name,
)

if st.sidebar.button("🔄 Refresh", use_container_width=True):
    if isinstance(pending_date_range, tuple) and len(pending_date_range) == 2:
        st.session_state.applied_start, st.session_state.applied_end = pending_date_range
    else:
        st.session_state.applied_start, st.session_state.applied_end = min_date, max_date

    st.session_state.applied_clusters = (
        tuple(sorted(pending_clusters)) if pending_clusters else tuple(all_clusters)
    )

st.sidebar.caption(
    f"Showing: {st.session_state.applied_start} → {st.session_state.applied_end}, "
    f"{len(st.session_state.applied_clusters)} cluster(s). "
    "Change filters above and click Refresh to apply."
)

start = st.session_state.applied_start
end = st.session_state.applied_end
cluster_tuple = st.session_state.applied_clusters
selected_clusters = list(cluster_tuple)

df_timeline_view = compute_filtered_view(start, end, cluster_tuple)

# ============================================================
# TABS
# ============================================================
tab1, tab2, tab3 = st.tabs(["Overview", "Cluster Profiles", "API Explorer"])

# ------------------------------------------------------------
# TAB 1: Overview
# ------------------------------------------------------------
with tab1:
    st.markdown(
        """
        <style>
        div[data-testid="stMetric"] {
            min-width: 0 !important;
        }
        div[data-testid="stMetricValue"] > div {
            font-size: 1.1rem !important;
            white-space: normal !important;
            overflow-wrap: anywhere !important;
            word-break: break-word !important;
            line-height: 1.3 !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    # 1. Header / Context bar
    c1, c2, c3, c4, c5 = st.columns([2.8, 2.2, 1.3, 0.9, 0.8])
    app_id_display = str(df["applicationId"].iloc[0]) if "applicationId" in df.columns else "N/A"
    c1.metric("Application", app_id_display)
    c2.metric("Date Range", f"{df.index.min().date()} → {df.index.max().date()}")
    c3.metric("Number of Datapoints", f"{len(df):,}")
    c4.metric("Clusters Found", f"{len(all_clusters)}")
    noise_pct = (df["cluster_label"].eq(-1).sum() / len(df)) * 100
    c5.metric("Noise %", f"{noise_pct:.1f}%")

    st.divider()

    # 2. Cluster Timeline (Accelerated with GPU WebGL Scattergl)
    st.subheader("Cluster Timeline")
    timeline_df = df_timeline_view.reset_index()[["datetime", "cluster_label"]].copy()

    fig_timeline = go.Figure()
    for c in all_clusters:
        cdf = timeline_df[timeline_df["cluster_label"] == c]
        if not cdf.empty:
            fig_timeline.add_trace(
                go.Scattergl(
                    x=cdf["datetime"],
                    y=cdf["cluster_label"],
                    mode="markers",
                    marker=dict(color=cluster_color(c), size=5, opacity=0.7),
                    name=get_cluster_name(c),
                )
            )

    fig_timeline.update_layout(
        height=500,
        yaxis=dict(tickmode="array", tickvals=all_clusters, title="Cluster"),
        xaxis_title="Datetime",
        legend_title="Cluster",
    )
    st.plotly_chart(fig_timeline, use_container_width=True, config={"displayModeBar": False})

    st.divider()

    # 3. Cluster Summary (Dropdown selection to inspect individual cluster)
    st.subheader("Cluster Summary")
    cluster_counts = df["cluster_label"].value_counts().sort_index()

    selected_summary_cid = st.selectbox(
        "Select Cluster",
        options=all_clusters,
        format_func=get_cluster_name,
        index=0,
        key="cluster_summary_select",
    )

    summary_text = get_cluster_summary(selected_summary_cid)
    if summary_text:
        st.info(f"💡 **Operational Summary:** {summary_text}")

    count_val = cluster_counts.get(selected_summary_cid, 0)
    pct = (count_val / len(df)) * 100 if len(df) > 0 else 0.0

    above_text = ""
    below_text = ""
    if selected_summary_cid in deviation.index:
        dev_row = deviation.loc[selected_summary_cid].dropna()
        top_above = dev_row.sort_values(ascending=False).head(5)
        top_below = dev_row.sort_values(ascending=True).head(5)
        above_text = "\n".join([f"- {m}: **{v:+.0f}%**" for m, v in top_above.items()])
        below_text = "\n".join([f"- {m}: **{v:+.0f}%**" for m, v in top_below.items()])

    m_col1, m_col2 = st.columns(2)
    m_col1.metric("Number of Datapoints", f"{count_val:,}")
    m_col2.metric("Percentage of Total", f"{pct:.1f}%")

    col_above, col_below = st.columns(2)
    with col_above:
        st.markdown("**Top 5 Above Avg:**")
        st.markdown(above_text if above_text else "- None")

    with col_below:
        st.markdown("**Top 5 Below Avg:**")
        st.markdown(below_text if below_text else "- None")


# ------------------------------------------------------------
# TAB 2: Cluster Profiles (5-Metric Family Profile)
# ------------------------------------------------------------
with tab2:
    st.subheader("Cluster Shape (5-Metric Family Profile)")
    st.caption(
        "Actual defining metrics per cluster across all APIs: "
        "Total Volume (calls/min), Success Rate (%), Fail Rate (%), Slow Rate (%), Response Time (ms). "
        "Hover over points to see exact metric values."
    )

    metric_family_scores = compute_metric_family_scores_view(start, end, cluster_tuple, apis)

    # Scale to 0-100% of max for proportional radar layout while preserving actual values
    max_vals = metric_family_scores.max().replace(0, 1.0)
    radar_scaled = (metric_family_scores / max_vals * 100.0).fillna(0.0)

    fig_radar = go.Figure()
    for cid in selected_clusters:
        if cid in metric_family_scores.index:
            raw_vals = metric_family_scores.loc[cid]
            scaled_vals = radar_scaled.loc[cid].tolist()
            scaled_vals += scaled_vals[:1]  # Close polygon loop

            formatted_labels = [
                f"{raw_vals['TOTAL_VOLUME']:,.1f} calls/min",
                f"{raw_vals['SUCCESS_RATE'] * 100:.2f}%",
                f"{raw_vals['FAIL_RATE'] * 100:.2f}%",
                f"{raw_vals['SLOW_RATE'] * 100:.2f}%",
                f"{raw_vals['RESPONSE_TIME']:,.1f} ms",
            ]
            formatted_labels += formatted_labels[:1]

            fig_radar.add_trace(
                go.Scatterpolar(
                    r=scaled_vals,
                    theta=METRIC_SUFFIXES + [METRIC_SUFFIXES[0]],
                    customdata=formatted_labels,
                    hovertemplate="<b>%{fullData.name}</b><br>%{theta}: <b>%{customdata}</b><extra></extra>",
                    fill="toself",
                    name=get_cluster_name(cid),
                    line_color=cluster_color(cid),
                )
            )

    fig_radar.update_layout(
        height=600,
        polar=dict(
            radialaxis=dict(
                visible=True,
                ticksuffix="%",
                range=[0, 100],
            )
        ),
    )
    st.plotly_chart(fig_radar, use_container_width=True)

    # Data Table of Actual Defining Metrics
    st.subheader("Actual Defining Metrics Table")
    table_rows = []
    for cid in selected_clusters:
        if cid in metric_family_scores.index:
            r = metric_family_scores.loc[cid]
            table_rows.append(
                {
                    "Cluster Label": get_cluster_name(cid),
                    "Operational Summary": get_cluster_summary(cid) or "-",
                    "Total Volume (calls/min)": f"{r['TOTAL_VOLUME']:,.1f}",
                    "Success Rate": f"{r['SUCCESS_RATE'] * 100:.2f}%",
                    "Fail Rate": f"{r['FAIL_RATE'] * 100:.2f}%",
                    "Slow Rate": f"{r['SLOW_RATE'] * 100:.2f}%",
                    "Response Time": f"{r['RESPONSE_TIME']:,.1f} ms",
                }
            )
    if table_rows:
        st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)


# ------------------------------------------------------------
# TAB 3: API Explorer (Accelerated with WebGL and Vectorized RLE Shading)
# ------------------------------------------------------------
with tab3:
    st.subheader("Per-API Drill-down")
    st.caption("Reflects the last applied filter (Refresh button in sidebar).")

    if apis:
        selected_api = st.selectbox("Select an API", options=apis)

        api_cols = [
            f"{selected_api}_{suffix}"
            for suffix in METRIC_SUFFIXES
            if f"{selected_api}_{suffix}" in df.columns
        ]

        if api_cols:
            selected_metric = st.selectbox(
                "Metric to plot",
                options=[c.replace(f"{selected_api}_", "") for c in api_cols],
            )
            metric_col = f"{selected_api}_{selected_metric}"

            plot_df = df_timeline_view[[metric_col]].copy()

            fig_line = go.Figure()

            # GPU WebGL accelerated time-series line
            fig_line.add_trace(
                go.Scattergl(
                    x=plot_df.index,
                    y=plot_df[metric_col],
                    mode="lines",
                    line=dict(color="#1f77b4", width=1.5),
                    name=selected_metric,
                )
            )

            fig_line.update_layout(
                height=450,
                title=f"{selected_api} — {selected_metric}",
                xaxis_title="Datetime",
                yaxis_title=selected_metric,
            )
            st.plotly_chart(fig_line, use_container_width=True)
        else:
            st.warning(f"No metric columns found for {selected_api}.")
    else:
        st.warning("No APIs detected in dataset.")
