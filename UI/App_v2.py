"""
App_v2.py
--------------------------------------------
Application & Clustering Pipeline Engine (Backend Logic Only).
Contains NO UI code (no Streamlit/Plotly).

Handles data loading, schema normalization (raw transaction telemetry
or wide format), zero-inflation correction, scaling, HDBSCAN clustering,
and metric profile computations.

Designed to be general-purpose and reusable for any application data
following the required telemetry schema.
"""

import os
import json
import warnings
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.preprocessing import StandardScaler
import hdbscan

warnings.filterwarnings("ignore")

# ============================================================
# CONSTANTS & DEFAULTS
# ============================================================
# Default to UBI data if available, fallback to demo/synthetic
DEFAULT_UBI_RAW_PATH = "ib_txn/heal_collated_txn_ubi_2026_merged.parquet"
DEFAULT_UBI_WIDE_CACHE = "Data/ubi_txn_wide_2026.parquet"
DEFAULT_TXN_PATH = "Data/TXN_Data.parquet"

# UBI clustering parameters from Clustering_testing_UBI.ipynb
DEFAULT_HDBSCAN_PARAMS = {
    "min_cluster_size": 200,
    "min_samples": 5,
    "metric": "euclidean",
    "cluster_selection_method": "eom",
    "core_dist_n_jobs": -1,
}

METRIC_SUFFIXES = [
    "TOTAL_VOLUME",
    "SUCCESS_RATE",
    "FAIL_RATE",
    "SLOW_RATE",
    "RESPONSE_TIME",
]

DEFAULT_NOISE_COLOR = "#f5a6c9"
BASE_PALETTE = [
    "#4169e1", "#dc143c", "#2ca02c", "#ff7f0e", "#9467bd",
    "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
    "#393b79", "#637939", "#8c6d31", "#843c39", "#7b4173",
    "#1f77b4", "#aec7e8", "#ffbb78", "#98df8a", "#c5b0d5",
]

RAW_REQUIRED_COLUMNS = [
    "applicationId",
    "txnId",
    "timestamp",
    "dcKpis_FAIL_VOLUME",
    "dcKpis_TOTAL_VOLUME",
    "dcKpis_RESPONSE_TIME",
    "dcKpis_SUCCESS_VOLUME",
    "dcKpis_SLOW_VOLUME",
]


# ============================================================
# DATA INGESTION & SCHEMA ADAPTATION
# ============================================================
def load_parquet(file_path: str) -> pd.DataFrame:
    """
    Reads a parquet file safely using PyArrow.
    If reading a raw transaction file, loads only the required columns
    for significant speedup.
    """
    parquet_file = pq.ParquetFile(file_path)
    file_cols = parquet_file.schema.names

    # If raw transaction schema, optimize by reading only essential columns
    if "txnId" in file_cols and any(c in file_cols for c in ["timestamp", "@timestamp"]):
        load_cols = [c for c in RAW_REQUIRED_COLUMNS if c in file_cols]
        if "@timestamp" in file_cols and "timestamp" not in load_cols:
            load_cols.append("@timestamp")
        table = parquet_file.read(columns=load_cols)
    else:
        table = parquet_file.read()

    return table.to_pandas()


def is_raw_transaction_format(df: pd.DataFrame) -> bool:
    """
    Checks if the DataFrame has a raw unpivoted transaction format
    (e.g., contains 'txnId' and timestamp).
    """
    has_txn_id = "txnId" in df.columns
    has_timestamp = "timestamp" in df.columns or "@timestamp" in df.columns
    return has_txn_id and has_timestamp


def transform_raw_to_wide(df: pd.DataFrame, app_id_override: Optional[str] = None) -> pd.DataFrame:
    """
    Transforms raw transaction-level telemetry into a continuous minute-by-minute wide matrix.
    Vectorized and optimized for high-volume datasets (7M+ rows in seconds).
    """
    df = df.copy()

    # 1. Resolve timestamp column and floor to minute
    ts_col = "timestamp" if "timestamp" in df.columns else "@timestamp"
    dt_series = pd.to_datetime(df[ts_col])
    if dt_series.dt.tz is not None:
        dt_series = dt_series.dt.tz_localize(None)
    df["minute_ts"] = dt_series.dt.floor("min")

    # 2. Resolve applicationId
    if "applicationId" in df.columns:
        app_id = app_id_override or str(df["applicationId"].dropna().iloc[0])
    else:
        app_id = app_id_override or "Unknown_App"

    # 3. Clean txnId using fast dict mapping on unique strings
    unique_txns = df["txnId"].dropna().unique()
    txn_map = {
        t: "/".join(str(t).split("|")[0].strip().split("/")[:2])
        for t in unique_txns
    }
    df["txnId"] = df["txnId"].map(txn_map)

    # 4. Map raw KPI columns
    col_mapping = {
        "dcKpis_FAIL_VOLUME": "FAIL_VOLUME",
        "dcKpis_TOTAL_VOLUME": "TOTAL_VOLUME",
        "dcKpis_RESPONSE_TIME": "RESPONSE_TIME",
        "dcKpis_SUCCESS_VOLUME": "SUCCESS_VOLUME",
        "dcKpis_SLOW_VOLUME": "SLOW_VOLUME",
    }
    for old_col, new_col in col_mapping.items():
        if old_col in df.columns and new_col not in df.columns:
            df[new_col] = df[old_col]

    metrics_needed = ["FAIL_VOLUME", "TOTAL_VOLUME", "RESPONSE_TIME", "SUCCESS_VOLUME", "SLOW_VOLUME"]
    for m in metrics_needed:
        if m not in df.columns:
            df[m] = 0.0

    # 5. Fast Groupby and Vectorized Unstack
    agg_rules = {
        "FAIL_VOLUME": "sum",
        "TOTAL_VOLUME": "sum",
        "RESPONSE_TIME": "mean",
        "SUCCESS_VOLUME": "sum",
        "SLOW_VOLUME": "sum",
    }
    grouped = df.groupby(["minute_ts", "txnId"]).agg(agg_rules)
    wide = grouped.unstack("txnId")
    # Flatten MultiIndex columns: e.g., 'POST#/corp_FAIL_VOLUME'
    wide.columns = [f"{col[1]}_{col[0]}" for col in wide.columns]

    # 6. Reindex over continuous minute timeline
    full_range = pd.date_range(start=wide.index.min(), end=wide.index.max(), freq="min")
    wide = wide.reindex(full_range, fill_value=0.0).fillna(0.0)

    # 7. Convert volumes to rates
    fail_cols = [c for c in wide.columns if c.endswith("_FAIL_VOLUME")]
    for fail_col in fail_cols:
        api_name = fail_col.rsplit("_FAIL_VOLUME", 1)[0]
        total_col = f"{api_name}_TOTAL_VOLUME"
        success_col = f"{api_name}_SUCCESS_VOLUME"
        slow_col = f"{api_name}_SLOW_VOLUME"

        total_safe = wide[total_col].replace(0, np.nan)
        wide[f"{api_name}_FAIL_RATE"] = (wide[fail_col] / total_safe).fillna(0.0)
        wide[f"{api_name}_SUCCESS_RATE"] = (wide[success_col] / total_safe).fillna(0.0)
        wide[f"{api_name}_SLOW_RATE"] = (wide[slow_col] / total_safe).fillna(0.0)

        # Drop raw volume intermediate columns
        wide = wide.drop(columns=[fail_col, success_col, slow_col])

    # 8. Date, Time, and applicationId metadata
    wide["Date"] = wide.index.strftime("%Y-%m-%d")
    wide["Time"] = wide.index.strftime("%H:%M")
    wide["applicationId"] = app_id

    # Reorder columns with metadata at the front
    front_cols = ["applicationId", "Date", "Time"]
    other_cols = [c for c in wide.columns if c not in front_cols]
    wide = wide[front_cols + other_cols]

    # Set datetime index
    wide["datetime"] = wide.index
    return wide


def standardize_wide_dataframe(df: pd.DataFrame, app_id_override: Optional[str] = None) -> pd.DataFrame:
    """
    Ensures Date and Time are converted, index is set to datetime,
    and missing rate columns are generated if raw volumes exist.
    """
    df = df.copy()

    if app_id_override:
        df["applicationId"] = app_id_override
    elif "applicationId" in df.columns:
        first_valid = df["applicationId"].dropna().iloc[0]
        df["applicationId"] = df["applicationId"].replace([0, "0", np.nan], first_valid)

    # Ensure DatetimeIndex
    if "datetime" in df.columns:
        df["datetime"] = pd.to_datetime(df["datetime"])
        df = df.set_index("datetime")
    elif "Date" in df.columns and "Time" in df.columns:
        df["datetime"] = pd.to_datetime(df["Date"].astype(str) + " " + df["Time"].astype(str), errors="coerce")
        df = df.set_index("datetime")

    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index)

    df["Date"] = pd.to_datetime(df.index.strftime("%Y-%m-%d"))
    df["Time"] = df.index.time

    # If dataset has raw volumes (_FAIL_VOLUME) but no rates, compute them
    fail_cols = [c for c in df.columns if c.endswith("_FAIL_VOLUME")]
    if fail_cols and not any(c.endswith("_FAIL_RATE") for c in df.columns):
        for fail_col in fail_cols:
            api_name = fail_col.rsplit("_FAIL_VOLUME", 1)[0]
            total_col = f"{api_name}_TOTAL_VOLUME"
            success_col = f"{api_name}_SUCCESS_VOLUME"
            slow_col = f"{api_name}_SLOW_VOLUME"

            if total_col in df.columns:
                total_safe = df[total_col].replace(0, np.nan)
                if success_col in df.columns:
                    df[f"{api_name}_SUCCESS_RATE"] = (df[success_col] / total_safe).fillna(0.0)
                if fail_col in df.columns:
                    df[f"{api_name}_FAIL_RATE"] = (df[fail_col] / total_safe).fillna(0.0)
                if slow_col in df.columns:
                    df[f"{api_name}_SLOW_RATE"] = (df[slow_col] / total_safe).fillna(0.0)

                cols_to_drop = [c for c in [fail_col, success_col, slow_col] if c in df.columns]
                df = df.drop(columns=cols_to_drop)

    return df


def prepare_telemetry_dataframe(df_raw: pd.DataFrame, app_id_override: Optional[str] = None) -> pd.DataFrame:
    """
    Universal ingestion handler: detects raw or wide format and outputs
    a standardized minute-level wide DataFrame indexed by datetime.
    """
    if is_raw_transaction_format(df_raw):
        wide_df = transform_raw_to_wide(df_raw, app_id_override=app_id_override)
        return standardize_wide_dataframe(wide_df, app_id_override=app_id_override)
    else:
        return standardize_wide_dataframe(df_raw, app_id_override=app_id_override)


# ============================================================
# PREPROCESSING & ZERO-INFLATION FIX
# ============================================================
def extract_features_and_fix_zero_inflation(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """
    Extracts numerical KPI features, drops metadata, and neutralizes zero-traffic minutes:
    - If total volume == 0, success_rate is set to 1.0 (not failure).
    - fail_rate and slow_rate are set to 0.0.
    - response_time is set to the API's global median.
    """
    features_to_drop = [c for c in ["Date", "Time", "applicationId"] if c in df.columns]
    X = df.drop(columns=features_to_drop).copy()

    vol_cols = [c for c in X.columns if "_TOTAL_VOLUME" in c]
    apis = [c.replace("_TOTAL_VOLUME", "") for c in vol_cols]

    for api in apis:
        vol_col = f"{api}_TOTAL_VOLUME"
        success_col = f"{api}_SUCCESS_RATE"
        fail_col = f"{api}_FAIL_RATE"
        slow_col = f"{api}_SLOW_RATE"
        rt_col = f"{api}_RESPONSE_TIME"

        if vol_col in X.columns:
            no_traffic_mask = X[vol_col] == 0
            if success_col in X.columns:
                X[success_col] = np.where(no_traffic_mask, 1.0, X[success_col])
            if fail_col in X.columns:
                X[fail_col] = np.where(no_traffic_mask, 0.0, X[fail_col])
            if slow_col in X.columns:
                X[slow_col] = np.where(no_traffic_mask, 0.0, X[slow_col])
            if rt_col in X.columns:
                X[rt_col] = np.where(no_traffic_mask, np.nan, X[rt_col])

    for api in apis:
        rt_col = f"{api}_RESPONSE_TIME"
        if rt_col in X.columns:
            median_val = X[rt_col].median()
            X[rt_col] = X[rt_col].fillna(median_val if not np.isnan(median_val) else 0.0)

    # Fill any remaining NaNs
    X = X.fillna(0.0)
    return X, apis


# ============================================================
# CLUSTERING & STATISTICAL PROFILING
# ============================================================
def perform_clustering(
    X: pd.DataFrame,
    hdbscan_params: Optional[Dict[str, Any]] = None,
) -> Tuple[np.ndarray, hdbscan.HDBSCAN, np.ndarray]:
    """
    Scales features with StandardScaler and clusters observations using HDBSCAN.
    """
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    params = hdbscan_params or DEFAULT_HDBSCAN_PARAMS
    clusterer = hdbscan.HDBSCAN(**params)
    cluster_labels = clusterer.fit_predict(X_scaled)

    return cluster_labels, clusterer, X_scaled


def compute_cluster_deviations(X: pd.DataFrame, cluster_labels: pd.Series) -> pd.DataFrame:
    """
    Calculates percentage deviation of each cluster's mean from the global mean:
    ((cluster_mean - global_mean) / global_mean) * 100
    """
    profile_df = X.copy()
    profile_df["cluster_label"] = cluster_labels.values

    global_means = profile_df.drop(columns=["cluster_label"]).mean()
    cluster_means = profile_df.groupby("cluster_label").mean()

    safe_global = global_means.replace(0, np.nan)
    deviation = ((cluster_means - safe_global) / safe_global) * 100
    return deviation


def compute_metric_family_scores_raw(
    X_subset: pd.DataFrame,
    cluster_labels_subset: pd.Series,
    apis: List[str],
) -> pd.DataFrame:
    """
    Averages each of the 5 metric types across all APIs per cluster for radar plotting.
    """
    rows = []
    for suffix in METRIC_SUFFIXES:
        cols = [f"{api}_{suffix}" for api in apis if f"{api}_{suffix}" in X_subset.columns]
        if cols:
            series = X_subset[cols].mean(axis=1).rename(suffix)
        else:
            series = pd.Series(0.0, index=X_subset.index, name=suffix)
        rows.append(series)

    metric_family_df = pd.concat(rows, axis=1)
    metric_family_df["cluster_label"] = cluster_labels_subset.values
    return metric_family_df.groupby("cluster_label").mean()


def get_cluster_palette(all_clusters: List[int]) -> Dict[int, str]:
    """
    Generates a color palette for any arbitrary set of clusters,
    keeping noise (-1) in light pink and assigning distinct colors.
    """
    palette = {}
    actual_clusters = [c for c in all_clusters if c != -1]

    for idx, c in enumerate(actual_clusters):
        palette[c] = BASE_PALETTE[idx % len(BASE_PALETTE)]

    if -1 in all_clusters:
        palette[-1] = DEFAULT_NOISE_COLOR

    return palette


def normalize_api_name(name: str) -> str:
    """Extracts base API endpoint from txnId string."""
    return "/".join(str(name).split("|")[0].strip().split("/")[:2])


def extract_cluster_profiles_for_llm(
    df: pd.DataFrame,
    X: pd.DataFrame,
    deviation: pd.DataFrame,
    apis: List[str],
    all_clusters: List[int],
) -> Dict[str, Any]:
    """
    Extracts high-level statistical summaries and distinguishing metrics per cluster
    for LLM semantic labeling.
    """
    total_rows = len(df)
    cluster_counts = df["cluster_label"].value_counts()
    metric_family_scores = compute_metric_family_scores_raw(X, df["cluster_label"], apis)

    profiles = {}
    for cid in all_clusters:
        if cid == -1:
            continue  # Do not send noise cluster (-1) to the LLM
        count = int(cluster_counts.get(cid, 0))
        pct = (count / total_rows * 100) if total_rows > 0 else 0.0

        top_deviations = []
        if cid in deviation.index:
            dev_row = deviation.loc[cid].dropna()
            top_above = dev_row.sort_values(ascending=False).head(4)
            top_deviations = [f"{m}: {v:+.0f}%" for m, v in top_above.items()]

        family_row = metric_family_scores.loc[cid] if cid in metric_family_scores.index else None

        profiles[str(cid)] = {
            "datapoints": count,
            "percent_of_total": f"{pct:.1f}%",
            "avg_total_volume": round(float(family_row["TOTAL_VOLUME"]), 1) if family_row is not None else 0.0,
            "avg_success_rate": f"{float(family_row['SUCCESS_RATE']) * 100:.2f}%" if family_row is not None else "0%",
            "avg_fail_rate": f"{float(family_row['FAIL_RATE']) * 100:.2f}%" if family_row is not None else "0%",
            "avg_slow_rate": f"{float(family_row['SLOW_RATE']) * 100:.2f}%" if family_row is not None else "0%",
            "avg_response_time_ms": round(float(family_row["RESPONSE_TIME"]), 1) if family_row is not None else 0.0,
            "top_distinguishing_metrics": top_deviations,
        }
    return profiles


def generate_cluster_descriptions(
    cluster_metrics: Dict[str, Any],
    cache_path: str = "Data/cluster_descriptions.json",
    model_name: str = "gemma4:latest",
) -> Dict[str, Dict[str, str]]:
    """
    Uses LangChain and local Ollama (gemma4) to generate semantic labels and concise
    behavioral summaries for each cluster. Caches results to JSON.
    """
    if os.path.exists(cache_path):
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                cached = json.load(f)
                if isinstance(cached, dict) and len(cached) >= len(cluster_metrics):
                    return cached
        except Exception:
            pass

    prompt_text = """You are an expert Site Reliability Engineer (SRE).
Below are telemetry metric profiles for clusters discovered in an API workload.

For each cluster ID, provide:
1. "label": A professional, descriptive 2-4 word operational label (e.g. "Normal Baseline", "Admin Outage Spike", "High Failure Incident", "Off-Peak Quiet Window"). Do NOT include the word "Cluster" or cluster numbers in the label.
2. "summary": A concise 1-2 sentence description explaining the cluster's operational behavior based on its metrics.

CLUSTER PROFILES:
{metrics_json}

Return strictly a valid JSON object matching this schema:
{{
  "clusters": {{
    "<cluster_id>": {{
      "label": "...",
      "summary": "..."
    }}
  }}
}}
"""
    try:
        import requests

        formatted_prompt = prompt_text.format(metrics_json=json.dumps(cluster_metrics, indent=2))
        print(f"Generating semantic labels with {model_name} via Ollama...")

        r = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": model_name,
                "prompt": formatted_prompt,
                "stream": False,
                "format": "json",
                "options": {"temperature": 0.1},
            },
            timeout=120,
        )
        if r.status_code == 200:
            data = r.json()
            raw_text = data.get("response", "")
            res = json.loads(raw_text)
            descriptions = res.get("clusters", res)

            # Normalize keys as string cluster IDs
            clean_descriptions = {}
            for cid_str, info in descriptions.items():
                if isinstance(info, dict):
                    clean_descriptions[str(cid_str)] = {
                        "label": info.get("label", f"Cluster {cid_str}"),
                        "summary": info.get("summary", "Operational cluster state."),
                    }

            if clean_descriptions:
                os.makedirs(os.path.dirname(cache_path), exist_ok=True)
                with open(cache_path, "w", encoding="utf-8") as f:
                    json.dump(clean_descriptions, f, indent=2)
                return clean_descriptions
    except Exception as e:
        print(f"Warning: Local LLM generation via Ollama failed ({e}). Falling back to standard labels.")

    # Fallback if Ollama is unreachable
    fallback = {}
    for cid_str in cluster_metrics.keys():
        fallback[str(cid_str)] = {
            "label": "Noise / Anomaly" if cid_str == "-1" else f"Cluster {cid_str}",
            "summary": "Telemetry pattern cluster grouping.",
        }
    return fallback


def get_cluster_name(cid: int, cluster_descriptions: Optional[Dict[str, Any]] = None) -> str:
    """Standardized human-readable cluster display name, using LLM labels if available."""
    if cid == -1:
        return "Noise"
    if cluster_descriptions and str(cid) in cluster_descriptions:
        return cluster_descriptions[str(cid)].get("label", f"Cluster {cid}")
    return f"Cluster {cid}"


# ============================================================
# MASTER PIPELINE
# ============================================================
def run_pipeline(
    data_source: Any,
    hdbscan_params: Optional[Dict[str, Any]] = None,
    app_id_override: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Full end-to-end processing pipeline:
    1. Checks for preprocessed wide cache (if raw UBI is requested).
    2. Loads or accepts DataFrame.
    3. Standardizes schema (raw or wide).
    4. Handles zero-inflation.
    5. Executes HDBSCAN clustering.
    6. Computes cluster profiling metrics, deviation, and family scores.
    7. Generates semantic labels and summaries using local Ollama (gemma4) via LangChain.
    """
    df = None

    if isinstance(data_source, str):
        # Check if wide cache exists for raw UBI to load instantaneously
        is_raw_ubi = "heal_collated_txn_ubi" in data_source
        if is_raw_ubi and os.path.exists(DEFAULT_UBI_WIDE_CACHE):
            print(f"Loading cached wide UBI dataset from {DEFAULT_UBI_WIDE_CACHE}...")
            df = standardize_wide_dataframe(load_parquet(DEFAULT_UBI_WIDE_CACHE), app_id_override)
        else:
            print(f"Loading data from {data_source}...")
            df_raw = load_parquet(data_source)
            df = prepare_telemetry_dataframe(df_raw, app_id_override=app_id_override)
            # Cache wide format if it was raw UBI
            if is_raw_ubi and not os.path.exists(DEFAULT_UBI_WIDE_CACHE):
                try:
                    os.makedirs(os.path.dirname(DEFAULT_UBI_WIDE_CACHE), exist_ok=True)
                    df.reset_index().to_parquet(DEFAULT_UBI_WIDE_CACHE)
                    print(f"Saved wide cache to {DEFAULT_UBI_WIDE_CACHE}")
                except Exception as e:
                    print(f"Cache write skipped: {e}")
    elif isinstance(data_source, pd.DataFrame):
        df = prepare_telemetry_dataframe(data_source, app_id_override=app_id_override)
    else:
        raise ValueError("data_source must be a file path string or a pandas DataFrame")

    # Extract features & fix zero inflation
    X, apis = extract_features_and_fix_zero_inflation(df)

    # Perform clustering (or reuse precomputed cluster labels if cached)
    if "cluster_label" in df.columns:
        cluster_labels = df["cluster_label"].values
        clusterer = None
    else:
        cluster_labels, clusterer, X_scaled = perform_clustering(X, hdbscan_params=hdbscan_params)
        df["cluster_label"] = cluster_labels
        # Update cache with cluster labels
        if is_raw_ubi or "ubi" in str(data_source).lower():
            try:
                os.makedirs(os.path.dirname(DEFAULT_UBI_WIDE_CACHE), exist_ok=True)
                df.reset_index().to_parquet(DEFAULT_UBI_WIDE_CACHE)
            except Exception:
                pass

    # Compute cluster profiling
    deviation = compute_cluster_deviations(X, df["cluster_label"])
    all_clusters = sorted(df["cluster_label"].unique())
    cluster_palette = get_cluster_palette(all_clusters)

    # Generate LLM semantic labels and summaries (cached to disk)
    cache_name = "Data/cluster_descriptions_ubi.json" if ("ubi" in str(data_source).lower()) else "Data/cluster_descriptions.json"
    cluster_profiles = extract_cluster_profiles_for_llm(df, X, deviation, apis, all_clusters)
    cluster_descriptions = generate_cluster_descriptions(cluster_profiles, cache_path=cache_name)

    return {
        "df": df,
        "X": X,
        "apis": apis,
        "deviation": deviation,
        "all_clusters": all_clusters,
        "cluster_palette": cluster_palette,
        "cluster_descriptions": cluster_descriptions,
        "clusterer": clusterer,
    }


if __name__ == "__main__":
    print("Running App_v2 pipeline test on UBI data...")
    target_path = DEFAULT_UBI_RAW_PATH if os.path.exists(DEFAULT_UBI_RAW_PATH) else DEFAULT_TXN_PATH
    results = run_pipeline(target_path)
    print(f"Loaded successfully from: {target_path}")
    print(f"Total minutes analyzed: {len(results['df'])}")
    print(f"Number of APIs detected: {len(results['apis'])}")
    print(f"Clusters found: {results['all_clusters']}")
