"""
App_v2.py
--------------------------------------------
Root-level wrapper exposing the backend clustering engine from UI/App_v2.py.
"""

from UI.App_v2 import (  # noqa: F401
    load_parquet,
    is_raw_transaction_format,
    normalize_api_name,
    transform_raw_to_wide,
    standardize_wide_dataframe,
    prepare_telemetry_dataframe,
    extract_features_and_fix_zero_inflation,
    perform_clustering,
    compute_cluster_deviations,
    compute_metric_family_scores_raw,
    get_cluster_palette,
    get_cluster_name,
    run_pipeline,
    METRIC_SUFFIXES,
    DEFAULT_HDBSCAN_PARAMS,
    DEFAULT_UBI_RAW_PATH,
    DEFAULT_UBI_WIDE_CACHE,
    DEFAULT_TXN_PATH,
)

if __name__ == "__main__":
    from UI.App_v2 import run_pipeline, DEFAULT_UBI_WIDE_CACHE, DEFAULT_UBI_RAW_PATH, DEFAULT_TXN_PATH
    import os

    target = (
        DEFAULT_UBI_WIDE_CACHE
        if os.path.exists(DEFAULT_UBI_WIDE_CACHE)
        else (DEFAULT_UBI_RAW_PATH if os.path.exists(DEFAULT_UBI_RAW_PATH) else DEFAULT_TXN_PATH)
    )
    print(f"Executing App_v2 on {target}...")
    results = run_pipeline(target)
    print(f"Total minutes analyzed: {len(results['df'])}")
    print(f"Clusters found: {results['all_clusters']}")
    import json
    print("Generated Cluster Descriptions:")
    print(json.dumps(results.get("cluster_descriptions", {}), indent=2))
