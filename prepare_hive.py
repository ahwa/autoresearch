"""
prepare_hive.py — Feature engineering for the Hive GMM segmentation pipeline.

Reads monthly chunk parquets from ~/.cache/autoresearch/hive_chunks/,
merges them, rolls up to user (accountid) level, engineers 12 features,
and saves ~/.cache/autoresearch/hive_user_features.parquet.

Usage:
    uv run prepare_hive.py

The chunk parquets must be fetched first by the Claude agent via Superset MCP.
Each chunk is an aggregated parquet at accountid+symbol+month granularity.

Do NOT modify this file — it is the fixed data layer for train_gmm.py.
"""

import os
import sys
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

REFERENCE_DATE = pd.Timestamp("2026-03-21")
CACHE_DIR = os.path.expanduser("~/.cache/autoresearch")
CHUNKS_DIR = os.path.join(CACHE_DIR, "hive_chunks")
HIVE_FEATURES_PATH = os.path.join(CACHE_DIR, "hive_user_features.parquet")

# Expected chunk files (year_month.parquet)
EXPECTED_CHUNKS = ["2025_12", "2026_01", "2026_02", "2026_03"]

# Numeric columns in each chunk parquet
NUMERIC_COLS = [
    "trade_count",
    "total_volume_usdt",
    "total_fee_usdt",
    "sell_count",
    "maker_count",
    "perp_count",
    "active_days",
    "last_event_ts_ms",
    "first_event_ts_ms",
]


# ---------------------------------------------------------------------------
# Load chunks
# ---------------------------------------------------------------------------

def load_chunks() -> pd.DataFrame:
    """
    Load all available chunk parquets from CHUNKS_DIR.
    Raises if no chunks found.
    """
    if not os.path.isdir(CHUNKS_DIR):
        print(f"ERROR: Chunks directory not found: {CHUNKS_DIR}")
        print("Ask the Claude agent to fetch data via Superset MCP first.")
        sys.exit(1)

    frames = []
    for name in EXPECTED_CHUNKS:
        path = os.path.join(CHUNKS_DIR, f"{name}.parquet")
        if os.path.exists(path):
            df = pd.read_parquet(path)
            frames.append(df)
            print(f"  [LOAD] {name}.parquet — {len(df):,} rows")
        else:
            print(f"  [SKIP] {name}.parquet not found (will be absent from features)")

    if not frames:
        print("ERROR: No chunk parquets found. Run data fetch first.")
        sys.exit(1)

    combined = pd.concat(frames, ignore_index=True)
    print(f"  Total chunk rows: {len(combined):,}")
    return combined


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------

def engineer_user_features(chunks: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate from accountid+symbol+month granularity to user (accountid) level.
    Returns a DataFrame with 12 features plus accountid column.
    """
    # Cast all numeric columns (Superset MCP returns everything as object/string)
    for col in NUMERIC_COLS:
        if col in chunks.columns:
            chunks[col] = pd.to_numeric(chunks[col], errors="coerce")

    # Drop rows with null accountid or zero/null trade_count
    chunks = chunks.dropna(subset=["accountid"])
    chunks = chunks[chunks["trade_count"].fillna(0) > 0].copy()

    # Ensure non-negative volumes (guard for bad data)
    chunks["total_volume_usdt"] = chunks["total_volume_usdt"].clip(lower=0)
    chunks["total_fee_usdt"] = chunks["total_fee_usdt"].clip(lower=0)

    # -----------------------------------------------------------------------
    # User-level aggregation
    # -----------------------------------------------------------------------
    g = chunks.groupby("accountid")

    user = pd.DataFrame(
        {
            "total_trades": g["trade_count"].sum(),
            # unique_symbols is pre-aggregated per chunk (COUNT DISTINCT symbol in SQL)
            # take the max across months as a proxy for 90-day symbol breadth
            "unique_symbols": g["unique_symbols"].max(),
            "total_volume_usdt": g["total_volume_usdt"].sum(),
            "sell_count": g["sell_count"].sum(),
            "maker_count": g["maker_count"].sum(),
            "perp_count": g["perp_count"].sum(),
            # active_days: sum across non-overlapping monthly chunks
            "active_days": g["active_days"].sum(),
            "last_event_ts_ms": g["last_event_ts_ms"].max(),
            "first_event_ts_ms": g["first_event_ts_ms"].min(),
        }
    )

    # -----------------------------------------------------------------------
    # Derived features
    # -----------------------------------------------------------------------
    tt = user["total_trades"].clip(lower=1)

    user["futures_ratio"] = (user["perp_count"] / tt).clip(0, 1)
    user["sell_ratio"] = (user["sell_count"] / tt).clip(0, 1)
    user["maker_ratio"] = (user["maker_count"] / tt).clip(0, 1)

    user["log_total_volume_usdt"] = np.log1p(user["total_volume_usdt"].clip(lower=0))
    user["log_avg_trade_size"] = np.log1p(
        (user["total_volume_usdt"] / tt).clip(lower=0)
    )

    user["trade_frequency"] = (tt / user["active_days"].clip(lower=1)).clip(lower=0)

    # Recency: days from last trade to reference date
    ref_ms = int(REFERENCE_DATE.timestamp() * 1000)
    user["recency_days"] = ((ref_ms - user["last_event_ts_ms"]) / (1000.0 * 86400)).clip(lower=0)

    # Tenure: span from first to last trade in window
    user["tenure_days"] = (
        (user["last_event_ts_ms"] - user["first_event_ts_ms"]) / (1000.0 * 86400)
    ).clip(lower=0)

    # -----------------------------------------------------------------------
    # Select and clean final feature set
    # -----------------------------------------------------------------------
    feature_cols = [
        "total_trades",
        "unique_symbols",
        "futures_ratio",
        "sell_ratio",
        "maker_ratio",
        "log_total_volume_usdt",
        "log_avg_trade_size",
        "active_days",
        "trade_frequency",
        "recency_days",
        "tenure_days",
    ]

    user[feature_cols] = user[feature_cols].fillna(0)
    user = user.reset_index()  # accountid becomes a column

    return user[["accountid"] + feature_cols]


# ---------------------------------------------------------------------------
# Public interface (imported by train_gmm.py)
# ---------------------------------------------------------------------------

def load_hive_features() -> pd.DataFrame:
    """
    Load cached Hive user features. Exits with a helpful message if missing.
    Analogous to prepare.py::load_user_features() in the K-Means pipeline.
    """
    if not os.path.exists(HIVE_FEATURES_PATH):
        print(f"Hive user features not found at: {HIVE_FEATURES_PATH}")
        print("Run: uv run prepare_hive.py  (chunk parquets must be fetched first)")
        sys.exit(1)
    return pd.read_parquet(HIVE_FEATURES_PATH)


# ---------------------------------------------------------------------------
# Main: build and cache user features from chunks
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=== prepare_hive.py: loading chunks ===")
    chunks = load_chunks()

    print("\n=== Engineering user features ===")
    user_df = engineer_user_features(chunks)

    os.makedirs(CACHE_DIR, exist_ok=True)
    user_df.to_parquet(HIVE_FEATURES_PATH, index=False)

    print(f"\nUsers: {len(user_df):,}")
    print(f"Features: {list(user_df.columns[1:])}")
    print(f"Saved: {HIVE_FEATURES_PATH}")
    print("\n--- Feature statistics ---")
    print(user_df.iloc[:, 1:].describe().round(3).to_string())
