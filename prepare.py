"""
Data utilities and fixed evaluation harness for user segmentation autoresearch.

Data is fetched once by Claude (via Superset MCP) and cached locally.
This file only loads the cached parquet and provides the fixed metric.

Data source: rs_prod.tradeservice.trade_ddb_orderstatus
Window: Aug–Oct 2024 (90 days, latest available data as of 2024-10-31)
Users: 26,101 brokerage users with ≥1 bot order in the window

Usage:
    uv run prepare.py --check    # verify cache and print stats
    uv run prepare.py --info     # print feature descriptions

Available features in user_features.parquet:
    user_id                  user identifier (UUID)
    last_order_ts_ms         timestamp of most recent order (ms)
    first_order_ts_ms        timestamp of earliest order (ms)
    order_count              total bot orders placed in window
    active_orders            count of non-closed orders
    closed_orders            count of canceled/stopped/closed orders
    total_investment         sum of quote_investment (USDT) across all orders
    total_volume             sum of total trading volume across orders
    total_grid_profit        sum of grid profit across orders
    total_realized_profit    sum of realized P&L across orders
    futures_ratio            fraction of orders that are futures-type
    bot_type_diversity       number of distinct bot types used
    recency_days             days since last order (R in RFM — KEY churn signal)
    tenure_days              span from first to last order in window
    active_order_ratio       fraction of orders still active (not closed)
    roi                      total_grid_profit / total_investment
    volume_per_order         avg trading volume per order
    is_churned               1 if recency_days > 30, else 0 (label, not a feature)
"""

import os
import sys
import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score

# ---------------------------------------------------------------------------
# Fixed constants — DO NOT MODIFY (define the evaluation harness)
# ---------------------------------------------------------------------------

CHURN_THRESHOLD_DAYS = 30    # days since last order → labeled "churned"
SILHOUETTE_SAMPLE = 10_000   # sample size cap for silhouette computation
CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "autoresearch")
FEATURES_PATH = os.path.join(CACHE_DIR, "user_features.parquet")

# ---------------------------------------------------------------------------
# Runtime utilities — imported by train.py
# ---------------------------------------------------------------------------

def load_user_features() -> pd.DataFrame:
    """Load cached user feature DataFrame. Exits with helpful message if missing."""
    if not os.path.exists(FEATURES_PATH):
        print(f"User features not found at {FEATURES_PATH}")
        print("Ask Claude to re-run the data fetch step.")
        sys.exit(1)
    return pd.read_parquet(FEATURES_PATH)


def compute_composite_score(
    X: np.ndarray,
    labels: np.ndarray,
    recency_col_idx: int,
    silhouette_weight: float = 0.6,
    churn_weight: float = 0.4,
) -> tuple:
    """
    Fixed evaluation metric — DO NOT MODIFY.

    Returns (composite_score, silhouette, churn_separation) where:
      composite_score = -(silhouette_weight * silhouette + churn_weight * churn_sep_norm)
    Lower composite_score is better (matches autoresearch convention).

    churn_separation: between-cluster variance of recency / within-cluster variance.
    Captures how well clusters separate churned (high recency) vs active users.
    Normalized to [0, 1] by capping at 10.
    """
    unique_labels = np.unique(labels)
    n_clusters = len(unique_labels)
    if n_clusters < 2 or n_clusters >= len(X):
        return 0.0, 0.0, 0.0

    sample = min(SILHOUETTE_SAMPLE, len(X))
    sil = float(silhouette_score(X, labels, sample_size=sample, random_state=42))

    recency = X[:, recency_col_idx]
    cluster_means = np.array([recency[labels == lbl].mean() for lbl in unique_labels])
    cluster_vars  = np.array([recency[labels == lbl].var() + 1e-10 for lbl in unique_labels])
    between_var = float(np.var(cluster_means))
    within_var  = float(np.mean(cluster_vars))
    churn_sep = between_var / (within_var + 1e-10)
    churn_sep_norm = min(churn_sep / 10.0, 1.0)

    composite = -(silhouette_weight * sil + churn_weight * churn_sep_norm)
    return composite, sil, churn_sep


# ---------------------------------------------------------------------------
# Main (check / info only — no data fetching)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Verify cached user features")
    parser.add_argument("--check", action="store_true", help="Print stats on cached features")
    parser.add_argument("--info",  action="store_true", help="Print feature descriptions")
    args = parser.parse_args()

    if args.info:
        print(__doc__)
        sys.exit(0)

    df = load_user_features()
    print(f"Cached features: {len(df):,} users, {len(df.columns)} columns")
    print(f"Churned (recency > {CHURN_THRESHOLD_DAYS}d): "
          f"{df['is_churned'].sum():,} ({df['is_churned'].mean()*100:.1f}%)")
    feat_cols = [c for c in df.columns if c not in ("user_id", "is_churned",
                 "last_order_ts_ms", "first_order_ts_ms")]
    print("\nFeature summary:")
    print(df[feat_cols].describe().round(3).to_string())
