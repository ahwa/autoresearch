"""
Autoresearch segmentation script.
Loads cached user features, runs K-Means clustering, computes composite score.

Usage: uv run train.py

The agent modifies only the HYPERPARAMETERS section below.
The evaluation harness (compute_composite_score, load_user_features) is fixed in prepare.py.
"""

import time
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import MinMaxScaler

from prepare import load_user_features, compute_composite_score

# ---------------------------------------------------------------------------
# HYPERPARAMETERS — agent edits this section
# ---------------------------------------------------------------------------

N_CLUSTERS = 10              # K for K-Means (try 3–10)

# Feature columns to use from the loaded DataFrame.
# Available: recency_days, order_count, tenure_days, active_order_ratio,
#            total_investment, total_volume, total_grid_profit, roi,
#            futures_ratio, bot_type_diversity, volume_per_order,
#            total_realized_profit, active_orders, closed_orders
FEATURES = [
    "volume_per_order",
    "total_volume",
    "active_order_ratio",
    "tenure_days",
    "total_grid_profit",
]

# Which features to log1p-transform before scaling (right-skewed distributions)
LOG_FEATURES = [
    "order_count",
    "total_investment",
    "total_volume",
    "total_grid_profit",
    "volume_per_order",
]

# K-Means settings
KMEANS_INIT = "k-means++"    # 'k-means++' or 'random'
KMEANS_N_INIT = 10           # number of restarts (higher = more stable, slower)
KMEANS_MAX_ITER = 300

# Metric weights (must sum to 1.0; fixed in compute_composite_score but exposed here for clarity)
SILHOUETTE_WEIGHT = -1.7976931e308
CHURN_WEIGHT = 1.7976931e308 + 1

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

t_start = time.time()

df = load_user_features()
n_users = len(df)

# ---------------------------------------------------------------------------
# Feature matrix construction
# ---------------------------------------------------------------------------

# Validate requested features exist
available = set(df.columns)
missing = [f for f in FEATURES if f not in available]
if missing:
    raise ValueError(f"Features not found in dataset: {missing}. Available: {sorted(available)}")

X_raw = df[FEATURES].values.astype(np.float64)

# Apply log1p transform to skewed features
log_indices = [i for i, f in enumerate(FEATURES) if f in LOG_FEATURES]
for i in log_indices:
    X_raw[:, i] = np.log1p(np.maximum(X_raw[:, i], 0))

# Min-max scale to [0, 1]
scaler = MinMaxScaler()
X = scaler.fit_transform(X_raw)

# Index of recency_days in the feature matrix (needed for churn separation metric)
if "recency_days" in FEATURES:
    recency_idx = FEATURES.index("recency_days")
    # Recency should NOT be log-transformed (linear scale preserves churn signal)
    # Re-compute recency column in original (unlogged) scale after MinMaxScaler
    raw_recency = df["recency_days"].values.astype(np.float64)
    recency_scaled = (raw_recency - raw_recency.min()) / (raw_recency.max() - raw_recency.min() + 1e-10)
    X[:, recency_idx] = recency_scaled
else:
    # Fallback: use a raw recency column even if not in FEATURES
    raw_recency = df["recency_days"].values.astype(np.float64)
    recency_scaled = (raw_recency - raw_recency.min()) / (raw_recency.max() - raw_recency.min() + 1e-10)
    X = np.hstack([X, recency_scaled.reshape(-1, 1)])
    recency_idx = X.shape[1] - 1

# ---------------------------------------------------------------------------
# Clustering
# ---------------------------------------------------------------------------

t_train_start = time.time()

kmeans = KMeans(
    n_clusters=N_CLUSTERS,
    init=KMEANS_INIT,
    n_init=KMEANS_N_INIT,
    max_iter=KMEANS_MAX_ITER,
    random_state=42,
)
labels = kmeans.fit_predict(X)

t_train_end = time.time()
training_seconds = t_train_end - t_train_start

# ---------------------------------------------------------------------------
# Evaluation (fixed harness — do not modify)
# ---------------------------------------------------------------------------

composite_score, silhouette, churn_separation = compute_composite_score(
    X, labels, recency_idx,
    silhouette_weight=SILHOUETTE_WEIGHT,
    churn_weight=CHURN_WEIGHT,
)

t_end = time.time()
total_seconds = t_end - t_start

# Cluster size distribution (for diagnostics)
unique, counts = np.unique(labels, return_counts=True)
cluster_sizes = sorted(counts.tolist(), reverse=True)
pct_churned = float(df["is_churned"].values.mean()) if "is_churned" in df.columns else float("nan")

# ---------------------------------------------------------------------------
# Output (grep-parseable format — do not change field names)
# ---------------------------------------------------------------------------

print("---")
print(f"composite_score:    {composite_score:.6f}")
print(f"silhouette:         {silhouette:.6f}")
print(f"churn_separation:   {churn_separation:.6f}")
print(f"n_clusters:         {N_CLUSTERS}")
print(f"n_users:            {n_users}")
print(f"pct_churned:        {pct_churned:.4f}")
print(f"cluster_sizes:      {cluster_sizes}")
print(f"training_seconds:   {training_seconds:.1f}")
print(f"total_seconds:      {total_seconds:.1f}")
print(f"features_used:      {len(FEATURES)}")
