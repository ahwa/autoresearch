"""
Autoresearch GMM segmentation script.
Loads cached Hive user features, runs Gaussian Mixture Model clustering,
selects best K by BIC, computes composite score.

Usage: uv run train_gmm.py > run_hive.log 2>&1

The agent modifies only the HYPERPARAMETERS section below.
"""

import time
import numpy as np
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

from prepare_hive import load_hive_features

# ---------------------------------------------------------------------------
# HYPERPARAMETERS — agent edits this section
# ---------------------------------------------------------------------------

# Range of components to evaluate; best K selected by BIC (lower = better)
N_COMPONENTS_MIN = 3
N_COMPONENTS_MAX = 12

# Covariance structure: 'full' | 'tied' | 'diag' | 'spherical'
GMM_COVARIANCE_TYPE = "tied"

# Number of random initializations per K (higher = more stable, slower)
GMM_N_INIT = 5

# Max EM iterations per initialization
GMM_MAX_ITER = 200

# Feature columns to use from hive_user_features.parquet
# Available: total_trades, unique_symbols, futures_ratio, sell_ratio, maker_ratio,
#            log_total_volume_usdt, log_avg_trade_size, active_days, trade_frequency,
#            recency_days, tenure_days
FEATURES = [
    "recency_days",
    "log_total_volume_usdt",
    "futures_ratio",
    "maker_ratio",
    "unique_symbols",
    "tenure_days",
]

# Features to apply additional log1p transform before StandardScaler
# (log_total_volume_usdt and log_avg_trade_size are pre-logged in prepare_hive.py)
LOG_FEATURES = [
    "total_trades",
    "active_days",
    "trade_frequency",
    "unique_symbols",
    "tenure_days",
]

# Metric weights for composite score (same formula as prepare.py for cross-pipeline comparability)
SILHOUETTE_WEIGHT = 0.6
CHURN_WEIGHT = 0.4

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

t_start = time.time()

df = load_hive_features()
n_users = len(df)

# ---------------------------------------------------------------------------
# Feature matrix construction
# ---------------------------------------------------------------------------

available = set(df.columns)
missing = [f for f in FEATURES if f not in available]
if missing:
    raise ValueError(f"Features not found: {missing}. Available: {sorted(available)}")

X_raw = df[FEATURES].values.astype(np.float64)

# Apply log1p to additional skewed features
log_indices = [i for i, f in enumerate(FEATURES) if f in LOG_FEATURES]
for i in log_indices:
    X_raw[:, i] = np.log1p(np.maximum(X_raw[:, i], 0))

# StandardScaler: GMM assumes Gaussian distributions
scaler = StandardScaler()
X = scaler.fit_transform(X_raw)

# Recency index for churn separation metric
if "recency_days" in FEATURES:
    recency_idx = FEATURES.index("recency_days")
    # Re-scale recency in original (unlogged) linear units for interpretability
    raw_recency = df["recency_days"].values.astype(np.float64)
    r_min, r_max = raw_recency.min(), raw_recency.max()
    X[:, recency_idx] = (raw_recency - r_min) / (r_max - r_min + 1e-10)
else:
    raw_recency = df["recency_days"].values.astype(np.float64)
    r_min, r_max = raw_recency.min(), raw_recency.max()
    recency_scaled = (raw_recency - r_min) / (r_max - r_min + 1e-10)
    X = np.hstack([X, recency_scaled.reshape(-1, 1)])
    recency_idx = X.shape[1] - 1

# ---------------------------------------------------------------------------
# GMM: fit K in [MIN, MAX], select best by BIC
# ---------------------------------------------------------------------------

t_train_start = time.time()

best_gmm = None
best_bic = np.inf
best_k = None
bic_scores = {}

for k in range(N_COMPONENTS_MIN, N_COMPONENTS_MAX + 1):
    gmm = GaussianMixture(
        n_components=k,
        covariance_type=GMM_COVARIANCE_TYPE,
        n_init=GMM_N_INIT,
        max_iter=GMM_MAX_ITER,
        random_state=42,
    )
    gmm.fit(X)
    bic = gmm.bic(X)
    bic_scores[k] = round(bic, 2)
    print(f"  k={k}  BIC={bic:.2f}  converged={gmm.converged_}", flush=True)

    if bic < best_bic:
        best_bic = bic
        best_gmm = gmm
        best_k = k

t_train_end = time.time()
training_seconds = t_train_end - t_train_start

# ---------------------------------------------------------------------------
# Evaluation (fixed harness)
# ---------------------------------------------------------------------------

labels = best_gmm.predict(X)

# Silhouette score (sampled for speed)
SILHOUETTE_SAMPLE = 10_000
sample_size = min(SILHOUETTE_SAMPLE, len(X))
silhouette = float(silhouette_score(X, labels, sample_size=sample_size, random_state=42))

# Churn separation: between-cluster variance of recency / within-cluster variance
recency = X[:, recency_idx]
unique_labels = np.unique(labels)
cluster_means = np.array([recency[labels == lbl].mean() for lbl in unique_labels])
cluster_vars = np.array([recency[labels == lbl].var() + 1e-10 for lbl in unique_labels])
between_var = float(np.var(cluster_means))
within_var = float(np.mean(cluster_vars))
churn_sep = between_var / (within_var + 1e-10)
churn_sep_norm = min(churn_sep / 10.0, 1.0)

composite_score = -(SILHOUETTE_WEIGHT * silhouette + CHURN_WEIGHT * churn_sep_norm)

t_end = time.time()
total_seconds = t_end - t_start

# Cluster size distribution
unique, counts = np.unique(labels, return_counts=True)
cluster_sizes = sorted(counts.tolist(), reverse=True)

# ---------------------------------------------------------------------------
# Output (grep-parseable — do not change field names)
# ---------------------------------------------------------------------------

print("---")
print(f"composite_score:    {composite_score:.6f}")
print(f"silhouette:         {silhouette:.6f}")
print(f"bic:                {best_bic:.2f}")
print(f"churn_separation:   {churn_sep:.6f}")
print(f"n_components:       {best_k}")
print(f"n_users:            {n_users}")
print(f"cluster_sizes:      {cluster_sizes}")
print(f"training_seconds:   {training_seconds:.1f}")
print(f"total_seconds:      {total_seconds:.1f}")
print(f"features_used:      {len(FEATURES)}")
print(f"bic_by_k:           {bic_scores}")

# ---------------------------------------------------------------------------
# Cluster profiles (business interpretation — not grep-parsed)
# ---------------------------------------------------------------------------

import pandas as pd

df_results = df.copy()
df_results["cluster"] = labels
profile = df_results.groupby("cluster")[FEATURES].mean().round(3)
print("\n--- Cluster Profiles (mean feature values) ---")
print(profile.to_string())
