# Plan: Hive GMM User Segmentation (seg-hive-gmm-mar21)

## Objective

Segment Pionex users by **trading behavior** using 90 days of raw execution data from
`hive.transactions.trade_ddb` (2025-12-21 to 2026-03-21). The goal is to discover groups
with similar trading patterns or preferences so that personalized trading/investment advice
can be targeted to each group.

This is a new pipeline alongside the existing K-Means churn-separation experiment.

---

## Algorithm: Gaussian Mixture Model (GMM)

GMM is chosen over K-Means because:
- Trading behavior clusters are non-spherical (different variances per group)
- Users can partially belong to multiple profiles (e.g., diversified + speculative)
- BIC enables principled selection of the number of components without manual tuning
- Soft probability assignments support confidence-weighted advice generation

---

## Data Source

| Property | Value |
|----------|-------|
| Table | `transactions.trade_ddb` (Superset database_id=1, Trino/Hive) |
| Window | 2025-12-21 to 2026-03-21 (90 days) |
| Filter | `symbol NOT LIKE 'USDT_%'` |
| Partition columns | `year`, `month`, `day` (string type) |
| All columns | VARCHAR — requires TRY_CAST for all numeric operations |

---

## Pipeline Overview

```
Superset MCP (Claude agent)
    └── 4 monthly SQL queries → ~/.cache/autoresearch/hive_chunks/{YYYY_MM}.parquet
            └── prepare_hive.py
                    └── feature engineering → ~/.cache/autoresearch/hive_user_features.parquet
                            └── train_gmm.py
                                    └── GMM fit, BIC selection, evaluate → run_hive.log
                                            └── results_hive.tsv (experiment log)
```

---

## Data Fetch (Step 1)

Claude agent fetches 4 chunks via Superset MCP `execute_sql`. Each chunk aggregates to
`accountid + symbol + month` granularity. Cached as parquet; skipped if already present.

| Chunk file | Coverage |
|------------|----------|
| `2025_12.parquet` | Dec 21–31, 2025 |
| `2026_01.parquet` | Jan 1–31, 2026 |
| `2026_02.parquet` | Feb 1–28, 2026 |
| `2026_03.parquet` | Mar 1–21, 2026 |

**SQL template** (partition-pruned, symbols filtered, all numerics TRY_CAST):
```sql
SELECT
  accountid, symbol, year, month,
  COUNT(*) AS trade_count,
  SUM(TRY_CAST(qty AS DOUBLE) * TRY_CAST(price AS DOUBLE)) AS total_volume_usdt,
  SUM(TRY_CAST(fee AS DOUBLE)) AS total_fee_usdt,
  SUM(CASE WHEN side = 'SELL' THEN 1 ELSE 0 END) AS sell_count,
  SUM(CASE WHEN role = 'MAKER' THEN 1 ELSE 0 END) AS maker_count,
  SUM(CASE WHEN symbol LIKE '%PERP%' THEN 1 ELSE 0 END) AS perp_count,
  COUNT(DISTINCT day) AS active_days,
  MAX(TRY_CAST(event_ts AS BIGINT)) AS last_event_ts_ms,
  MIN(TRY_CAST(event_ts AS BIGINT)) AS first_event_ts_ms
FROM transactions.trade_ddb
WHERE year = '...' AND month = '...' [AND day filter]
  AND symbol NOT LIKE 'USDT_%'
GROUP BY accountid, symbol, year, month
```

Row limit: 200k per chunk. If truncation detected (result rows == limit), fall back to
weekly sub-queries (day ranges 1-7, 8-14, 15-21, 22-end) at 50k each.

---

## Feature Engineering (Step 2 — prepare_hive.py)

Reads chunk parquets → merges → rolls up to user (accountid) level.

| Feature | Description |
|---------|-------------|
| `total_trades` | Total trade executions in 90-day window |
| `unique_symbols` | Number of distinct symbols traded |
| `futures_ratio` | Fraction of trades on perpetual (PERP) symbols |
| `sell_ratio` | Fraction of SELL-side trades |
| `maker_ratio` | Fraction of MAKER-role trades (passive liquidity) |
| `log_total_volume_usdt` | log1p of total USD trading volume |
| `log_avg_trade_size` | log1p of average USD volume per trade |
| `active_days` | Number of distinct days with at least one trade |
| `trade_frequency` | Trades per active day |
| `recency_days` | Days since last trade (from 2026-03-21) |
| `tenure_days` | Span from first to last trade in window |
| `symbol_concentration` | HHI of volume across symbols (1=all-in-one, low=diversified) |

HHI must be computed at `accountid+symbol` grain before user-level rollup.

---

## GMM Training (Step 3 — train_gmm.py)

Agent-editable hyperparameters section at top; fixed harness below (same pattern as train.py).

- Preprocessing: log1p for skewed features + StandardScaler (not MinMaxScaler — GMM needs Gaussian)
- BIC loop over K in [N_COMPONENTS_MIN, N_COMPONENTS_MAX], selects best K
- Evaluation: BIC (primary), silhouette score, composite_score (same formula as prepare.py)
- Output: grep-parseable format compatible with existing pipeline conventions

---

## Experiment Loop

```
uv run train_gmm.py > run_hive.log 2>&1
grep "^composite_score:" run_hive.log
```

Log results to `results_hive.tsv` (tab-separated):
```
commit  composite_score  bic  n_components  n_users  status  description
```

**Ideas to explore in order:**
1. Baseline: 6 features, covariance='full', BIC k=3-8
2. Feature ablation: remove/add one feature at a time
3. covariance_type='tied', then 'diag' (fewer parameters, may generalize better)
4. Extend K range to 10 if BIC keeps decreasing
5. Adjust LOG_FEATURES
6. GMM_N_INIT=10 for stability

---

## Files

| File | Role |
|------|------|
| `prepare_hive.py` | Feature engineering (fixed, do not modify) |
| `train_gmm.py` | GMM hyperparameters (agent edits HYPERPARAMETERS section only) |
| `results_hive.tsv` | Experiment log |
| `run_hive.log` | Last run output |
| `~/.cache/autoresearch/hive_chunks/` | Raw monthly chunk parquets |
| `~/.cache/autoresearch/hive_user_features.parquet` | Engineered user features |
