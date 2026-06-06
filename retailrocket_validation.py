"""
FlowBreak External Validation: RetailRocket (Anonymized)
IEEE DSAA Reproducibility Script

This public validation uses the RetailRocket dataset and acts as a methodological
robustness check. Note that the target (product view vs. cart/transaction) is 
conceptually similar but not identical to the proprietary SaaS 14-day non-return task.

Task Definition:
- Positive class (churned = 1): Sessions with product views but NO add-to-cart and NO transaction.
- Negative class (churned = 0): Sessions with add-to-cart OR transaction.
Since the vast majority of e-commerce sessions result in abandonment, the minority 
class is the negative class (retained/converted). Minority PR-AUC is reported to 
meaningfully evaluate performance in this highly skewed setup.
"""

import argparse
import time
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
from xgboost import XGBClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

def bootstrap_ci(y_true, y_score, metric_fn, n=1000, seed=42):
    rng = np.random.RandomState(seed)
    scores = []
    for _ in range(n):
        idx = rng.randint(0, len(y_score), len(y_score))
        if len(np.unique(y_true[idx])) < 2: continue
        scores.append(metric_fn(y_true[idx], y_score[idx]))
    return np.percentile(scores, 2.5), np.percentile(scores, 97.5)

def parse_args():
    parser = argparse.ArgumentParser(description="Run RetailRocket external validation")
    parser.add_argument("--events-input", type=str, required=True, help="Path to RetailRocket events.csv")
    parser.add_argument("--output", type=str, default=None, help="Optional path to save session features CSV")
    parser.add_argument("--min-events", type=int, default=2, help="Minimum events per session")
    parser.add_argument("--gap-minutes", type=int, default=30, help="Inactivity gap for sessionization in minutes")
    return parser.parse_args()

def main():
    args = parse_args()
    t0 = time.time()
    
    print(f"Loading RetailRocket events from {args.events_input}...")
    rr = pd.read_csv(args.events_input)
    
    req_cols = {'timestamp', 'visitorid', 'event', 'itemid'}
    if not req_cols.issubset(rr.columns):
        raise ValueError(f"RetailRocket data missing required columns: {req_cols - set(rr.columns)}")
        
    rr['datetime'] = pd.to_datetime(rr['timestamp'], unit='ms')
    rr = rr.sort_values(['visitorid', 'datetime']).reset_index(drop=True)
    
    # 1. Sessionization
    gap_seconds = args.gap_minutes * 60
    rr['time_diff_s'] = rr.groupby('visitorid')['timestamp'].diff().fillna(0) / 1000.0
    rr['new_session'] = (rr['time_diff_s'] > gap_seconds) | (rr.groupby('visitorid').cumcount() == 0)
    rr['session_id'] = rr['new_session'].cumsum()
    print(f"  Loaded {len(rr):,} events, {rr['session_id'].nunique():,} sessions in {time.time()-t0:.1f}s")
    
    # 2. Task Definition (Churn vs Retained)
    rr['is_view'] = (rr['event'] == 'view').astype(int)
    rr['is_addtocart'] = (rr['event'] == 'addtocart').astype(int)
    rr['is_transaction'] = (rr['event'] == 'transaction').astype(int)
    
    sess_flags = rr.groupby('session_id').agg(
        has_view=('is_view', 'max'),
        has_cart=('is_addtocart', 'max'),
        has_tx=('is_transaction', 'max'),
    ).reset_index()
    
    # Exclude sessions that contain none of the meaningful interactions
    valid_sessions = sess_flags[(sess_flags['has_view'] == 1) | (sess_flags['has_cart'] == 1) | (sess_flags['has_tx'] == 1)]
    
    # Positive class = churned (view but no cart and no tx)
    valid_sessions['churned'] = ((valid_sessions['has_cart'] == 0) & (valid_sessions['has_tx'] == 0)).astype(int)
    
    rr_valid = rr[rr['session_id'].isin(valid_sessions['session_id'])].copy()
    
    # 3. Vectorized feature engineering
    print("Computing FlowBreak-style features...")
    rr_valid['time_delta_ms'] = rr_valid['time_diff_s'] * 1000.0
    rr_valid['is_pause'] = (rr_valid['time_delta_ms'] >= 30000).astype(int)
    rr_valid['pause_ms'] = rr_valid['time_delta_ms'].where(rr_valid['is_pause'] == 1, 0.0)
    
    session_first_ts = rr_valid.groupby('session_id')['timestamp'].transform('min')
    rr_valid['session_elapsed_ms'] = rr_valid['timestamp'] - session_first_ts
    
    rr_valid['prev1'] = rr_valid.groupby('session_id')['event'].shift(1)
    rr_valid['is_backtrack'] = (rr_valid['event'] == rr_valid['prev1']).astype(int)
    rr_valid['transition'] = rr_valid['prev1'].fillna('START').astype(str) + '->' + rr_valid['event'].astype(str)
    
    agg = rr_valid.groupby('session_id').agg(
        visitorid=('visitorid', 'first'),
        session_start=('datetime', 'min'),
        n_events=('event', 'count'),
        n_pauses=('is_pause', 'sum'),
        total_pause_ms=('pause_ms', 'sum'),
        session_duration_ms=('session_elapsed_ms', 'max'),
        mean_ie=('time_delta_ms', 'mean'),
        std_ie=('time_delta_ms', 'std'),
        median_ie=('time_delta_ms', 'median'),
        n_backtracks=('is_backtrack', 'sum'),
        n_unique_transitions=('transition', 'nunique'),
    ).reset_index()
    
    p95 = rr_valid.groupby('session_id')['time_delta_ms'].quantile(0.95).reset_index(name='p95_ie')
    agg = agg.merge(p95, on='session_id')
    
    # Attach labels
    agg = agg.merge(valid_sessions[['session_id', 'churned']], on='session_id')
    
    # Derived
    agg['session_duration_min'] = agg['session_duration_ms'] / 60000.0
    agg['active_time_min'] = (agg['session_duration_ms'] - agg['total_pause_ms']).clip(lower=0) / 60000.0
    agg['total_pause_pct'] = np.where(agg['session_duration_ms'] > 0, agg['total_pause_ms'] / agg['session_duration_ms'], 0.0)
    agg['std_ie'] = agg['std_ie'].fillna(0)
    agg['repeat_ratio'] = agg['n_backtracks'] / agg['n_events']
    agg['looping_rate'] = agg['repeat_ratio']
    
    # User history (Prior-only to prevent leakage)
    agg = agg.sort_values(['visitorid', 'session_start']).reset_index(drop=True)
    agg['user_prior_sessions'] = agg.groupby('visitorid').cumcount()
    agg['user_avg_session_events'] = agg.groupby('visitorid')['n_events'].transform(lambda s: s.expanding().mean().shift(1))
    
    # Note: `n_unique_events` and `event_diversity_ratio` are EXCLUDED because with only 3 event types 
    # (view, addtocart, transaction), these features directly leak the target label.

    # 4. Temporal Split
    agg = agg.sort_values('session_start').reset_index(drop=True)
    split_idx = int(len(agg) * 0.75)
    
    # We must calculate the global median for the fallback using ONLY the training period
    train_agg = agg.iloc[:split_idx]
    train_median_events = train_agg['n_events'].median()
    agg['user_avg_session_events'] = agg['user_avg_session_events'].fillna(train_median_events).round(2)
    agg['is_first_session'] = (agg['user_prior_sessions'] == 0).astype(int)

    df = agg[agg['n_events'] >= args.min_events].copy()
    
    if args.output:
        df.to_csv(args.output, index=False)
        
    print(f"Valid Sessions (>= {args.min_events} events): {len(df):,}")
    print(f"Abandonment rate (churned=1): {df['churned'].mean():.1%}")
    print(f"Conversion rate  (churned=0): {1-df['churned'].mean():.1%}")
    
    FEATURES = [
        'n_events',
        'n_pauses', 'total_pause_pct', 'session_duration_min', 'active_time_min',
        'mean_ie', 'std_ie', 'median_ie', 'p95_ie',
        'n_backtracks', 'repeat_ratio', 'n_unique_transitions', 'looping_rate',
        'user_prior_sessions', 'user_avg_session_events', 'is_first_session',
    ]
    for c in FEATURES: 
        df[c] = df[c].fillna(0).astype(float)
        
    # Recompute split index for valid sessions
    df = df.sort_values('session_start').reset_index(drop=True)
    valid_split_idx = int(len(df) * 0.75)
    
    train_df, test_df = df.iloc[:valid_split_idx], df.iloc[valid_split_idx:]
    X_train = train_df[FEATURES].values.astype(np.float64)
    y_train = train_df['churned'].values.astype(int)
    X_test = test_df[FEATURES].values.astype(np.float64)
    y_test = test_df['churned'].values.astype(int)

    print(f"\nTrain: {len(train_df):,} sessions (Abandonment: {y_train.mean():.1%})")
    print(f"Test:  {len(test_df):,} sessions (Abandonment: {y_test.mean():.1%})")

    # 5. Model Training
    print("\nTraining FlowBreak XGBoost...")
    pos = y_train.sum()
    neg = len(y_train) - pos
    spw = neg / pos if pos > 0 else 1.0
    
    xgb = XGBClassifier(
        n_estimators=100, 
        learning_rate=0.05, 
        max_depth=4,
        scale_pos_weight=spw, 
        eval_metric='logloss', 
        random_state=42
    )
    xgb.fit(X_train, y_train)
    
    xgb_p = xgb.predict_proba(X_test)[:, 1]
    
    # Compute metrics for majority class (Churned=1) and minority class (Retained=0)
    xgb_roc = roc_auc_score(y_test, xgb_p)
    xgb_pr_maj = average_precision_score(y_test, xgb_p)
    xgb_pr_min = average_precision_score(1 - y_test, 1 - xgb_p)
    xgb_f1 = f1_score(y_test, (xgb_p > 0.5).astype(int), average='macro')
    
    xgb_roc_ci = bootstrap_ci(y_test, xgb_p, roc_auc_score)
    xgb_pr_min_ci = bootstrap_ci(1 - y_test, 1 - xgb_p, average_precision_score)

    print("Training LogisticRegression...")
    sc = StandardScaler()
    X_tr_s = sc.fit_transform(X_train)
    X_te_s = sc.transform(X_test)
    lr = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
    lr.fit(X_tr_s, y_train)
    
    fabs_p = lr.predict_proba(X_te_s)[:, 1]
    fabs_roc = roc_auc_score(y_test, fabs_p)
    fabs_pr_min = average_precision_score(1 - y_test, 1 - fabs_p)
    fabs_f1 = f1_score(y_test, (fabs_p > 0.5).astype(int), average='macro')
    
    fabs_roc_ci = bootstrap_ci(y_test, fabs_p, roc_auc_score)
    fabs_pr_min_ci = bootstrap_ci(1 - y_test, 1 - fabs_p, average_precision_score)

    # 6. Output Results
    print("\n" + "=" * 100)
    print("  RETAILROCKET SESSION ABANDONMENT — EXTERNAL VALIDATION RESULTS")
    print("=" * 100)
    print(f"{'Model':<30} {'ROC-AUC':<25} {'Minority PR-AUC':<25} {'Macro-F1':<15}")
    print("-" * 100)
    print(f"{'FlowBreak XGBoost':<30} {f'{xgb_roc:.3f} [{xgb_roc_ci[0]:.3f}-{xgb_roc_ci[1]:.3f}]':<25} {f'{xgb_pr_min:.3f} [{xgb_pr_min_ci[0]:.3f}-{xgb_pr_min_ci[1]:.3f}]':<25} {xgb_f1:.3f}")
    print(f"{'FABS (Theory-Derived)':<30} {f'{fabs_roc:.3f} [{fabs_roc_ci[0]:.3f}-{fabs_roc_ci[1]:.3f}]':<25} {f'{fabs_pr_min:.3f} [{fabs_pr_min_ci[0]:.3f}-{fabs_pr_min_ci[1]:.3f}]':<25} {fabs_f1:.3f}")
    
    print("\n--- Top 10 XGBoost Features ---")
    imp = pd.DataFrame({'Feature': FEATURES, 'Importance': xgb.feature_importances_}).sort_values('Importance', ascending=False)
    print(imp.head(10).to_string(index=False))

if __name__ == "__main__":
    main()
