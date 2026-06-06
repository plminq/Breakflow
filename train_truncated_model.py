"""
FlowBreak Truncated Model Training and Leakage Audit (Anonymized)
IEEE DSAA Reproducibility Script

This minimal public script supports fixed-prefix and remove-final-events 
leakage audits. Event-by-event replay from the paper is not included in 
this minimal release.

Demonstrates:
- Temporal holdout split to prevent future leakage
- XGBoost training with class imbalance weighting
- Truncated-session evaluation to test mid-session prediction capabilities
"""

import argparse
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from xgboost import XGBClassifier
from extract_features import extract_features

def bootstrap_ci(y_true, y_pred, metric_func, n_bootstraps=1000):
    np.random.seed(42)
    scores = []
    for _ in range(n_bootstraps):
        indices = np.random.randint(0, len(y_pred), len(y_pred))
        if len(np.unique(y_true[indices])) < 2: 
            continue
        score = metric_func(y_true[indices], y_pred[indices])
        scores.append(score)
    return np.percentile(scores, 2.5), np.percentile(scores, 97.5)

def recall_at_budget(y_true, y_score, budget_frac=0.10):
    """
    Computes the fraction of true churned sessions captured when intervening on 
    the top `budget_frac` proportion of sessions (sorted by predicted risk).
    """
    if len(y_true) == 0 or sum(y_true) == 0:
        return 0.0
    
    # Sort by predicted score descending
    sorted_indices = np.argsort(y_score)[::-1]
    y_true_sorted = np.array(y_true)[sorted_indices]
    
    budget_count = int(np.ceil(len(y_true) * budget_frac))
    captured_churn = sum(y_true_sorted[:budget_count])
    total_churn = sum(y_true)
    
    return captured_churn / total_churn

def parse_args():
    parser = argparse.ArgumentParser(description="Train FlowBreak XGBoost and perform leakage audit")
    parser.add_argument("--events-input", type=str, required=True, help="Path to raw events CSV")
    parser.add_argument("--session-input", type=str, required=True, help="Path to session summary CSV")
    parser.add_argument("--remove-final-events", type=int, default=0, help="Number of final events to truncate")
    parser.add_argument("--prefix-frac", type=float, default=1.0, help="Fraction of session events to keep (e.g. 0.5)")
    parser.add_argument("--budget-frac", type=float, default=0.10, help="Alert budget fraction for Recall evaluation")
    return parser.parse_args()

def main():
    args = parse_args()
    
    # 1. Load Session Summary
    session_summary_df = pd.read_csv(args.session_input)
    
    # Validate session columns
    required_session_cols = {'user_id', 'session_id', 'session_start', 'session_end', 'churned', 'n_events'}
    if not required_session_cols.issubset(session_summary_df.columns):
        raise ValueError(f"Session data missing required columns: {required_session_cols - set(session_summary_df.columns)}")

    session_summary_df['session_start'] = pd.to_datetime(session_summary_df['session_start'], utc=True)
    session_summary_df['session_end'] = pd.to_datetime(session_summary_df['session_end'], utc=True)
    
    # 2. Define Temporal Train/Test Split BEFORE truncating events
    session_summary_df = session_summary_df.sort_values('session_start').reset_index(drop=True)
    split_idx = int(len(session_summary_df) * 0.75)
    
    # Create temporal keys (user_id, session_id)
    # This prevents any possibility of session_id collisions and properly respects temporal ordering
    train_keys = set(zip(session_summary_df.iloc[:split_idx]['user_id'], session_summary_df.iloc[:split_idx]['session_id']))
    test_keys = set(zip(session_summary_df.iloc[split_idx:]['user_id'], session_summary_df.iloc[split_idx:]['session_id']))
    
    # 3. Load and Truncate Events
    events_df = pd.read_csv(args.events_input, low_memory=False)
    events_df['timestamp'] = pd.to_datetime(events_df['timestamp'], utc=True)
    events_df = events_df.sort_values(['user_id', 'session_id', 'timestamp']).reset_index(drop=True)
    
    if args.remove_final_events > 0 or args.prefix_frac < 1.0:
        sess_sizes = events_df.groupby(['user_id', 'session_id']).size().reset_index(name='total_events')
        events_df = events_df.merge(sess_sizes, on=['user_id', 'session_id'], how='left')
        
        events_df['event_seq'] = events_df.groupby(['user_id', 'session_id']).cumcount() + 1
            
        mask = pd.Series(True, index=events_df.index)
        if args.remove_final_events > 0:
            mask = mask & (events_df['event_seq'] <= (events_df['total_events'] - args.remove_final_events))
        if args.prefix_frac < 1.0:
            mask = mask & (events_df['event_seq'] <= (events_df['total_events'] * args.prefix_frac).apply(np.ceil))
            
        events_df = events_df[mask].copy()
    
    # 4. Extract Features on Truncated Event Prefix
    model_ready_df, feature_cols = extract_features(events_df, session_summary_df)
    
    if len(model_ready_df) == 0:
        print("No sessions left after truncation.")
        return

    # Create key column for joining
    model_ready_df['key'] = list(zip(model_ready_df['user_id'], model_ready_df['session_id']))
    
    # 5. Assign train/test membership using pre-computed temporal keys
    train_df = model_ready_df[model_ready_df['key'].isin(train_keys)].copy()
    test_df = model_ready_df[model_ready_df['key'].isin(test_keys)].copy()
    
    X_train = train_df[feature_cols].values.astype(np.float64)
    y_train = train_df['churned'].values.astype(int)
    X_test = test_df[feature_cols].values.astype(np.float64)
    y_test = test_df['churned'].values.astype(int)
    
    scale = (len(y_train) - sum(y_train)) / sum(y_train) if sum(y_train) > 0 else 1.0
    
    # 6. Train XGBoost
    model = XGBClassifier(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=4,
        scale_pos_weight=scale,
        eval_metric='logloss',
        random_state=42
    )
    model.fit(X_train, y_train)
    
    # 7. Evaluate
    y_proba = model.predict_proba(X_test)[:, 1]
    
    roc = roc_auc_score(y_test, y_proba)
    pr = average_precision_score(y_test, y_proba)
    recall_budget = recall_at_budget(y_test, y_proba, budget_frac=args.budget_frac)
    
    roc_ci = bootstrap_ci(y_test, y_proba, roc_auc_score)
    pr_ci = bootstrap_ci(y_test, y_proba, average_precision_score)

    train_pos_rate = np.mean(y_train) * 100 if len(y_train) > 0 else 0
    test_pos_rate = np.mean(y_test) * 100 if len(y_test) > 0 else 0

    print("\n" + "="*40)
    print("        EVALUATION RESULTS")
    print("="*40)
    print(f"Prefix Frac:         {args.prefix_frac}")
    print(f"Remove Final Events: {args.remove_final_events}")
    print(f"Train Sessions:      {len(train_df)} (Pos Rate: {train_pos_rate:.1f}%)")
    print(f"Test Sessions:       {len(test_df)} (Pos Rate: {test_pos_rate:.1f}%)")
    print("-" * 40)
    print(f"ROC-AUC:             {roc:.3f}  [95% CI: {roc_ci[0]:.3f} - {roc_ci[1]:.3f}]")
    print(f"PR-AUC:              {pr:.3f}  [95% CI: {pr_ci[0]:.3f} - {pr_ci[1]:.3f}]")
    print(f"Recall@{int(args.budget_frac*100)}%:          {recall_budget:.3f}")
    print("="*40 + "\n")

if __name__ == "__main__":
    main()
