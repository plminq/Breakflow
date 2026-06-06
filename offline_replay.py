"""
FlowBreak Offline Replay Simulation (Anonymized)
IEEE DSAA Reproducibility Script

This script documents the event-by-event offline replay simulation for 
early-warning evaluation. It incrementally evaluates prefixes from start-step 
up to the full session to measure alert-before-failure rates and lead time.

Note: This minimal public script does not include proprietary SaaS telemetry 
or reproduce private-data metrics without compatible private inputs.
"""

import argparse
import pickle
import numpy as np
import pandas as pd

def parse_args():
    parser = argparse.ArgumentParser(description="Run FlowBreak event-by-event offline replay")
    parser.add_argument("--events-input", type=str, required=True, help="Path to raw events CSV")
    parser.add_argument("--session-input", type=str, required=True, help="Path to session summary CSV")
    parser.add_argument("--model-input", type=str, default=None, help="Optional: Path to trained XGBoost model pickle")
    parser.add_argument("--feature-cols-input", type=str, default=None, help="Optional: Path to feature cols list pickle")
    parser.add_argument("--threshold", type=float, default=0.5, help="Risk score threshold for alerting")
    parser.add_argument("--min-events", type=int, default=3, help="Minimum events required to replay a session")
    parser.add_argument("--start-step", type=int, default=2, help="First event index to evaluate (prefix length)")
    parser.add_argument("--output", type=str, default=None, help="Optional: Path to save replay results CSV")
    return parser.parse_args()

def compute_features_for_prefix(prefix_events, meta_row):
    """
    Optimized helper function to compute the 23 behavioral features for a single 
    prefix, avoiding the overhead of dataframe merging for single-session loops.
    Output keys align exactly with the extract_features.py output.
    """
    ev = prefix_events
    n_events = len(ev)
    if n_events == 0:
        return None
        
    n_unique = ev['event'].nunique()
    n_pauses = int(ev['is_pause'].sum())
    total_pause_ms = float(ev['pause_duration_ms'].sum())
    session_dur_ms = float(ev['session_elapsed_ms'].max())
    session_dur_min = session_dur_ms / 60000.0
    diversity = n_unique / n_events if n_events > 0 else 0
    active_min = max(0, session_dur_ms - total_pause_ms) / 60000.0
    pause_pct = total_pause_ms / session_dur_ms if session_dur_ms > 0 else 0
    
    deltas = ev['time_delta_ms'].values
    mean_ie = float(deltas.mean())
    std_ie = float(deltas.std()) if len(deltas) > 1 else 0.0
    median_ie = float(np.median(deltas))
    p95_ie = float(np.percentile(deltas, 95)) if len(deltas) > 0 else 0.0
    
    if len(deltas) >= 3:
        x = np.arange(len(deltas), dtype=float)
        xm, ym = x.mean(), deltas.mean()
        denom = np.sum((x - xm)**2)
        accel = float(np.sum((x - xm)*(deltas - ym)) / denom) if denom != 0 else 0.0
    else:
        accel = 0.0
        
    credit_kws = ['exhaust', 'below_1', 'exceeded', 'error', 'fail', 'denied', 'insufficient', 'credit_limit', 'credit_error']
    is_error = ev['event'].str.lower().apply(lambda e: any(kw in e for kw in credit_kws) if isinstance(e, str) else False).values
    
    n_credit = int(sum(is_error))
    err_rate = n_credit / n_events if n_events > 0 else 0
    last5 = int(sum(is_error[-5:]))
    
    max_run = cur = 0
    for v in is_error:
        if v:
            cur += 1
            max_run = max(max_run, cur)
        else:
            cur = 0
            
    # Navigation: backtracks
    events_arr = ev['event'].values
    is_bt = np.zeros(n_events, dtype=int)
    for i in range(1, n_events):
        if events_arr[i] in events_arr[max(0, i-3):i]:
            is_bt[i] = 1
            
    n_bt = int(is_bt.sum())
    repeat = n_bt / n_events if n_events > 0 else 0
    n_uniq_trans = ev['event_transition'].nunique()
    
    row = {
        'n_events': n_events,
        'n_unique_event_types': n_unique,
        'event_diversity_ratio': diversity,
        'n_pauses': n_pauses,
        'total_pause_pct': pause_pct,
        'session_duration_min': session_dur_min,
        'active_time_min': active_min,
        'mean_inter_event_ms': mean_ie,
        'std_inter_event_ms': std_ie,
        'median_inter_event_ms': median_ie,
        'p95_inter_event_ms': p95_ie,
        'acceleration': accel,
        'n_credit_errors': n_credit,
        'error_rate': err_rate,
        'credit_error_in_last_5': last5,
        'max_consecutive_errors': max_run,
        'n_back_tracks': n_bt,
        'repeat_ratio': repeat,
        'n_unique_transitions': n_uniq_trans,
        'looping_rate': repeat,
        'user_prior_sessions': meta_row['user_prior_sessions'],
        'user_avg_session_events': meta_row['user_avg_session_events'],
        'is_first_session': meta_row['is_first_session']
    }
    return row

def main():
    args = parse_args()
    
    print("Loading data...")
    session_summary_df = pd.read_csv(args.session_input)
    
    # 1. Validate Session Columns
    req_session = {'user_id', 'session_id', 'session_start', 'session_end', 'churned', 'n_events'}
    if not req_session.issubset(session_summary_df.columns):
        raise ValueError(f"Session data missing required columns: {req_session - set(session_summary_df.columns)}")
        
    session_summary_df['session_start'] = pd.to_datetime(session_summary_df['session_start'], utc=True)
    
    # Compute user history properties
    _session_order = session_summary_df[['user_id', 'session_id', 'session_start', 'n_events']].sort_values(['user_id', 'session_start']).copy()
    _session_order['user_prior_sessions'] = _session_order.groupby('user_id').cumcount()
    _session_order['is_first_session'] = (_session_order['user_prior_sessions'] == 0).astype(int)
    _session_order['user_avg_session_events'] = _session_order.groupby('user_id')['n_events'].transform(lambda s: s.expanding().mean().shift(1))
    _global_median = _session_order['n_events'].median()
    _session_order['user_avg_session_events'] = _session_order['user_avg_session_events'].fillna(_global_median).round(2)
    session_summary_df = session_summary_df.merge(_session_order[['user_id', 'session_id', 'user_prior_sessions', 'is_first_session', 'user_avg_session_events']], on=['user_id', 'session_id'], how='left')

    # 2. Define Temporal Split
    session_summary_df = session_summary_df.sort_values('session_start').reset_index(drop=True)
    split_idx = int(len(session_summary_df) * 0.75)
    
    test_keys = set(zip(session_summary_df.iloc[split_idx:]['user_id'], session_summary_df.iloc[split_idx:]['session_id']))
    test_meta = session_summary_df[session_summary_df.apply(lambda row: (row['user_id'], row['session_id']) in test_keys, axis=1)].copy()
    
    # 3. Load Events Data
    events_df = pd.read_csv(args.events_input, low_memory=False)
    req_events = {'user_id', 'session_id', 'event', 'timestamp'}
    if not req_events.issubset(events_df.columns):
        raise ValueError(f"Events data missing required columns: {req_events - set(events_df.columns)}")
        
    events_df['timestamp'] = pd.to_datetime(events_df['timestamp'], utc=True)
    events_df = events_df.sort_values(['user_id', 'session_id', 'timestamp']).reset_index(drop=True)
    
    # Precompute basic temporal/sequence properties for the event dataframe
    events_df['time_delta_ms'] = events_df.groupby(['user_id', 'session_id'])['timestamp'].diff().dt.total_seconds().mul(1000).fillna(0.0)
    events_df['session_elapsed_ms'] = events_df.groupby(['user_id', 'session_id'])['timestamp'].transform(lambda s: (s - s.iloc[0]).dt.total_seconds() * 1000)
    events_df['is_pause'] = events_df['time_delta_ms'] >= 30_000
    events_df['pause_duration_ms'] = events_df['time_delta_ms'].where(events_df['is_pause'], 0.0)
    events_df['event_seq'] = events_df.groupby(['user_id', 'session_id']).cumcount() + 1
    events_df['prev_event'] = events_df.groupby(['user_id', 'session_id'])['event'].shift(1)
    events_df['event_transition'] = events_df['prev_event'].fillna('SESSION_START') + ' -> ' + events_df['event']

    # Filter to test events
    events_df['key'] = list(zip(events_df['user_id'], events_df['session_id']))
    test_events = events_df[events_df['key'].isin(test_keys)].copy()
    
    # Model Loading
    model = None
    feature_cols = None
    if args.model_input and args.feature_cols_input:
        with open(args.model_input, 'rb') as f:
            model = pickle.load(f)
        with open(args.feature_cols_input, 'rb') as f:
            feature_cols = pickle.load(f)
            
    # Filter sessions meeting minimum event threshold
    test_meta_valid = test_meta[test_meta['n_events'] >= args.min_events].copy()
    print(f"Replaying {len(test_meta_valid)} test sessions with >= {args.min_events} events...")
    
    # 4. Offline Replay Loop
    alert_results = []
    count = 0
    
    for _, meta_row in test_meta_valid.iterrows():
        sid = meta_row['session_id']
        uid = meta_row['user_id']
        y = int(meta_row['churned'])
        
        sess_ev = test_events[(test_events['session_id'] == sid) & (test_events['user_id'] == uid)].sort_values('event_seq')
        total = len(sess_ev)
        
        if total < args.min_events:
            continue
        
        first_alert_step = None
        
        for k in range(args.start_step, total + 1):
            prefix = sess_ev.iloc[:k]
            
            if model and feature_cols:
                feats_dict = compute_features_for_prefix(prefix, meta_row)
                if feats_dict is None:
                    continue
                
                # Predict
                X = np.array([[feats_dict.get(c, 0.0) for c in feature_cols]], dtype=np.float64)
                prob = model.predict_proba(X)[0, 1]
                
                if prob >= args.threshold:
                    first_alert_step = k
                    break
            else:
                # Without a model, we just simulate iteration to ensure logic executes without failure
                _ = compute_features_for_prefix(prefix, meta_row)
                
        alert_results.append({
            'user_id': uid,
            'session_id': sid,
            'churned': y,
            'total_events': total,
            'first_alert_step': first_alert_step,
            'alerted': first_alert_step is not None,
        })
        
        count += 1
        if count % 500 == 0:
            print(f"  Replayed {count}/{len(test_meta_valid)} sessions...")

    results_df = pd.DataFrame(alert_results)
    
    # 5. Output Results
    if args.output:
        results_df.to_csv(args.output, index=False)
        print(f"Results saved to {args.output}")

    if model is None:
        print("\nReplay loop finished. No model provided, so no alert metrics computed.")
        return

    # Metrics Computation
    churn_sessions = results_df[results_df['churned'] == 1]
    retained_sessions = results_df[results_df['churned'] == 0]

    alert_before_fail = churn_sessions['alerted'].mean() if len(churn_sessions) > 0 else 0

    alerted_churn = churn_sessions[churn_sessions['alerted']]
    if len(alerted_churn) > 0:
        alerted_churn = alerted_churn.copy()
        alerted_churn['lead_events'] = alerted_churn['total_events'] - alerted_churn['first_alert_step']
        median_lead = alerted_churn['lead_events'].median()
        mean_lead = alerted_churn['lead_events'].mean()
        alerted_churn['pct_remaining'] = alerted_churn['lead_events'] / alerted_churn['total_events']
        median_pct_remaining = alerted_churn['pct_remaining'].median()
    else:
        median_lead = 0
        mean_lead = 0
        median_pct_remaining = 0

    false_alerts = retained_sessions['alerted'].sum()
    false_alert_rate = (false_alerts / len(results_df)) * 100 if len(results_df) > 0 else 0

    total_alerted = results_df['alerted'].sum()
    true_alerts = churn_sessions['alerted'].sum()
    alert_precision = true_alerts / total_alerted if total_alerted > 0 else 0
    alert_recall = true_alerts / len(churn_sessions) if len(churn_sessions) > 0 else 0

    print("\n" + "=" * 60)
    print("  OFFLINE REPLAY SIMULATION RESULTS")
    print("=" * 60)
    print(f"Total sessions replayed:        {len(results_df)}")
    print(f"Churn sessions:                 {len(churn_sessions)}")
    print(f"Retained sessions:              {len(retained_sessions)}")
    print("-" * 60)
    print(f"Alert-before-failure rate:      {alert_before_fail:.1%}")
    print(f"Median lead time (events):      {median_lead:.0f}")
    print(f"Mean lead time (events):        {mean_lead:.1f}")
    print(f"Median % session remaining:     {median_pct_remaining:.1%}")
    print(f"False alerts per 100 sessions:  {false_alert_rate:.1f}")
    print(f"Alert precision:                {alert_precision:.3f}")
    print(f"Alert recall:                   {alert_recall:.3f}")
    print("=" * 60)

if __name__ == "__main__":
    main()
