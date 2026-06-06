"""
FlowBreak Feature Extraction (Anonymized)
IEEE DSAA Reproducibility Script

This script demonstrates how the 23 behavioral micro-signals are constructed.
Note for prefix evaluation: Features must be recomputed ONLY on the observed
prefix of the session. Features like "credit_error_in_last_5" refer to the
last 5 events *at the time of decision*, not the terminal 5 events of the full session.
"""

import pandas as pd
import numpy as np

def extract_features(events_df: pd.DataFrame, session_summary_df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """
    Extract 23 FlowBreak behavioral features from raw events.
    
    Args:
        events_df (pd.DataFrame): The raw event log with at minimum columns:
            - user_id: Unique user identifier
            - session_id: Unique session identifier
            - event: String name of the event type
            - timestamp: Datetime of the event
        session_summary_df (pd.DataFrame): Summary table of sessions with columns:
            - user_id
            - session_id
            - session_start: Datetime of the first event
            - session_end: Datetime of the last event
            - churned: Binary label for 14-day non-return target
            - n_events: Total number of events in the full session
            
    Returns:
        tuple: (model_ready_df, feature_cols)
    """
    # Required column validation
    required_event_cols = {'user_id', 'session_id', 'event', 'timestamp'}
    missing_event_cols = required_event_cols - set(events_df.columns)
    if missing_event_cols:
        raise ValueError(f"events_df is missing required columns: {missing_event_cols}")

    required_session_cols = {'user_id', 'session_id', 'session_start', 'session_end', 'churned', 'n_events'}
    missing_session_cols = required_session_cols - set(session_summary_df.columns)
    if missing_session_cols:
        raise ValueError(f"session_summary_df is missing required columns: {missing_session_cols}")

    # Work with sessioned events only
    _ev = events_df[events_df['session_id'] != 'no_session'].copy()
    
    # Ensure correct datetime and sorting
    _ev['timestamp'] = pd.to_datetime(_ev['timestamp'], utc=True)
    _ev = _ev.sort_values(['user_id', 'session_id', 'timestamp']).reset_index(drop=True)
    
    # Compute base properties required for feature extraction
    if 'time_delta_ms' not in _ev.columns:
        _ev['time_delta_ms'] = _ev.groupby(['user_id', 'session_id'])['timestamp'].diff().dt.total_seconds().mul(1000).fillna(0.0)
    if 'session_elapsed_ms' not in _ev.columns:
        _ev['session_elapsed_ms'] = _ev.groupby(['user_id', 'session_id'])['timestamp'].transform(lambda s: (s - s.iloc[0]).dt.total_seconds() * 1000)
    if 'is_pause' not in _ev.columns:
        _ev['is_pause'] = _ev['time_delta_ms'] >= 30_000
    if 'pause_duration_ms' not in _ev.columns:
        _ev['pause_duration_ms'] = _ev['time_delta_ms'].where(_ev['is_pause'], 0.0)
    if 'event_seq' not in _ev.columns:
        _ev['event_seq'] = _ev.groupby(['user_id', 'session_id']).cumcount() + 1
    if 'event_transition' not in _ev.columns:
        _ev['prev_event'] = _ev.groupby(['user_id', 'session_id'])['event'].shift(1)
        _ev['event_transition'] = _ev['prev_event'].fillna('SESSION_START') + ' -> ' + _ev['event']

    # 1. GROUP 1: SESSION BEHAVIOR (7 features)
    _sess_behavior = (
        _ev.groupby(['user_id', 'session_id'])
        .agg(
            n_events             = ('event', 'count'),
            n_unique_event_types = ('event', 'nunique'),
            n_pauses             = ('is_pause', 'sum'),
            total_pause_ms       = ('pause_duration_ms', 'sum'),
            session_duration_ms  = ('session_elapsed_ms', 'max'),
        )
        .reset_index()
    )

    _sess_behavior['session_duration_min'] = (_sess_behavior['session_duration_ms'] / 60_000.0).round(4)
    _sess_behavior['event_diversity_ratio'] = (_sess_behavior['n_unique_event_types'] / _sess_behavior['n_events']).round(6)
    _sess_behavior['active_time_min'] = ((_sess_behavior['session_duration_ms'] - _sess_behavior['total_pause_ms']).clip(lower=0) / 60_000.0).round(4)
    _sess_behavior['total_pause_pct'] = np.where(
        _sess_behavior['session_duration_ms'] > 0,
        _sess_behavior['total_pause_ms'] / _sess_behavior['session_duration_ms'],
        0.0
    ).round(6)

    _sess_behavior = _sess_behavior.drop(columns=['session_duration_ms', 'total_pause_ms'], errors='ignore')
    
    _behavior_cols = [
        'n_events', 'n_unique_event_types', 'event_diversity_ratio',
        'n_pauses', 'total_pause_pct', 'session_duration_min', 'active_time_min'
    ]

    # 2. GROUP 2: TEMPORAL RHYTHM (5 features)
    _timing = (
        _ev.groupby(['user_id', 'session_id'])['time_delta_ms']
        .agg(
            mean_inter_event_ms   = 'mean',
            std_inter_event_ms    = 'std',
            median_inter_event_ms = 'median',
            p95_inter_event_ms    = lambda x: x.quantile(0.95),
        )
        .reset_index()
    )
    _timing['std_inter_event_ms'] = _timing['std_inter_event_ms'].fillna(0)

    def _compute_acceleration(group):
        deltas = group['time_delta_ms'].values
        if len(deltas) < 3:
            return 0.0
        x = np.arange(len(deltas), dtype=float)
        x_mean = x.mean()
        y_mean = deltas.mean()
        num = np.sum((x - x_mean) * (deltas - y_mean))
        denom = np.sum((x - x_mean) ** 2)
        if denom == 0:
            return 0.0
        return float(num / denom)

    _accel = _ev.groupby(['user_id', 'session_id']).apply(_compute_acceleration).reset_index(name='acceleration')
    _timing = _timing.merge(_accel, on=['user_id', 'session_id'], how='left')
    _timing['acceleration'] = _timing['acceleration'].fillna(0.0)

    _rhythm_cols = ['mean_inter_event_ms', 'std_inter_event_ms', 'median_inter_event_ms', 'p95_inter_event_ms', 'acceleration']

    # 3. GROUP 3: ERROR / CREDIT SIGNALS (4 features)
    _credit_kws = ['exhaust', 'below_1', 'exceeded', 'error', 'fail', 'denied', 'insufficient', 'credit_limit', 'credit_error']

    _ev['_is_credit_error'] = _ev['event'].str.lower().apply(
        lambda e: any(kw in e for kw in _credit_kws) if isinstance(e, str) else False
    ).astype(int)

    _error_feats = (
        _ev.groupby(['user_id', 'session_id'])
        .agg(
            n_credit_errors = ('_is_credit_error', 'sum'),
            n_events_err    = ('event', 'count'),
        )
        .reset_index()
    )
    _error_feats['error_rate'] = (_error_feats['n_credit_errors'] / _error_feats['n_events_err']).round(6)
    _error_feats = _error_feats.drop(columns=['n_events_err'])

    # Credit error in last 5 events (of the observed prefix at decision time, not the terminal 5 events of the full session)
    _tail5 = _ev.groupby(['user_id', 'session_id']).tail(5)
    _tail5_errors = _tail5.groupby(['user_id', 'session_id'])['_is_credit_error'].sum().reset_index(name='credit_error_in_last_5')
    
    _error_feats = _error_feats.merge(_tail5_errors, on=['user_id', 'session_id'], how='left')
    _error_feats['credit_error_in_last_5'] = _error_feats['credit_error_in_last_5'].fillna(0).astype(int)

    def _max_consecutive(group):
        vals = group['_is_credit_error'].values
        if vals.sum() == 0: return 0
        max_run = 0
        current = 0
        for v in vals:
            if v == 1:
                current += 1
                max_run = max(max_run, current)
            else:
                current = 0
        return max_run

    _max_consec = _ev.groupby(['user_id', 'session_id']).apply(_max_consecutive).reset_index(name='max_consecutive_errors')
    _error_feats = _error_feats.merge(_max_consec, on=['user_id', 'session_id'], how='left')

    _error_cols = ['n_credit_errors', 'error_rate', 'credit_error_in_last_5', 'max_consecutive_errors']

    # 4. GROUP 4: NAVIGATION / LOOPING PATTERNS (4 features)
    _ev['_prev1'] = _ev.groupby(['user_id', 'session_id'])['event'].shift(1)
    _ev['_prev2'] = _ev.groupby(['user_id', 'session_id'])['event'].shift(2)
    _ev['_prev3'] = _ev.groupby(['user_id', 'session_id'])['event'].shift(3)
    _ev['_is_backtrack'] = (
        (_ev['event'] == _ev['_prev1']) |
        (_ev['event'] == _ev['_prev2']) |
        (_ev['event'] == _ev['_prev3'])
    ).astype(int)

    _nav_feats = (
        _ev.groupby(['user_id', 'session_id'])
        .agg(
            n_back_tracks       = ('_is_backtrack', 'sum'),
            n_total_events_nav  = ('event', 'count'),
            n_unique_transitions = ('event_transition', 'nunique'),
        )
        .reset_index()
    )
    _nav_feats['repeat_ratio'] = (_nav_feats['n_back_tracks'] / _nav_feats['n_total_events_nav']).round(6)
    _nav_feats['looping_rate'] = _nav_feats['repeat_ratio']  # alias
    _nav_feats = _nav_feats.drop(columns=['n_total_events_nav'])

    _nav_cols = ['n_back_tracks', 'repeat_ratio', 'n_unique_transitions', 'looping_rate']

    # 5. GROUP 5: USER HISTORY (3 features)
    _session_order = (
        session_summary_df[['user_id', 'session_id', 'session_start']]
        .sort_values(['user_id', 'session_start'])
        .copy()
    )
    _session_order['user_prior_sessions'] = _session_order.groupby('user_id').cumcount()
    _session_order['is_first_session'] = (_session_order['user_prior_sessions'] == 0).astype(int)

    _user_hist = _session_order.merge(
        session_summary_df[['user_id', 'session_id', 'n_events']],
        on=['user_id', 'session_id'], how='left'
    )
    _user_hist = _user_hist.sort_values(['user_id', 'session_start']).reset_index(drop=True)
    _user_hist['user_avg_session_events'] = (
        _user_hist.groupby('user_id')['n_events']
        .transform(lambda s: s.expanding().mean().shift(1))
    )
    
    # In a strict deployment implementation, this fallback median should be computed 
    # on the training period only and passed into this function. It is included 
    # here only as a simple reproducibility default.
    _global_median_events = _user_hist['n_events'].median()
    _user_hist['user_avg_session_events'] = _user_hist['user_avg_session_events'].fillna(_global_median_events).round(2)

    _user_feats = _user_hist[['user_id', 'session_id', 'user_prior_sessions', 'user_avg_session_events', 'is_first_session']]
    _user_cols = ['user_prior_sessions', 'user_avg_session_events', 'is_first_session']

    # ASSEMBLY
    model_ready_df = session_summary_df[['user_id', 'session_id', 'session_start', 'session_end', 'churned']].copy()
    
    # Merge feature groups
    model_ready_df = model_ready_df.merge(_sess_behavior, on=['user_id', 'session_id'], how='inner')
    model_ready_df = model_ready_df.merge(_timing[['user_id', 'session_id'] + _rhythm_cols], on=['user_id', 'session_id'], how='inner')
    model_ready_df = model_ready_df.merge(_error_feats[['user_id', 'session_id'] + _error_cols], on=['user_id', 'session_id'], how='inner')
    model_ready_df = model_ready_df.merge(_nav_feats[['user_id', 'session_id'] + _nav_cols], on=['user_id', 'session_id'], how='inner')
    model_ready_df = model_ready_df.merge(_user_feats, on=['user_id', 'session_id'], how='inner')

    feature_cols = _behavior_cols + _rhythm_cols + _error_cols + _nav_cols + _user_cols

    # Ensure clean data types and fill missing
    for _col in feature_cols:
        model_ready_df[_col] = model_ready_df[_col].fillna(0).astype(float)
    model_ready_df['churned'] = model_ready_df['churned'].astype(int)

    print(f"Audit: Extracted {len(feature_cols)} features for {len(model_ready_df)} sessions.")
    
    return model_ready_df, feature_cols
