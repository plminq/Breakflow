# Expected Data Schema

To run `train_truncated_model.py` and `extract_features.py`, you must provide two CSV files: an events log and a session summary log. 

## 1. Events Log (`your_dataset_events.csv`)

This file contains the raw behavioral telemetry, with one row per event. 

| Column Name | Type | Description |
| :--- | :--- | :--- |
| `user_id` | String | A unique identifier for the user. |
| `session_id` | String | A unique identifier for the session. |
| `event` | String | The categorical name or type of the event (e.g., 'page_view', 'add_to_cart', 'error_limit_exceeded'). Error identification relies on matching keywords like 'error', 'fail', 'denied'. |
| `timestamp` | Datetime (ISO 8601) | The exact UTC timestamp of the event. |

*Note: The feature extraction script will automatically compute required derived fields such as `time_delta_ms`, `is_pause`, `event_seq`, and `event_transition` based on the sorting of these four base columns.*

## 2. Session Summary Log (`your_dataset_sessions.csv`)

This file contains session-level metadata and the ground-truth classification target. It must contain exactly one row per session.

| Column Name | Type | Description |
| :--- | :--- | :--- |
| `user_id` | String | A unique identifier for the user. |
| `session_id` | String | A unique identifier for the session. |
| `session_start` | Datetime (ISO 8601) | The timestamp of the first event in the session. Used for strict chronological train/test splitting. |
| `session_end` | Datetime (ISO 8601) | The timestamp of the last event in the session. |
| `n_events` | Integer | Total number of events in the full session. |
| `churned` | Integer (0 or 1) | The binary target variable. `1` indicates the user failed to return within 14 days (or the relevant operational horizon). |
