# FlowBreak: Prefix-Based Modeling of Session Abandonment

This is the anonymous supplementary repository for the paper *FlowBreak: Prefix-Based Modeling of Session Abandonment in Product Event Streams*.

> **Note**: The proprietary SaaS telemetry dataset is not included. These scripts are released to document the feature engineering, temporal split, model configuration, and leakage-audit evaluation logic. Users should provide an event log matching the schema in `data_schema.md`.

To ensure full methodological transparency while preserving double-blind review constraints, this repository provides:
1. The exact feature extraction logic used to compute the 23 behavioral micro-signals.
2. The model training and evaluation logic, including our temporal split strategy and XGBoost hyperparameters.
3. Our replication code on the public RetailRocket dataset.

### Contents

- **`data_schema.md`**: Description of the expected generic input columns.
- **`extract_features.py`**: Implementation of the 23 behavioral micro-signals (Session Behavior, Temporal Rhythm, Error Signals, Navigation Patterns, User History).
- **`train_truncated_model.py`**: The training pipeline demonstrating the temporal split, class imbalance handling, and truncated-prefix performance evaluation.
- **`offline_replay.py`** & **`early_session_evaluation.py`**: The offline simulation scripts used to compute early-warning timing (e.g., median session time remaining at alert).
- **`retailrocket_validation.py`**: Public data replication script using the Kaggle RetailRocket dataset.

### Setup and Requirements

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### Running the Code

If you have a dataset conforming to `data_schema.md`, you can run the truncated-session evaluation (leakage audit):

```bash
# Example: Evaluate performance using only the first 50% of each session
python train_truncated_model.py \
    --events-input your_dataset_events.csv \
    --session-input your_dataset_sessions.csv \
    --prefix-frac 0.50

# Example: Evaluate performance dropping the final 5 events
python train_truncated_model.py \
    --events-input your_dataset_events.csv \
    --session-input your_dataset_sessions.csv \
    --remove-final-events 5
```

### Public Data Replication (RetailRocket)

Due to privacy and proprietary constraints, the primary SaaS dataset cannot be published. However, you can replicate our methodology on the public RetailRocket dataset.

1. Download the [RetailRocket recommender system dataset from Kaggle](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset).
2. Run `python retailrocket_validation.py` to preprocess the sessions and evaluate the models.
