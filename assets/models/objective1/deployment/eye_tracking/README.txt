EYE TRACKING - TCN INFERENCE PACKAGE

CONTENTS
- models/: five TCN checkpoints and five fold-specific scalers
- sequences.npy: prepared sequences, shape (1440, 64, 11)
- sequence_metadata.csv: metadata aligned with sequences
- eye_tcn_behavior_embeddings.csv: out-of-fold embeddings
- eye_tcn_metrics.json: selected model metrics
- folds.json: actor-independent fold definitions
- metadata.json: model and preprocessing configuration
- model_comparison.json: GRU, original TCN and centered TCN comparison

INFERENCE
1. Extract compatible gaze and head-pose signals.
2. Apply confidence filtering and temporal preprocessing.
3. Select the appropriate fold checkpoint and scaler.
4. Resample to 64 steps and scale using that fold's scaler.
5. Run the TCN encoder to obtain a 32-dimensional embedding.

IMPORTANT
The five encoders have fold-specific latent spaces.
For each Notebook 4 evaluation fold, use that fold's encoder
and scaler consistently for training, validation and test data.
Do not directly combine embeddings from different encoders.

This package does not include live camera capture or OpenFace execution.
The model is a research feature extractor, not a validated pilot-state
diagnostic system.