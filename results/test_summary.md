# Test & Experiment Execution Summary

## 1. Backend Pytest Suite (`backend/tests/`)

- **Command**: `cd backend; pytest -v`
- **Outcome**: **13 passed, 0 failed, 0 skipped** (22.75s)
  - `tests/test_health.py` (2 passed): `test_root_endpoint`, `test_health_endpoint`
  - `tests/test_dataset.py` (7 passed): `test_resolve_dataset_dir_invalid_raises`, `test_dataset_metadata_and_column_deduplication`, `test_dataset_summary_endpoint`, `test_dataset_preview_and_filters`, `test_dataset_preview_invalid_session`, `test_dataset_sensors_and_plot`, `test_dataset_distribution_and_activities`
  - `tests/test_models.py` (4 passed): `test_train_predict_and_results`, `test_predict_untrained_model_returns_404`, `test_invalid_train_payload_returns_422`, `test_missing_data_experiment_endpoint`

## 2. Frontend Checks (`frontend/`)

- `npm run lint` (`tsc --noEmit`): **0 errors**
- `npm run build` (`tsc -b && vite build`): **Passed** (`dist/index.html`, CSS, JS bundle)

## 3. Saved Experimental Outputs (`results/`)

- `results/dataset_audit.json` — Full 24-session incremental audit (`869,387` rows, `250` columns, `3.97%` natural missingness)
- `results/model_comparison.csv` — 2,160-window sequential CPU benchmark (`1,620` train / `540` test)
- `results/experiment_results.json` — Full metrics, confusion matrices, classification reports, and 5%/10%/20% MCAR trials
- `results/confusion_matrices/*.csv` — Per-classifier confusion matrix CSV exports
- `results/api_verified_results.json` — Live HTTP API verification (`3,600` train / `1,200` test across DT, RF, SVM, KNN + 12 missing-data trials)
