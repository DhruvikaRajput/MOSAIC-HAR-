# OPPORTUNITY++ Activity Recognition Studio

A full-stack Statistical Machine Learning (SML) platform for multimodal Human Activity Recognition (HAR) using wearable inertial sensors and ambient environmental sensors from the **OPPORTUNITY++** corpus.

---

## 1. Project Description

OPPORTUNITY++ Activity Recognition Studio is a research-oriented machine learning workbench that lets you inspect raw 30 Hz multi-sensor recordings, visualize time-series waveforms with interactive zoom/pan, engineer sliding-window statistical features without temporal or participant leakage, train and compare four classical classifiers (`Decision Tree`, `Random Forest`, `Support Vector Machine`, and `K-Nearest Neighbors`), run activity predictions on held-out test windows, and evaluate model robustness under controlled `5%–30%` missing sensor readings.

---

## 2. Problem Statement

Human activity recognition in naturalistic environments faces four core Statistical Machine Learning challenges:

1. **Multimodal heterogeneity & noise**: 242 wearable accelerometers, body/shoe IMUs, object accelerometers, ambient reed switches, and UWB tags produce high-dimensional 30 Hz streams with naturally occurring wireless sensor dropouts (**3.97%** missing cells across the dataset).
2. **Temporal autocorrelation & data leakage**: Randomly splitting overlapping sliding windows across train and test leaks near-duplicate adjacent windows and participant identity, inflating accuracy artificially.
3. **Class imbalance**: Locomotion classes (`Stand` 39.73%, `Walk` 22.91%, `Sit` 15.74%, `Lie` 2.92%, plus `Null / Unlabeled` 18.69%) require macro-averaged evaluation alongside accuracy.
4. **Missing-data resilience**: High-dimensional sensor vectors break under naive listwise deletion when even moderate packet loss occurs, making training-fitted imputation essential.

---

## 3. Key Features

- **Real Dataset Inspector & Explorer**: Parses whitespace-separated headerless ASCII sensor logs (`*_sensors_data.txt`), disambiguates duplicate column headers in `column_names.txt`, filters by session/activity/modality, and surfaces missingness and descriptive statistics.
- **Interactive Sensor Waveform Viewer**: Plots real 30 Hz sensor readings by session, channel, and activity filter with Recharts zoom/pan (`Brush`) and signal statistics (`mean`, `std`, `min`, `max`, `median`, `variance`, `range`, `missing %`).
- **Leakage-Free ML Pipeline**: Enforces participant-aware (`Leave-One-Subject-Out`) or session-aware (`ADL1–3 + Drill` vs `ADL4–5`) splitting, excludes all 7 annotation tracks and timestamps (`MILLISEC`), and fits `SimpleImputer` + `StandardScaler` strictly on training windows.
- **Four Configurable Classifiers**: Interactive hyperparameter tuning and local `.joblib` model persistence for Decision Tree, Random Forest, SVM, and KNN.
- **Evaluation & Confusion Matrix Dashboard**: Accuracy, Weighted Precision, Weighted Recall, Macro F1-score, Weighted F1-score, confusion matrix heatmap, and per-class classification report.
- **Missing-Data Simulation Experiment**: Compares Baseline vs Mean Imputation, Median Imputation, and Drop Incomplete Rows at `5%`, `10%`, `20%`, and `30%` synthetic MCAR dropout with reproducible random seeds.

---

## 4. Technology Stack

- **Frontend**: React 18, TypeScript, Vite, Tailwind CSS, Recharts, Axios, Lucide React
- **Backend**: Python 3.10+, FastAPI, Uvicorn, Pydantic, Pandas, NumPy
- **Machine Learning**: Scikit-learn (`DecisionTreeClassifier`, `RandomForestClassifier`, `SVC`, `KNeighborsClassifier`), Joblib
- **Testing**: Pytest + HTTPX/TestClient (backend), TypeScript (`tsc --noEmit`) + Vite production build (frontend)
- **Persistence**: Local dataset files + local `.joblib` and `.json` artifacts (no external database or cloud API required)

---

## 5. System Architecture

```mermaid
flowchart LR
    DS["OPPORTUNITY++ Dataset\n(24 sessions, 30 Hz ASCII logs)"] --> DL["data_loader.py\nParser & Summary Cache"]
    DL --> FE["feature_engineering.py\nSliding Windows + 8 Stats/ch"]
    FE --> PP["preprocessing.py\nSubject/Session Holdout + Imputer + Scaler"]
    PP --> MT["model_trainer.py\nDT / RF / SVM / KNN"]
    MT --> SM["saved_models/\n.joblib + results_registry.json"]
    SM --> PR["prediction.py\nInference + Z-Score Explanations"]
    DL --> EXP["experiments.py\nMCAR 5-30% Dropout Simulation"]
    DL & MT & PR & EXP --> API["FastAPI Routers (/api/*)"]
    API <--> UI["React + Vite + Recharts Studio (:5173)"]
```

See [docs/architecture.md](docs/architecture.md), [docs/methodology.md](docs/methodology.md), and [docs/experiments.md](docs/experiments.md) for deep technical details.

---

## 6. Folder Structure

```text
har2/
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py
│   │   ├── config.py
│   │   ├── data_loader.py
│   │   ├── preprocessing.py
│   │   ├── feature_engineering.py
│   │   ├── model_trainer.py
│   │   ├── evaluation.py
│   │   ├── prediction.py
│   │   ├── experiments.py
│   │   ├── schemas.py
│   │   └── routers/
│   │       ├── health.py
│   │       ├── dataset.py
│   │       ├── models.py
│   │       └── experiments.py
│   ├── tests/
│   │   ├── conftest.py
│   │   ├── test_health.py
│   │   ├── test_dataset.py
│   │   └── test_models.py
│   ├── saved_models/
│   ├── requirements.txt
│   └── .env.example
├── frontend/
│   ├── src/
│   │   ├── api/client.ts
│   │   ├── components/
│   │   ├── pages/
│   │   ├── types/api.ts
│   │   ├── App.tsx
│   │   └── main.tsx
│   ├── package.json
│   ├── package-lock.json
│   ├── tsconfig.json
│   ├── vite.config.ts
│   └── .env.example
├── dataset/
│   └── .gitkeep
├── docs/
│   ├── architecture.md
│   ├── methodology.md
│   └── experiments.md
├── results/
│   ├── dataset_audit.json
│   ├── model_comparison.csv
│   ├── experiment_results.json
│   ├── test_summary.md
│   └── confusion_matrices/
├── screenshots/
│   └── .gitkeep
├── .gitignore
├── .gitattributes
├── CONTRIBUTING.md
├── LICENSE
├── README.md
├── start_backend.bat
├── start_frontend.bat
└── start_project.bat
```

---

## 7. Dataset Information & Setup

### Audited Dataset Statistics (Verified in Workspace)

- **Root**: `data/opportunity++/Opportunity++` (excluded from Git via `.gitignore`)
- **Total Size**: `3,276.37 MB` across `243` files (`24` sensor `.txt`, `24` OpenPose `.csv`, `24` `.avi`, `168` `.srt`, plus `column_names.txt`, `label_legend.txt`, `data_tree.txt`)
- **Participants & Sessions**: `4` participants (`S1`, `S2`, `S3`, `S4`), `6` sessions each (`ADL1`–`ADL5`, `Drill`) = `24` sessions
- **Total Sensor Rows**: `869,387` rows at `30 Hz`
- **Columns**: `250` (`MILLISEC` + `242` sensor channels + `7` annotation columns)
- **Naturally Missing Sensor Values**: `8,380,350` cells (`3.97%` overall)
- **Primary Target (`Locomotion`)**: `Stand` (345,397 / 39.73%), `Walk` (199,213 / 22.91%), `Sit` (136,852 / 15.74%), `Lie` (25,395 / 2.92%), `Null` (162,530 / 18.69%)
- **Secondary Target (`HL_Activity`)**: `Sandwich time` (174,278), `Early morning` (138,449), `Coffee time` (88,113), `Cleanup` (85,797), `Relaxing` (43,941), `Null` (338,809)

### Dataset Setup Instructions

1. Place the `Opportunity++` directory (containing `column_names.txt`, `label_legend.txt`, and `data/`) at `data/opportunity++/Opportunity++` or `dataset/Opportunity++`.
2. Copy `backend/.env.example` to `backend/.env` and verify `DATASET_DIR`:
   ```env
   DATASET_DIR=../data/opportunity++/Opportunity++
   ```
3. Copy `frontend/.env.example` to `frontend/.env`:
   ```env
   VITE_API_BASE_URL=http://127.0.0.1:8000/api
   ```

---

## 8. Installation & Startup Instructions (Windows)

### One-Click Startup

Double-click or run from PowerShell/CMD:

```bat
start_project.bat
```

Or launch services individually:

```bat
start_backend.bat
start_frontend.bat
```

### Manual Startup

**Backend (Port 8000):**
```powershell
cd backend
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
set OMP_NUM_THREADS=1
set OPENBLAS_NUM_THREADS=1
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

**Frontend (Port 5173):**
```powershell
cd frontend
npm install
npm run dev -- --host 127.0.0.1 --port 5173
```

- **Frontend URL**: `http://127.0.0.1:5173`
- **Backend API**: `http://127.0.0.1:8000`
- **Swagger Docs**: `http://127.0.0.1:8000/docs`

---

## 9. API Documentation

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/api/health` | Service status, dataset detection, trained model count |
| `GET` | `/api/dataset/summary` | Audited row counts, sessions, missingness, distributions |
| `GET` | `/api/dataset/preview` | Paginated real sensor rows, search, activity/category filters |
| `GET` | `/api/dataset/activities` | Activity label legend and track counts |
| `GET` | `/api/dataset/sensors` | 242 sensor channel metadata and default wearable subset |
| `GET` | `/api/dataset/distribution` | Class counts and session breakdown for a target track |
| `GET` | `/api/sensors/plot` | Downsampled real time-series points + signal stats |
| `POST` | `/api/models/train` | Train DT/RF/SVM/KNN with leakage-free split and persist artifact |
| `GET` | `/api/models/results` | Compare all trained models, confusion matrices, best model |
| `POST` | `/api/models/predict` | Run inference on a held-out test window or custom feature dict |
| `POST` | `/api/experiments/missing-data` | Run 5%–30% MCAR dropout vs baseline & imputation strategies |

---

## 10. ML Methodology, Features & Splitting

- **Sliding-Window Segmentation**: Contiguous intra-session windows (default `60` samples = `2.0 s` at 30 Hz, `50%` overlap = `1.0 s` step), requiring `>= 70%` majority non-null label purity.
- **Sensor Selection (`body_wearable`)**: 18 reliable body-worn accelerometer/IMU channels (`HIP`, `BACK`, `RUA`, `RLA`, `LUA`, `LLA`, X/Y/Z axes).
- **Feature Engineering**: 8 time-domain statistics per channel (`mean`, `std`, `min`, `max`, `median`, `var`, `range`, `rms`) = **144 features** per window.
- **Train/Test Splitting**: Participant-aware (`subject_holdout`: Train `S1–S3`, Test `S4`) or Session-aware (`session_holdout`: Train `ADL1–3 + Drill`, Test `ADL4–5`). Zero shared subjects or overlapping windows across splits; all 7 annotation tracks, `MILLISEC`, and identifiers excluded; imputers and scalers fitted strictly on training windows.
- **Sample-Based CPU Defaults**: Capped per-session windows (`max_windows_per_session`, default `200`–`350` in UI; `90` in lightweight benchmark) with `random_seed=42` for laptop CPU responsiveness.

---

## 11. Experimental Results (Actual Measured Runs)

### A. API-Verified 4-Classifier Benchmark (`max_windows_per_session=200`, `3,600` train / `1,200` test windows, `S1–S3` -> `S4`, `Locomotion`)

| Classifier | Accuracy | Weighted Precision | Weighted Recall | Macro F1 | Weighted F1 | Train Time |
| --- | --- | --- | --- | --- | --- | --- |
| **Random Forest** (`n_estimators=100, max_depth=15`) | **92.83%** | **93.09%** | **92.83%** | **94.18%** | **92.86%** | 3.59s |
| **SVM** (`kernel=rbf, C=1.0`) | 92.25% | 92.36% | 92.25% | 93.23% | 92.27% | 1.27s |
| **KNN** (`n_neighbors=5`) | 87.17% | 88.76% | 87.17% | 89.84% | 87.28% | 0.18s |
| **Decision Tree** (`max_depth=10, min_samples_leaf=5`) | 82.00% | 85.35% | 82.00% | 70.45% | 81.28% | 10.78s* |

*\*Decision Tree run included initial session loading & window caching.*  
*(Note: Sample-based results on a deterministic 4,800-window subset; see `results/model_comparison.csv` for the separate 2,160-window `90/session` comparison including Linear SVM at 92.89% Macro F1.)*

### B. Missing-Data Simulation (`Random Forest`, `2,700` train / `900` test windows, `seed=42`)

Baseline (natural missingness only): **Accuracy = 93.67%**, **Macro F1 = 94.95%**

| Synthetic MCAR % | Mean Imputation (Macro F1) | Median Imputation (Macro F1) | Drop Incomplete Rows (Macro F1 / Surviving) |
| --- | --- | --- | --- |
| **5%** | 94.72% | **95.14%** | 94.55% (897 / 900) |
| **10%** | **95.04%** | 94.90% | 85.57% (891 / 900) |
| **20%** | **94.57%** | 93.95% | 70.35% (269 / 900) |
| **30%** | 93.14% | **93.23%** | 18.75% (5 / 900) |

---

## 12. Limitations & Future Scope

- **Sampling & Compute**: Uses reproducible per-session window caps (`max_windows_per_session`) for CPU feasibility; sample-based metrics are not full-dataset claims.
- **Synthetic MCAR Dropout**: Independent random dropouts do not model correlated Bluetooth burst outages.
- **Future Scope**: Frequency-domain FFT/spectral features, temporal 1D-CNN/BiLSTM encoders, and multimodal fusion with the companion `*_pose.csv` OpenPose skeleton tracks.

---

## 13. Screenshots

After launching `start_project.bat`, capture screenshots of the live dashboard and save them to `screenshots/`:

- `screenshots/01_overview.png` — Overview KPIs & Activity Distributions
- `screenshots/02_dataset_explorer.png` — Paginated Records & Missingness Audit
- `screenshots/03_sensor_visualization.png` — Interactive 30 Hz Time-Series Signal Plot
- `screenshots/04_activity_recognition.png` — Classifier Training & Held-Out Prediction
- `screenshots/05_model_evaluation.png` — Comparison Chart & Confusion Matrix
- `screenshots/06_missing_data_experiment.png` — MCAR Dropout Degradation Curves

---

## 14. Testing Instructions

```powershell
# Backend tests (13 tests)
cd backend
pytest -v

# Frontend type check & production build
cd frontend
npm run lint
npm run build
```

---

## 15. License & Dataset Attribution

- **Source Code License**: Licensed under the **MIT License** (see [LICENSE](LICENSE)).
- **OPPORTUNITY++ Dataset**: Not included in this repository and **not relicensed under MIT**. All dataset files (`*_sensors_data.txt`, `*_pose.csv`, `*_side.avi`, `*.srt`) remain governed by the original OPPORTUNITY++ dataset creators' terms and license; exact redistribution terms should be verified with the dataset authors before sharing data externally.
