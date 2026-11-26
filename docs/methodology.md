# Machine Learning Methodology

## 1. Dataset Parsing & Validation

- **Format**: Whitespace-separated headerless ASCII files (`*_sensors_data.txt`) sampled at 30 Hz with 250 columns (`column_names.txt`) and 7 annotation tracks (`label_legend.txt`).
- **Disambiguation**: Duplicate sensor column labels in the original `column_names.txt` (columns 135–194 object accelerometers) are automatically disambiguated into distinct `accX`/`accY`/`accZ` channel identifiers.
- **Target Selection**: `Locomotion` (`Stand`, `Walk`, `Sit`, `Lie`) is the primary classification target due to dense non-null coverage (81.3% of samples) across all 4 participants (`S1`–`S4`) and all 20 ADL sessions (with `Stand`, `Walk`, `Sit` in `Drill` runs). `HL_Activity` (5 ADL episode classes) is available as a secondary target across the 20 ADL sessions.

## 2. Data Leakage Prevention

- **Excluded Predictors**: All 7 annotation tracks (`Locomotion`, `HL_Activity`, `LL_Left_Arm`, `LL_Left_Arm_Object`, `LL_Right_Arm`, `LL_Right_Arm_Object`, `ML_Both_Arms`), `MILLISEC`, `participant`, and `session_id` are strictly excluded from model features.
- **Group-Aware Splitting**:
  - `subject_holdout` (default): Leave-One-Subject-Out (e.g., train on `S1, S2, S3`, test on `S4`).
  - `session_holdout`: Train on `ADL1–ADL3` and `Drill`; test on `ADL4–ADL5` across all subjects.
  - Overlapping windows from the same recording session are never split across train and test.
- **Fit-on-Train-Only Preprocessing**: `SimpleImputer` and `StandardScaler` are encapsulated inside a `scikit-learn` `Pipeline` fitted exclusively on training windows.

## 3. Sliding-Window Segmentation & Statistical Features

- Contiguous intra-session windows (default `window_size = 60` samples = 2.0 s, `overlap = 0.5`, step = 30 samples = 1.0 s).
- Windows require majority non-null target purity `>= 70%` and are capped reproducibly per session (`random_seed = 42`) to keep CPU laptop training fast.
- Default `body_wearable` modality uses 18 low-missingness wearable 3-axis accelerometers/IMUs (`HIP`, `BACK`, `RUA`, `RLA`, `LUA`, `LLA`), yielding `18 * 8 = 144` statistical features per window:
  - `mean`, `std`, `min`, `max`, `median`, `var`, `range` (`max - min`), and `rms` (root mean square).

## 4. Classifiers & Evaluation

- **Decision Tree**: `DecisionTreeClassifier` (`max_depth`, `min_samples_leaf` configurable).
- **Random Forest**: `RandomForestClassifier` (`n_estimators`, `max_depth` configurable).
- **Support Vector Machine (SVM)**: `SVC` (`kernel`, `C` configurable, `probability=True`, reproducible training cap `MAX_SVM_TRAIN_SAMPLES=6000` for CPU responsiveness).
- **K-Nearest Neighbors (KNN)**: `KNeighborsClassifier` (`n_neighbors` configurable).
- **Metrics**: Accuracy, weighted Precision, weighted Recall, Macro F1-score (primary model ranking metric), Weighted F1-score, Confusion Matrix, and per-class Classification Report.
