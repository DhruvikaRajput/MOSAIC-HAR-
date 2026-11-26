"""Leakage-free data splitting and preprocessing pipelines."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.feature_engineering import WindowedDataset


@dataclass
class SplitData:
    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    train_sessions: np.ndarray
    test_sessions: np.ndarray
    train_window_indices: np.ndarray
    test_window_indices: np.ndarray
    split_description: str


def split_windowed_dataset(
    dataset: WindowedDataset,
    split_strategy: Literal["subject_holdout", "session_holdout"] = "subject_holdout",
    test_subject: str = "S4",
) -> SplitData:
    """Split windowed data strictly by participant or recording session to eliminate temporal leakage.

    Overlapping sliding windows from the same recording session are NEVER split across train and test.
    """
    if split_strategy == "subject_holdout":
        available_subjects = sorted(set(dataset.participants.tolist()))
        chosen_test_subj = test_subject if test_subject in available_subjects else available_subjects[-1]
        test_mask = dataset.participants == chosen_test_subj
        train_mask = ~test_mask
        train_subjects = [s for s in available_subjects if s != chosen_test_subj]
        split_desc = (
            f"Participant-aware holdout (Leave-One-Subject-Out): "
            f"Train on {', '.join(train_subjects)}; Test on {chosen_test_subj}. "
            f"Zero shared subjects or overlapping windows between splits."
        )
    else:
        # Session-aware holdout: ADL4 and ADL5 per subject held out for testing
        test_mask = np.array(
            [("ADL4" in sid or "ADL5" in sid) for sid in dataset.sessions],
            dtype=bool,
        )
        train_mask = ~test_mask
        split_desc = (
            "Session-aware holdout: Train on ADL1, ADL2, ADL3, and Drill recordings; "
            "Test on held-out ADL4 and ADL5 recordings across all participants. "
            "Zero overlapping windows shared between train and test."
        )

    if not np.any(train_mask) or not np.any(test_mask):
        raise ValueError(
            f"Splitting strategy '{split_strategy}' produced an empty train or test set."
        )

    return SplitData(
        X_train=dataset.X[train_mask],
        X_test=dataset.X[test_mask],
        y_train=dataset.y[train_mask],
        y_test=dataset.y[test_mask],
        train_sessions=dataset.sessions[train_mask],
        test_sessions=dataset.sessions[test_mask],
        train_window_indices=dataset.window_indices[train_mask],
        test_window_indices=dataset.window_indices[test_mask],
        split_description=split_desc,
    )


def build_preprocessor(
    imputation_strategy: Literal["median", "mean"] = "median",
    scale: bool = True,
) -> Pipeline:
    """Build a scikit-learn preprocessing pipeline fitted strictly on training windows."""
    steps: list[tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy=imputation_strategy)),
    ]
    if scale:
        steps.append(("scaler", StandardScaler()))
    return Pipeline(steps=steps)
