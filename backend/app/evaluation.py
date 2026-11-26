"""Real evaluation metric computations and plain-language explanations."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

METRIC_EXPLANATIONS: dict[str, str] = {
    "accuracy": "Share of all test activity windows classified correctly.",
    "precision_weighted": "When the model predicts an activity, how often it is right (weighted by class support).",
    "recall_weighted": "How many of the true activity windows the model successfully catches (weighted by class support).",
    "f1_macro": "Unweighted average F1 across all activity classes — treats rare classes like Lie equally with Stand.",
    "f1_weighted": "Support-weighted F1 balancing precision and recall according to class prevalence.",
}


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    label_map: dict[int, str],
) -> dict[str, Any]:
    """Compute accuracy, weighted precision/recall, macro & weighted F1, confusion matrix, and per-class report.

    Safely handles classes absent from y_test by fixing the label order from label_map.
    """
    sorted_ids = sorted(label_map.keys())
    label_names = [label_map[lid] for lid in sorted_ids]

    acc = float(accuracy_score(y_true, y_pred))
    prec_w = float(precision_score(y_true, y_pred, labels=sorted_ids, average="weighted", zero_division=0))
    rec_w = float(recall_score(y_true, y_pred, labels=sorted_ids, average="weighted", zero_division=0))
    f1_m = float(f1_score(y_true, y_pred, labels=sorted_ids, average="macro", zero_division=0))
    f1_w = float(f1_score(y_true, y_pred, labels=sorted_ids, average="weighted", zero_division=0))

    cm = confusion_matrix(y_true, y_pred, labels=sorted_ids).tolist()
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=sorted_ids,
        target_names=label_names,
        output_dict=True,
        zero_division=0,
    )

    class_report_entries: list[dict[str, Any]] = []
    for lname in label_names:
        entry = report_dict.get(lname, {})
        class_report_entries.append(
            {
                "label": lname,
                "precision": round(float(entry.get("precision", 0.0)), 4),
                "recall": round(float(entry.get("recall", 0.0)), 4),
                "f1_score": round(float(entry.get("f1-score", 0.0)), 4),
                "support": int(entry.get("support", 0)),
            }
        )

    return {
        "labels": label_names,
        "accuracy": round(acc, 4),
        "precision_weighted": round(prec_w, 4),
        "recall_weighted": round(rec_w, 4),
        "f1_macro": round(f1_m, 4),
        "f1_weighted": round(f1_w, 4),
        "confusion_matrix": cm,
        "classification_report": class_report_entries,
    }
