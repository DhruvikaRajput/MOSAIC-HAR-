"""Activity prediction service using persisted scikit-learn pipelines."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np

from app.config import settings
from app.schemas import PredictRequest


class ModelNotTrainedError(FileNotFoundError):
    """Raised when predicting with an algorithm that has not been trained yet."""


def predict_activity(
    req: PredictRequest,
    models_dir: Path | None = None,
) -> dict[str, Any]:
    """Load persisted model artifact and run inference on a held-out sample or custom feature dict."""
    target_dir = models_dir or settings.saved_models_dir
    model_path = target_dir / f"model_{req.algorithm}.joblib"
    if not model_path.is_file():
        raise ModelNotTrainedError(
            f"Model '{req.algorithm}' has not been trained yet. Train it first via /api/models/train."
        )

    artifact = joblib.load(model_path)
    pipeline = artifact["pipeline"]
    feature_names: list[str] = artifact["feature_names"]
    label_map: dict[int, str] = artifact["label_map"]
    train_means: list[float] = artifact["train_means"]
    train_stds: list[float] = artifact["train_stds"]
    sample_windows: list[dict[str, Any]] = artifact.get("sample_test_windows", [])

    actual_label: str | None = None
    session_id: str | None = None
    window_index: int | None = None

    if req.sample_index is not None:
        if req.sample_index >= len(sample_windows):
            raise ValueError(
                f"sample_index {req.sample_index} out of range (available: 0..{max(0, len(sample_windows)-1)})."
            )
        chosen = sample_windows[req.sample_index]
        feat_source = dict(chosen["features"])
        if req.features:
            feat_source.update(req.features)
        actual_label = chosen["actual_label"]
        session_id = chosen["session_id"]
        window_index = chosen["window_index"]
    elif req.features:
        # Fill any omitted features with training means (safe default when editing subset of channels)
        feat_source = {
            fname: float(req.features.get(fname, train_means[i]))
            for i, fname in enumerate(feature_names)
        }
    else:
        raise ValueError("Provide either sample_index (from held-out test windows) or a features dictionary.")

    vector = np.array(
        [[float(feat_source.get(fname, np.nan)) for fname in feature_names]],
        dtype=np.float32,
    )

    pred_id = int(pipeline.predict(vector)[0])
    predicted_label = label_map.get(pred_id, str(pred_id))

    probabilities: dict[str, float] = {}
    clf = pipeline.named_steps["classifier"]
    if hasattr(pipeline, "predict_proba"):
        probs = pipeline.predict_proba(vector)[0]
        for cls_id, prob in zip(clf.classes_, probs):
            cname = label_map.get(int(cls_id), str(int(cls_id)))
            probabilities[cname] = round(float(prob), 4)

    # Identify top 6 features by absolute z-score relative to training baseline
    top_features: list[dict[str, Any]] = []
    for i, fname in enumerate(feature_names):
        val = float(vector[0, i])
        if np.isnan(val):
            continue
        std = float(train_stds[i]) if i < len(train_stds) and train_stds[i] > 1e-9 else 1.0
        mean = float(train_means[i]) if i < len(train_means) else 0.0
        z = (val - mean) / std
        top_features.append(
            {
                "feature": fname,
                "value": round(val, 3),
                "z_score": round(z, 2),
                "_abs_z": abs(z),
            }
        )
    top_features.sort(key=lambda item: item["_abs_z"], reverse=True)
    top_features = [
        {"feature": item["feature"], "value": item["value"], "z_score": item["z_score"]}
        for item in top_features[:6]
    ]

    is_correct = (predicted_label == actual_label) if actual_label is not None else None
    top_prob = max(probabilities.values()) if probabilities else None
    conf_str = f" with {round(top_prob * 100, 1)}% confidence" if top_prob is not None else ""
    lead_feat = top_features[0]["feature"] if top_features else "body sensor features"
    lead_z = top_features[0]["z_score"] if top_features else 0.0

    explanation = (
        f"{artifact['display_name']} classified this {artifact['target']} window as '{predicted_label}'{conf_str}. "
        f"The strongest deviation from the training baseline occurred on {lead_feat} (z = {lead_z:+.2f})."
    )
    if actual_label is not None:
        verdict = "matches" if is_correct else "differs from"
        explanation += f" This {verdict} the ground-truth annotation '{actual_label}' from session {session_id}."

    return {
        "algorithm": req.algorithm,
        "display_name": artifact["display_name"],
        "target": artifact["target"],
        "predicted_label": predicted_label,
        "actual_label": actual_label,
        "is_correct": is_correct,
        "session_id": session_id,
        "window_index": window_index,
        "probabilities": probabilities,
        "explanation": explanation,
        "top_features": top_features,
    }
