import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from src.audio_processing import EXPECTED_FEATURE_COUNT


def load_threshold(meta_path: str | Path, default: float = 0.5) -> float:
    """Load decision threshold from model metadata JSON if available."""
    path = Path(meta_path)
    if not path.is_file():
        return default
    data = json.loads(path.read_text(encoding="utf-8"))
    return float(data.get("threshold", default))


def load_model(
    model_path: str | Path,
    expected_features: int = EXPECTED_FEATURE_COUNT,
) -> Any:
    """Load the trained classifier from the given path."""
    path = Path(model_path)

    if not path.is_file():
        raise FileNotFoundError(f"Trained model was not found: {path}")

    model = joblib.load(path)

    model_feature_count = getattr(model, "n_features_in_", None)
    if (
        model_feature_count is not None
        and model_feature_count != expected_features
    ):
        raise ValueError(
            f"The model expects {model_feature_count} features, "
            f"but this project extracts {expected_features}."
        )

    return model


def predict_features(
    model: Any,
    features: np.ndarray,
    threshold: float = 0.5,
) -> tuple[int, float, np.ndarray]:
    """Return the predicted class, its model score in percent, and all class scores."""
    expected_cols = features.shape[1] if features.ndim == 2 else 0
    if features.ndim != 2 or expected_cols == 0:
        raise ValueError("Expected a non-empty 2D feature array.")

    scores = model.predict_proba(features)[0]
    prediction = 1 if float(scores[1]) >= threshold else 0
    confidence = float(scores[prediction]) * 100

    return prediction, confidence, scores
