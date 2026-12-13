from pathlib import Path
from typing import Any

import joblib
import numpy as np

from src.audio_processing import EXPECTED_FEATURE_COUNT


def load_model(model_path: str | Path) -> Any:
    """Load the trained classifier from the given path."""
    path = Path(model_path)

    if not path.is_file():
        raise FileNotFoundError(f"Trained model was not found: {path}")

    model = joblib.load(path)

    model_feature_count = getattr(model, "n_features_in_", None)
    if (
        model_feature_count is not None
        and model_feature_count != EXPECTED_FEATURE_COUNT
    ):
        raise ValueError(
            f"The model expects {model_feature_count} features, "
            f"but this project extracts {EXPECTED_FEATURE_COUNT}."
        )

    return model


def predict_features(model: Any, features: np.ndarray) -> tuple[int, float, np.ndarray]:
    """Return the predicted class, its model score in percent, and all class scores."""
    if features.ndim != 2 or features.shape[1] != EXPECTED_FEATURE_COUNT:
        raise ValueError(
            f"Expected a 2D feature array with {EXPECTED_FEATURE_COUNT} columns."
        )

    prediction = int(model.predict(features)[0])
    scores = model.predict_proba(features)[0]
    confidence = float(scores[prediction]) * 100

    return prediction, confidence, scores
