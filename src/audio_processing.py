from pathlib import Path

import librosa
import numpy as np


SAMPLE_RATE = 16000
N_MFCC = 40
EXPECTED_FEATURE_COUNT = 160


def extract_features(audio_path: str | Path) -> np.ndarray:
    """Extract the same 160 audio features used by the trained model.

    Feature order:
    1. MFCC means (40)
    2. MFCC standard deviations (40)
    3. Delta means (40)
    4. Delta standard deviations (40)
    """
    audio, sample_rate = librosa.load(str(audio_path), sr=SAMPLE_RATE)

    if audio.size == 0:
        raise ValueError("The audio file is empty or contains no readable audio.")

    mfccs = librosa.feature.mfcc(
        y=audio,
        sr=sample_rate,
        n_mfcc=N_MFCC,
    )
    delta = librosa.feature.delta(mfccs)

    features = np.concatenate(
        [
            mfccs.mean(axis=1),
            mfccs.std(axis=1),
            delta.mean(axis=1),
            delta.std(axis=1),
        ]
    ).reshape(1, -1)

    if features.shape[1] != EXPECTED_FEATURE_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_FEATURE_COUNT} features, "
            f"but extracted {features.shape[1]}."
        )

    if not np.isfinite(features).all():
        raise ValueError("Audio processing produced invalid feature values.")

    return features
