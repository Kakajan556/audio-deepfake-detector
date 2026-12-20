from pathlib import Path

import librosa
import numpy as np
from scipy.fft import dct


SAMPLE_RATE = 16000
N_MFCC = 40
EXPECTED_FEATURE_COUNT = 160
EXPECTED_FEATURE_COUNT_V2 = 378
MAX_DURATION_SEC = 6.0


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


def preprocess_audio(
    audio: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    max_duration_sec: float = MAX_DURATION_SEC,
) -> np.ndarray:
    """Trim leading/trailing silence, cap duration, and RMS-normalise audio."""
    if audio.size == 0:
        raise ValueError("The audio file is empty or contains no readable audio.")

    trimmed, _ = librosa.effects.trim(audio, top_db=25)
    if trimmed.size > int(0.2 * sample_rate):
        audio = trimmed

    max_samples = int(max_duration_sec * sample_rate)
    if audio.size > max_samples:
        start = (audio.size - max_samples) // 2
        audio = audio[start : start + max_samples]

    rms = float(np.sqrt(np.mean(audio**2)))
    if rms > 1e-8:
        audio = audio * (0.1 / rms)
    return np.clip(audio, -1.0, 1.0).astype(np.float32)


def _linear_filterbank(
    sample_rate: int = SAMPLE_RATE,
    n_fft: int = 512,
    n_filters: int = 40,
) -> np.ndarray:
    """Build a linearly spaced triangular filterbank for LFCC extraction."""
    n_bins = n_fft // 2 + 1
    freqs = np.linspace(0.0, sample_rate / 2.0, n_bins)
    edges = np.linspace(0.0, sample_rate / 2.0, n_filters + 2)

    fb = np.zeros((n_filters, n_bins), dtype=np.float32)
    for i in range(n_filters):
        left, center, right = edges[i], edges[i + 1], edges[i + 2]
        up = (freqs - left) / max(center - left, 1e-8)
        down = (right - freqs) / max(right - center, 1e-8)
        fb[i] = np.maximum(0.0, np.minimum(up, down))
    return fb


_LFCC_FILTERBANK = _linear_filterbank(SAMPLE_RATE, n_fft=512, n_filters=40)


def extract_features_v2(audio_path: str | Path) -> np.ndarray:
    """Extract 378 normalised acoustic features (MFCC + LFCC + spectral).

    Includes silence trimming and RMS loudness normalisation to reduce
    dataset-specific shortcuts, plus LFCCs and spectral descriptors to
    capture high-frequency vocoder artefacts.
    """
    audio, sample_rate = librosa.load(str(audio_path), sr=SAMPLE_RATE, mono=True)
    audio = preprocess_audio(audio, sample_rate=sample_rate)

    # 1. MFCCs without c0 (overall energy) + delta + delta2 -> 39 * 3 * 2 = 234
    mfcc_full = librosa.feature.mfcc(
        y=audio,
        sr=sample_rate,
        n_mfcc=N_MFCC,
        n_fft=512,
        hop_length=160,
        win_length=400,
    )
    mfcc = mfcc_full[1:]
    mfcc_d1 = librosa.feature.delta(mfcc)
    mfcc_d2 = librosa.feature.delta(mfcc, order=2)

    # 2. LFCCs (linear frequency cepstral coefficients) without c0 -> 20 * 3 * 2 = 120
    power_spec = np.abs(
        librosa.stft(audio, n_fft=512, hop_length=160, win_length=400)
    ) ** 2
    linear_energies = np.maximum(_LFCC_FILTERBANK @ power_spec, 1e-10)
    lfcc = dct(np.log(linear_energies), type=2, axis=0, norm="ortho")[1:21]
    lfcc_d1 = librosa.feature.delta(lfcc)
    lfcc_d2 = librosa.feature.delta(lfcc, order=2)

    # 3. Spectral & voice-quality descriptors -> 12 * 2 = 24
    spectral_blocks = [
        librosa.feature.spectral_flatness(S=power_spec),
        librosa.feature.spectral_contrast(S=np.sqrt(power_spec), sr=sample_rate, n_fft=512),
        librosa.feature.spectral_rolloff(S=np.sqrt(power_spec), sr=sample_rate),
        librosa.feature.spectral_centroid(S=np.sqrt(power_spec), sr=sample_rate),
        librosa.feature.spectral_bandwidth(S=np.sqrt(power_spec), sr=sample_rate),
        librosa.feature.zero_crossing_rate(y=audio, frame_length=400, hop_length=160),
    ]
    spectral = np.vstack(spectral_blocks)

    parts = [mfcc, mfcc_d1, mfcc_d2, lfcc, lfcc_d1, lfcc_d2, spectral]
    stats = []
    for block in parts:
        stats.append(block.mean(axis=1))
        stats.append(block.std(axis=1))

    features = np.concatenate(stats).astype(np.float32).reshape(1, -1)

    if features.shape[1] != EXPECTED_FEATURE_COUNT_V2:
        raise ValueError(
            f"Expected {EXPECTED_FEATURE_COUNT_V2} features, "
            f"but extracted {features.shape[1]}."
        )

    if not np.isfinite(features).all():
        raise ValueError("Audio processing produced invalid feature values.")

    return features