import os
import tempfile
from pathlib import Path

import streamlit as st

from src.audio_processing import EXPECTED_FEATURE_COUNT_V2, extract_features_v2
from src.prediction import load_model, load_threshold, predict_features


st.set_page_config(
    page_title="Audio-Deepfake-Detector",
    layout="centered",
)

st.title("---Audio-Deepfake-Detector---")
st.write("Upload an audio file in WAV, FLAC или MP3 format.")

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "model_v2.pkl"
META_PATH = BASE_DIR / "model" / "model_v2_meta.json"
THRESHOLD = load_threshold(META_PATH, default=0.52)


@st.cache_resource
def get_model():
    return load_model(MODEL_PATH, expected_features=EXPECTED_FEATURE_COUNT_V2)


try:
    model = get_model()
    st.success("Model loaded successfully and ready to use.")

    uploaded_file = st.file_uploader(
        "Select an audio file to analyze",
        type=["wav", "flac", "mp3"],
    )

    if uploaded_file is not None:
        st.audio(uploaded_file)

        if st.button("Check to a deepfake", type="primary"):
            suffix = Path(uploaded_file.name).suffix.lower()

            with st.spinner("Analyzing audio and extracting features..."):
                temporary_path = None

                try:
                    with tempfile.NamedTemporaryFile(
                        delete=False,
                        suffix=suffix,
                    ) as temporary_file:
                        temporary_file.write(uploaded_file.getvalue())
                        temporary_path = temporary_file.name

                    features = extract_features_v2(temporary_path)
                    prediction, confidence, _ = predict_features(
                        model, features, threshold=THRESHOLD
                    )

                    st.markdown("---")
                    st.subheader("Analysis Results:")

                    if prediction == 0:
                        st.success("**Real human speech (Bonafide)**")
                    elif prediction == 1:
                        st.error("**Warning: Possible audio deepfake (Spoof)**")
                    else:
                        st.warning(f"The model returned an unknown class")

                    st.write(
                        f"Model score for the predicted class: **{confidence:.2f}%**"
                    )

                except Exception as error:
                    st.error(f"Failed to process audio: {error}")

                finally:
                    if temporary_path and os.path.exists(temporary_path):
                        os.remove(temporary_path)

except Exception as error:
    st.error(f"Failed to load the model: {error}")
