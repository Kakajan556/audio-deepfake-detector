import os
import tempfile
from pathlib import Path

import streamlit as st

from src.audio_processing import EXPECTED_FEATURE_COUNT_V2, extract_features_v2
from src.prediction import load_model, load_threshold, predict_features


st.set_page_config(
    page_title="Детектор дипфейк-аудио",
    layout="centered",
)

st.title("---Детектор дипфейк-аудио---")
st.write("Загрузи аудиофайл в формате WAV, FLAC или MP3.")

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "model_v2.pkl"
META_PATH = BASE_DIR / "model" / "model_v2_meta.json"
THRESHOLD = load_threshold(META_PATH, default=0.52)


@st.cache_resource
def get_model():
    return load_model(MODEL_PATH, expected_features=EXPECTED_FEATURE_COUNT_V2)


try:
    model = get_model()
    st.success("Модель успешно загружена и готова к работе.")

    uploaded_file = st.file_uploader(
        "Выберите файл для проверки",
        type=["wav", "flac", "mp3"],
    )

    if uploaded_file is not None:
        st.audio(uploaded_file)

        if st.button("Проверить на дипфейк", type="primary"):
            suffix = Path(uploaded_file.name).suffix.lower()

            with st.spinner("Анализируем аудио и извлекаем признаки..."):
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
                    st.subheader("Результат анализа:")

                    if prediction == 0:
                        st.success("**Это живой голос (Bonafide)**")
                    elif prediction == 1:
                        st.error("**Внимание! Обнаружен дипфейк (Spoof)**")
                    else:
                        st.warning(f"Модель вернула неизвестный класс: {prediction}")

                    st.write(
                        f"Оценка модели для выбранного класса: **{confidence:.2f}%**"
                    )

                except Exception as error:
                    st.error(f"Не удалось обработать аудио: {error}")

                finally:
                    if temporary_path and os.path.exists(temporary_path):
                        os.remove(temporary_path)

except Exception as error:
    st.error(f"Не удалось загрузить модель: {error}")