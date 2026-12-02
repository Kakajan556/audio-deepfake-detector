import streamlit as st
import joblib
import librosa
import numpy as np
import os
import tempfile
from pathlib import Path

st.set_page_config(
    page_title='Детектор дипфейк-аудио',
    layout='centered'
)

st.title('---Детектор дипфейк-аудио---')
st.write("Загрузи аудиофайл в форме '.flac', '.wav' или '.mp3'.")

@st.cache_resource
def load_trained_model():
    base_dir = Path(__file__).resolve().parent
    model_path = base_dir / "model" / "model_for.pkl"

    if not model_path.exists():
        st.error(f"Модель не найдена: {model_path}")
        return None

    return joblib.load(model_path)

model = load_trained_model()
if model is None:
    st.error("Файл модели 'model_for.pkl' не найден!")
else:
    st.success('Модель успешно загружено и готова к работе')

    uploaded_file = st.file_uploader("Выберите файл для проверки", type=["wav", "flac", "mp3"])
    if uploaded_file is not None:
        st.audio(uploaded_file, format='audio/wav')

        if st.button('Проверить на дипфейк', type='primary'):
            with st.spinner('Анализизуем аудио и извлекаем MFFC признаки...'):
                with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as tmp_file:
                    tmp_file.write(uploaded_file.getvalue())
                    tmp_path = tmp_file.name
                try:
                    y, sr = librosa.load(tmp_path, sr=16000)

                    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
                    delta = librosa.feature.delta(mfccs)
                    features = np.concatenate([
                            mfccs.mean(axis=1), mfccs.std(axis=1),
                            delta.mean(axis=1), delta.std(axis=1)
                        ]).reshape(1, -1)

                    features = features.reshape(1, -1)

                    prediction = model.predict(features)[0]
                    probabilities = model.predict_proba(features)[0]

                    confidence = probabilities[prediction] * 100

                    st.markdown('---')
                    st.subheader('Результат анализа:')

                    if prediction == 0:
                        st.success("**Это живой голос (Bonafide)**")
                        st.write(f'Уверенность модели: **{confidence:.2f}%**')
                    else:
                        st.error('**Внимание! Обнаружен дипфейк (Spoof)**')
                        st.write(f'Уверреность модели: **{confidence:.2f}%**')
                except Exception as e:
                    st.error(f'Произошла ошибка при обработке файла: {e}')
                finally:
                    if os.path.exists(tmp_path):
                        os.remove(tmp_path)
