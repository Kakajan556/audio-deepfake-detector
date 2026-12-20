import asyncio
import logging
import os
import tempfile
from pathlib import Path

from aiogram import Bot, Dispatcher, F
from aiogram.types import Message
from dotenv import load_dotenv

from src.audio_processing import EXPECTED_FEATURE_COUNT_V2, extract_features_v2
from src.prediction import load_model, load_threshold, predict_features


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "model_v2.pkl"
META_PATH = BASE_DIR / "model" / "model_v2_meta.json"
THRESHOLD = load_threshold(META_PATH, default=0.52)

load_dotenv(BASE_DIR / ".env")
BOT_TOKEN = os.getenv("BOT_TOKEN")

logging.basicConfig(level=logging.INFO)

if not BOT_TOKEN:
    raise RuntimeError("BOT_TOKEN is missing from .env")

bot = Bot(token=BOT_TOKEN)
dp = Dispatcher()

model = None


def analyze_audio(audio_path):
    features = extract_features_v2(audio_path)
    prediction, confidence, scores = predict_features(
        model, features, threshold=THRESHOLD
    )

    if hasattr(prediction, "__len__"):
        prediction = prediction[0]

    return int(prediction), float(confidence)


@dp.message(F.text == "/start")
async def start(message: Message):
    await message.answer(
        "Welcome to Audio Deepfake Detector!\n\n"
        "Send me an audio file or a voice message, "
        "and I will analyze it using a machine learning model."
    )


@dp.message(F.voice | F.audio | F.document)
async def handle_audio(message: Message):
    if message.voice:
        audio = message.voice
        suffix = ".ogg"

    elif message.audio:
        audio = message.audio
        suffix = Path(message.audio.file_name or "audio.mp3").suffix or ".mp3"

    else:
        audio = message.document
        filename = audio.file_name or "audio"
        suffix = Path(filename).suffix.lower()

        allowed_extensions = {".wav", ".flac", ".mp3", ".ogg", ".oga", ".m4a"}

        if suffix not in allowed_extensions and not (
            audio.mime_type and audio.mime_type.startswith("audio/")
        ):
            await message.answer("Please send an audio file.")
            return

        if not suffix:
            suffix = ".audio"

    if audio.file_size and audio.file_size > 20 * 1024 * 1024:
        await message.answer("The audio file is too large. Maximum size is 20 MB.")
        return

    status = await message.answer("Analyzing audio. Please wait...")

    temporary_path = None

    try:
        file_info = await bot.get_file(audio.file_id)

        with tempfile.NamedTemporaryFile(
            suffix=suffix,
            delete=False
        ) as temporary_file:
            temporary_path = temporary_file.name

        await bot.download_file(
            file_info.file_path,
            destination=temporary_path
        )

        prediction, confidence = await asyncio.to_thread(
            analyze_audio,
            temporary_path
        )

        if prediction == 0:
            result = "BONAFIDE — Real audio"
        else:
            result = "SPOOF — Potentially fake audio"

        await status.edit_text(
            f"Analysis complete!\n\n"
            f"Result: {result}\n"
            f"Model score: {confidence:.2f}%\n\n"
            f"Note: This is a model score, not a guaranteed probability."
        )

    except Exception:
        logging.exception("Audio processing failed")
        await status.edit_text(
            "Sorry, I couldn't process this audio. "
            "Please try another file."
        )

    finally:
        if temporary_path and os.path.exists(temporary_path):
            os.remove(temporary_path)


async def main():
    global model

    model = load_model(MODEL_PATH, expected_features=EXPECTED_FEATURE_COUNT_V2)

    logging.info("Model loaded successfully.")
    logging.info("Telegram bot is starting...")

    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())