# Audio Deepfake Detector

A Random Forest model that classifies a speech recording as real (bonafide) or fake (spoof). It is available as a [Streamlit app](https://audio-deepfake-detector-nd3wkwx5muxc4eh4lyhiws.streamlit.app/) and as a Telegram bot.

This is a research prototype. Its answer is not proof that a recording is real or fake.

## How it works

1. Audio is loaded as 16 kHz mono with Librosa.
2. 40 MFCCs and their deltas are calculated.
3. The mean and standard deviation over time give 160 features.
4. A Random Forest with 300 trees makes the prediction.

## Results

| Experiment | Test data | Accuracy |
|---|---|---|
| 13 MFCCs, ASVspoof 2019 LA + LibriSpeech, random split | 20% of the data | 94.64% |
| Same, speaker-independent split (5 folds) | unseen speakers | 88.15% |
| 160 features, trained on FoR-Norm | FoR-Norm testing set | about 81% |
| Same model | ASVspoof 2019 LA training partition | 13.30% |

On ASVspoof the balanced accuracy is 51.73%: the model labels almost all fake recordings as real. A good result on one dataset did not carry over to another.

The first experiment has a limitation: LibriSpeech contains only real speech, so the model may partly recognise the source of a recording.

## Setup

```
git clone https://github.com/Kakajan556/audio-deepfake-detector.git
cd audio-deepfake-detector
python -m venv .venv
.venv\Scripts\activate        # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Run the web app

```
streamlit run app.py
```

It accepts WAV, FLAC and MP3 files.

## Run the Telegram bot

Create a bot with [@BotFather](https://t.me/BotFather), then add a `.env` file to the project folder:

```
BOT_TOKEN=your_token
```

```
python bot.py
```

The bot accepts voice messages and audio files up to 20 MB. It works only while the script is running. Accuracy on compressed Telegram voice messages has not been measured.

## Train the model

The datasets are not included: [FoR](https://bil.eecs.yorku.ca/datasets/), [ASVspoof 2019](https://doi.org/10.7488/ds/2555), [LibriSpeech](https://www.openslr.org/12).

1. Set `ROOT` (FoR-Norm folder) and `OUT` (output folder) in `features_for.py`, then run it.
2. Run `train_for.py` from the output folder. The ASVspoof test also needs `x_data.npy`, `Y_data.npy` and `speakers.npy` there.
3. Move the new `model_for.pkl` to `model/`.

## Author

Kakajan ([@Kakajan556](https://github.com/Kakajan556))
