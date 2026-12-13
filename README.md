# Audio Deepfake Detector

Can a simple model that spots fake speech on one dataset do the same on another? In my tests it could not.

I trained a Random Forest to tell real speech from fake and tested it on data it had not seen. It can be used through a web app or a Telegram bot.

**[Open the web app](https://audio-deepfake-detector-nd3wkwx5muxc4eh4lyhiws.streamlit.app/)**

## Main result

The model was trained on the FoR-Norm training split.

| Tested on | Accuracy | Balanced accuracy | EER |
|---|---|---|---|
| FoR-Norm validation | 98.40% | 98.40% | 1.20% |
| FoR-Norm testing | 80.77% | 80.75% | 19.01% |
| ASVspoof 2019 LA training partition | 13.30% | 51.73% | 42.34% |

On ASVspoof the model labelled almost all fake recordings as real. A high score on validation data said little about how it would work elsewhere.

EER (equal error rate) is the error rate at the threshold where both kinds of mistakes are equally frequent. Lower is better, and 50% means random guessing.

## Earlier experiment: new speakers

Here I used 13 MFCCs and a 100-tree Random Forest on ASVspoof 2019 LA with added real speech from LibriSpeech.

| Split | Accuracy | Balanced accuracy |
|---|---|---|
| Random 80/20 | 94.64% | 86.89% |
| Stratified 80/20 | 94.73% | 87.89% |
| Speaker-independent, 5 folds | 88.15% | 76.37% |

## How the app model works

1. Librosa loads the audio as 16 kHz mono.
2. It extracts 40 MFCCs and their deltas.
3. The mean and standard deviation over time give 160 features.
4. A Random Forest with 300 trees classifies the recording.

## Quick start

```bash
git clone https://github.com/Kakajan556/audio-deepfake-detector.git
cd audio-deepfake-detector
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The web app accepts WAV, FLAC and MP3 files.

### Telegram bot

Create a bot with [@BotFather](https://t.me/BotFather) and put its token in a `.env` file:

```
BOT_TOKEN=your_token
```

Then run `python bot.py`. The bot accepts voice messages and audio files up to 20 MB.

## Training

Download the datasets first: [FoR](https://bil.eecs.yorku.ca/datasets/), [ASVspoof 2019](https://doi.org/10.7488/ds/2555), [LibriSpeech](https://www.openslr.org/12).

The scripts contain local Windows paths. Change them to your own folders before running.

1. Run `features_for.py` to extract FoR-Norm features into its `OUT` folder.
2. From the same folder, run `features_asv.py`. It creates `x_data.npy`, `Y_data.npy` and `speakers.npy`.
3. From the same folder, run `train_for.py`. It trains the model and prints the main results.
4. Move `model_for.pkl` to `model/`.

To repeat the speaker split experiment, run `experiment_13mfcc.py`.

## Files

| File | Purpose |
|---|---|
| `app.py` | Streamlit app |
| `bot.py` | Telegram bot |
| `src/` | audio processing and prediction used by the bot |
| `features_for.py` | feature extraction for FoR-Norm |
| `features_asv.py` | feature extraction for the ASVspoof test |
| `train_for.py` | training and evaluation of the app model |
| `experiment_13mfcc.py` | speaker split experiment |

## Limitations

This is a research prototype, and its answer does not prove that a recording is real or fake. I have not tested it on the official ASVspoof evaluation partition or measured its accuracy on compressed Telegram voice messages.
