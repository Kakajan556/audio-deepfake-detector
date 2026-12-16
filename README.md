# Audio Deepfake Detector

**[Web app](https://audio-deepfake-detector-nd3wkwx5muxc4eh4lyhiws.streamlit.app/)**

## Introduction

Speech synthesis and voice conversion can now produce recordings that sound like a real person. Such recordings are already used for fraud and disinformation, so there is a practical need to tell real speech from fake.

In this project I tested whether a simple detector that works on one dataset still works on speech from another. I chose classical methods on purpose. They let me see every step: how the audio is turned into numbers, how the model is trained and where it fails.

I used three open datasets: ASVspoof 2019 LA, LibriSpeech and FoR-Norm. I described each recording with MFCC features and classified it with a Random Forest. I then tested the model on new speakers, on another dataset and on a few voices I generated myself. The result is a working web app and Telegram bot, but also a clear limit: the model that looked good on its own data did not carry over to other data.

## Methodology

**Features.** Librosa loads each recording as 16 kHz mono. I extract 40 MFCCs and their deltas, then take the mean and standard deviation over time. This gives 160 features per recording. In my first experiment I used only the mean of 13 MFCCs.

**Model.** I use scikit-learn. The main model is a Random Forest with 300 trees and `class_weight="balanced"`, because the datasets contain different numbers of real and fake recordings. A Random Forest is built once and does not train in epochs. For comparison I also trained logistic regression with standardised features.

**Experiments.**

1. Speaker split. ASVspoof 2019 LA plus real speech from LibriSpeech, 13 MFCCs, 100 trees. I compared a random split with one where the test speakers never appear in training.
2. Cross-dataset test. I trained on the FoR-Norm training split and tested on its validation and testing splits and on ASVspoof 2019 LA.
3. Training on two datasets. The same model trained on FoR-Norm and ASVspoof together, tested on the FoR-Norm testing split and ASVspoof dev.
4. Logistic regression instead of Random Forest, on the same data.

**Metrics.** Accuracy alone is misleading here because ASVspoof has far more fake recordings than real ones. I also report balanced accuracy (the average recall of the two classes) and EER, the error rate at the threshold where missed fakes and rejected real recordings are equally frequent. Lower EER is better, and 50% means random guessing.

**Data used.**

| Set | Real | Fake |
|---|---|---|
| FoR-Norm validation | 5,398 | 5,396 |
| FoR-Norm testing | 2,264 | 2,370 |
| ASVspoof 2019 LA train | 2,580 | 22,800 |
| ASVspoof 2019 LA dev | 2,548 | 22,296 |

## Results

### Experiment 2: trained on FoR-Norm

| Tested on | Accuracy | Balanced accuracy | EER |
|---|---|---|---|
| FoR-Norm validation | 98.40% | 98.40% | 1.20% |
| FoR-Norm testing | 80.77% | 80.75% | 19.01% |
| ASVspoof 2019 LA train | 13.30% | 51.73% | 42.34% |

The model reaches 98% on the validation split, but on the testing split of the same dataset it drops to about 81%. On ASVspoof it labels almost all fake recordings as real.

### Experiment 1: new speakers

| Split | Accuracy | Balanced accuracy |
|---|---|---|
| Random 80/20 | 94.64% | 86.89% |
| Stratified 80/20 | 94.73% | 87.89% |
| Speaker-independent, 5 folds | 88.15% | 76.37% |

In this set about 81% of the recordings are fake, so always answering "fake" would already give about 81% accuracy. LibriSpeech contains only real speech, so the model may partly recognise which dataset a recording comes from.

### Experiments 3 and 4: two datasets and two models

Each cell shows balanced accuracy / EER.

| Training data | Model | FoR testing | ASVspoof dev |
|---|---|---|---|
| FoR | Random Forest | 80.75% / 19.01% | 52.41% / 42.26% |
| FoR | Logistic regression | 71.18% / 29.09% | 52.80% / 33.44% |
| FoR + ASVspoof | Random Forest | 86.83% / 12.39% | 64.17% / 16.63% |
| FoR + ASVspoof | Logistic regression | 76.56% / 22.66% | 68.46% / 24.03% |

Adding ASVspoof to the training data helped both models. Replacing the model did not solve the transfer problem on its own. ASVspoof dev has the same attack types as the training partition, so these numbers are not a test on unseen attacks.

I also tried a higher decision threshold (0.68). It improved real-speech recognition on ASVspoof dev, but on FoR testing the model then found only 16.88% of fake recordings, so I kept 0.50.

### Modern synthetic voices

I tried both Random Forest models on five voices from TTSMaker and five LibriVox recordings. Both judged all real recordings correctly. Of the synthetic ones, the model trained on FoR found none and the one trained on two datasets found one. Ten files are too few to measure accuracy, but they show that the model can fail on modern voices.

The web app and the bot use the model trained only on FoR-Norm.

## Hypothesis

I think the model relies on features specific to FoR-Norm, such as recording conditions, preprocessing or the synthesis methods used, instead of properties of fake speech in general. My experiments do not show which of these matters most. Next I want to equalise loudness and silence in all datasets, test on the official ASVspoof evaluation partition, add compression and noise to the training data and see which attack types cause the most errors.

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

I made a Telegram bot for the model. Create a bot with [@BotFather](https://t.me/BotFather) and put its token in a `.env` file:

```
BOT_TOKEN=your_token
```

Then run `python bot.py`. The bot accepts voice messages and audio files up to 20 MB. It works only while the script runs on my computer.

## Reproducing the results

Download the datasets first: [FoR](https://bil.eecs.yorku.ca/datasets/), [ASVspoof 2019](https://doi.org/10.7488/ds/2555) and [LibriSpeech](https://www.openslr.org/12). The scripts contain local Windows paths, so change them to your own folders.

1. Run `features_for.py` to extract the FoR-Norm features.
2. In the same folder run `features_asv.py` and `features_dev.py`. They create the ASVspoof train and dev features.
3. Run `train_for.py` to train on FoR-Norm and print the results of experiment 2.
4. Run `train_mixed.py` for experiment 3 and `compare_models.py` for the model comparison.
5. Run `experiment_13mfcc.py` for experiment 1.
6. Move the model you want to use to `model/model_for.pkl`.

## Files

| File | Purpose |
|---|---|
| `app.py` | Streamlit app |
| `bot.py` | Telegram bot |
| `src/` | audio processing and prediction used by the bot |
| `features_for.py` | features for FoR-Norm |
| `features_asv.py` | features for ASVspoof train |
| `features_dev.py` | features for ASVspoof dev |
| `train_for.py` | training on FoR-Norm and evaluation |
| `train_mixed.py` | training on FoR-Norm and ASVspoof |
| `compare_models.py` | Random Forest and logistic regression compared |
| `experiment_13mfcc.py` | speaker split experiment |

## Limitations

This is a research prototype, and its answer does not prove that a recording is real or fake. I did not test it on the official ASVspoof evaluation partition. I have not measured accuracy on compressed Telegram voice messages. The test on modern synthetic voices used only ten files.

## References

[1] Todisco, M., Wang, X., Vestman, V., Sahidullah, M., Delgado, H., Nautsch, A., et al. (2019). ASVspoof 2019: Future horizons in spoofed and fake audio detection. *Proc. Interspeech 2019*, 1008–1012. https://doi.org/10.21437/Interspeech.2019-2249

[2] Panayotov, V., Chen, G., Povey, D., & Khudanpur, S. (2015). Librispeech: An ASR corpus based on public domain audio books. *ICASSP 2015*, 5206–5210. https://doi.org/10.1109/ICASSP.2015.7178964

[3] Davis, S., & Mermelstein, P. (1980). Comparison of parametric representations for monosyllabic word recognition in continuously spoken sentences. *IEEE Trans. on Acoustics, Speech, and Signal Processing*, 28(4), 357–366. https://doi.org/10.1109/TASSP.1980.1163420

[4] Breiman, L. (2001). Random forests. *Machine Learning*, 45, 5–32. https://doi.org/10.1023/A:1010933404324

[5] Reimao, R., & Tzerpos, V. (2019). FoR: A dataset for synthetic speech detection. *2019 International Conference on Speech Technology and Human-Computer Dialogue (SpeD)*. https://bil.eecs.yorku.ca/datasets/

[6] McFee, B., Raffel, C., Liang, D., Ellis, D. P. W., McVicar, M., Battenberg, E., & Nieto, O. (2015). librosa: Audio and music signal analysis in Python. *Proc. 14th Python in Science Conference*, 18–25. https://doi.org/10.25080/Majora-7b98e3ed-003

[7] Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830. https://jmlr.org/papers/v12/pedregosa11a.html
