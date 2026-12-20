# Audio Deepfake Detector

**[Web app](https://audio-deepfake-detector-nd3wkwx5muxc4eh4lyhiws.streamlit.app/)**

## Introduction

Recent advances in text-to-speech (TTS) and voice-conversion technologies have made it possible to generate artificial speech that can closely resemble recordings of real people. These systems are useful in accessibility tools, content production and human-computer interaction. However, realistic synthetic voices can also be misused in situations where the authenticity of a recording matters, including impersonation, fraud and the spread of misleading information. This creates a practical challenge: determining whether an audio recording contains genuine human speech or speech generated or manipulated by an artificial system.

Audio deepfake detection is a machine-learning task in which a model analyses characteristics of a recording and predicts whether it is bona fide or spoofed. Unlike text-based classification, the input is a signal that changes over time. A detector therefore needs to represent relevant acoustic information in a form that a machine-learning algorithm can process. In this project, I use signal-processing techniques to extract numerical features from audio and train classifiers to distinguish real speech from synthetic speech.

One of the main challenges I investigate is **generalisation**. A model may perform well on recordings that resemble its training data but make more errors when it encounters different speakers, datasets, recording conditions or speech-generation systems. This means that a high score on one test split does not necessarily indicate that a detector will work reliably on unfamiliar audio. To study this problem, I experimented with the FoR-Norm and ASVspoof 2019 LA datasets, and used LibriSpeech as a source of genuine speech in earlier experiments. I compared results across different evaluation partitions rather than relying on a single accuracy score.

The project developed through several experiments. I initially used MFCC-based features with a Random Forest classifier and later compared this approach with Logistic Regression. These baseline experiments helped identify weaknesses in cross-dataset performance and showed that changing the training data or classifier alone did not fully address the problem. I then revised the feature-extraction pipeline and moved to **HistGradientBoostingClassifier**, which is the model used in the current version of the application. The updated pipeline combines MFCC, LFCC and additional spectral descriptors to represent different aspects of each recording.

The aim of the project is to build and evaluate an accessible prototype for audio deepfake detection while documenting both its improvements and its limitations. The model is not intended to provide forensic proof that a recording is genuine or fake. Instead, it produces a prediction that can be used for preliminary analysis and experimentation. Its performance must be interpreted in the context of the datasets and evaluation conditions used, especially because the results on development data and on an official evaluation partition can differ.

The current system is available through a [Streamlit web application](https://audio-deepfake-detector-nd3wkwx5muxc4eh4lyhiws.streamlit.app/) and a Telegram bot. These interfaces make it possible to submit audio recordings and receive a model prediction without running the training pipeline manually. The sections below describe the current model, the experiments that led to it, the evaluation results and the limitations that remain.

## Current model

### Classifier

The current detector uses `HistGradientBoostingClassifier`. It replaced the earlier Random Forest model after experiments showed that changing the training data and feature representation, together with testing a different classifier, produced better results.

HistGradientBoostingClassifier is a gradient-boosting model based on decision trees. Unlike the earlier Random Forest, which combines many independently trained trees, it builds trees sequentially, with each stage learning to reduce errors made by the previous stages.

### Audio features

The current feature-extraction pipeline produces **378 features per recording**. It combines several types of audio descriptors, including:

- MFCC features;
- LFCC features;
- spectral characteristics;
- voice-related and statistical descriptors.

The audio-processing pipeline also includes preprocessing steps such as silence handling and RMS-based loudness normalisation. The same feature-extraction procedure must be used during training and inference.

Earlier experiments used 160 features based on 40 MFCC coefficients and their first-order deltas, with mean and standard deviation statistics. Those experiments are retained below as part of the project's development history; they do not describe the current feature pipeline.

## Datasets

The project experiments use three public datasets:

- **FoR-Norm** — real and synthetic speech.
- **ASVspoof 2019 LA** — bona fide and spoofed speech.
- **LibriSpeech** — real speech used in the earlier experiments.

The datasets have different recording conditions and class distributions. This makes cross-dataset evaluation useful for checking whether a model has learned general characteristics of synthetic speech or dataset-specific patterns.

## Experiments and results

### Earlier experiments: MFCC features and baseline models

The first experiments used MFCC-based features and Random Forest with 300 trees. Logistic Regression was also tested as a comparison.

| Training data | Model | FoR testing: balanced accuracy / EER | ASVspoof dev: balanced accuracy / EER |
|---|---|---:|---:|
| FoR | Random Forest | 80.75% / 19.01% | 52.41% / 42.26% |
| FoR | Logistic Regression | 71.18% / 29.09% | 52.80% / 33.44% |
| FoR + ASVspoof | Random Forest | 86.83% / 12.39% | 64.17% / 16.63% |
| FoR + ASVspoof | Logistic Regression | 76.56% / 22.66% | 68.46% / 24.03% |

Adding ASVspoof to the training data improved cross-dataset results, but the earlier models still struggled to detect synthetic speech from unfamiliar sources. Replacing Random Forest with Logistic Regression did not solve the transfer problem on its own.

### Current experiment: HistGradientBoostingClassifier

The later experiment introduced a broader feature set and HistGradientBoostingClassifier.

| Evaluation set | Balanced accuracy | EER |
|---|---:|---:|
| FoR-Norm test | 84.09% | 6.62% |
| ASVspoof 2019 LA dev | 98.86% | 1.30% |
| ASVspoof 2019 LA eval | 77.67% | 25.51% |

The results differ across evaluation sets. In particular, the lower result on the official ASVspoof evaluation partition shows that performance on the development partition does not necessarily transfer to unseen evaluation conditions.

I also tested the updated model on additional real and generated recordings from sources outside the earlier test examples. In these manual checks, the model correctly classified the recordings I tested. These checks are encouraging, but they are not a substitute for a larger, documented evaluation with a fixed test set and reported class-specific metrics.

### Interpreting the metrics

Accuracy alone can be misleading when the number of real and fake recordings is different. I therefore use:

- **Balanced accuracy** — the average recall across the two classes.
- **EER (Equal Error Rate)** — the error rate at the threshold where the false acceptance and false rejection rates are equal. Lower is better.

The model's `predict_proba` outputs are scores from the classifier. Unless probability calibration is performed and evaluated, a score such as 0.99 should not be interpreted as a verified 99% chance that a recording is fake.

## Limitations

This project is a research prototype. Its prediction does not prove that a recording is genuine or synthetic.

- Performance varies across datasets and evaluation partitions.
- The ASVspoof development result is much stronger than the result on the official evaluation partition.
- Manual checks on additional recordings are limited in size and should not be treated as a formal benchmark.
- More testing is needed across independent TTS systems, languages, codecs, background noise and recording conditions.
- The classifier's probability scores have not been established as calibrated probabilities.

## Quick start

```bash
git clone https://github.com/Kakajan556/audio-deepfake-detector.git
cd audio-deepfake-detector
python -m venv .venv
.venv\\Scripts\\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The web app accepts WAV, FLAC and MP3 files.

### Telegram bot

The project also includes a Telegram bot. Create a bot with [@BotFather](https://t.me/BotFather) and put its token in a `.env` file:

```
BOT_TOKEN=your_token
```

Then run `python bot.py`. The bot accepts voice messages and audio files up to 20 MB. It works only while the script runs on my computer.

## Reproducing the earlier experiments

Download the datasets first: [FoR](https://bil.eecs.yorku.ca/datasets/), [ASVspoof 2019](https://doi.org/10.7488/ds/2555) and [LibriSpeech](https://www.openslr.org/12). Some experiment scripts contain local paths, so change them to match your folders.

The earlier MFCC and baseline-model experiments are retained in the repository for comparison. Check the individual scripts for the exact inputs and outputs of each experiment.

## References

[1] Todisco, M., Wang, X., Vestman, V., Sahidullah, M., Delgado, H., Nautsch, A., et al. (2019). ASVspoof 2019: Future horizons in spoofed and fake audio detection. *Proc. Interspeech 2019*, 1008–1012. https://doi.org/10.21437/Interspeech.2019-2249

[2] Panayotov, V., Chen, G., Povey, D., & Khudanpur, S. (2015). Librispeech: An ASR corpus based on public domain audio books. *ICASSP 2015*, 5206–5210. https://doi.org/10.1109/ICASSP.2015.7178964

[3] Davis, S., & Mermelstein, P. (1980). Comparison of parametric representations for monosyllabic word recognition in continuously spoken sentences. *IEEE Trans. on Acoustics, Speech, and Signal Processing*, 28(4), 357–366. https://doi.org/10.1109/TASSP.1980.1163420

[4] Breiman, L. (2001). Random forests. *Machine Learning*, 45, 5–32. https://doi.org/10.1023/A:1010933404324

[5] Reimao, R., & Tzerpos, V. (2019). FoR: A dataset for synthetic speech detection. *2019 International Conference on Speech Technology and Human-Computer Dialogue (SpeD)*. https://bil.eecs.yorku.ca/datasets/

[6] McFee, B., Raffel, C., Liang, D., Ellis, D. P. W., McVicar, M., Battenberg, E., & Nieto, O. (2015). librosa: Audio and music signal analysis in Python. *Proc. 14th Python in Science Conference*, 18–25. https://doi.org/10.25080/Majora-7b98e3ed-003

[7] Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830. https://jmlr.org/papers/v12/pedregosa11a.html
