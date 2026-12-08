# Audio Deepfake Detector

An audio classification project that uses machine learning to distinguish between **bonafide (genuine) speech** and **spoofed or AI-generated speech**.

The project combines audio feature extraction with a Random Forest classifier and provides a simple web interface built with Streamlit. Users can upload an audio file and receive a prediction from the trained model.

> **Note:** This is an experimental research prototype. Its predictions should not be treated as proof that an audio recording is genuine or fake.

## Table of Contents

- [Project Overview](#project-overview)
- [How It Works](#how-it-works)
- [Technologies](#technologies)
- [Features](#features)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Run Locally](#run-locally)
- [Using the Application](#using-the-application)
- [Model and Feature Extraction](#model-and-feature-extraction)
- [Research and Evaluation](#research-and-evaluation)
- [Limitations](#limitations)
- [Future Improvements](#future-improvements)
- [Author](#author)

## Project Overview

Synthetic speech and audio manipulation technologies are becoming increasingly accessible. This project explores how machine learning can be used to identify differences between genuine and spoofed speech recordings.

The detector extracts numerical features from an audio recording and passes them to a trained **Random Forest** model. The application displays the model's predicted class and its output scores.

The project was developed as an independent machine learning and audio-processing research project.

## How It Works

The application follows this general pipeline:

1. **Audio upload** — the user uploads an audio recording.
2. **Audio preprocessing** — the recording is loaded, converted to mono where necessary, and resampled to 16 kHz.
3. **Feature extraction** — the system calculates Mel-Frequency Cepstral Coefficients (MFCCs) and first-order Delta features.
4. **Feature aggregation** — temporal means and standard deviations are calculated to create a fixed-length feature vector.
5. **Classification** — the feature vector is passed to a trained Random Forest classifier.
6. **Prediction** — the application displays the predicted class and model output scores.

## Technologies

- **Python** — main programming language
- **Librosa** — audio loading and feature extraction
- **NumPy** — numerical operations
- **Pandas** — data handling
- **scikit-learn** — machine learning model and evaluation
- **Joblib** — model serialization
- **SoundFile** — audio file support
- **Streamlit** — web application interface

## Features

- Upload audio recordings through a web interface.
- Process audio at a consistent sample rate of 16 kHz.
- Extract MFCC and Delta-based features.
- Classify recordings into bonafide or spoof classes.
- Display the model's prediction and output scores.
- Run the application locally or access the deployed demo.

## Project Structure

The repository may contain the following main files and directories:

```text
audio-deepfake-detector/
├── app.py                  # Streamlit application
├── features_for.py         # Audio feature extraction
├── train_for.py            # Model training script
├── requirements.txt        # Python dependencies
├── model/
│   └── model_for.pkl       # Trained model (if included)
├── .gitignore
└── README.md
```

The exact contents of the `model/` directory may vary depending on how the model is stored in the repository. If the trained model is not included, follow the project-specific instructions for obtaining it before launching the application.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/Kakajan556/audio-deepfake-detector.git
cd audio-deepfake-detector
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv .venv
```

Activate it:

**Windows**
```bash
.venv\Scripts\activate
```

**macOS / Linux**
```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

Use a Python version compatible with the dependency versions in `requirements.txt`.

## Run Locally

Start the Streamlit application:

```bash
streamlit run app.py
```

Streamlit will provide a local URL in the terminal. Open that URL in your browser to use the detector.

## Using the Application

1. Open the Streamlit application.
2. Upload a supported audio file.
3. Wait for the audio processing and prediction to finish.
4. Review the predicted class and the scores displayed by the application.

The application currently supports **WAV, FLAC, and MP3** uploads.

## Model and Feature Extraction

The deployed application uses a Random Forest classifier.

The feature extraction pipeline is based on:

- 40 MFCC coefficients;
- first-order Delta features calculated from the MFCC matrix;
- temporal mean and standard deviation for both feature matrices.

This produces a **160-dimensional feature vector**:

```text
40 MFCC means
+ 40 MFCC standard deviations
+ 40 Delta means
+ 40 Delta standard deviations
= 160 features
```

The application must use the same feature extraction procedure and feature order that were used when training the model. Changing the preprocessing or feature configuration without retraining and validating the model can lead to incorrect predictions.

The model's output scores are classifier scores. Unless probability calibration has been evaluated, they should not be interpreted as calibrated probabilities of an audio recording being fake or genuine.

## Research and Evaluation

The project is also being developed as a research study. The experiments investigate audio feature representations, Random Forest classification, and the ability of a model to generalize across different datasets.

An important part of this work is evaluating performance on data that is separate from the training data. Cross-dataset evaluation is particularly useful because audio recordings from different datasets can have different recording and processing characteristics.

Reported metrics should always be accompanied by the dataset, data split, class distribution, and evaluation procedure used to obtain them. Results from different experiments should not be directly compared when their datasets or protocols differ.

## Limitations

- The system is a research prototype, not a certified forensic tool.
- Performance may vary across datasets, speakers, recording devices, codecs, and audio conditions.
- A prediction can be incorrect; the result should not be used as the only basis for important decisions.
- Classifier output scores are not necessarily calibrated probabilities.
- Generalization to unseen datasets and real-world recordings requires further evaluation.

## Future Improvements

Potential directions for further development include:

- speaker-independent evaluation;
- more extensive cross-dataset testing;
- comparison of different audio feature configurations;
- comparison with other machine learning classifiers;
- robustness testing under different recording conditions;
- evaluation with additional metrics such as ROC-AUC, PR-AUC, and Equal Error Rate (EER).

## Author

**Kakajan**

GitHub: [@Kakajan556](https://github.com/Kakajan556)

---

If you find this project interesting, feel free to explore the repository.
