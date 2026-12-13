from pathlib import Path
import librosa
import numpy as np
import pandas as pd
from tqdm import tqdm

LA_DIR = Path(r"C:\datasets\LA")
AUDIO_DIR = LA_DIR / "ASVspoof2019_LA_train" / "flac"
PROTOCOL = (LA_DIR / "ASVspoof2019_LA_cm_protocols"
            / "ASVspoof2019.LA.cm.train.trn.txt")

LABELS = {"bonafide": 0, "spoof": 1}

protocol = pd.read_csv(PROTOCOL, sep=" ", header=None, names=["speaker_id", "file_id", "system_id", "empty", "label"])
protocol = protocol.drop_duplicates(subset="file_id")

features, labels, speakers = [], [], []

for row in tqdm(protocol.itertuples(), total=len(protocol)):
    if row.label not in LABELS:
        continue
    path = AUDIO_DIR / f"{row.file_id}.flac"
    try:
        y, sr = librosa.load(path, sr=16000)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
        delta = librosa.feature.delta(mfcc)
        features.append(np.concatenate([
            mfcc.mean(axis=1), mfcc.std(axis=1),
            delta.mean(axis=1), delta.std(axis=1),
        ]))
        labels.append(LABELS[row.label])
        speakers.append(row.speaker_id)
    except Exception as error:
        print(f"Could not read {path}: {error}")

np.save("x_data.npy", np.array(features))
np.save("Y_data.npy", np.array(labels))
np.save("speakers.npy", np.array(speakers))
print(f"Processed {len(features)} files")
