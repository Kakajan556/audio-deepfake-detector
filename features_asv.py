import librosa
from librosa import feature
import os
import pandas as pd
import numpy as np
import soundfile as sf
from librosa.feature import delta
from tqdm import tqdm

audio_dir = r"C:\Users\USER\Desktop\datasets\LA\ASVspoof2019_LA_train\flac"
protocal_path = r"C:\Users\USER\Desktop\datasets\LA\ASVspoof2019_LA_cm_protocols\ASVspoof2019.LA.cm.train.trn.txt"

df_protocal = pd.read_csv(protocal_path, sep=' ', header=None)
df_protocal.columns = ['speaker_id', 'file_id', 'system_id', 'empty', 'label']
df_protocal = df_protocal.drop_duplicates(subset='file_id')
df_subset = df_protocal

features_list = []
labels_list = []
speaker_list = []
print('Начинаем обработку файлов...')

for index, row in tqdm(df_subset.iterrows(), total=len(df_subset)):
    file_name = row['file_id'] + '.flac'
    file_path = os.path.join(audio_dir, file_name)
    if row['label'] == 'bonafide':
        label = 0
    elif row['label'] == 'spoof':
        label = 1
    else:
        continue
    try:
        y, sr = librosa.load(file_path, sr=16000)

        mfccs = feature.mfcc(y=y, sr=sr, n_mfcc=40)
        delta = feature.delta(mfccs)
        mfccs_mean = np.concatenate([
            mfccs.mean(axis=1), mfccs.std(axis=1),
            delta.mean(axis=1), delta.std(axis=1)
        ])
        features_list.append(mfccs_mean)
        labels_list.append(label)
        speaker_list.append(row['speaker_id'])
    except Exception as e:
        print(f'Не удалось прочитать файл {file_path}: {e}')


x = np.array(features_list)
Y = np.array(labels_list)
speakers = np.array(speaker_list)

np.save('x_data.npy', x)
np.save('Y_data.npy', Y)
np.save('speakers.npy', speakers)
print(f"Успешно обработано файлов: {len(features_list)}")

print('Готова!')
print(f'Размер таблицы признаков (Х): {x.shape}')
print(f'Размер массива ответов (y): {Y.shape}')
