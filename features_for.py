import os, glob
import numpy as np
import librosa
from tqdm import tqdm

ROOT = r"C:\datasets\for-norm"
OUT = r"C:\Users\USER\PycharmProjects\PythonProject"
LIMIT = None

def extract(path):
    y, sr = librosa.load(path, sr=16000)
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
    delta = librosa.feature.delta(mfccs)
    return np.concatenate([
        mfccs.mean(axis=1), mfccs.std(axis=1),
        delta.mean(axis=1), delta.std(axis=1)
    ])

def main():
    tag = '_test' if LIMIT else ''
    print('Сохраняю в:', OUT, flush=True)
    for split in ['training', 'validation', 'testing']:
        out_x = os.path.join(OUT, f'for_x_{split}{tag}.npy')
        out_y = os.path.join(OUT, f'for_y_{split}{tag}.npy')
        if os.path.exists(out_x):
            print(split, 'уже посчитан, пропускаю', flush=True)
            continue

        files = []
        for ext in ('wav', 'flac', 'mp3'):
            files += glob.glob(os.path.join(ROOT, split, '**', f'*.{ext}'), recursive=True)
        files = [f for f in files
                 if os.path.basename(os.path.dirname(f)).lower() in ('real', 'fake')]
        print(split, 'найдено файлов:', len(files), flush=True)

        if LIMIT:
            np.random.default_rng(0).shuffle(files)
            files = files[:LIMIT]

        X, Y, errors = [], [], []
        for f in tqdm(files, desc=split, mininterval=5):
            label = 0 if os.path.basename(os.path.dirname(f)).lower() == 'real' else 1
            try:
                X.append(extract(f))
                Y.append(label)
            except Exception as e:
                errors.append(f'{f}: {e}')

        print('Сохраняю...', flush=True)
        X, Y = np.array(X), np.array(Y)
        np.save(out_x, X)
        np.save(out_y, Y)
        with open(os.path.join(OUT, f'errors_{split}{tag}.txt'), 'w', encoding='utf-8') as fh:
            fh.write('\n'.join(errors))
        print(f'{split}: {X.shape}, real {(Y == 0).sum()}, fake {(Y == 1).sum()}, '
              f'ошибок {len(errors)}', flush=True)

if __name__ == '__main__':
    main()