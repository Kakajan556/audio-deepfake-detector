
import os
import numpy as np
import pandas as pd
import librosa

from pathlib import Path
from tqdm import tqdm

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedGroupKFold
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)


ASV_AUDIO = Path(
    r"C:\datasets\LA\ASVspoof2019_LA_train\flac"
)

ASV_PROTOCOL = Path(
    r"C:\datasets\LA\ASVspoof2019_LA_cm_protocols"
    r"\ASVspoof2019.LA.cm.train.trn.txt"
)

LIBRI_AUDIO = Path(
    r"C:\datasets\LibriSpeech\dev-clean"
)

OUTPUT_DIR = Path(r"C:\datasets\experiment_13mfcc")
OUTPUT_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42


def create_dataset():

    records = []

    print("\nЧитаем протокол ASVspoof...")

    protocol = pd.read_csv(
        ASV_PROTOCOL,
        sep=r"\s+",
        header=None
    )

    protocol.columns = [
        "speaker_id",
        "file_id",
        "system_id",
        "empty",
        "label"
    ]

    for _, row in protocol.iterrows():

        if row["label"] == "bonafide":
            label = 0
        elif row["label"] == "spoof":
            label = 1
        else:
            continue

        file_path = ASV_AUDIO / (row["file_id"] + ".flac")

        if not file_path.exists():
            continue

        records.append({
            "path": str(file_path),
            "source": "ASVspoof",
            "speaker": "ASV_" + str(row["speaker_id"]),
            "label": label
        })

    print("Читаем LibriSpeech...")

    libri_files = list(LIBRI_AUDIO.rglob("*.flac"))

    for file_path in libri_files:

        speaker_id = file_path.parts[-3]

        records.append({
            "path": str(file_path),
            "source": "LibriSpeech",
            "speaker": "LIBRI_" + str(speaker_id),
            "label": 0
        })

    df = pd.DataFrame(records)

    print("\nРазмер собранного датасета:", len(df))
    print("\nРаспределение классов:")
    print(df["label"].value_counts())

    print("\nРаспределение по источникам:")
    print(pd.crosstab(df["source"], df["label"]))

    df.to_csv(
        OUTPUT_DIR / "dataset_manifest.csv",
        index=False
    )

    return df


def extract_features(df):

    features = []
    valid_records = []

    print("\nИзвлекаем 13 MFCC из аудиозаписей...")

    for _, row in tqdm(df.iterrows(), total=len(df)):

        try:
            y, sr = librosa.load(
                row["path"],
                sr=16000
            )

            mfccs = librosa.feature.mfcc(
                y=y,
                sr=sr,
                n_mfcc=13
            )

            mfcc_mean = mfccs.mean(axis=1)

            features.append(mfcc_mean)
            valid_records.append(row)

        except Exception as e:
            print(f"\nОшибка: {row['path']}")
            print(e)

    X = np.array(features)
    metadata = pd.DataFrame(valid_records).reset_index(drop=True)

    y = metadata["label"].to_numpy()
    groups = metadata["speaker"].to_numpy()
    sources = metadata["source"].to_numpy()

    np.savez_compressed(
        OUTPUT_DIR / "features_13mfcc.npz",
        X=X,
        y=y,
        groups=groups,
        sources=sources
    )

    metadata.to_csv(
        OUTPUT_DIR / "processed_manifest.csv",
        index=False
    )

    print("\nИзвлечение завершено.")
    print("Размер матрицы признаков:", X.shape)

    return X, y, groups, sources


def create_model():

    return RandomForestClassifier(
        n_estimators=100,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )


def evaluate_model(X, y, train_idx, test_idx, name, sources=None):

    model = create_model()

    model.fit(X[train_idx], y[train_idx])

    predictions = model.predict(X[test_idx])

    print("\n" + "=" * 55)
    print(name)
    print("=" * 55)

    print("Train:", len(train_idx))
    print("Test:", len(test_idx))

    print(
        "Accuracy:",
        round(accuracy_score(y[test_idx], predictions), 4)
    )

    print(
        "Balanced accuracy:",
        round(balanced_accuracy_score(y[test_idx], predictions), 4)
    )

    print(
        "Macro F1:",
        round(f1_score(y[test_idx], predictions, average="macro"), 4)
    )

    print("\nConfusion matrix:")
    print(confusion_matrix(y[test_idx], predictions))

    print("\nClassification report:")
    print(
        classification_report(
            y[test_idx],
            predictions,
            target_names=["bonafide", "spoof"],
            digits=4,
            zero_division=0
        )
    )

    if sources is not None:

        print("Результаты по источникам:")

        test_sources = sources[test_idx]

        for source in np.unique(test_sources):

            mask = test_sources == source

            print(
                source,
                "| recordings:", int(mask.sum()),
                "| accuracy:",
                round(
                    accuracy_score(
                        y[test_idx][mask],
                        predictions[mask]
                    ),
                    4
                )
            )

    return model


def main():

    print("Создаём объединённый датасет...")

    df = create_dataset()

    X, y, groups, sources = extract_features(df)

    print("\nКоличество признаков:", X.shape[1])

    # EXPERIMENT 1: Original random split

    indices = np.arange(len(y))

    train_idx, test_idx = train_test_split(
        indices,
        test_size=0.2,
        random_state=RANDOM_STATE
    )

    evaluate_model(
        X,
        y,
        train_idx,
        test_idx,
        "EXPERIMENT 1: Random Split without Stratify",
        sources
    )

    # EXPERIMENT 2: Stratified split

    train_idx, test_idx = train_test_split(
        indices,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y
    )

    evaluate_model(
        X,
        y,
        train_idx,
        test_idx,
        "EXPERIMENT 2: Stratified Split",
        sources
    )

    # EXPERIMENT 3: Speaker-independent evaluation

    print("\n" + "=" * 55)
    print("EXPERIMENT 3: Speaker-independent Evaluation")
    print("=" * 55)

    cv = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    accuracies = []
    balanced_accuracies = []
    macro_f1_scores = []

    for fold, (train_idx, test_idx) in enumerate(
        cv.split(X, y, groups),
        start=1
    ):

        print("\nРаспределение TEST:")
        print(
            pd.crosstab(
                sources[test_idx],
                y[test_idx],
                rownames=["Source"],
                colnames=["Label"]
            )
        )

        print("\nКоличество говорящих в TEST:")
        print(len(np.unique(groups[test_idx])))

        overlap = set(groups[train_idx]) & set(groups[test_idx])

        if overlap:
            raise RuntimeError("Обнаружено пересечение говорящих!")

        model = create_model()
        model.fit(X[train_idx], y[train_idx])

        predictions = model.predict(X[test_idx])

        acc = accuracy_score(y[test_idx], predictions)
        bal = balanced_accuracy_score(y[test_idx], predictions)
        f1 = f1_score(
            y[test_idx],
            predictions,
            average="macro"
        )

        accuracies.append(acc)
        balanced_accuracies.append(bal)
        macro_f1_scores.append(f1)

        print(f"\nFold {fold}")
        print("Accuracy:", round(acc, 4))
        print("Balanced accuracy:", round(bal, 4))
        print("Macro F1:", round(f1, 4))
        print("Speaker overlap:", len(overlap))

        print("Confusion matrix:")
        print(confusion_matrix(y[test_idx], predictions))

    print("\nИТОГИ SPEAKER-INDEPENDENT EVALUATION")

    print(
        "Accuracy:",
        f"{np.mean(accuracies):.4f} ± {np.std(accuracies):.4f}"
    )

    print(
        "Balanced accuracy:",
        f"{np.mean(balanced_accuracies):.4f} ± "
        f"{np.std(balanced_accuracies):.4f}"
    )

    print(
        "Macro F1:",
        f"{np.mean(macro_f1_scores):.4f} ± "
        f"{np.std(macro_f1_scores):.4f}"
    )

    print("\nВсе эксперименты завершены.")
    print("Результаты и таблицы сохранены в:", OUTPUT_DIR)


if __name__ == "__main__":
    main()