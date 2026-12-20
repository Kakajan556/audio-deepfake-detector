"""Extract v2 acoustic features (378-dim) for FoR-Norm and ASVspoof 2019 LA."""

from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.audio_processing import extract_features_v2

FOR_ROOT = Path(r"C:\datasets\for-norm")
LA_ROOT = Path(r"C:\datasets\LA")
OUT_DIR = Path("data_v2")
OUT_DIR.mkdir(exist_ok=True)

LA_LABELS = {"bonafide": 0, "spoof": 1}


def extract_for_split(split: str) -> None:
    """Extract v2 features for a FoR-Norm split (training/validation/testing)."""
    out_x = OUT_DIR / f"for_x_{split}.npy"
    out_y = OUT_DIR / f"for_y_{split}.npy"
    if out_x.exists() and out_y.exists():
        print(f"[FoR {split}] already exists, skipping.")
        return

    split_dir = FOR_ROOT / split
    if not split_dir.exists():
        print(f"[FoR {split}] folder not found: {split_dir}")
        return

    files = []
    for ext in ("wav", "flac", "mp3"):
        files.extend(split_dir.rglob(f"*.{ext}"))
    files = [f for f in files if f.parent.name.lower() in ("real", "fake")]
    print(f"[FoR {split}] found {len(files)} files")

    features, labels, errors = [], [], []
    for file_path in tqdm(files, desc=f"FoR {split}", mininterval=3):
        label = 0 if file_path.parent.name.lower() == "real" else 1
        try:
            features.append(extract_features_v2(file_path)[0])
            labels.append(label)
        except Exception as exc:
            errors.append(f"{file_path}: {exc}")

    np.save(out_x, np.asarray(features, dtype=np.float32))
    np.save(out_y, np.asarray(labels, dtype=np.int64))
    if errors:
        (OUT_DIR / f"errors_for_{split}.txt").write_text(
            "\n".join(errors), encoding="utf-8"
        )
    print(f"[FoR {split}] saved {len(features)} samples, errors: {len(errors)}")


def extract_asvspoof_split(split: str, protocol_name: str) -> None:
    """Extract v2 features for an ASVspoof 2019 LA split (train/dev/eval)."""
    out_x = OUT_DIR / f"la_x_{split}.npy"
    out_y = OUT_DIR / f"la_y_{split}.npy"
    out_sp = OUT_DIR / f"la_speakers_{split}.npy"
    if out_x.exists() and out_y.exists() and out_sp.exists():
        print(f"[ASVspoof {split}] already exists, skipping.")
        return

    audio_dir = LA_ROOT / f"ASVspoof2019_LA_{split}" / "flac"
    protocol_path = LA_ROOT / "ASVspoof2019_LA_cm_protocols" / protocol_name
    if not audio_dir.exists() or not protocol_path.exists():
        print(f"[ASVspoof {split}] not found, skipping ({protocol_path}).")
        return

    protocol = pd.read_csv(
        protocol_path,
        sep=" ",
        header=None,
        names=["speaker_id", "file_id", "system_id", "empty", "label"],
    ).drop_duplicates(subset="file_id")

    features, labels, speakers, errors = [], [], [], []
    for row in tqdm(protocol.itertuples(), total=len(protocol), desc=f"LA {split}", mininterval=3):
        if row.label not in LA_LABELS:
            continue
        file_path = audio_dir / f"{row.file_id}.flac"
        try:
            features.append(extract_features_v2(file_path)[0])
            labels.append(LA_LABELS[row.label])
            speakers.append(row.speaker_id)
        except Exception as exc:
            errors.append(f"{file_path}: {exc}")

    np.save(out_x, np.asarray(features, dtype=np.float32))
    np.save(out_y, np.asarray(labels, dtype=np.int64))
    np.save(out_sp, np.asarray(speakers))
    if errors:
        (OUT_DIR / f"errors_la_{split}.txt").write_text(
            "\n".join(errors), encoding="utf-8"
        )
    print(f"[ASVspoof {split}] saved {len(features)} samples, errors: {len(errors)}")


def main() -> None:
    for split in ("training", "validation", "testing"):
        extract_for_split(split)

    la_splits = [
        ("train", "ASVspoof2019.LA.cm.train.trn.txt"),
        ("dev", "ASVspoof2019.LA.cm.dev.trl.txt"),
        ("eval", "ASVspoof2019.LA.cm.eval.trl.txt"),
    ]
    for split, protocol_name in la_splits:
        extract_asvspoof_split(split, protocol_name)


if __name__ == "__main__":
    main()
