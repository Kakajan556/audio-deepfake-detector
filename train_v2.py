"""Train and evaluate v2 deepfake detectors on 378-dim normalised features."""

import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_curve
from sklearn.utils.class_weight import compute_sample_weight

from src.audio_processing import extract_features_v2

DATA_DIR = Path("data_v2")
MODEL_DIR = Path("model")
MODEL_DIR.mkdir(exist_ok=True)
CHECK_DIR = Path("check")


def compute_eer(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute Equal Error Rate (lower is better)."""
    fpr, tpr, _ = roc_curve(y_true, y_score)
    idx = int(np.argmin(np.abs(fpr - (1.0 - tpr))))
    return float((fpr[idx] + 1.0 - tpr[idx]) / 2.0)


def load_split(x_name: str, y_name: str) -> tuple[np.ndarray, np.ndarray] | None:
    x_path, y_path = DATA_DIR / x_name, DATA_DIR / y_name
    if not x_path.exists() or not y_path.exists():
        return None
    return np.load(x_path), np.load(y_path)


def make_balanced_weights(
    y_list: list[np.ndarray],
) -> np.ndarray:
    """Balance both classes within each dataset and equalise dataset totals."""
    weights = []
    for y in y_list:
        w = compute_sample_weight("balanced", y)
        w = w * (len(y) / w.sum())
        w = w / len(y)  # each dataset gets equal total weight = 1.0
        weights.append(w)
    combined = np.concatenate(weights)
    return combined * (len(combined) / combined.sum())


def find_best_threshold(
    model,
    val_sets: list[tuple[np.ndarray, np.ndarray]],
) -> float:
    """Find threshold maximising mean balanced accuracy on validation sets."""
    scores = [(model.predict_proba(x)[:, 1], y) for x, y in val_sets]
    thresholds = np.arange(0.10, 0.91, 0.02)
    best_t, best_score = 0.50, -1.0
    for t in thresholds:
        mean_bal = float(
            np.mean([balanced_accuracy_score(y, (s >= t).astype(int)) for s, y in scores])
        )
        if mean_bal > best_score:
            best_score = mean_bal
            best_t = float(t)
    return best_t


def evaluate_split(
    name: str,
    model,
    x: np.ndarray,
    y: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    proba = model.predict_proba(x)[:, 1]
    pred = (proba >= threshold).astype(int)
    bal = float(balanced_accuracy_score(y, pred))
    macro_f1 = float(f1_score(y, pred, average="macro"))
    eer = compute_eer(y, proba)
    real_rec = float((pred[y == 0] == 0).mean())
    fake_rec = float((pred[y == 1] == 1).mean())
    print(
        f"  {name:<15} | bal_acc={bal:.4f} | macro_f1={macro_f1:.4f} "
        f"| EER={eer:.4f} | real_rec={real_rec:.3f} | fake_rec={fake_rec:.3f}"
    )
    return {
        "balanced_accuracy": round(bal, 4),
        "macro_f1": round(macro_f1, 4),
        "eer": round(eer, 4),
        "real_recall": round(real_rec, 4),
        "fake_recall": round(fake_rec, 4),
    }


def evaluate_check_folder(model, threshold: float) -> None:
    if not CHECK_DIR.exists():
        return
    files = sorted(CHECK_DIR.iterdir())
    if not files:
        return
    print("  check/ (real=LibriVox, fake=TTSMaker):")
    for f in files:
        if not f.is_file():
            continue
        x = extract_features_v2(f)
        p_fake = float(model.predict_proba(x)[0, 1])
        label = "FAKE" if p_fake >= threshold else "REAL"
        print(f"    {f.name:<38} -> p_fake={p_fake:.3f} ({label})")


def build_models():
    return {
        "RandomForest_v2": RandomForestClassifier(
            n_estimators=300,
            random_state=42,
            n_jobs=-1,
        ),
        "HistGradientBoosting_v2": HistGradientBoostingClassifier(
            max_iter=400,
            learning_rate=0.05,
            max_leaf_nodes=63,
            min_samples_leaf=30,
            l2_regularization=1.0,
            random_state=42,
        ),
    }


def main() -> None:
    for_tr = load_split("for_x_training.npy", "for_y_training.npy")
    for_va = load_split("for_x_validation.npy", "for_y_validation.npy")
    for_te = load_split("for_x_testing.npy", "for_y_testing.npy")
    la_tr = load_split("la_x_train.npy", "la_y_train.npy")
    la_dev = load_split("la_x_dev.npy", "la_y_dev.npy")
    la_eval = load_split("la_x_eval.npy", "la_y_eval.npy")

    if for_tr is None or for_va is None or for_te is None:
        raise FileNotFoundError("Missing FoR-Norm files in data_v2/. Run extract_features_v2.py first.")

    setups: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, list[tuple[np.ndarray, np.ndarray]]]] = [
        (
            "FoR_only",
            for_tr[0],
            for_tr[1],
            make_balanced_weights([for_tr[1]]),
            [for_va],
        )
    ]
    if la_tr is not None and la_dev is not None:
        setups.append(
            (
                "FoR_plus_ASVspoof",
                np.concatenate([for_tr[0], la_tr[0]]),
                np.concatenate([for_tr[1], la_tr[1]]),
                make_balanced_weights([for_tr[1], la_tr[1]]),
                [for_va, la_dev],
            )
        )

    test_sets: list[tuple[str, tuple[np.ndarray, np.ndarray]]] = [("FoR testing", for_te)]
    if la_dev is not None:
        test_sets.append(("ASVspoof dev", la_dev))
    if la_eval is not None:
        test_sets.append(("ASVspoof eval", la_eval))

    best_score = -1.0
    best_bundle: dict | None = None

    for setup_name, x_tr, y_tr, sample_w, val_sets in setups:
        for model_name, model in build_models().items():
            full_name = f"{setup_name}__{model_name}"
            print(f"\n=== {full_name} ===")
            model.fit(x_tr, y_tr, sample_weight=sample_w)

            threshold = find_best_threshold(model, val_sets)
            print(f"  Selected validation threshold: {threshold:.2f}")

            metrics = {}
            for t_name, (xt, yt) in test_sets:
                metrics[t_name] = evaluate_split(t_name, model, xt, yt, threshold)

            evaluate_check_folder(model, threshold)

            # Rank mixed models by mean balanced accuracy across test sets
            if setup_name == "FoR_plus_ASVspoof" or la_tr is None:
                score = float(np.mean([m["balanced_accuracy"] for m in metrics.values()]))
                if score > best_score:
                    best_score = score
                    best_bundle = {
                        "name": full_name,
                        "model": model,
                        "threshold": threshold,
                        "metrics": metrics,
                    }

    if best_bundle is not None:
        out_model = MODEL_DIR / "model_v2.pkl"
        joblib.dump(best_bundle["model"], out_model, compress=3)
        meta = {
            "name": best_bundle["name"],
            "threshold": best_bundle["threshold"],
            "metrics": best_bundle["metrics"],
        }
        (MODEL_DIR / "model_v2_meta.json").write_text(
            json.dumps(meta, indent=2), encoding="utf-8"
        )
        print(f"\nSaved best model: {best_bundle['name']} -> {out_model}")
        print(f"Saved metadata -> {MODEL_DIR / 'model_v2_meta.json'}")


if __name__ == "__main__":
    main()