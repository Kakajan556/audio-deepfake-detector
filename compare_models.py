import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def eer(y, score):
    fpr, tpr, _ = roc_curve(y, score)
    i = np.argmin(np.abs(fpr - (1 - tpr)))
    return (fpr[i] + 1 - tpr[i]) / 2


def models():
    return {
        'RandomForest': RandomForestClassifier(
            n_estimators=300, class_weight='balanced',
            random_state=42, n_jobs=-1),
        'LogisticRegression': make_pipeline(
            StandardScaler(),
            LogisticRegression(class_weight='balanced', max_iter=2000)),
    }


x_for, y_for = np.load('for_x_training.npy'), np.load('for_y_training.npy')
x_asv, y_asv = np.load('x_data.npy'), np.load('Y_data.npy')

setups = {
    'обучение: FoR': (x_for, y_for),
    'обучение: FoR + ASVspoof': (np.concatenate([x_for, x_asv]),
                                 np.concatenate([y_for, y_asv])),
}
tests = {
    'FoR testing': (np.load('for_x_testing.npy'), np.load('for_y_testing.npy')),
    'ASVspoof dev': (np.load('x_dev.npy'), np.load('Y_dev.npy')),
}

for setup, (x, y) in setups.items():
    for model_name, model in models().items():
        model.fit(x, y)
        print(f'\n=== {setup} | {model_name} ===')
        for test_name, (xt, yt) in tests.items():
            pred = model.predict(xt)
            score = model.predict_proba(xt)[:, 1]
            print(f'{test_name}: balanced accuracy '
                  f'{balanced_accuracy_score(yt, pred):.4f}, '
                  f'EER {eer(yt, score):.4f}')