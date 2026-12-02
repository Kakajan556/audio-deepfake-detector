import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (classification_report, balanced_accuracy_score,
                             confusion_matrix)

Xtr, Ytr = np.load('for_x_training.npy'), np.load('for_y_training.npy')
Xva, Yva = np.load('for_x_validation.npy'), np.load('for_y_validation.npy')
Xte, Yte = np.load('for_x_testing.npy'), np.load('for_y_testing.npy')

model = RandomForestClassifier(n_estimators=300, class_weight='balanced',
                               random_state=42, n_jobs=-1)
model.fit(Xtr, Ytr)

for name, X, Y in [('validation', Xva, Yva), ('testing', Xte, Yte)]:
    pred = model.predict(X)
    print(f'\n=== {name} ===')
    print(classification_report(Y, pred, target_names=['real', 'fake']))
    print('balanced accuracy:', round(balanced_accuracy_score(Y, pred), 3))
    print(confusion_matrix(Y, pred))

# Проверка на другом датасете: только ASVspoof, без LibriSpeech
xa = np.load('x_data.npy')
xa = xa.reshape(len(xa), -1)
ya = np.load('Y_data.npy')
sp = np.load('speakers.npy').astype(str)
mask = np.char.startswith(sp, 'LA_')
pred = model.predict(xa[mask])
print('\n=== ASVspoof (модель, обученная на FoR) ===')
print(classification_report(ya[mask], pred, target_names=['real', 'fake']))
print('balanced accuracy:', round(balanced_accuracy_score(ya[mask], pred), 3))
print(confusion_matrix(ya[mask], pred))

joblib.dump(model, 'model_for.pkl')