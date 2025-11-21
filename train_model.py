import json
import os
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import joblib

DATA_DIR = "gesture_data"
OUTPUT_MODEL = "model.pkl"

gestures = []
X = []
y = []

print("Wczytywanie danych...")

for file in os.listdir(DATA_DIR):
    if file.endswith(".json"):
        gesture_name = file.replace(".json", "")
        with open(os.path.join(DATA_DIR, file)) as f:
            samples = json.load(f)

        for s in samples:
            X.append(s)
            y.append(gesture_name)

        gestures.append(gesture_name)
        print(f"Załadowano gest: {gesture_name}")

X = np.array(X)
y = np.array(y)

print("Trenowanie modelu...")
model = RandomForestClassifier(n_estimators=200)
model.fit(X, y)

joblib.dump(model, OUTPUT_MODEL)
print("Zapisano model → model.pkl")
