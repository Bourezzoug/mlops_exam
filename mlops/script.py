"""
script.py – Churn Classification Pipeline (Atelier 4 – MLOps)

Génère un dataset synthétique de churn, applique SMOTE pour rééquilibrer
les classes, entraîne un RandomForestClassifier, et produit :
  - data/           → features d'entraînement (X_train, X_test, y_train, y_test)
  - models/         → modèle entraîné (model.joblib)
  - metrics.txt     → accuracy, precision, recall, F1-score
  - conf_matrix.png → matrice de confusion (heatmap seaborn)
"""

import os
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")  # backend non-interactif pour CI
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)
from imblearn.over_sampling import SMOTE


# ──────────────────────────────────────────────
# 1. Génération du dataset synthétique de churn
# ──────────────────────────────────────────────
RANDOM_STATE = 42
N_SAMPLES = 5000
N_FEATURES = 20
WEIGHTS = [0.85, 0.15]  # 85 % non-churn, 15 % churn → déséquilibré

X, y = make_classification(
    n_samples=N_SAMPLES,
    n_features=N_FEATURES,
    n_informative=12,
    n_redundant=4,
    n_clusters_per_class=2,
    weights=WEIGHTS,
    flip_y=0.03,
    random_state=RANDOM_STATE,
)

feature_names = [f"feature_{i}" for i in range(N_FEATURES)]
df = pd.DataFrame(X, columns=feature_names)
df["churn"] = y

# ──────────────────────────────────────────────
# 2. Séparation train / test
# ──────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    df[feature_names], df["churn"],
    test_size=0.2,
    stratify=df["churn"],
    random_state=RANDOM_STATE,
)

# ──────────────────────────────────────────────
# 3. Rééquilibrage avec SMOTE
# ──────────────────────────────────────────────
smote = SMOTE(random_state=RANDOM_STATE)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

print(f"Avant SMOTE  : {dict(zip(*np.unique(y_train, return_counts=True)))}")
print(f"Après SMOTE  : {dict(zip(*np.unique(y_train_res, return_counts=True)))}")

# ──────────────────────────────────────────────
# 4. Entraînement du modèle
# ──────────────────────────────────────────────
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=12,
    random_state=RANDOM_STATE,
    n_jobs=-1,
)
model.fit(X_train_res, y_train_res)

# ──────────────────────────────────────────────
# 5. Évaluation
# ──────────────────────────────────────────────
y_pred = model.predict(X_test)

accuracy  = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall    = recall_score(y_test, y_pred)
f1        = f1_score(y_test, y_pred)

print(f"\nAccuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")

# ──────────────────────────────────────────────
# 6. Sauvegarde des artefacts
# ──────────────────────────────────────────────
os.makedirs("data", exist_ok=True)
os.makedirs("models", exist_ok=True)

# Données
X_train.to_csv("data/X_train.csv", index=False)
X_test.to_csv("data/X_test.csv", index=False)
pd.Series(y_train, name="churn").to_csv("data/y_train.csv", index=False)
pd.Series(y_test, name="churn").to_csv("data/y_test.csv", index=False)

# Modèle
joblib.dump(model, "models/model.joblib")

# Métriques (texte brut)
with open("metrics.txt", "w") as f:
    f.write(f"Accuracy:  {accuracy:.4f}\n")
    f.write(f"Precision: {precision:.4f}\n")
    f.write(f"Recall:    {recall:.4f}\n")
    f.write(f"F1 Score:  {f1:.4f}\n")

# Matrice de confusion (image)
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Non-Churn", "Churn"],
            yticklabels=["Non-Churn", "Churn"])
plt.title("Matrice de Confusion")
plt.ylabel("Classe Réelle")
plt.xlabel("Classe Prédite")
plt.tight_layout()
plt.savefig("conf_matrix.png", dpi=150)
plt.close()

print("\n✅ Artefacts générés :")
print("   - data/X_train.csv, data/X_test.csv, data/y_train.csv, data/y_test.csv")
print("   - models/model.joblib")
print("   - metrics.txt")
print("   - conf_matrix.png")
