"""Train Raman classifiers on data/train.csv, evaluate on data/test.csv.

Outputs:
  models/raman_model.joblib     best pipeline + centroids for unknown detection
  results/cv_scores.csv         cross-validation scores of candidate models
  results/test_predictions.csv  per-scan predictions on the test file
  results/confusion_matrix.png
"""
import os

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from preprocess import RamanPreprocessor, load_spectra

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SEED = 0


def split_xy(df):
    cols = [c for c in df.columns if c.startswith("Intensity_")]
    return df[cols].to_numpy(dtype=float), df["label"].to_numpy()


def class_centroids(Xp, y):
    classes = np.unique(y)
    c = np.array([Xp[y == k].mean(axis=0) for k in classes])
    return classes, c / np.linalg.norm(c, axis=1, keepdims=True)


_, shift = load_spectra()
train = pd.read_csv("data/train.csv", index_col="Test_No")
test = pd.read_csv("data/test.csv", index_col="Test_No")
X_train, y_train = split_xy(train)
X_test, y_test = split_xy(test)

prep = RamanPreprocessor(shift)
Xp_train = prep.transform(X_train)
Xp_test = prep.transform(X_test)

candidates = {
    "pca_svm": Pipeline([("pca", PCA(n_components=15, random_state=SEED)),
                         ("clf", SVC(kernel="rbf", C=10, gamma="scale", probability=True,
                                     random_state=SEED))]),
    "logreg": LogisticRegression(C=10, max_iter=5000),
    "knn_cosine": KNeighborsClassifier(n_neighbors=3, metric="cosine"),
    "random_forest": RandomForestClassifier(n_estimators=300, random_state=SEED),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
scores = {name: cross_val_score(m, Xp_train, y_train, cv=cv) for name, m in candidates.items()}
cv_table = pd.DataFrame({n: {"cv_mean": s.mean(), "cv_std": s.std()} for n, s in scores.items()}).T
cv_table["test_acc"] = [accuracy_score(y_test, m.fit(Xp_train, y_train).predict(Xp_test))
                        for m in candidates.values()]
print("Model comparison (CV on train, accuracy on held-out test):")
print(cv_table.round(3).to_string())

best_name = cv_table["cv_mean"].idxmax()  # selected on CV only, not on test
best = candidates[best_name].fit(Xp_train, y_train)
print(f"\nSelected model: {best_name}")

# Unknown detection: a spectrum whose best cosine similarity to any class
# centroid falls below what was seen in training is reported as "Unknown".
classes, centroids = class_centroids(Xp_train, y_train)
train_sim = (Xp_train @ centroids.T).max(axis=1)
sim_threshold = float(np.percentile(train_sim, 1) - 0.05)

pred = best.predict(Xp_test)
proba = best.predict_proba(Xp_test).max(axis=1)
sim = (Xp_test @ centroids.T).max(axis=1)
final = np.where(sim < sim_threshold, "Unknown", pred)

print(f"\nTest accuracy: {accuracy_score(y_test, final):.3f} ({len(y_test)} scans)")
print(classification_report(y_test, final, zero_division=0))

os.makedirs("results", exist_ok=True)
os.makedirs("models", exist_ok=True)
cv_table.to_csv("results/cv_scores.csv")
pd.DataFrame({"Test_No": test.index, "true_label": y_test, "predicted": final,
              "confidence": proba.round(3), "centroid_similarity": sim.round(3),
              "correct": y_test == final}).to_csv("results/test_predictions.csv", index=False)

fig, ax = plt.subplots(figsize=(6, 5))
ConfusionMatrixDisplay.from_predictions(y_test, final, ax=ax, colorbar=False, cmap="Blues")
ax.set_title(f"Test set - {best_name}")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.savefig("results/confusion_matrix.png", dpi=120)

# Refit on train only; test stays untouched for honest reporting.
joblib.dump({"pipeline": Pipeline([("prep", prep), ("model", best)]),
             "classes": classes, "centroids": centroids,
             "sim_threshold": sim_threshold, "model_name": best_name},
            "models/raman_model.joblib")
print("Saved models/raman_model.joblib")
