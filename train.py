"""Train the Raman classifier on data/train.csv and export it to ONNX.

Run make_split.py first. Outputs:
  models/raman_model.onnx        end-to-end model (raw spectrum -> chemical)
  models/model_info.json         input/output description, classes, thresholds
  results/model_comparison.csv   candidate models: CV and cross-session accuracy
  results/test_predictions.csv   per-scan predictions on data/test.csv (via ONNX)
  results/rejected_predictions.csv  what the model says about rejected scans
  results/confusion_matrix.png
"""
import os

import matplotlib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC

from export_onnx import build_onnx
from preprocess import INTENSITY_COLS, crop_range, features, load_all, sg_operator
from raman_predictor import RamanPredictor

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SEED = 0
MODEL_PATH = "models/raman_model.onnx"

_, shift = load_all()
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
rejected = pd.read_csv("data/rejected.csv")
F_train = features(train[INTENSITY_COLS].to_numpy(), shift)
F_test = features(test[INTENSITY_COLS].to_numpy(), shift)
y_train, y_test = train["label"].to_numpy(), test["label"].to_numpy()


def final_model():
    return LogisticRegression(C=10, max_iter=5000)


# Compare candidates. Cross-session accuracy (train on one measurement day,
# test on another) is the best guide to performance on new samples.
candidates = {
    "logreg": final_model,
    "linear_svm": lambda: LinearSVC(C=1, max_iter=20000),
    "knn_cosine": lambda: KNeighborsClassifier(n_neighbors=3, metric="cosine"),
    "random_forest": lambda: RandomForestClassifier(n_estimators=300, random_state=SEED),
}
good = pd.concat([train, test], ignore_index=True)
F_good, y_good = features(good[INTENSITY_COLS].to_numpy(), shift), good["label"].to_numpy()
sessions = sorted(good["session"].unique())
shared = set.intersection(*(set(good.loc[good.session == s, "label"]) for s in sessions))
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
rows = {}
for name, make in candidates.items():
    row = {"cv_mean": cross_val_score(make(), F_train, y_train, cv=cv).mean(),
           "test_acc": accuracy_score(y_test, make().fit(F_train, y_train).predict(F_test))}
    for s in sessions:
        tr = (good.session != s).to_numpy() & np.isin(y_good, list(shared))
        te = (good.session == s).to_numpy() & np.isin(y_good, list(shared))
        row[f"test_on_{s}"] = accuracy_score(y_good[te], make().fit(F_good[tr], y_good[tr]).predict(F_good[te]))
    rows[name] = row
comparison = pd.DataFrame(rows).T
print("Model comparison (cross-session columns: trained on the other session, "
      f"shared chemicals {sorted(shared)}):")
print(comparison.round(3).to_string())

# Final model. Logistic regression is linear, so the whole pipeline exports
# to plain ONNX ops; it also matched the best cross-session accuracy.
model = final_model().fit(F_train, y_train)
classes = model.classes_

# Unknown detection: cosine similarity to the predicted class's mean feature
# vector. Per-class thresholds, because some chemicals (e.g. Sodium Nitrate)
# give much weaker, noisier spectra than others. A scan less similar than
# nearly all training scans of its predicted class is reported "Unknown".
centroids = np.array([F_train[y_train == c].mean(axis=0) for c in classes])
centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)
own_sim = (F_train * centroids[np.searchsorted(classes, y_train)]).sum(axis=1)
thresholds = np.array([np.percentile(own_sim[y_train == c], 1) - 0.05 for c in classes])

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)
start, stop = crop_range(shift)
build_onnx(shift, start, stop, sg_operator(stop - start), model.coef_, model.intercept_,
           classes, centroids, thresholds, MODEL_PATH, "models/model_info.json")

# Evaluate through the exported ONNX model: exactly what the device will run.
predictor = RamanPredictor(MODEL_PATH)
onnx_test = predictor.predict(test[INTENSITY_COLS].to_numpy())
pred = np.array([r["label"] for r in onnx_test])
sk_pred = model.predict(F_test)
sk_idx = np.searchsorted(classes, sk_pred)
sk_sim = (F_test * centroids[sk_idx]).sum(axis=1)
sk_final = np.where(sk_sim < thresholds[sk_idx], "Unknown", sk_pred)
assert (pred == sk_final).all(), "ONNX and scikit-learn predictions differ"

print("\nUnknown thresholds:", dict(zip(classes, thresholds.round(3).tolist())))
print(f"Test accuracy (ONNX): {accuracy_score(y_test, pred):.3f} ({len(y_test)} scans)")
print(classification_report(y_test, pred, zero_division=0))

pd.DataFrame({"session": test.session, "Test_No": test.Test_No, "true_label": y_test,
              "predicted": pred,
              "confidence": [round(r["confidence"], 3) for r in onnx_test],
              "similarity": [round(r["similarity"], 3) for r in onnx_test],
              "correct": y_test == pred}).to_csv("results/test_predictions.csv", index=False)
comparison.to_csv("results/model_comparison.csv")

onnx_rej = predictor.predict(rejected[INTENSITY_COLS].to_numpy())
rej = pd.DataFrame({"session": rejected.session, "Test_No": rejected.Test_No,
                    "batch_label": rejected.label, "predicted": [r["label"] for r in onnx_rej],
                    "similarity": [round(r["similarity"], 3) for r in onnx_rej],
                    "reject_reason": rejected.reason})
rej.to_csv("results/rejected_predictions.csv", index=False)
print("Rejected scans as seen by the model:")
print(rej.predicted.value_counts().to_string())

fig, ax = plt.subplots(figsize=(7, 6))
ConfusionMatrixDisplay.from_predictions(y_test, pred, ax=ax, colorbar=False, cmap="Blues")
ax.set_title("Test set (ONNX model)")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.savefig("results/confusion_matrix.png", dpi=120)
print(f"\nSaved {MODEL_PATH} ({os.path.getsize(MODEL_PATH) / 1e6:.1f} MB) and models/model_info.json")
