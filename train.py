"""Train the Raman classifier on data/train.csv and export it to ONNX.

Run make_split.py first. Outputs:
  models/raman_model.onnx        end-to-end model (raw spectrum -> chemical)
  models/model_info.json         input/output description, classes, thresholds
  models/sample_spectra.csv      known spectra for check_install.py
  results/model_comparison.csv   candidate models: CV and cross-session accuracy
  results/test_predictions.csv   per-scan predictions on data/test.csv (via ONNX)
  results/rejected_predictions.csv  what the model says about rejected scans
  results/robustness.csv         accuracy on weakened test scans and empty scans
  results/confusion_matrix.png

Robustness measures (see README "How the model works"):
  - weakened training copies: every training scan is also added at 8-60 % of
    its strength plus real detector noise, so a weak scan of a chemical is
    still recognised (and not mistaken for the weakest class, Sodium Nitrate);
  - "No signal" class trained on detector noise, so an empty measurement gets
    its own answer instead of a high probability for some chemical;
  - Unknown check against several reference spectra per chemical (one per
    measurement batch), corrected for the scan's noise level.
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
from preprocess import (INTENSITY_COLS, NO_SIGNAL, feature_operators, features, load_all,
                        load_ambient, noise_fraction)
from raman_predictor import RamanPredictor

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SEED = 0
MODEL_PATH = "models/raman_model.onnx"
WEAK_COPIES = 3                  # weakened copies of each training scan
WEAK_MIN, WEAK_MAX = 0.08, 0.6   # their strength relative to the original
N_BLANK = 400                    # synthetic empty scans for the "No signal" class
MIN_BATCH_SCANS = 3              # scans needed for a batch's own reference spectrum
THRESHOLD_MARGIN = 0.15          # below the 1st percentile of training scans
THRESHOLD_MIN, THRESHOLD_MAX = 0.65, 0.85
MAX_NOISE = 0.92                 # noisier than this: too weak to confirm -> Unknown
MIN_BLANK_NOISE = 0.5            # "No signal" needs at least this much noise, else Unknown

_, shift = load_all()
ambient = load_ambient()
rng = np.random.default_rng(SEED)


def detector_noise(n, gen=rng):
    """n spectra of real detector noise: differences of two ambient readings."""
    i, j = gen.integers(0, len(ambient), n), gen.integers(0, len(ambient), n)
    return ambient[i] - ambient[j]


def weakened(X, strength, gen=rng):
    """X scaled to `strength` (scalar or one per row) plus detector noise."""
    return X * np.reshape(strength, (-1, 1)) + detector_noise(len(X), gen)


train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
rejected = pd.read_csv("data/rejected.csv")
X_train, y_train = train[INTENSITY_COLS].to_numpy(float), train["label"].to_numpy()
X_test, y_test = test[INTENSITY_COLS].to_numpy(float), test["label"].to_numpy()
F_train, F_test = features(X_train, shift), features(X_test, shift)
chemicals = sorted(set(y_train) - {NO_SIGNAL})
classes = np.array(chemicals + [NO_SIGNAL])      # "No signal" always last
NS = len(classes) - 1


def final_model():
    return LogisticRegression(C=10, max_iter=5000)


# Compare candidates on the real scans. Cross-session accuracy (train on one
# measurement day, test on another) is the best guide to performance on new samples.
candidates = {
    "logreg": final_model,
    "linear_svm": lambda: LinearSVC(C=1, max_iter=20000),
    "knn_cosine": lambda: KNeighborsClassifier(n_neighbors=3, metric="cosine"),
    "random_forest": lambda: RandomForestClassifier(n_estimators=300, random_state=SEED),
}
good = pd.concat([train, test], ignore_index=True)
good = good[good.label != NO_SIGNAL]
F_good, y_good = features(good[INTENSITY_COLS].to_numpy(), shift), good["label"].to_numpy()
sessions = sorted(good["session"].unique())
shared = set.intersection(*(set(good.loc[good.session == s, "label"]) for s in sessions))
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
chem_tr, chem_te = y_train != NO_SIGNAL, y_test != NO_SIGNAL
rows = {}
for name, make in candidates.items():
    row = {"cv_mean": cross_val_score(make(), F_train[chem_tr], y_train[chem_tr], cv=cv).mean(),
           "test_acc": accuracy_score(y_test[chem_te], make().fit(F_train[chem_tr], y_train[chem_tr])
                                      .predict(F_test[chem_te]))}
    for s in sessions:
        tr = (good.session != s).to_numpy() & np.isin(y_good, list(shared))
        te = (good.session == s).to_numpy() & np.isin(y_good, list(shared))
        if len(set(y_good[tr])) < 2 or not te.any():
            continue   # needs 2+ chemicals measured in this and another session
        row[f"test_on_{s}"] = accuracy_score(y_good[te], make().fit(F_good[tr], y_good[tr]).predict(F_good[te]))
    rows[name] = row
comparison = pd.DataFrame(rows).T
if len(shared) < 2:
    print(f"Cross-session test skipped: chemicals measured in every session: {sorted(shared)} "
          "(need at least 2). Check the Chemical_Name column of each main.csv.")
print("Model comparison (cross-session columns: trained on the other session, "
      f"shared chemicals {sorted(shared)}):")
print(comparison.round(3).to_string())

# Final model: real scans + weakened copies + empty scans.
X_chem, y_chem = X_train[chem_tr], y_train[chem_tr]
strength = np.exp(rng.uniform(np.log(WEAK_MIN), np.log(WEAK_MAX), WEAK_COPIES * len(X_chem)))
X_weak = weakened(np.tile(X_chem, (WEAK_COPIES, 1)), strength)
X_fit = np.vstack([X_train, X_weak, detector_noise(N_BLANK)])
y_fit = np.concatenate([y_train, np.tile(y_chem, WEAK_COPIES), [NO_SIGNAL] * N_BLANK])
model = final_model().fit(features(X_fit, shift), y_fit)
order = [list(model.classes_).index(c) for c in classes]
coef, intercept = model.coef_[order], model.intercept_[order]

# Unknown check. Reference spectra: mean features of each measurement batch of
# each chemical (a chemical can look different between batches, e.g. measured
# through a container). A scan's similarity is its best match among the
# predicted chemical's references, divided by sqrt(1 - noise_fraction): the
# similarity a noise-free copy of the scan would have. Below the chemical's
# threshold -> Unknown; noise_fraction above MAX_NOISE -> too weak to confirm.
batch = (train.session + "/" + train.batch.astype(str)).to_numpy()
prototypes, prototype_class = [], []
for k, c in enumerate(chemicals):
    groups = [g for g in np.unique(batch[y_train == c])
              if ((y_train == c) & (batch == g)).sum() >= MIN_BATCH_SCANS]
    masks = [(y_train == c) & (batch == g) for g in groups] or [y_train == c]
    for m in masks:
        v = F_train[m].mean(axis=0)
        prototypes.append(v / np.linalg.norm(v))
        prototype_class.append(k)
prototypes, prototype_class = np.array(prototypes), np.array(prototype_class)


def corrected_similarity(F, noise, class_idx):
    sim = np.where(prototype_class[None, :] == np.asarray(class_idx)[:, None],
                   F @ prototypes.T, -2.0).max(axis=1)
    return sim / np.sqrt(1 - np.minimum(noise, 0.99))


train_idx = np.searchsorted(classes[:NS], y_chem)
own_sim = corrected_similarity(F_train[chem_tr], noise_fraction(X_chem, shift), train_idx)
thresholds = np.zeros(len(classes))
for k, c in enumerate(chemicals):
    thresholds[k] = np.clip(np.percentile(own_sim[train_idx == k], 1) - THRESHOLD_MARGIN,
                            THRESHOLD_MIN, THRESHOLD_MAX)


def reference_predict(X):
    """Same decision as the ONNX graph, in numpy (float64), to check the export."""
    F, noise = features(X, shift), noise_fraction(X, shift)
    best = (F @ coef.T + intercept).argmax(axis=1)
    sim = corrected_similarity(F, noise, best)
    unknown = (((sim < thresholds[best]) | (noise > MAX_NOISE)) & (best != NS)
               | ((best == NS) & (noise <= MIN_BLANK_NOISE)))
    return np.where(unknown, "Unknown", classes[best])


os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)
start, stop, M, H, noise_ratio = feature_operators(shift)
build_onnx(shift, start, stop, M, H, noise_ratio, coef, intercept, list(classes), NS,
           prototypes, prototype_class, thresholds, MAX_NOISE, MIN_BLANK_NOISE, MODEL_PATH,
           "models/model_info.json")

# Evaluate through the exported ONNX model: exactly what the device will run.
predictor = RamanPredictor(MODEL_PATH)
top3 = RamanPredictor.top3_text
onnx_test = predictor.predict(X_test)
pred = np.array([r["label"] for r in onnx_test])
onnx_rej = predictor.predict(rejected[INTENSITY_COLS].to_numpy())
for X_chk, r_chk in [(X_test, onnx_test), (rejected[INTENSITY_COLS].to_numpy(), onnx_rej)]:
    assert (np.array([r["label"] for r in r_chk]) == reference_predict(X_chk)).all(), \
        "ONNX and numpy predictions differ"

print("\nReference spectra per chemical:",
      dict(zip(chemicals, np.bincount(prototype_class).tolist())))
print("Unknown thresholds:", dict(zip(chemicals, thresholds[:NS].round(3).tolist())),
      f"max noise fraction {MAX_NOISE}, 'No signal' min noise fraction {MIN_BLANK_NOISE}")
print(f"Test accuracy (ONNX): {accuracy_score(y_test, pred):.3f} ({len(y_test)} scans)")
print(classification_report(y_test, pred, zero_division=0))

pd.DataFrame({"session": test.session, "Test_No": test.Test_No, "true_label": y_test,
              "predicted": pred,
              "confidence": [round(r["confidence"], 3) for r in onnx_test],
              "similarity": [round(r["similarity"], 3) for r in onnx_test],
              "noise_fraction": [round(r["noise_fraction"], 3) for r in onnx_test],
              "top3": [top3(r) for r in onnx_test],
              "correct": y_test == pred}).to_csv("results/test_predictions.csv", index=False)
comparison.to_csv("results/model_comparison.csv")

rej = pd.DataFrame({"session": rejected.session, "Test_No": rejected.Test_No,
                    "batch_label": rejected.label, "predicted": [r["label"] for r in onnx_rej],
                    "similarity": [round(r["similarity"], 3) for r in onnx_rej],
                    "top3": [top3(r) for r in onnx_rej],
                    "reject_reason": rejected.reason})
rej.to_csv("results/rejected_predictions.csv", index=False)
print("Rejected scans as seen by the model:")
print(rej.predicted.value_counts().to_string())

# Robustness: test scans weakened to a fraction of their strength (fresh noise,
# not used in training), and empty scans. "wrong" = a different chemical named.
eval_rng = np.random.default_rng(SEED + 1)
rob = []
X_tc, y_tc = X_test[chem_te], y_test[chem_te]
for a in [1.0, 0.5, 0.3, 0.15]:
    reps = 1 if a == 1.0 else 4
    Xw = np.vstack([X_tc if a == 1.0 else weakened(X_tc, a, eval_rng) for _ in range(reps)])
    yw = np.tile(y_tc, reps)
    res = predictor.predict(Xw)
    lab = np.array([r["label"] for r in res])
    first = np.array([r["top3"][0]["chemical"] for r in res])
    in3 = np.array([t in [g["chemical"] for g in r["top3"]] for t, r in zip(yw, res)])
    rob.append({"strength": a, "scans": len(yw), "correct": np.mean(lab == yw),
                "unknown_or_no_signal": np.mean(np.isin(lab, ["Unknown", NO_SIGNAL])),
                "wrong_chemical": np.mean(~np.isin(lab, ["Unknown", NO_SIGNAL]) & (lab != yw)),
                "top1_correct": np.mean(first == yw), "in_top3": np.mean(in3)})
res = predictor.predict(detector_noise(500, eval_rng))
lab = np.array([r["label"] for r in res])
chem_prob = np.array([max(v for k, v in r["probabilities"].items() if k != NO_SIGNAL) for r in res])
rob.append({"strength": 0.0, "scans": len(res), "correct": np.mean(lab == NO_SIGNAL),
            "unknown_or_no_signal": np.mean(np.isin(lab, ["Unknown", NO_SIGNAL])),
            "wrong_chemical": np.mean(~np.isin(lab, ["Unknown", NO_SIGNAL])),
            "top1_correct": np.mean([r["top3"][0]["chemical"] == NO_SIGNAL for r in res]),
            "in_top3": np.nan, "max_chemical_probability_mean": chem_prob.mean()})
rob = pd.DataFrame(rob)
rob.to_csv("results/robustness.csv", index=False)
print("\nRobustness (strength 0 = empty scan, 'correct' there means 'No signal'):")
print(rob.round(3).to_string(index=False))

# Spectra for check_install.py: one test scan per chemical, one scan the model
# calls Unknown, one empty scan. "expected" is this PC's ONNX answer.
samples = [(f"{test.session[i]} Test {test.Test_No[i]}", X_test[i])
           for i in [np.where(y_test == c)[0][0] for c in chemicals]]
unk = [i for i, r in enumerate(onnx_rej) if r["label"] == "Unknown"]
if unk:
    samples.append((f"{rejected.session[unk[0]]} Test {rejected.Test_No[unk[0]]}",
                    rejected[INTENSITY_COLS].to_numpy(float)[unk[0]]))
samples.append(("empty (detector noise)", detector_noise(1, eval_rng)[0]))
sample_res = predictor.predict(np.array([x for _, x in samples]))
pd.concat([pd.DataFrame({"name": [n for n, _ in samples],
                         "expected": [r["label"] for r in sample_res]}),
           pd.DataFrame(np.array([x for _, x in samples]), columns=INTENSITY_COLS)],
          axis=1).to_csv("models/sample_spectra.csv", index=False)

fig, ax = plt.subplots(figsize=(7, 6))
ConfusionMatrixDisplay.from_predictions(y_test, pred, ax=ax, colorbar=False, cmap="Blues")
ax.set_title("Test set (ONNX model)")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.savefig("results/confusion_matrix.png", dpi=120)
print(f"\nSaved {MODEL_PATH} ({os.path.getsize(MODEL_PATH) / 1e6:.1f} MB), "
      "models/model_info.json, models/sample_spectra.csv")
