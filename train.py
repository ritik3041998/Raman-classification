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
  - real empty scans (empty holder: its own background peaks + noise) added
    again at 30-1000 % strength, so an empty holder is not called a chemical;
  - Unknown check against several reference spectra per chemical (one per
    measurement batch), corrected for the scan's noise level, and a minimum
    top probability (MIN_CONFIDENCE).
"""
import json
import os
import warnings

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
REAL_BLANK_COPIES = 30           # augmented copies of each real empty scan
REAL_BLANK_MIN, REAL_BLANK_MAX = 0.3, 10.0  # their strength (holder background + noise)
MIN_BATCH_SCANS = 3              # scans needed for a batch's own reference spectrum
THRESHOLD_MARGIN = 0.15          # below the 1st percentile of training scans
THRESHOLD_MIN, THRESHOLD_MAX = 0.65, 0.85
MAX_NOISE = 0.92                 # noisier than this: too weak to confirm -> Unknown
MIN_BLANK_NOISE = 0.5            # "No signal" needs at least this much noise, else Unknown
MIN_CONFIDENCE = 0.95            # a chemical needs this top probability, else Unknown
MIN_CLASS_SCANS = 30             # chemicals with fewer training scans get varied copies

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
labels_in = {s: set(good.loc[good.session == s, "label"]) for s in sessions}
# For each session: the chemicals also measured in some other session.
shared = {s: labels_in[s] & set().union(*(labels_in[o] for o in sessions if o != s))
          for s in sessions}
chem_tr, chem_te = y_train != NO_SIGNAL, y_test != NO_SIGNAL
min_count = pd.Series(y_train[chem_tr]).value_counts().min()
cv = StratifiedKFold(n_splits=int(np.clip(min_count, 2, 5)), shuffle=True, random_state=SEED)
rows = {}
with warnings.catch_warnings():
    warnings.simplefilter("ignore")   # tiny classes: sklearn warns about folds
    for name, make in candidates.items():
        row = {"cv_mean": cross_val_score(make(), F_train[chem_tr], y_train[chem_tr], cv=cv).mean(),
               "test_acc": accuracy_score(y_test[chem_te], make().fit(F_train[chem_tr], y_train[chem_tr])
                                          .predict(F_test[chem_te])) if chem_te.any() else np.nan}
        for s in sessions:
            both = list(shared[s])
            tr = (good.session != s).to_numpy() & np.isin(y_good, both)
            te = (good.session == s).to_numpy() & np.isin(y_good, both)
            if len(set(y_good[tr])) < 2 or not te.any():
                continue   # needs 2+ chemicals measured in this and another session
            row[f"test_on_{s}"] = accuracy_score(y_good[te], make().fit(F_good[tr], y_good[tr])
                                                 .predict(F_good[te]))
        rows[name] = row
comparison = pd.DataFrame(rows).T
print("Model comparison (test_on_<day>: trained on the other days, tested on that day, "
      "using the chemicals measured on that day and on another day):")
for s in sessions:
    if len(shared[s]) < 2:
        print(f"  {s}: no cross-day test (chemicals also measured on another day: "
              f"{sorted(shared[s]) or 'none'}; need 2)")
print(comparison.round(3).to_string())

# Final model: real scans + weakened copies + empty scans. Real empty scans
# (empty holder) show the holder's own background peaks, so they are added
# again at random strength with fresh detector noise; synthetic empty scans
# (pure detector noise) cover a fully blocked laser.
X_chem, y_chem = X_train[chem_tr], y_train[chem_tr]
strength = np.exp(rng.uniform(np.log(WEAK_MIN), np.log(WEAK_MAX), WEAK_COPIES * len(X_chem)))
X_weak = weakened(np.tile(X_chem, (WEAK_COPIES, 1)), strength)
X_real_blank = X_train[~chem_tr]
blank_strength = np.exp(rng.uniform(np.log(REAL_BLANK_MIN), np.log(REAL_BLANK_MAX),
                                    REAL_BLANK_COPIES * len(X_real_blank)))
X_blank_aug = weakened(np.tile(X_real_blank, (REAL_BLANK_COPIES, 1)), blank_strength)

def varied_copies(Xc, n, gen=rng):
    """n new versions of the scans Xc: 0.5-2x strength, peaks moved by up to
    1 pixel (small calibration drift), part of a real empty-holder scan added
    (holder background varies), fresh detector noise."""
    pick = Xc[gen.integers(0, len(Xc), n)]
    moved = np.array([np.roll(x, k) for x, k in zip(pick, gen.integers(-1, 2, n))])
    out = moved * np.exp(gen.uniform(np.log(0.5), np.log(2.0), n))[:, None]
    if len(X_real_blank):
        out += X_real_blank[gen.integers(0, len(X_real_blank), n)] * gen.uniform(0, 1, n)[:, None]
    return out + detector_noise(n, gen)


# Chemicals with few training scans (e.g. a new chemical added with 2 scans)
# get varied copies up to MIN_CLASS_SCANS, so the model learns them properly
# instead of treating them as rare.
X_rare, y_rare = [], []
for c in chemicals:
    n_real = int((y_chem == c).sum())
    if n_real < MIN_CLASS_SCANS:
        X_rare.append(varied_copies(X_chem[y_chem == c], MIN_CLASS_SCANS - n_real))
        y_rare += [c] * (MIN_CLASS_SCANS - n_real)
X_rare = np.vstack(X_rare) if X_rare else np.zeros((0, X_train.shape[1]))
few = {c: int((y_chem == c).sum()) for c in chemicals if (y_chem == c).sum() < MIN_CLASS_SCANS}
if few:
    print("\nChemicals with few training scans (varied copies added up to "
          f"{MIN_CLASS_SCANS}): " + ", ".join(f"{c} ({n})" for c, n in few.items()))

X_fit = np.vstack([X_train, X_weak, X_rare, X_blank_aug, detector_noise(N_BLANK)])
y_fit = np.concatenate([y_train, np.tile(y_chem, WEAK_COPIES), y_rare,
                        [NO_SIGNAL] * (len(X_blank_aug) + N_BLANK)])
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
    logits = F @ coef.T + intercept
    prob = np.exp(logits - logits.max(axis=1, keepdims=True))
    conf = (prob / prob.sum(axis=1, keepdims=True)).max(axis=1)
    unknown = (((sim < thresholds[best]) | (noise > MAX_NOISE) | (conf < MIN_CONFIDENCE))
               & (best != NS)
               | ((best == NS) & (noise <= MIN_BLANK_NOISE)))
    return np.where(unknown, "Unknown", classes[best])


os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)
previous_classes = []
if os.path.exists("models/model_info.json"):
    with open("models/model_info.json") as f:
        previous_classes = json.load(f).get("classes", [])
start, stop, M, H, noise_ratio = feature_operators(shift)
build_onnx(shift, start, stop, M, H, noise_ratio, coef, intercept, list(classes), NS,
           prototypes, prototype_class, thresholds, MAX_NOISE, MIN_BLANK_NOISE, MIN_CONFIDENCE,
           MODEL_PATH,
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
      f"max noise fraction {MAX_NOISE}, 'No signal' min noise fraction {MIN_BLANK_NOISE}, "
      f"min confidence {MIN_CONFIDENCE}")
if len(y_test):
    print(f"Test accuracy (ONNX): {accuracy_score(y_test, pred):.3f} ({len(y_test)} scans)")
    print(classification_report(y_test, pred, zero_division=0))
else:
    print("No test scans (every chemical has too few scans to keep some for testing): "
          "the model is trained but its accuracy can't be measured yet.")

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
for a in [1.0, 0.5, 0.3, 0.15] if len(X_tc) else []:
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
# Real empty-holder test scans (not used in training), as measured and at
# other strengths: must never be named as a chemical.
X_tb = X_test[~chem_te]
for a in [0.5, 1.0, 2.0, 4.0, 8.0] if len(X_tb) else []:
    Xb = X_tb if a == 1.0 else np.vstack([weakened(X_tb, a, eval_rng) for _ in range(10)])
    lab = np.array([r["label"] for r in predictor.predict(Xb)])
    rob.append({"strength": f"empty holder x{a:g}", "scans": len(lab),
                "correct": np.mean(lab == NO_SIGNAL),
                "unknown_or_no_signal": np.mean(np.isin(lab, ["Unknown", NO_SIGNAL])),
                "wrong_chemical": np.mean(~np.isin(lab, ["Unknown", NO_SIGNAL]))})
rob = pd.DataFrame(rob)
rob.to_csv("results/robustness.csv", index=False)
print("\nRobustness (strength 0 = synthetic empty scan, 'empty holder' = real empty test "
      "scans; 'correct' there means 'No signal', 'wrong_chemical' = a chemical was named):")
print(rob.round(3).to_string(index=False))

# Spectra for check_install.py: one test scan per chemical, one scan the model
# calls Unknown, one empty scan. "expected" is this PC's ONNX answer.
samples = []
for c in chemicals:   # a test scan of each chemical, preferably one it gets right
    if (y_test == c).any():
        idx = np.where(y_test == c)[0]
        right = idx[pred[idx] == c]
        i = right[0] if len(right) else idx[0]
        samples.append((f"{test.session[i]} Test {test.Test_No[i]}", X_test[i]))
    else:              # no test scan: use a training scan
        i = np.where(y_train == c)[0][0]
        samples.append((f"{train.session[i]} Test {train.Test_No[i]}", X_train[i]))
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

if len(y_test):
    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay.from_predictions(y_test, pred, ax=ax, colorbar=False, cmap="Blues")
    ax.set_title("Test set (ONNX model)")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig("results/confusion_matrix.png", dpi=120)
print(f"\nSaved {MODEL_PATH} ({os.path.getsize(MODEL_PATH) / 1e6:.1f} MB), "
      "models/model_info.json, models/sample_spectra.csv")
print(f"Classes ({len(classes)}): {', '.join(classes)}")
added = [c for c in classes if c not in previous_classes]
removed = [c for c in previous_classes if c not in classes]
if previous_classes and added:
    print(f"NEW compared with the previous model: {', '.join(added)}")
if previous_classes and removed:
    print(f"NO LONGER in the model (not enough good scans now?): {', '.join(removed)}")
if previous_classes and (added or removed):
    print("C++ apps: update CLASSES from models/model_info.json. Python apps: nothing to change.")
