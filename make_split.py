"""Quality-check all sessions in raw_data/ and split into train/test files.

A scan is rejected when any of these holds:
  - its signal-to-noise ratio is below MIN_SNR (empty / very weak scan);
  - it is listed in BAD_SCANS (manually marked);
  - its spectrum does not match its chemical's reference spectrum
    (cosine similarity < MIN_SIMILARITY), or matches another chemical better.
References are the median baseline-corrected spectrum of each chemical,
recomputed from the accepted scans a few times so bad scans don't skew them.
Scans in KEEP_SCANS were checked by eye and are always kept. Scans labelled
"No signal" (empty measurements) skip the checks, since they have no peaks.

Outputs data/train.csv, data/test.csv and data/rejected.csv (with reasons).
"""
import os

import numpy as np
import pandas as pd

from preprocess import (INTENSITY_COLS, NO_SIGNAL, baseline_corrected, load_all,
                        signal_to_noise)

N_TEST_PER_BATCH = 5
MIN_SNR = 5
# 0.75 rather than stricter: weaker but genuine scans (like the device produces)
# must stay in training, or the model calls such scans Unknown.
MIN_SIMILARITY = 0.75
MARGIN = 0.03
# (session, Test_No) of scans marked "x" in main.csv (near-empty measurements).
BAD_SCANS = {("2026-11-05", 56), ("2026-11-05", 57)}
# Checked by eye and kept despite the similarity check. PNBA 2026-11-12 tests
# 1-15 show all PNBA peaks (628, 862, 1108, 1353, 1599 cm-1) but weaker and
# on extra broad background, which fools the check.
KEEP_SCANS = {("2026-11-12", t) for t in range(1, 16)}

df, shift = load_all()
X = df[INTENSITY_COLS].to_numpy(dtype=float)
y = df["label"].to_numpy()

corrected, raw, smooth = baseline_corrected(X, shift)
snr = signal_to_noise(corrected, raw, smooth)
corrected /= np.linalg.norm(corrected, axis=1, keepdims=True)
manual = np.array([(s, t) in BAD_SCANS for s, t in zip(df.session, df.Test_No)])
forced = np.array([(s, t) in KEEP_SCANS for s, t in zip(df.session, df.Test_No)])
blank = y == NO_SIGNAL

classes = np.unique(y[~blank])
own_col = np.searchsorted(classes, y).clip(0, len(classes) - 1)
keep = (snr >= MIN_SNR) & ~manual
for _ in range(3):
    refs = np.array([np.median(corrected[keep & (y == c)], axis=0) for c in classes])
    refs /= np.linalg.norm(refs, axis=1, keepdims=True)
    sim = corrected @ refs.T
    own = np.where(blank, np.nan, sim[np.arange(len(y)), own_col])
    keep = ((snr >= MIN_SNR) & (own >= MIN_SIMILARITY) & (own >= sim.max(axis=1) - MARGIN)
            | forced | blank) & ~manual

reasons = []
for i in range(len(df)):
    r = []
    if keep[i]:
        reasons.append("")
        continue
    if manual[i]:
        r.append("marked bad")
    if snr[i] < MIN_SNR:
        r.append(f"low signal (SNR {snr[i]:.1f})")
    if own[i] < MIN_SIMILARITY:
        r.append(f"does not match {y[i]} reference (similarity {own[i]:.2f})")
    elif own[i] < sim[i].max() - MARGIN:
        r.append(f"matches {classes[sim[i].argmax()]} better than {y[i]}")
    reasons.append("; ".join(r))

df.insert(4, "snr", snr.round(1))
df.insert(5, "ref_similarity", own.round(3))
rejected = df[~keep].copy()
rejected.insert(6, "reason", [reasons[i] for i in np.where(~keep)[0]])
good = df[keep]

# Test scans are spread evenly through each batch so they cover the different
# measurement spots within it. Small batches give up at most a third of scans.
test_idx = []
for _, g in good.groupby(["session", "batch"]):
    n_test = min(N_TEST_PER_BATCH, len(g) // 3)
    pos = np.linspace(0, len(g) - 1, n_test + 2)[1:-1].round().astype(int)
    test_idx.extend(g.index[pos])

test = good.loc[test_idx]
train = good.drop(index=test_idx)

os.makedirs("data", exist_ok=True)
train.to_csv("data/train.csv", index=False)
test.to_csv("data/test.csv", index=False)
rejected.to_csv("data/rejected.csv", index=False)

print(f"train {len(train)}, test {len(test)}, rejected {len(rejected)}")
print("\nRejected scans:")
print(rejected[["session", "Test_No", "label", "reason"]].to_string(index=False))
print("\nAccepted scans per chemical and session:")
print(good.groupby(["label", "session"]).size().unstack(fill_value=0).to_string())
print("\nTest scans:")
print(test.groupby(["label", "session"]).Test_No.apply(list).to_string())
