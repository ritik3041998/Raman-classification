"""Quality-check all sessions in raw_data/ and split into train/test files.

A scan is rejected when any of these holds:
  - its signal-to-noise ratio is below MIN_SNR (empty / very weak scan);
  - it is marked "exclude" in scan_overrides.csv (checked by eye);
  - its spectrum does not match its chemical's reference spectrum
    (cosine similarity < MIN_SIMILARITY), or matches another chemical better.
References are the median baseline-corrected spectrum of each chemical,
recomputed from the accepted scans a few times so bad scans don't skew them.
Scans marked "keep" in scan_overrides.csv are always kept. Scans labelled
"No signal" (empty measurements) skip the checks, since they have no peaks.
A chemical needs MIN_SCANS_PER_CHEMICAL accepted scan(s) to be trained, so a
new chemical can be added with just 1-2 scans. Chemicals with fewer than
FEW_SCANS accepted scans are all used for training (none kept for testing)
and listed with a warning: they work, but are less reliable until more scans
are added.

scan_overrides.csv (no code change needed): one row per range of scans,
  session,first_test,last_test,action,reason      action = exclude or keep

Outputs data/train.csv, data/test.csv and data/rejected.csv (with reasons).
"""
import os
import sys

import numpy as np
import pandas as pd

from preprocess import (INTENSITY_COLS, NO_SIGNAL, baseline_corrected, load_all,
                        session_date, signal_to_noise)

N_TEST_PER_BATCH = 5
MIN_SNR = 5
# 0.75 rather than stricter: weaker but genuine scans (like the device produces)
# must stay in training, or the model calls such scans Unknown.
MIN_SIMILARITY = 0.75
MARGIN = 0.03
MIN_SCANS_PER_CHEMICAL = 1
FEW_SCANS = 6               # below this: all scans go to training, warning printed
OVERRIDES_FILE = "scan_overrides.csv"


def session_key(name):
    """Sessions are matched by date, so 2026-12-10 and 10-12-2026 are the same."""
    return session_date(name) or name


def load_overrides(path=OVERRIDES_FILE):
    """{(session, Test_No): reason} for scans to exclude and to keep."""
    exclude, keep = {}, {}
    if not os.path.exists(path):
        return exclude, keep
    table = pd.read_csv(path, dtype={"session": str}).fillna("")
    for n, row in table.iterrows():
        action = str(row.action).strip().lower()
        if action not in ("exclude", "keep"):
            sys.exit(f"{path} line {n + 2}: action must be 'exclude' or 'keep', not '{row.action}'")
        last = row.last_test if str(row.last_test).strip() != "" else row.first_test
        for t in range(int(row.first_test), int(last) + 1):
            target = exclude if action == "exclude" else keep
            target[(session_key(row.session.strip()), t)] = str(row.reason) or f"marked {action} in {path}"
    return exclude, keep


BAD_SCANS, KEEP_SCANS = load_overrides()
df, shift = load_all()
ses_key = [session_key(s) for s in df.session]
unknown_sessions = {s for s, _ in {**BAD_SCANS, **KEEP_SCANS}} - set(ses_key)
if unknown_sessions:
    print(f"WARNING: {OVERRIDES_FILE} names sessions not in raw_data/: "
          f"{sorted(s.strftime('%Y-%m-%d') if hasattr(s, 'strftime') else s for s in unknown_sessions)}")
X = df[INTENSITY_COLS].to_numpy(dtype=float)
y = df["label"].to_numpy()

corrected, raw, smooth = baseline_corrected(X, shift)
snr = signal_to_noise(corrected, raw, smooth)
corrected /= np.linalg.norm(corrected, axis=1, keepdims=True)
manual = np.array([(s, t) in BAD_SCANS for s, t in zip(ses_key, df.Test_No)])
forced = np.array([(s, t) in KEEP_SCANS for s, t in zip(ses_key, df.Test_No)])
blank = y == NO_SIGNAL

classes = np.unique(y[~blank])
own_col = np.searchsorted(classes, y).clip(0, len(classes) - 1)


def reference(c, keep):
    """Median spectrum of chemical c's accepted scans (falls back to all of its
    scans not excluded, so a chemical with only weak scans still gets one)."""
    for m in (keep & (y == c), ~manual & (y == c), y == c):
        if m.any():
            v = np.median(corrected[m], axis=0)
            return v / max(np.linalg.norm(v), 1e-12)


keep = (snr >= MIN_SNR) & ~manual
for _ in range(3):
    refs = np.array([reference(c, keep) for c in classes]) if len(classes) else np.zeros((0, X.shape[1]))
    sim = corrected @ refs.T if len(classes) else np.zeros((len(y), 1))
    own = np.where(blank, np.nan, sim[np.arange(len(y)), own_col])
    keep = ((snr >= MIN_SNR) & (own >= MIN_SIMILARITY) & (own >= sim.max(axis=1) - MARGIN)
            | forced | blank) & ~manual

# A chemical needs a minimum number of accepted scans to be learned and tested.
too_few = {c: int((keep & (y == c)).sum()) for c in classes
           if (keep & (y == c)).sum() < MIN_SCANS_PER_CHEMICAL}
few = np.isin(y, list(too_few))
keep &= ~few

reasons = []
for i in range(len(df)):
    r = []
    if keep[i]:
        reasons.append("")
        continue
    if manual[i]:
        r.append(BAD_SCANS[(ses_key[i], df.Test_No[i])])
    if few[i]:
        r.append(f"{y[i]} has only {too_few[y[i]]} good scans (need {MIN_SCANS_PER_CHEMICAL})")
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
# Every chemical gets at least one test scan, even if all its batches are tiny.
for c, g in good.groupby("label"):
    if len(g) >= FEW_SCANS and not g.index.isin(test_idx).any():
        test_idx.append(g.index[len(g) // 2])

# Chemicals with few scans: every scan is needed for training.
few_scans = good.label.value_counts()
few_scans = few_scans[(few_scans < FEW_SCANS) & (few_scans.index != NO_SIGNAL)]
test_idx = [i for i in test_idx if good.label[i] not in few_scans.index]
test = good.loc[test_idx]
train = good.drop(index=test_idx)

os.makedirs("data", exist_ok=True)
train.to_csv("data/train.csv", index=False)
test.to_csv("data/test.csv", index=False)
rejected.to_csv("data/rejected.csv", index=False)

print(f"train {len(train)}, test {len(test)}, rejected {len(rejected)}")
if too_few:
    print(f"\nWARNING: not trained, too few good scans (need {MIN_SCANS_PER_CHEMICAL}): "
          + ", ".join(f"{c} ({n})" for c, n in too_few.items())
          + ". Measure more of them, or check their names in main.csv.")
if len(few_scans):
    print(f"\nNOTE: few scans, all used for training and not tested: "
          + ", ".join(f"{c} ({n})" for c, n in few_scans.items())
          + f". They are added to the model, but will more often be Unknown; add more "
          f"scans (ideally 45-60 over several days) when you can.")
if len(set(good.label) - {NO_SIGNAL}) < 2:
    sys.exit("ERROR: fewer than 2 chemicals with enough good scans; nothing to train.")
print("\nRejected scans:")
print(rejected[["session", "Test_No", "label", "reason"]].to_string(index=False))
print("\nAccepted scans per chemical and session:")
print(good.groupby(["label", "session"]).size().unstack(fill_value=0).to_string())
print("\nTest scans:")
print(test.groupby(["label", "session"]).Test_No.apply(list).to_string())
