"""Read our own instrument's scans (raw_data/<session>/) for testing.

Only reads files; nothing in raw_data/ is changed. Each session folder needs
main.csv (Test_No, Chemical_Name), intensity.csv and raman_shift.csv.

Duplicate folders: if two folders hold exactly the same intensity.csv, only one
is used: the one with main_original.csv (its main.csv has been corrected by
hand), otherwise the first by name. Example: raw_data/10-12-2026 is a copy of
raw_data/2026-12-10 whose main.csv holds the instrument's own guesses, i.e.
2026-12-10/main_original.csv, not the true chemicals.
"""
import glob
import hashlib
import os
import re
import warnings

import numpy as np
import pandas as pd

from common import canonical, preprocess_one, resample

HERE = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.environ.get("RAMAN_RAW_DIR", os.path.join(HERE, "..", "raw_data"))

NO_SIGNAL = "No signal"
NOT_IN_LIB = "Not in lib"
_NO_SIGNAL_KEYS = {"nosignal", "nochemical", "nochemicals", "nochem", "empty", "emptyholder",
                   "blank", "none", "nothing", "nosample"}


def clean_truth(label):
    label = " ".join(str(label).replace(" ", " ").split())
    key = re.sub(r"[\s_\-]", "", label.lower())
    if key in _NO_SIGNAL_KEYS:
        return NO_SIGNAL
    if key in ("notinlib", "notinlibrary", "unknown"):
        return NOT_IN_LIB
    if label.isupper() and len(label) > 5:      # 'UREA' style
        label = label.title()
    return canonical(label)


def _md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def session_folders(verbose=True):
    folders = sorted(os.path.dirname(p) for p in glob.glob(os.path.join(RAW_DIR, "*", "main.csv")))
    folders = [f for f in folders if os.path.exists(os.path.join(f, "intensity.csv"))
               and os.path.exists(os.path.join(f, "raman_shift.csv"))]
    by_hash = {}
    for f in folders:
        by_hash.setdefault(_md5(os.path.join(f, "intensity.csv")), []).append(f)
    use = []
    for group in by_hash.values():
        group.sort(key=lambda f: (not os.path.exists(os.path.join(f, "main_original.csv")), f))
        use.append(group[0])
        for dup in group[1:]:
            if verbose:
                print(f"  skipped {os.path.basename(dup)}: same spectra as "
                      f"{os.path.basename(group[0])} (labels taken from that folder)")
    return sorted(use)


def load_own(sessions=None, verbose=True):
    """All scans as a DataFrame (session, Test_No, truth) + raw intensity matrix + axis."""
    rows, mats, axis = [], [], None
    for f in session_folders(verbose):
        ses = os.path.basename(f)
        if sessions and ses not in sessions:
            continue
        main = pd.read_csv(os.path.join(f, "main.csv"), encoding="utf-8-sig")
        main.columns = [c.strip() for c in main.columns]
        main = main.dropna(subset=["Test_No"])
        main["Test_No"] = main["Test_No"].astype(float).astype(int)
        inten = pd.read_csv(os.path.join(f, "intensity.csv")).set_index("Test_No")
        ax = pd.read_csv(os.path.join(f, "raman_shift.csv")).iloc[0, 1:].to_numpy(dtype=float)
        if axis is None:
            axis = ax
        elif len(ax) != len(axis) or not np.allclose(ax, axis, atol=0.5):
            warnings.warn(f"{ses}: different Raman shift axis; resampled separately")
        main = main[main["Test_No"].isin(inten.index)]
        X = inten.loc[main["Test_No"]].to_numpy(dtype=float)
        good = np.isfinite(X).all(axis=1)
        main, X = main[good], X[good]
        part = pd.DataFrame({"session": ses, "Test_No": main["Test_No"].to_numpy(),
                             "truth": [clean_truth(v) for v in main["Chemical_Name"]]})
        rows.append(part)
        mats.append(np.array([resample(ax, x)[0] for x in X]))
    if not rows:
        raise ValueError(f"no session folders with main.csv/intensity.csv/raman_shift.csv in {RAW_DIR}")
    return pd.concat(rows, ignore_index=True), np.vstack(mats)


def preprocess_own(Xres):
    """Our scans cover the whole common axis: background removal + unit norm.
    (No broadening: the public spectra are broadened to our resolution instead.)"""
    mask = np.ones(Xres.shape[1], dtype=bool)
    return np.array([preprocess_one(x, mask) for x in Xres])
