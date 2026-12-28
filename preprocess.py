"""Shared data loading, spectral preprocessing and quality checks.

Model features (also built into the ONNX graph, see export_onnx.py):
  600-1750 cm-1 window -> background removal (Whittaker high-pass, computed on
  a slightly wider window so the edges are handled) -> Savitzky-Golay 1st
  derivative -> unit L2 norm.
Background removal and derivative are one fixed matrix, so they run inside
ONNX with no extra code on the device. Removing the background matters: every
scan sits on the same steep instrument/fluorescence background, and without
removing it weak spectra (and empty scans) all look alike.

noise_fraction() estimates how much of the feature vector is detector noise;
the Unknown check uses it so weak-but-genuine scans are not rejected.

ALS baseline removal is only used by the quality check (make_split.py).
"""
import csv
import difflib
import glob
import os
import re
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.signal import savgol_filter
from scipy.sparse.linalg import spsolve

RAW_DIR = os.environ.get("RAMAN_RAW_DIR", "raw_data")
N_POINTS = 3594
# Quality-check window. Below ~450 cm-1 the laser-rejection filter edge
# dominates every spectrum; above ~1750 there is no signal for these chemicals.
SHIFT_MIN, SHIFT_MAX = 480.0, 1750.0
# Model window. 480-600 cm-1 carries strong fluorescence ripple in bright
# scans and only minor peaks, so the model starts at 600.
MODEL_SHIFT_MIN = 600.0
BASELINE_CONTEXT = 60      # extra pixels each side used by the background filter
BASELINE_LAMBDA = 1e4      # Whittaker smoothness: larger = smoother background
SG_WINDOW, SG_ORDER = 15, 2
NOISE_SMOOTH = 7           # window of the smoother used to estimate pixel noise

# Label of the "nothing measured" class (empty holder, laser blocked, ...).
NO_SIGNAL = "No signal"
# Other ways of writing "nothing in the holder" in main.csv (compared lower-case,
# without spaces, dashes or underscores).
NO_SIGNAL_ALIASES = {"nosignal", "nochemical", "nochemicals", "nochem", "empty", "emptyholder",
                     "blank", "none", "nothing", "nosample"}

INTENSITY_COLS = [f"Intensity_{i}" for i in range(1, N_POINTS + 1)]


LABEL_COLUMN = "Chemical_Name"


def clean_label(label):
    """Tidy a chemical name: trim and single spaces; any "no chemical" spelling -> NO_SIGNAL."""
    label = " ".join(label.replace("\u00a0", " ").split())
    if re.sub(r"[\s_\-]", "", label.lower()) in NO_SIGNAL_ALIASES:
        return NO_SIGNAL
    return " ".join(_tidy_word(w) for w in label.split())


def _tidy_word(word):
    """'urea' -> 'Urea', 'NITRATE' -> 'Nitrate'; abbreviations up to 5 capitals
    (TNT, DMSO, PNBA), mixed-case words and words with digits or symbols
    (p-Nitrobenzoic, 2,4-DNT) stay as typed."""
    if word.isalpha() and (word.islower() or (word.isupper() and len(word) > 5)):
        return word[0].upper() + word[1:].lower()
    return word


def load_labels(path):
    """Return DataFrame indexed by Test_No with columns label, batch.

    Columns are found by their header names (Test_No, Chemical_Name), so extra
    or reordered columns are fine. A new batch starts at every blank row and
    wherever the chemical changes. Labels are tidied with clean_label().
    """
    rows, batch, prev, seen = [], 1, None, set()
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        for name in ("Test_No", LABEL_COLUMN):
            if name not in header:
                raise ValueError(f"{path}: no '{name}' column in the header {header}")
        i_test, i_label = header.index("Test_No"), header.index(LABEL_COLUMN)
        for row in reader:
            if len(row) <= i_test or not row[i_test].strip():
                batch += 1
                prev = None
                continue
            label = clean_label(row[i_label]) if i_label < len(row) else ""
            if not label or re.fullmatch(r"\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}", label):
                raise ValueError(f"{path}: Test_No {row[i_test]} has label '{label}' in "
                                 f"'{LABEL_COLUMN}'; it must be the chemical name")
            test_no = int(float(row[i_test]))
            if test_no in seen:
                raise ValueError(f"{path}: Test_No {test_no} appears twice")
            seen.add(test_no)
            if prev is not None and label != prev:
                batch += 1
            prev = label
            rows.append((test_no, label, batch))
    return pd.DataFrame(rows, columns=["Test_No", "label", "batch"]).set_index("Test_No")


def load_spectra(intensity_path, shift_path):
    """Return (intensity DataFrame indexed by Test_No, raman shift axis)."""
    intensity = pd.read_csv(intensity_path).set_index("Test_No")
    shift = pd.read_csv(shift_path).iloc[0, 1:].to_numpy(dtype=float)
    return intensity, shift


def session_date(name):
    """Date of a session folder named YYYY-MM-DD or DD-MM-YYYY (also with _ or .), else None."""
    for fmt in ("%Y-%m-%d", "%d-%m-%Y"):
        try:
            return datetime.strptime(re.sub(r"[_.]", "-", name), fmt)
        except ValueError:
            pass
    return None


def sessions():
    """Session folders in raw_data/ that have main.csv, oldest first (by the date
    in the folder name; folders without a date come last, by name)."""
    names = [os.path.basename(os.path.dirname(p))
             for p in glob.glob(os.path.join(RAW_DIR, "*", "main.csv"))]
    return sorted(names, key=lambda n: (session_date(n) is None, session_date(n) or datetime.min, n))


def load_all():
    """Combine every session into one DataFrame.

    Columns: session, Test_No, label, batch, Intensity_1..N. Returns (df, shift).
    All sessions must share the same Raman shift axis.
    """
    parts, shift, shift_from = [], None, None
    for ses in sessions():
        d = os.path.join(RAW_DIR, ses)
        missing = [f for f in ("intensity.csv", "raman_shift.csv")
                   if not os.path.exists(os.path.join(d, f))]
        if missing:
            warnings.warn(f"session {ses} skipped: missing {', '.join(missing)}")
            continue
        labels = load_labels(os.path.join(d, "main.csv"))
        inside = main_dates(os.path.join(d, "main.csv"))
        if session_date(ses) and inside and session_date(ses) not in inside:
            warnings.warn(f"session folder {ses}: main.csv's Date column says "
                          f"{', '.join(sorted(x.strftime('%Y-%m-%d') for x in inside))}; "
                          "check the folder name")
        intensity, ax = load_spectra(os.path.join(d, "intensity.csv"),
                                     os.path.join(d, "raman_shift.csv"))
        if intensity.shape[1] != N_POINTS or len(ax) != N_POINTS:
            raise ValueError(f"session {ses}: expected {N_POINTS} intensity values per scan, "
                             f"found {intensity.shape[1]} (raman_shift.csv: {len(ax)})")
        if shift is None:
            shift, shift_from = ax, ses
        elif not np.allclose(ax, shift, atol=0.5):
            raise ValueError(
                f"session {ses} has a different Raman shift axis than {shift_from} (largest "
                f"difference {np.abs(ax - shift).max():.2f} cm-1): the instrument was "
                "recalibrated. The model needs one axis; ask for the spectra to be resampled.")
        no_spec = sorted(set(labels.index) - set(intensity.index))
        no_label = sorted(set(intensity.index) - set(labels.index))
        if no_spec:
            warnings.warn(f"session {ses}: {len(no_spec)} Test_No in main.csv have no spectrum "
                          f"in intensity.csv (e.g. {no_spec[:5]}); ignored")
        if no_label:
            warnings.warn(f"session {ses}: {len(no_label)} spectra have no label in main.csv "
                          f"(e.g. {no_label[:5]}); ignored")
        df = labels.join(intensity, how="inner").reset_index()
        if df[INTENSITY_COLS].isna().any().any():
            bad = df.Test_No[df[INTENSITY_COLS].isna().any(axis=1)].tolist()
            warnings.warn(f"session {ses}: Test_No {bad[:10]} have empty/invalid values; ignored")
            df = df[~df[INTENSITY_COLS].isna().any(axis=1)]
        df.insert(0, "session", ses)
        parts.append(df)
    if not parts:
        raise ValueError(f"no usable session folders in {RAW_DIR}/ (each needs main.csv, "
                         "intensity.csv and raman_shift.csv)")
    df = pd.concat(parts, ignore_index=True)
    check_duplicates(df)
    df["label"] = unify_spellings(df["label"])
    return df, shift


def check_duplicates(df):
    """Stop if the same spectrum is in two session folders (a session copied
    twice, e.g. once with corrected and once with the instrument's labels):
    training on both would give identical spectra different labels."""
    key = pd.util.hash_pandas_object(df[INTENSITY_COLS], index=False)
    dup = df[key.duplicated(keep=False)]
    pairs = dup.groupby(key[dup.index]).session.agg(lambda s: tuple(sorted(set(s))))
    pairs = pairs[pairs.map(len) > 1].value_counts()
    if len(pairs):
        msg = "; ".join(f"{' and '.join(p)}: {n} identical spectra" for p, n in pairs.items())
        raise ValueError(f"the same spectra are in more than one session folder ({msg}). "
                         "Keep one copy (the one with the corrected labels) and move the "
                         "other out of raw_data/.")


def main_dates(path):
    """Dates in main.csv's Date column (as datetimes; unreadable ones skipped)."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        if "Date" not in header:
            return set()
        i = header.index("Date")
        return {d for r in reader if len(r) > i and (d := session_date(r[i].strip()))}


def unify_spellings(labels):
    """Same chemical written with different upper/lower case -> one name (the
    most used spelling; on a tie the first seen, oldest session first), so the
    class name stays stable when a new session uses other capitals ("UREA").
    Warns about names that are nearly the same (possible typos), which are NOT
    merged automatically."""
    counts = labels.value_counts(sort=False)
    best = {}
    for lab in labels.drop_duplicates():
        key = lab.lower()
        if key not in best or counts[lab] > counts[best[key]]:
            best[key] = lab
    labels = labels.map(lambda lab: best[lab.lower()])
    names = sorted(set(labels) - {NO_SIGNAL})
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if difflib.SequenceMatcher(None, a.lower(), b.lower()).ratio() >= 0.85:
                warnings.warn(f"chemical names '{a}' and '{b}' are very similar: if they are "
                              "the same chemical, use one spelling in every main.csv")
    return labels


def load_ambient():
    """All "Ambient Measurement" rows (laser off) from every session's spectrum.csv.

    Differences between two ambient readings are pure detector noise; training
    uses them to simulate weak scans and empty scans.
    """
    rows = []
    for ses in sessions():
        path = os.path.join(RAW_DIR, ses, "spectrum.csv")
        if not os.path.exists(path):
            continue
        with open(path, newline="") as f:
            rows += [np.array(r[1:N_POINTS + 1], dtype=float)
                     for r in csv.reader(f) if r and r[0] == "Ambient Measurement"]
    if len(rows) < 2:
        raise ValueError("need spectrum.csv files with 'Ambient Measurement' rows in raw_data/")
    return np.array(rows)


def crop_range(shift, shift_min=SHIFT_MIN):
    """(start, stop) column indices of the window shift_min..SHIFT_MAX."""
    idx = np.where((shift >= shift_min) & (shift <= SHIFT_MAX))[0]
    return int(idx[0]), int(idx[-1]) + 1


def feature_operators(shift):
    """Fixed matrices of the model preprocessing.

    Returns (start, stop, M, H, noise_ratio). With R = X[:, start:stop]:
      R @ M   background-removed 1st derivative on the model window
      R @ H   high-frequency residual on the model window (noise estimate)
      noise_ratio converts residual energy into feature-noise energy (white noise).
    """
    s, e = crop_range(shift, MODEL_SHIFT_MIN)
    start, stop = s - BASELINE_CONTEXT, e + BASELINE_CONTEXT
    n = stop - start
    eye = np.eye(n)
    d2 = np.diff(eye, 2, axis=0)
    background = np.linalg.inv(eye + BASELINE_LAMBDA * d2.T @ d2)   # Whittaker smoother
    deriv = savgol_filter(eye, SG_WINDOW, SG_ORDER, deriv=1, axis=0)
    keep = slice(BASELINE_CONTEXT, BASELINE_CONTEXT + (e - s))
    M = (deriv @ (eye - background)).T[:, keep]
    H = (eye - savgol_filter(eye, NOISE_SMOOTH, SG_ORDER, axis=0)).T[:, keep]
    noise_ratio = np.trace(M.T @ M) / np.trace(H.T @ H)
    return start, stop, M, H, float(noise_ratio)


def features(X, shift):
    """Model features: background removal + SG 1st derivative, unit L2 norm."""
    start, stop, M, _, _ = feature_operators(shift)
    Z = np.asarray(X, dtype=float)[:, start:stop] @ M
    return Z / np.linalg.norm(Z, axis=1, keepdims=True).clip(1e-12)


def noise_fraction(X, shift):
    """Estimated share (0-1) of each feature vector's energy that is detector noise."""
    start, stop, M, H, ratio = feature_operators(shift)
    R = np.asarray(X, dtype=float)[:, start:stop]
    signal = ((R @ M) ** 2).sum(axis=1)
    noise = ((R @ H) ** 2).sum(axis=1)
    return np.clip(ratio * noise / np.maximum(signal, 1e-12), 0, 1)


def als_baseline(y, lam=1e4, p=0.005, n_iter=10):
    """Asymmetric least squares baseline (Eilers & Boelens)."""
    n = len(y)
    d = sparse.diags([1, -2, 1], [0, -1, -2], shape=(n, n - 2))
    penalty = lam * d.dot(d.T)
    w = np.ones(n)
    for _ in range(n_iter):
        z = spsolve(sparse.spdiags(w, 0, n, n) + penalty, w * y)
        w = p * (y > z) + (1 - p) * (y < z)
    return z


def baseline_corrected(X, shift):
    """Crop -> smooth -> ALS baseline removal. Returns (corrected, raw_crop, smooth)."""
    start, stop = crop_range(shift)
    raw = np.asarray(X, dtype=float)[:, start:stop]
    smooth = savgol_filter(raw, 9, 3, axis=1)
    return np.array([s - als_baseline(s) for s in smooth]), raw, smooth


def signal_to_noise(corrected, raw, smooth):
    """Peak height after baseline removal divided by high-frequency noise."""
    return corrected.max(axis=1) / np.std(raw - smooth, axis=1)
