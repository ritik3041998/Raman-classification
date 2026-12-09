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
import glob
import os
import re

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.signal import savgol_filter
from scipy.sparse.linalg import spsolve

RAW_DIR = "raw_data"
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

INTENSITY_COLS = [f"Intensity_{i}" for i in range(1, N_POINTS + 1)]


LABEL_COLUMN = "Chemical_Name"


def load_labels(path):
    """Return DataFrame indexed by Test_No with columns label, batch.

    Columns are found by their header names (Test_No, Chemical_Name), so extra
    or reordered columns are fine. Blank rows separate batches.
    """
    rows, batch = [], 1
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
                continue
            label = row[i_label].strip() if i_label < len(row) else ""
            if not label or re.fullmatch(r"\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}", label):
                raise ValueError(f"{path}: Test_No {row[i_test]} has label '{label}' in "
                                 f"'{LABEL_COLUMN}'; it must be the chemical name")
            rows.append((int(float(row[i_test])), label, batch))
    return pd.DataFrame(rows, columns=["Test_No", "label", "batch"]).set_index("Test_No")


def load_spectra(intensity_path, shift_path):
    """Return (intensity DataFrame indexed by Test_No, raman shift axis)."""
    intensity = pd.read_csv(intensity_path).set_index("Test_No")
    shift = pd.read_csv(shift_path).iloc[0, 1:].to_numpy(dtype=float)
    return intensity, shift


def sessions():
    """Measurement session folders in raw_data/, oldest first."""
    return sorted(os.path.basename(os.path.dirname(p))
                  for p in glob.glob(os.path.join(RAW_DIR, "*", "main.csv")))


def load_all():
    """Combine every session into one DataFrame.

    Columns: session, Test_No, label, batch, Intensity_1..N. Returns (df, shift).
    All sessions must share the same Raman shift axis.
    """
    parts, shift = [], None
    for ses in sessions():
        d = os.path.join(RAW_DIR, ses)
        labels = load_labels(os.path.join(d, "main.csv"))
        intensity, ax = load_spectra(os.path.join(d, "intensity.csv"),
                                     os.path.join(d, "raman_shift.csv"))
        if shift is None:
            shift = ax
        elif not np.allclose(ax, shift):
            raise ValueError(f"session {ses} has a different Raman shift axis")
        df = labels.join(intensity, how="inner").reset_index()
        df.insert(0, "session", ses)
        parts.append(df)
    return pd.concat(parts, ignore_index=True), shift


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
