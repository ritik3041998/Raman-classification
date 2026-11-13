"""Shared data loading, spectral preprocessing and quality checks.

Model features (also built into the ONNX graph, see export_onnx.py):
  crop to 480-1750 cm-1 -> Savitzky-Golay 1st derivative -> unit L2 norm.
The derivative removes the slowly varying fluorescence background and is a
fixed linear operator, so it runs inside ONNX with no extra code on the device.

ALS baseline removal is only used by the quality check (make_split.py).
"""
import csv
import glob
import os

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.signal import savgol_filter
from scipy.sparse.linalg import spsolve

RAW_DIR = "raw_data"
N_POINTS = 3594
# Fingerprint window. Below ~450 cm-1 the laser-rejection filter edge dominates
# every spectrum; above ~1750 there is no signal for these chemicals.
SHIFT_MIN, SHIFT_MAX = 480.0, 1750.0
SG_WINDOW, SG_ORDER = 15, 2

INTENSITY_COLS = [f"Intensity_{i}" for i in range(1, N_POINTS + 1)]


def load_labels(path):
    """Return DataFrame indexed by Test_No with columns label, batch."""
    rows, batch = [], 1
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            if not row or not row[0].strip():
                batch += 1
                continue
            rows.append((int(row[0]), row[3].strip(), batch))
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


def crop_range(shift):
    """(start, stop) column indices of the fingerprint window."""
    idx = np.where((shift >= SHIFT_MIN) & (shift <= SHIFT_MAX))[0]
    return int(idx[0]), int(idx[-1]) + 1


def sg_operator(n):
    """Matrix M such that x @ M equals the Savitzky-Golay 1st derivative of x."""
    return savgol_filter(np.eye(n), SG_WINDOW, SG_ORDER, deriv=1, axis=1)


def features(X, shift):
    """Model features: crop -> SG 1st derivative -> unit L2 norm."""
    start, stop = crop_range(shift)
    Z = np.asarray(X, dtype=float)[:, start:stop] @ sg_operator(stop - start)
    return Z / np.linalg.norm(Z, axis=1, keepdims=True).clip(1e-12)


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
