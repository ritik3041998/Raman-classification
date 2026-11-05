"""Shared data loading and spectral preprocessing for Raman classification."""
import csv

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.signal import savgol_filter
from scipy.sparse.linalg import spsolve
from sklearn.base import BaseEstimator, TransformerMixin

# Fingerprint window. Below ~450 cm-1 the laser-rejection filter edge dominates
# every spectrum; above ~1750 there is no signal for these chemicals.
SHIFT_MIN, SHIFT_MAX = 480.0, 1750.0


def load_labels(path="main.csv"):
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


def load_spectra(intensity_path="intensity.csv", shift_path="raman_shift.csv"):
    """Return (intensity DataFrame indexed by Test_No, raman shift axis)."""
    intensity = pd.read_csv(intensity_path).set_index("Test_No")
    shift = pd.read_csv(shift_path).iloc[0, 1:].to_numpy(dtype=float)
    return intensity, shift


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


class RamanPreprocessor(BaseEstimator, TransformerMixin):
    """Crop -> Savitzky-Golay smooth -> ALS baseline removal -> unit-norm."""

    def __init__(self, shift, shift_min=SHIFT_MIN, shift_max=SHIFT_MAX,
                 sg_window=9, sg_order=3, als_lam=1e4, als_p=0.005):
        self.shift = shift
        self.shift_min = shift_min
        self.shift_max = shift_max
        self.sg_window = sg_window
        self.sg_order = sg_order
        self.als_lam = als_lam
        self.als_p = als_p

    def fit(self, X, y=None):
        return self

    def mask(self):
        return (self.shift >= self.shift_min) & (self.shift <= self.shift_max)

    def transform(self, X):
        X = np.asarray(X, dtype=float)[:, self.mask()]
        X = savgol_filter(X, self.sg_window, self.sg_order, axis=1)
        X = np.array([s - als_baseline(s, self.als_lam, self.als_p) for s in X])
        return X / np.linalg.norm(X, axis=1, keepdims=True).clip(1e-12)


def signal_to_noise(X, shift):
    """Peak height after baseline removal divided by high-frequency noise."""
    m = (shift >= SHIFT_MIN) & (shift <= SHIFT_MAX)
    raw = np.asarray(X, dtype=float)[:, m]
    smooth = savgol_filter(raw, 9, 3, axis=1)
    corrected = np.array([s - als_baseline(s) for s in smooth])
    return corrected.max(axis=1) / np.std(raw - smooth, axis=1)
