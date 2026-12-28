"""Shared pieces of the public-data model: common axis, preprocessing, names.

Every spectrum (public library or our own instrument) goes through the SAME
steps, so a model trained on public spectra can be applied to our scans:

  1. resample onto one Raman-shift axis (AXIS_MIN..AXIS_MAX cm-1, AXIS_STEP)
  2. remove the background (asymmetric least squares, "ALS")
  3. broaden to the resolution of our instrument (public spectra are sharper)
  4. scale to unit length (L2 norm); parts of the axis a public spectrum
     does not cover are set to 0 and remembered in a coverage mask

This module is independent of the main project code (preprocess.py, train.py,
...), which is not used or changed.
"""
import re

import numpy as np
from scipy import sparse
from scipy.ndimage import gaussian_filter1d
from scipy.sparse.linalg import splu

# ---------------------------------------------------------------- axis
# Below ~480 cm-1 our instrument's laser-rejection filter edge dominates;
# above ~1750 cm-1 none of our chemicals has useful peaks (and many public
# spectra stop at ~1300).
AXIS_MIN, AXIS_MAX, AXIS_STEP = 480.0, 1750.0, 2.0
AXIS = np.arange(AXIS_MIN, AXIS_MAX + AXIS_STEP / 2, AXIS_STEP)
N_AXIS = len(AXIS)

# Minimum part of AXIS a public spectrum must cover to be used (fraction).
MIN_COVERAGE = 0.55

# ---------------------------------------------------------------- preprocessing
ALS_LAMBDA = 1e5        # background smoothness (larger = smoother background)
ALS_P = 0.01            # asymmetry (small = background stays below the peaks)
ALS_ITER = 10
# Resolution of our instrument, as Gaussian sigma in cm-1 (FWHM = 2.355 sigma).
# Measured on sharp single peaks of our scans (see README).
OWN_SIGMA_CM = 4.0


def _als_operator(n, lam=ALS_LAMBDA):
    d = sparse.diags([1, -2, 1], [0, 1, 2], shape=(n - 2, n))
    return lam * (d.T @ d)


_PENALTY = {}


def als_baseline(y, lam=ALS_LAMBDA, p=ALS_P, n_iter=ALS_ITER):
    """Asymmetric least squares background (Eilers & Boelens 2005)."""
    n = len(y)
    key = (n, lam)
    if key not in _PENALTY:
        _PENALTY[key] = _als_operator(n, lam).tocsc()
    penalty = _PENALTY[key]
    w = np.ones(n)
    z = y
    for _ in range(n_iter):
        W = sparse.diags(w, 0, format="csc")
        z = splu(W + penalty).solve(w * y)
        w_new = np.where(y > z, p, 1 - p)
        if np.array_equal(w_new, w):
            break
        w = w_new
    return z


def resample(wn, y, axis=AXIS):
    """Linear interpolation onto `axis`. Returns (values, coverage mask)."""
    wn = np.asarray(wn, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(wn) & np.isfinite(y)
    wn, y = wn[ok], y[ok]
    order = np.argsort(wn)
    wn, y = wn[order], y[order]
    wn, keep = np.unique(wn, return_index=True)
    y = y[keep]
    mask = (axis >= wn[0]) & (axis <= wn[-1])
    out = np.zeros(len(axis))
    if mask.sum() >= 2:
        out[mask] = np.interp(axis[mask], wn, y)
    return out, mask


def preprocess_one(y, mask, sigma_cm=0.0):
    """Background removal + optional broadening + unit L2 norm on covered points."""
    out = np.zeros(len(y))
    idx = np.where(mask)[0]
    if len(idx) < 20:
        return out
    seg = y[idx[0]: idx[-1] + 1].astype(float)
    seg = seg - als_baseline(seg)
    if sigma_cm > 0:
        seg = gaussian_filter1d(seg, sigma_cm / AXIS_STEP, mode="nearest")
    # small negative wiggles are noise; large negative values are baseline errors
    seg = np.clip(seg, 0, None)
    out[idx[0]: idx[-1] + 1] = seg
    n = np.linalg.norm(out)
    return out / n if n > 0 else out


def preprocess_many(Y, masks, sigma_cm=0.0):
    return np.array([preprocess_one(y, m, sigma_cm) for y, m in zip(Y, masks)])


# ---------------------------------------------------------------- names
def name_key(name):
    """Lower case, no spaces/dashes/commas: 'Dimethyl Sulfoxide' -> 'dimethylsulfoxide'."""
    return re.sub(r"[\s_\-,'()\[\]\.]", "", str(name).lower())


# Different names of the same chemical in public sources and in our main.csv.
# Left: name_key() of any spelling. Right: the one name the model uses
# (our own spelling where we have that chemical).
SYNONYMS = {
    # sodium nitrate
    "nitratine": "Sodium Nitrate", "sodiumnitrate": "Sodium Nitrate",
    "sodanitre": "Sodium Nitrate", "chilesaltpeter": "Sodium Nitrate",
    # potassium nitrate
    "niter": "Potassium Nitrate", "nitre": "Potassium Nitrate",
    "saltpeter": "Potassium Nitrate", "saltpetre": "Potassium Nitrate",
    "potassiumnitrate": "Potassium Nitrate",
    # potassium dichromate
    "lopezite": "Potassium Dichromate", "potassiumdichromate": "Potassium Dichromate",
    # paracetamol
    "paracetamol": "Paracetamol", "acetaminophen": "Paracetamol",
    "4acetamidophenol": "Paracetamol",
    # DMSO
    "dimethylsulfoxide": "DMSO", "dimethylsulphoxide": "DMSO", "dmso": "DMSO",
    # zinc (our "Zinc Dust")
    "zinc": "Zinc", "zincdust": "Zinc", "zincpowder": "Zinc",
    # our other chemicals, in case a future public source has them
    "urea": "Urea", "carbamide": "Urea",
    "naphthalene": "Napthalene", "napthalene": "Napthalene",
    "ammoniumnitrate": "Ammonium Nitrate",
    "potassiumchlorate": "Potassium Chlorate",
    "camphor": "Camphor",
    "4nitrobenzoicacid": "PNBA", "pnitrobenzoicacid": "PNBA", "pnba": "PNBA",
    "246trinitrotoluene": "TNT", "trinitrotoluene": "TNT", "tnt": "TNT",
    "135trinitrobenzene": "TNB", "trinitrobenzene": "TNB", "tnb": "TNB",
    "24dinitrotoluene": "DNT", "dinitrotoluene": "DNT", "dnt": "DNT",
    "rdx": "RDX", "hexogen": "RDX", "cyclotrimethylenetrinitramine": "RDX",
    "ethylenediamine": "Ethylene Diamine", "ureanitrate": "Urea Nitrate",
    "potassiumperchlorate": "Potassium Perchlorate",
}


def canonical(name):
    """One spelling per chemical (synonyms merged, otherwise tidy title case)."""
    name = " ".join(str(name).replace(" ", " ").split())
    key = name_key(name)
    if key in SYNONYMS:
        return SYNONYMS[key]
    return name[:1].upper() + name[1:]
