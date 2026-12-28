"""Model features and training augmentation for the public-data model.

features():   background-removed spectrum -> 600-1750 cm-1 window ->
              Savitzky-Golay 1st derivative -> unit L2 norm.
              The derivative ignores broad humps (fluorescence, the holder
              background around 1060 cm-1) and keeps the sharp Raman peaks,
              which is what transfers between instruments. Tested against plain
              background-subtracted spectra: top-1 library match on our scans
              0.49 vs 0.22 (see README).
augment():    makes a clean public spectrum look like a scan from our
              instrument: peak shift (calibration), broadening (resolution),
              changed relative intensities (other laser/detector), empty-holder
              background and noise, partly missing high-wavenumber range.
remove_holder(): removes the direction of our empty-holder background (see
              holder_template) from the features of every spectrum.
"""
import numpy as np
from joblib import Parallel, delayed
from scipy.ndimage import gaussian_filter1d
from scipy.signal import savgol_filter

from common import AXIS, AXIS_STEP, als_baseline

FEAT_MIN = 600.0                 # model window start (below: filter-edge ripple)
FEAT_IDX = np.where(AXIS >= FEAT_MIN)[0]
N_FEAT = len(FEAT_IDX)
SG_WINDOW, SG_ORDER = 7, 2
BASE_LAMBDA = 1e4                # ALS background smoothness on the 2 cm-1 grid
EDGE = 4                         # points dropped at the ends of a covered range


def remove_background(y, mask):
    """ALS background removal over the covered part (480-1750 cm-1 context)."""
    out = np.zeros(len(y), dtype=np.float32)
    idx = np.where(mask)[0]
    if len(idx) < 30:
        return out
    seg = np.asarray(y[idx[0]: idx[-1] + 1], dtype=float)
    seg = seg - als_baseline(seg, lam=BASE_LAMBDA, p=0.01)
    out[idx[0]: idx[-1] + 1] = seg
    return out


def remove_background_many(Y, masks, n_jobs=-1):
    chunks = np.array_split(np.arange(len(Y)), max(1, min(len(Y) // 200, 64)))
    parts = Parallel(n_jobs=n_jobs)(
        delayed(lambda ix: np.array([remove_background(Y[i], masks[i]) for i in ix]))(ix)
        for ix in chunks)
    return np.vstack(parts)


def holder_template(blanks):
    """Feature-space direction of our instrument's empty-holder background.

    Average of the empty-holder scans (averaging removes the noise and keeps the
    holder peaks near 700 cm-1 and the hump near 1060 cm-1), as unit vector."""
    t = features(np.mean(blanks, axis=0, keepdims=True))
    return t / np.linalg.norm(t)


def remove_holder(F, template):
    """Remove the holder-background direction from features, renormalise.
    Applied the same way to public training spectra and to our scans."""
    if template is None:
        return F
    T = np.atleast_2d(template).astype(np.float32)
    F = F - (F @ T.T) @ T
    n = np.linalg.norm(F, axis=1, keepdims=True)
    return (F / np.clip(n, 1e-12, None)).astype(np.float32)


def features(B, masks=None):
    """Background-removed spectra (n, N_AXIS) -> model features (n, N_FEAT)."""
    B = np.atleast_2d(np.asarray(B, dtype=np.float32))
    if masks is None:
        masks = np.ones(B.shape, dtype=bool)
    D = savgol_filter(B, SG_WINDOW, SG_ORDER, deriv=1, axis=1)
    # derivative is invalid at the ends of a covered range: zero a few points
    m = masks.copy()
    for k in range(1, EDGE + 1):
        m[:, k:] &= masks[:, :-k]
        m[:, :-k] &= masks[:, k:]
    D = np.where(m, D, 0.0)[:, FEAT_IDX]
    n = np.linalg.norm(D, axis=1, keepdims=True)
    return (D / np.clip(n, 1e-12, None)).astype(np.float32)


# ------------------------------------------------------------------ augmentation
def _shift(B, delta_cm):
    """Move each spectrum by delta_cm (one value per row) along the axis."""
    out = np.empty_like(B)
    for i, d in enumerate(delta_cm):
        out[i] = np.interp(AXIS - d, AXIS, B[i], left=0.0, right=0.0)
    return out


def _broaden(B, sigma_cm):
    out = np.empty_like(B)
    bins = np.round(np.asarray(sigma_cm) * 2) / 2          # group equal sigmas
    for s in np.unique(bins):
        rows = bins == s
        out[rows] = gaussian_filter1d(B[rows], s / AXIS_STEP, axis=1, mode="nearest") if s > 0 else B[rows]
    return out


def _smooth_curve(n, rng, n_knots=6):
    x = np.linspace(0, 1, n_knots)
    t = np.linspace(0, 1, len(AXIS))
    return np.array([np.interp(t, x, rng.standard_normal(n_knots)) for _ in range(n)])


def augment(B, masks, blanks, rng, holder_prob=0.85):
    """Instrument-like copies of background-removed public spectra.

    B, masks : (n, N_AXIS) spectra and coverage masks
    blanks   : (k, N_AXIS) background-removed empty-holder scans of our
               instrument (no chemical), or None for public-only training
    Returns (B_aug, masks_aug).
    """
    n = len(B)
    B = np.clip(B, 0, None)                         # tiny negative wiggles: noise
    B = _shift(B, rng.uniform(-4, 4, n))
    B = _broaden(B, rng.uniform(1.0, 5.0, n))
    # other laser / detector: smooth change of relative intensities (x0.5-x2)
    B = B * np.exp(0.35 * _smooth_curve(n, rng))
    # peak-height non-linearity (strong vs weak peaks)
    B = np.clip(B, 0, None) ** rng.uniform(0.75, 1.25, (n, 1))
    B = B / np.clip(B.max(axis=1, keepdims=True), 1e-12, None)
    masks = masks.copy()
    # part of the high-wavenumber range missing (as in many public spectra)
    cut = rng.random(n) < 0.25
    for i in np.where(cut)[0]:
        masks[i, AXIS > rng.uniform(1250, 1750)] = False
    if blanks is not None and len(blanks):
        use = rng.random(n) < holder_prob
        j = rng.integers(0, len(blanks), n)
        strength = np.exp(rng.uniform(np.log(0.05), np.log(5.0), n)) * use
        bl = blanks[j] / np.clip(np.abs(blanks[j]).max(axis=1, keepdims=True), 1e-12, None)
        bl = _shift(bl, rng.uniform(-1, 1, n))
        B = B + strength[:, None] * bl
    # noise relative to the strongest peak: from very clean to weak scans
    noise = np.exp(rng.uniform(np.log(0.003), np.log(0.3), n))
    B = B + noise[:, None] * rng.standard_normal(B.shape)
    # slight left-over background curvature
    B = B + 0.03 * rng.standard_normal((n, 1)) * _smooth_curve(n, rng, 3)
    B = np.where(masks, B, 0.0)
    return B.astype(np.float32), masks


def augment_blanks(blanks, n, rng):
    """Empty-holder copies for the 'No signal' class."""
    j = rng.integers(0, len(blanks), n)
    bl = blanks[j] / np.clip(np.abs(blanks[j]).max(axis=1, keepdims=True), 1e-12, None)
    bl = _shift(bl, rng.uniform(-1.5, 1.5, n)) * rng.uniform(0.5, 2, (n, 1))
    bl = bl + np.exp(rng.uniform(np.log(0.002), np.log(0.3), (n, 1))) * rng.standard_normal(bl.shape)
    return bl.astype(np.float32), np.ones(bl.shape, dtype=bool)
