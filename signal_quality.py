"""Signal quality of every chemical in every session.

Per (chemical, session) it reports, as medians over the scans:
  snr            peak height / noise (quality check needs >= 5; good > 15)
  noise_fraction share of the model's features that is detector noise (0 clean, 1 noise)
  peak_counts    height of the chemical's main peak above the background (counts)
  main_peak      position of that peak (cm-1); the holder peaks 664/692 cm-1 are skipped
  fluorescence   broad background under the peaks / main peak height (high = fluorescent)
  peak_width     width of the main peak (cm-1, at half height); a Raman peak is
                 10-40 cm-1 wide, a broad hump (> 50) is fluorescence or another artefact
  peak_cv_pct    scan-to-scan variation of the main peak height (high = inconsistent
                 focus / spot / amount of sample)
  holder_ratio   692 cm-1 peak / main peak (> 1: the 692 peak is stronger than the
                 chemical's own peak: weak sample, or the chemical has its own peak there)
  rejected_pct   share of scans the quality check (make_split.py) rejected
and a verdict. Saves results/signal_quality.csv and results/signal_quality.png
(median spectrum of each chemical per session). Run make_split.py first.
"""
import matplotlib
import numpy as np
import pandas as pd
from scipy.signal import find_peaks, peak_widths

from preprocess import (INTENSITY_COLS, NO_SIGNAL, baseline_corrected, crop_range, load_all,
                        noise_fraction, signal_to_noise)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HOLDER_PEAKS = [664, 692]   # empty-holder peaks (cm-1), not the chemical's own
HOLDER_SKIP = 14            # cm-1 around them skipped when finding the main peak

df, shift = load_all()
X = df[INTENSITY_COLS].to_numpy(float)
corrected, raw, smooth = baseline_corrected(X, shift)
snr = signal_to_noise(corrected, raw, smooth)
nu = noise_fraction(X, shift)
start, stop = crop_range(shift)
s = shift[start:stop]
fp_window = (s >= 500) & (s <= 1700)
own_window = fp_window & ~np.any([np.abs(s - h) < HOLDER_SKIP for h in HOLDER_PEAKS], axis=0)
background = smooth - corrected          # baseline found by the ALS fit

rejected = pd.read_csv("data/rejected.csv")
rej_keys = set(zip(rejected.session, rejected.Test_No))
is_rej = np.array([(a, b) in rej_keys for a, b in zip(df.session, df.Test_No)])


def at(v, x, half=4):
    i = np.abs(s - x).argmin()
    return v[i - half:i + half + 1].max()


rows, curves = [], {}
for (label, ses), g in df.groupby(["label", "session"]):
    i = g.index.to_numpy()
    med = np.median(corrected[i], axis=0)
    curves[(label, ses)] = med
    if label == NO_SIGNAL:
        k_main, height, width, cv = None, np.nan, np.nan, np.nan
    else:
        # main peak: the most prominent local maximum outside the holder peaks
        pk, props = find_peaks(med, prominence=0)
        ok = own_window[pk]
        k_main = pk[ok][props["prominences"][ok].argmax()]
        height = np.median(corrected[i][:, k_main])
        width = peak_widths(med, [k_main], rel_height=0.5)[0][0] * abs(s[1] - s[0])
        h_scans = corrected[i][:, k_main]
        cv = 100 * h_scans.std() / max(abs(h_scans.mean()), 1e-9)
    holder = np.median([at(c, 692) for c in corrected[i]])
    bg = np.median(background[i][:, fp_window].mean(axis=1))
    rows.append({
        "chemical": label, "session": ses, "scans": len(i),
        "snr": np.median(snr[i]), "snr_min": snr[i].min(),
        "noise_fraction": np.median(nu[i]),
        "peak_counts": height,
        "main_peak": np.nan if k_main is None else round(float(s[k_main])),
        "peak_width": width, "peak_cv_pct": cv,
        "fluorescence": bg / height if height and height > 0 else np.nan,
        "holder_ratio": holder / height if height and height > 0 else np.nan,
        "rejected_pct": 100 * is_rej[i].mean(),
    })
q = pd.DataFrame(rows)


def verdict(r):
    if r.chemical == NO_SIGNAL:
        return "empty holder"
    issues = []
    if r.snr < 8:
        issues.append("weak signal")
    if r.noise_fraction > 0.5:
        issues.append("noisy")
    if r.peak_width > 50:
        issues.append("broad hump (fluorescence)")
    if r.peak_cv_pct > 50:
        issues.append("inconsistent scans")
    if r.holder_ratio > 1:
        issues.append("692 peak > own peak")
    if r.fluorescence > 20:
        issues.append("fluorescent")
    if r.rejected_pct > 30:
        issues.append(f"{r.rejected_pct:.0f}% rejected")
    return ", ".join(issues) or "good"


q["verdict"] = q.apply(verdict, axis=1)
q = q.sort_values(["chemical", "session"])
q.round({"snr": 1, "snr_min": 1, "noise_fraction": 2, "peak_counts": 0, "fluorescence": 1,
         "peak_width": 0, "peak_cv_pct": 0, "holder_ratio": 2, "rejected_pct": 0}).to_csv("results/signal_quality.csv", index=False)

pd.set_option("display.width", 200)
print(q.round({"snr": 1, "snr_min": 1, "noise_fraction": 2, "peak_counts": 0,
               "fluorescence": 1, "peak_width": 0, "peak_cv_pct": 0, "holder_ratio": 2, "rejected_pct": 0}).to_string(index=False))

chems = sorted(q.chemical.unique())
fig, axes = plt.subplots(len(chems), 1, figsize=(10, 2.1 * len(chems)), sharex=True)
for ax, c in zip(axes, chems):
    for ses in sorted(q.session[q.chemical == c]):
        ax.plot(s, curves[(c, ses)], lw=1, label=ses)
    for h in HOLDER_PEAKS:
        ax.axvline(h, color="gray", lw=0.6, ls="--")
    v = q[q.chemical == c]
    ax.set_title(f"{c}: " + "; ".join(f"{r.session} SNR {r.snr:.0f}, {r.verdict}"
                                       for r in v.itertuples()), fontsize=9, loc="left")
    ax.legend(fontsize=7, loc="upper right")
    ax.set_ylabel("counts", fontsize=8)
axes[-1].set_xlabel("Raman shift (cm-1); dashed: holder peaks")
axes[-1].set_xlim(480, 1750)
plt.tight_layout()
plt.savefig("results/signal_quality.png", dpi=90)
print("\nSaved results/signal_quality.csv and results/signal_quality.png")
