"""Why are our scans harder to identify than the public spectra? A signal analysis.

    python analyze_signal.py            # -> results/*.csv, figures/*.png (about 1 minute)

Reads only: raw_data/ (our scans: spectrum.csv has the raw detector readings),
the public library cache and the trained public model (public_model/). Nothing
else in the project is changed.

For the chemicals in both datasets (Potassium Dichromate, Paracetamol, DMSO,
Potassium Nitrate, Sodium Nitrate) it measures:
  1. detector budget   raw counts of the Sample and Ambient readings, saturation,
                       how much of the 14-bit range the Raman peaks use
  2. signal quality    peak height above the background, noise, signal-to-noise
                       ratio (SNR) and peak-to-background ratio, ours vs public
  3. spectral shape    our average spectrum vs the public one: similarity, peak
                       shift (calibration), peak width (resolution), relative
                       peak heights (detector response), overlap with the
                       empty-holder background
  4. SNR vs result     how often the public model is right at each SNR
  5. averaging test    average k scans of the same sample (= k times the signal
                       collection time) and predict again: does more signal fix it?
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PM = os.path.join(ROOT, "public_model")
sys.path.insert(0, PM)

from common import AXIS, als_baseline, resample  # noqa: E402
from features import features, remove_background, remove_holder  # noqa: E402
from own_data import NO_SIGNAL, clean_truth, load_own, session_folders  # noqa: E402
from public_data import build_library  # noqa: E402
from public_predictor import PublicRamanModel  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy.signal import find_peaks  # noqa: E402

RES = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "figures")
COMMON = ["Potassium Dichromate", "Paracetamol", "DMSO", "Potassium Nitrate", "Sodium Nitrate"]
FULL_SCALE = 16383            # 14-bit detector (highest reading seen: 16383.75 = 4-frame average)
REGION = (480.0, 1750.0)      # Raman window the public model uses
BG_LAMBDA, BG_P = 1e4, 0.01   # same background removal as the public model
RNG = np.random.default_rng(0)

# colours: validated default palette, light surface (dataviz skill, references/palette.md)
C_PUBLIC, C_OWN, C_HOLDER = "#257de0", "#f47230", "#00b894"
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.titlecolor": INK, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "figure.facecolor": "#ffffff", "axes.facecolor": "#ffffff",
    "lines.linewidth": 2, "savefig.dpi": 150, "savefig.bbox": "tight",
})


# ------------------------------------------------------------------ helpers
def noise_sigma(y):
    """Robust white-noise level from second differences (peaks are sparse, so the
    median ignores them): sigma = MAD(d2 y) / 0.6745 / sqrt(6)."""
    d2 = np.diff(np.asarray(y, float), 2)
    return float(np.median(np.abs(d2 - np.median(d2))) / 0.6745 / np.sqrt(6))


def peak_at(r, pos, half_window=10.0):
    """Highest point of background-removed spectrum r within pos +- half_window cm-1."""
    sel = np.abs(AXIS - pos) <= half_window
    k = np.argmax(np.where(sel, r, -np.inf))
    return float(r[k]), int(k)


def fwhm(r, k):
    """Full width at half maximum (cm-1) of the peak at index k of r (linear interpolation)."""
    h = r[k] / 2
    if r[k] <= 0:
        return np.nan
    i = k
    while i > 0 and r[i] > h:
        i -= 1
    j = k
    while j < len(r) - 1 and r[j] > h:
        j += 1
    if i == 0 or j == len(r) - 1:
        return np.nan
    left = AXIS[i] + (h - r[i]) / (r[i + 1] - r[i]) * (AXIS[i + 1] - AXIS[i])
    right = AXIS[j - 1] + (r[j - 1] - h) / (r[j - 1] - r[j]) * (AXIS[j] - AXIS[j - 1])
    return float(right - left)


def background_split(y, mask=None):
    """(Raman part, background) of a spectrum on AXIS, over its covered range."""
    mask = np.ones(len(y), bool) if mask is None else mask
    idx = np.where(mask)[0]
    r = np.full(len(y), np.nan)
    bl = np.full(len(y), np.nan)
    seg = np.asarray(y[idx[0]: idx[-1] + 1], float)
    b = als_baseline(seg, lam=BG_LAMBDA, p=BG_P)
    r[idx[0]: idx[-1] + 1] = seg - b
    bl[idx[0]: idx[-1] + 1] = b
    return r, bl


def read_raw_counts(folder):
    """{Test_No: (raman_shift, ambient, sample)} from a session's spectrum.csv."""
    out, test, rows = {}, None, {}
    with open(os.path.join(folder, "spectrum.csv"), encoding="utf-8-sig") as f:
        for line in f:
            parts = line.rstrip("\n").split(",")
            if parts[0].startswith("Test "):
                test, rows = int(parts[0].split()[1]), {}
            elif parts[0] in ("Raman Shift", "Ambient Measurement", "Sample Reading"):
                rows[parts[0]] = np.array(parts[1:], float)
                if len(rows) == 3:
                    out[test] = (rows["Raman Shift"], rows["Ambient Measurement"], rows["Sample Reading"])
    return out


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, name))
    plt.close(fig)
    print(f"  figure {name}")


# ------------------------------------------------------------------ main
def main():
    os.makedirs(RES, exist_ok=True)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    model = PublicRamanModel()
    lib = build_library(verbose=False)
    meta, Xres = load_own(verbose=False)          # corrected intensity (sample - ambient) on AXIS
    truth = meta["truth"].to_numpy()

    # ---------------------------------------------------------- 1. detector budget (raw counts)
    print("1. detector budget")
    raw = {os.path.basename(f): read_raw_counts(f) for f in session_folders(verbose=False)}
    budget = []
    for i, r in meta.iterrows():
        sh, amb, smp = raw[r["session"]][int(r["Test_No"])]
        reg = (sh >= REGION[0]) & (sh <= REGION[1])
        sat = smp >= FULL_SCALE
        budget.append({
            "laser_line_saturated": bool(sat[np.abs(sh) < 150].any()),
            "saturated_pixels": int(sat.sum()),
            "saturated_in_raman_window": bool(sat[reg].any()),
            "saturated_300_700": bool(sat[(sh >= 300) & (sh <= 700)].any()),
            "ambient_counts": float(np.median(amb[reg])),
            "sample_max_counts": float(smp[reg].max()),
            "detector_fill_pct": float(100 * smp[reg].max() / FULL_SCALE),
            "laser_line_counts": float(smp[np.abs(sh) < 150].max()),
        })
    per_scan = pd.concat([meta.reset_index(drop=True), pd.DataFrame(budget)], axis=1)

    # ---------------------------------------------------------- 2. signal quality, ours
    print("2. signal quality")
    R_own = np.zeros_like(Xres)
    BL_own = np.zeros_like(Xres)
    for i, y in enumerate(Xres):
        R_own[i], BL_own[i] = background_split(y)
    per_scan["noise_counts"] = [noise_sigma(y) for y in Xres]
    win = (AXIS >= 500) & (AXIS <= REGION[1])
    per_scan["max_peak_counts"] = [float(np.nanmax(np.where(win, r, np.nan))) for r in R_own]

    # public spectra of the common chemicals: reference peaks, SNR
    pub_rows, ref_peaks, pub_mean, pub_R = [], {}, {}, {}
    for chem in COMMON:
        idx = np.where(lib["name"] == chem)[0]
        rs = []
        for j in idx:
            r, bl = background_split(lib["Xraw"][j], lib["mask"][j])
            rs.append((j, r, bl))
        # reference: mean of max-normalised public spectra
        stack = np.array([np.nan_to_num(r / np.nanmax(np.where(win, r, np.nan))) for _, r, _ in rs])
        mean = stack.mean(0)
        pub_mean[chem] = mean
        pub_R[chem] = rs
        pk, _ = find_peaks(np.where(win, mean, 0), distance=10, prominence=0.05)
        pk = pk[np.argsort(-mean[pk])][:4]
        ref_peaks[chem] = [float(AXIS[k]) for k in pk]
        main_pos = ref_peaks[chem][0]
        for j, r, bl in rs:
            h, k = peak_at(np.nan_to_num(r, nan=-np.inf), main_pos)
            covered = lib["mask"][j]
            sig = noise_sigma(lib["Xraw"][j][covered])
            pub_rows.append({"chemical": chem, "source": str(lib["source"][j]), "laser_nm": int(lib["laser"][j]),
                             "sample": str(lib["sample"][j]), "main_peak_cm1": main_pos,
                             "peak_height": h, "noise": sig, "snr": h / sig if sig > 0 else np.nan,
                             "background_at_peak": float(bl[k]),
                             "peak_to_background": h / bl[k] if bl[k] > 0 else np.nan})
    pub = pd.DataFrame(pub_rows)
    pub.to_csv(os.path.join(RES, "public_signal_per_spectrum.csv"), index=False)

    # our scans at the same reference peak
    main_h, snr, pbr, bg_at = [], [], [], []
    for i, t in enumerate(truth):
        if t in ref_peaks:
            h, k = peak_at(R_own[i], ref_peaks[t][0])
            main_h.append(h); bg_at.append(float(BL_own[i][k]))
            snr.append(h / per_scan.at[i, "noise_counts"]); pbr.append(h / BL_own[i][k] if BL_own[i][k] > 0 else np.nan)
        else:
            main_h.append(np.nan); bg_at.append(np.nan); snr.append(np.nan); pbr.append(np.nan)
    per_scan["main_peak_counts"] = main_h
    per_scan["background_at_peak_counts"] = bg_at
    per_scan["snr"] = snr
    per_scan["peak_to_background"] = pbr

    # holder share: energy of each scan's model features along the holder direction
    t = np.atleast_2d(model.holder_template).astype(np.float32)
    F_own = features(np.array([remove_background(y, np.ones(len(y), bool)) for y in Xres]))
    per_scan["holder_share"] = ((F_own @ t.T)[:, 0] ** 2).astype(float)

    # predictions of the public model (public_model/results/own_predictions.csv)
    pred = pd.read_csv(os.path.join(PM, "results", "own_predictions.csv"))
    per_scan = per_scan.merge(pred[["session", "Test_No", "prediction", "outcome", "confidence", "top3"]],
                              on=["session", "Test_No"], how="left")
    per_scan["top1_correct"] = [isinstance(tp, str) and tp.startswith(f"{tr} ") for tr, tp
                                in zip(per_scan["truth"], per_scan["top3"])]
    per_scan["final_correct"] = per_scan["prediction"] == per_scan["truth"]
    per_scan.to_csv(os.path.join(RES, "own_signal_per_scan.csv"), index=False)

    # ---------------------------------------------------------- 3. spectral shape ours vs public
    print("3. spectral shape")
    holder_idx = np.where(truth == NO_SIGNAL)[0]
    holder_mean = R_own[holder_idx].mean(0)
    shape_rows, own_mean = [], {}
    for chem in COMMON:
        ii = np.where(truth == chem)[0]
        om = R_own[ii].mean(0)
        own_mean[chem] = om
        pm = pub_mean[chem]
        a = np.where(win, om, 0); b = np.where(win, pm, 0)
        cos_raw = float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))
        # calibration shift: cross-correlation lag (2 cm-1 steps), parabolic refinement
        lags = np.arange(-12, 13)
        cc = np.array([np.dot(np.roll(a, L), b) for L in lags])
        k = int(np.argmax(cc))
        frac = 0.0
        if 0 < k < len(lags) - 1:
            den = cc[k - 1] - 2 * cc[k] + cc[k + 1]
            frac = 0.5 * (cc[k - 1] - cc[k + 1]) / den if den != 0 else 0.0
        shift_cm = -float((lags[k] + frac) * (AXIS[1] - AXIS[0]))    # + = our peaks at higher shift
        main_pos = ref_peaks[chem][0]
        ho, ko = peak_at(om, main_pos)
        hp, kp = peak_at(pm, main_pos)
        rel = []
        for pos in ref_peaks[chem][1:]:
            o_h, _ = peak_at(om, pos + shift_cm); p_h, _ = peak_at(pm, pos)
            rel.append(f"{pos:.0f}: ours {o_h / ho:.2f} / public {p_h / hp:.2f}")
        # model-feature similarity of our average scan to the public average (best case, no noise)
        mask = np.ones(len(AXIS), bool)
        Fo = remove_holder(features(remove_background(Xres[ii].mean(0), mask)[None]), model.holder_template)
        jj = np.where(lib["name"] == chem)[0]
        Fp = remove_holder(features(np.array([remove_background(lib["Xraw"][j], lib["mask"][j]) for j in jj]),
                                    lib["mask"][jj]), model.holder_template)
        Fp_raw = features(np.array([remove_background(lib["Xraw"][j], lib["mask"][j]) for j in jj]), lib["mask"][jj])
        s = per_scan[per_scan["truth"] == chem]
        ps = pub[pub["chemical"] == chem]
        avg_pred = model.predict(Xres[ii].mean(0)[None], AXIS)[0]
        shape_rows.append({
            "chemical": chem, "our_scans": len(ii), "public_spectra": len(jj),
            "main_peak_cm1": round(main_pos, 1),
            "our_median_snr": round(float(s["snr"].median()), 1),
            "public_median_snr": round(float(ps["snr"].median()), 1),
            "our_median_peak_counts": round(float(s["main_peak_counts"].median()), 1),
            "our_median_noise_counts": round(float(s["noise_counts"].median()), 2),
            "our_median_peak_to_background": round(float(s["peak_to_background"].median()), 3),
            "public_median_peak_to_background": round(float(ps["peak_to_background"].median()), 3),
            "our_median_detector_fill_pct": round(float(s["detector_fill_pct"].median()), 1),
            "shape_similarity_avg_vs_public": round(cos_raw, 3),
            "feature_similarity_avg_vs_public": round(float((Fo @ Fp.T).max()), 3),
            "peak_shift_cm1": round(shift_cm, 1),
            "fwhm_ours_cm1": round(fwhm(om, ko), 1), "fwhm_public_cm1": round(fwhm(pm, kp), 1),
            "relative_peak_heights": "; ".join(rel),
            "holder_share_public": round(float(((Fp_raw @ t.T)[:, 0] ** 2).mean()), 3),
            "holder_share_ours": round(float(s["holder_share"].median()), 3),
            "top1_correct_pct": round(100 * float(s["top1_correct"].mean()), 1),
            "final_correct_pct": round(100 * float(s["final_correct"].mean()), 1),
            "average_of_all_scans_predicted_as": f"{avg_pred['label']} (top 1 {avg_pred['model_top1']}, "
                                                 f"{100 * avg_pred['confidence']:.0f} %)",
        })
    shape = pd.DataFrame(shape_rows)
    # the empty holder itself, for scale
    hs = per_scan[per_scan["truth"] == NO_SIGNAL]
    holder_row = {"empty_holder_scans": len(hs), "median_max_peak_counts": float(hs["max_peak_counts"].median()),
                  "median_noise_counts": float(hs["noise_counts"].median())}
    shape.to_csv(os.path.join(RES, "comparison_by_chemical.csv"), index=False)

    # ---------------------------------------------------------- 4. SNR vs result
    print("4. SNR vs result")
    c = per_scan[per_scan["truth"].isin(COMMON)].copy()
    bins = [0, 5, 10, 20, 40, np.inf]
    labels = ["< 5", "5-10", "10-20", "20-40", "> 40"]
    c["snr_bin"] = pd.cut(c["snr"], bins, labels=labels, right=False)
    snr_tab = c.groupby("snr_bin", observed=False).agg(
        scans=("snr", "size"), top1_correct_pct=("top1_correct", lambda v: 100 * v.mean()),
        final_correct_pct=("final_correct", lambda v: 100 * v.mean())).round(1)
    snr_tab.to_csv(os.path.join(RES, "result_by_snr.csv"))

    # ---------------------------------------------------------- 5. averaging test
    print("5. averaging test (predicting averaged scans)")
    ks = [1, 2, 4, 8, 16, 32]
    avg_rows = []
    for chem in COMMON:
        for ses in sorted(meta.loc[meta["truth"] == chem, "session"].unique()):
            ii = np.where((truth == chem) & (meta["session"].to_numpy() == ses))[0]
            for k in ks + ["all"]:
                kk = len(ii) if k == "all" else k
                if kk > len(ii) or (k != "all" and k == len(ii)):
                    continue
                draws = 1 if k == "all" else min(20, len(ii))
                Xs = np.array([Xres[RNG.choice(ii, kk, replace=False)].mean(0) for _ in range(draws)])
                res = model.predict(Xs, AXIS)
                for x, r in zip(Xs, res):
                    rr, _ = background_split(x)
                    h, _ = peak_at(rr, ref_peaks[chem][0])
                    avg_rows.append({"chemical": chem, "session": ses, "scans_averaged": kk,
                                     "all_scans": k == "all", "snr": h / noise_sigma(x),
                                     "top1_correct": r["model_top1"] == chem, "final_correct": r["label"] == chem,
                                     "answer": r["label"], "confidence": r["confidence"]})
    avg = pd.DataFrame(avg_rows)
    avg.to_csv(os.path.join(RES, "averaging_test.csv"), index=False)
    avg_tab = avg[~avg["all_scans"]].groupby(["chemical", "scans_averaged"]).agg(
        draws=("snr", "size"), median_snr=("snr", "median"),
        top1_correct_pct=("top1_correct", lambda v: 100 * v.mean()),
        final_correct_pct=("final_correct", lambda v: 100 * v.mean())).round(1)
    avg_tab.to_csv(os.path.join(RES, "averaging_summary.csv"))

    # ---------------------------------------------------------- figures
    print("figures")
    fig_budget(per_scan, raw)
    fig_spectra(own_mean, pub_mean, holder_mean, ref_peaks, shape)
    fig_snr(per_scan, pub)
    fig_result_by_snr(snr_tab)
    fig_averaging(avg_tab)

    # ---------------------------------------------------------- console summary
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print("\nDETECTOR BUDGET (all %d scans)" % len(per_scan))
    print(f"  laser line saturated in {per_scan['laser_line_saturated'].mean():.0%} of scans; "
          f"saturation reaches 300-700 cm-1 in {per_scan['saturated_300_700'].mean():.0%}")
    print(f"  Raman window 480-1750 cm-1: ambient/dark level {per_scan['ambient_counts'].median():.0f} counts, "
          f"highest sample reading {per_scan['sample_max_counts'].median():.0f} counts "
          f"(median) = {per_scan['detector_fill_pct'].median():.1f} % of the {FULL_SCALE}-count range")
    print(f"  empty holder: strongest holder feature {holder_row['median_max_peak_counts']:.0f} counts, "
          f"noise {holder_row['median_noise_counts']:.1f} counts")
    print("\nOURS vs PUBLIC, by chemical")
    print(shape.drop(columns=["relative_peak_heights"]).T.to_string())
    print("\nRelative peak heights (to the main peak):")
    for _, r in shape.iterrows():
        print(f"  {r['chemical']}: {r['relative_peak_heights']}")
    print("\nPUBLIC MODEL RESULT BY SNR (our scans of the 5 common chemicals)")
    print(snr_tab.to_string())
    print("\nAVERAGING TEST (top-1 / final correct %, by number of averaged scans)")
    print(avg_tab.reset_index().pivot(index="chemical", columns="scans_averaged",
                                      values="top1_correct_pct").to_string())
    print(avg_tab.reset_index().pivot(index="chemical", columns="scans_averaged",
                                      values="final_correct_pct").to_string())
    allr = avg[avg["all_scans"]]
    print("\nAll scans of a session averaged:")
    for _, r in allr.iterrows():
        print(f"  {r['chemical']:22s} {r['session']}: {r['scans_averaged']:3d} scans, SNR {r['snr']:.0f} -> "
              f"{r['answer']} (conf {r['confidence']:.2f})")
    print(f"\nSaved tables in {RES} and figures in {FIG}")


# ------------------------------------------------------------------ figures
def fig_budget(per_scan, raw):
    s = per_scan[per_scan["truth"] == "Potassium Nitrate"]
    row = s.iloc[(s["sample_max_counts"] - s["sample_max_counts"].median()).abs().argsort().iloc[0]]
    sh, amb, smp = raw[row["session"]][int(row["Test_No"])]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1.3, 1]})
    for ax in (a1, a2):
        ax.plot(sh, smp, color=C_OWN, lw=1.2)
        ax.plot(sh, amb, color=INK2, lw=1.0)
        ax.axvspan(*REGION, color=C_PUBLIC, alpha=0.07, lw=0)
    a1.axhline(FULL_SCALE, color=INK, lw=1, ls="--")
    a1.text(-1450, FULL_SCALE * 0.96, f"full scale\n{FULL_SCALE} counts", color=INK, va="top")
    a1.annotate("laser line (0 cm$^{-1}$): saturated", xy=(0, FULL_SCALE), xytext=(700, 12000),
                color=INK, arrowprops=dict(arrowstyle="-", color=INK2))
    a1.text(np.mean(REGION), 2500, "Raman window\nused by the model", ha="center", color=INK2)
    a1.set_xlim(-1500, 3000); a1.set_ylim(0, FULL_SCALE * 1.05)
    a1.set_xlabel("Raman shift (cm$^{-1}$)"); a1.set_ylabel("detector counts")
    a1.set_title(f"A typical Potassium Nitrate scan ({row['session']}, Test {int(row['Test_No'])})", loc="left")
    reg = (sh >= REGION[0] - 20) & (sh <= REGION[1])
    a2.set_xlim(REGION[0] - 20, REGION[1])
    lo, hi = amb[reg].min(), smp[reg].max()
    a2.set_ylim(lo - 70, hi + 60)
    a2.set_xlabel("Raman shift (cm$^{-1}$)")
    a2.set_title("Same scan, Raman window only", loc="left")
    a2.text(REGION[1] - 10, np.median(smp[reg]) + 0.35 * (hi - np.median(smp[reg])), "sample reading",
            color=INK, ha="right")
    a2.text(REGION[0] + 10, lo - 12, "ambient (dark + room light)", color=INK2, ha="left", va="top")
    fill = 100 * smp[reg].max() / FULL_SCALE
    a2.text(0.02, 0.97, f"highest reading {smp[reg].max():.0f} counts = {fill:.1f} % of full scale",
            transform=a2.transAxes, va="top", color=INK)
    save(fig, "1_detector_budget.png")


def fig_spectra(own_mean, pub_mean, holder_mean, ref_peaks, shape):
    fig, axes = plt.subplots(len(COMMON), 1, figsize=(10, 2.4 * len(COMMON)), sharex=True)
    win = (AXIS >= 500) & (AXIS <= REGION[1])
    for ax, chem in zip(axes, COMMON):
        om = own_mean[chem]
        h_own, _ = peak_at(om, ref_peaks[chem][0])
        pm = pub_mean[chem] / pub_mean[chem][np.argmin(np.abs(AXIS - ref_peaks[chem][0]))] * h_own
        ax.plot(AXIS, holder_mean, color=C_HOLDER, lw=1.2)
        ax.plot(AXIS, pm, color=C_PUBLIC, lw=1.6)
        ax.plot(AXIS, om, color=C_OWN, lw=1.6)
        r = shape[shape["chemical"] == chem].iloc[0]
        ax.set_title(f"{chem}: our average of {r['our_scans']} scans vs {r['public_spectra']} public spectra "
                     f"(shape similarity {r['shape_similarity_avg_vs_public']:.2f})", loc="left", fontsize=10)
        top = max(np.nanmax(np.where(win, om, np.nan)), np.nanmax(np.where(win, pm, np.nan)))
        ax.set_ylim(-0.12 * top, 1.12 * top)
        ax.set_ylabel("counts")
    fig.text(0.07, 1.0, "public (mean, scaled to our main peak)", color=C_PUBLIC, fontweight="bold")
    fig.text(0.42, 1.0, "ours (mean)", color=C_OWN, fontweight="bold")
    fig.text(0.56, 1.0, "empty holder (mean, same counts scale)", color=C_HOLDER, fontweight="bold")
    axes[-1].set_xlim(480, REGION[1])
    axes[-1].set_xlabel("Raman shift (cm$^{-1}$), background removed")
    fig.tight_layout()
    save(fig, "2_spectra_ours_vs_public.png")


def fig_snr(per_scan, pub):
    fig, ax = plt.subplots(figsize=(9, 4))
    for y, chem in enumerate(COMMON):
        o = per_scan.loc[per_scan["truth"] == chem, "snr"].clip(lower=0.5)
        p = pub.loc[pub["chemical"] == chem, "snr"].clip(lower=0.5)
        jo = RNG.uniform(-0.12, 0.12, len(o)); jp = RNG.uniform(-0.12, 0.12, len(p))
        ax.scatter(o, y + 0.18 + jo, s=16, color=C_OWN, alpha=0.55, lw=0)
        ax.scatter(p, y - 0.18 + jp, s=22, color=C_PUBLIC, alpha=0.8, lw=0)
        ax.plot([o.median()] * 2, [y + 0.02, y + 0.34], color=INK, lw=2)
        ax.plot([p.median()] * 2, [y - 0.34, y - 0.02], color=INK, lw=2)
    ax.set_xscale("log")
    ax.set_yticks(range(len(COMMON))); ax.set_yticklabels(COMMON)
    ax.invert_yaxis()
    ax.set_xlabel("signal-to-noise ratio of the main Raman peak (log scale); black tick = median")
    ax.set_title("Our scans have far lower signal-to-noise than the public spectra", loc="left")
    ax.grid(axis="y", visible=False)
    ax.text(1.0, 1.02, "ours", color=C_OWN, transform=ax.transAxes, ha="right", fontweight="bold")
    ax.text(0.92, 1.02, "public", color=C_PUBLIC, transform=ax.transAxes, ha="right", fontweight="bold")
    save(fig, "3_snr_ours_vs_public.png")


def fig_result_by_snr(tab):
    fig, ax = plt.subplots(figsize=(7.5, 4))
    x = np.arange(len(tab))
    ax.plot(x, tab["top1_correct_pct"], color=C_PUBLIC, marker="o", ms=7)
    ax.plot(x, tab["final_correct_pct"], color=C_OWN, marker="o", ms=7)
    for i, (n, v) in enumerate(zip(tab["scans"], tab["top1_correct_pct"])):
        ax.text(i, v + 4, f"{v:.0f} %", ha="center", color=INK, fontsize=9)
        ax.text(i, -12, f"n={n}", ha="center", color=INK2, fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(tab.index)
    ax.set_ylim(-18, 112)
    ax.set_xlabel("signal-to-noise ratio of the main peak")
    ax.set_ylabel("% of scans")
    ax.set_title("Public model on our 5 common chemicals, by signal-to-noise", loc="left")
    ax.text(0.02, 0.95, "right first choice", color=C_PUBLIC, transform=ax.transAxes, fontweight="bold")
    ax.text(0.02, 0.87, "named correctly (final answer)", color=C_OWN, transform=ax.transAxes, fontweight="bold")
    ax.text(0, -0.25, "Groups mix chemicals: '> 40' is mostly Potassium Dichromate, '20-40' mostly Potassium "
            "Nitrate (named 0 % for another reason).\nFigure 5 tests signal alone.", transform=ax.transAxes,
            color=INK2, fontsize=8, va="top")
    ax.set_xlim(-0.4, len(tab) - 0.6)
    save(fig, "4_result_by_snr.png")


def fig_averaging(tab):
    t = tab.reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, col, title in ((axes[0], "top1_correct_pct", "Right first choice"),
                           (axes[1], "final_correct_pct", "Named correctly (final answer)")):
        ends = []
        for chem, colr in zip(COMMON, SLOTS):
            d = t[t["chemical"] == chem]
            ax.plot(d["scans_averaged"], d[col], color=colr, marker="o", ms=6)
            ends.append([float(d[col].iloc[-1]), chem, colr])
        ends.sort(key=lambda e: -e[0])
        for i in range(1, len(ends)):                  # keep labels >= 8 points apart
            ends[i][0] = min(ends[i][0], ends[i - 1][0] - 8)
        x0 = t["scans_averaged"].max() * 1.35
        for y, chem, colr in ends:
            ax.plot([x0, x0 * 1.25], [y, y], color=colr, lw=3, solid_capstyle="round")
            ax.text(x0 * 1.35, y, chem, color=INK, va="center", fontsize=8)
        ax.set_xscale("log", base=2)
        ax.set_xticks(sorted(t["scans_averaged"].unique()))
        ax.set_xticklabels(sorted(t["scans_averaged"].unique()))
        ax.set_xlim(0.8, t["scans_averaged"].max() * 9)
        ax.set_xlabel("scans averaged (= times longer signal collection)")
        ax.set_title(title, loc="left")
    axes[0].set_ylabel("% of averaged spectra")
    axes[0].set_ylim(-14, 105)
    axes[0].set_yticks(range(0, 101, 20))
    fig.suptitle("Does more signal help? Averaging scans of the same sample", x=0.01, ha="left", color=INK)
    fig.tight_layout()
    save(fig, "5_averaging_test.png")


if __name__ == "__main__":
    main()
