"""Predict chemicals with the public-data model from a CSV file or session folder.

    python predict_public.py ../raw_data/08-12-2026                  # a session folder
    python predict_public.py ../raw_data/08-12-2026 --test-no 13     # some scans of it
    python predict_public.py ../data/test.csv                        # any CSV (see below)
    python predict_public.py my_scans.csv --shift my_raman_shift.csv

Accepted CSV layouts:
  1. our instrument's layout: columns Intensity_1..Intensity_N, one scan per
     row (like intensity.csv, data/test.csv). Other columns (Test_No,
     session, label, ...) are kept. The Raman-shift axis comes from --shift,
     else from raw_data/<session>/raman_shift.csv (same instrument).
  2. wavenumbers as column headers (e.g. "150.0, 151.0, ..."), one spectrum
     per row, from any instrument; non-numeric columns are kept.
  3. one spectrum as two columns: Raman shift, intensity (header optional).

If the CSV has a true-label column (label, Chemical_Name, truth, true_label,
chemical), the true chemical is shown next to the prediction and a summary
(correct / Unknown / wrong) is printed at the end.

Output: the screen, and results/predictions_<name>.csv
"""
import argparse
import glob
import os
import re
import sys

import numpy as np
import pandas as pd

from decision import UNKNOWN
from own_data import NO_SIGNAL, RAW_DIR, clean_truth
from public_predictor import PublicRamanModel

HERE = os.path.dirname(os.path.abspath(__file__))
TRUTH_COLS = ("label", "Chemical_Name", "truth", "true_label", "chemical")
_NUM = re.compile(r"^\s*-?\d+(\.\d+)?([eE][-+]?\d+)?\s*$")


def default_shift(n_points):
    """Raman-shift axis of our instrument from any raw_data session with n_points values."""
    for path in sorted(glob.glob(os.path.join(RAW_DIR, "*", "raman_shift.csv")), reverse=True):
        shift = pd.read_csv(path).iloc[0, 1:].to_numpy(dtype=float)
        if len(shift) == n_points:
            return shift, path
    return None, None


def read_input(path, shift_path):
    """Returns (info DataFrame, intensity matrix, Raman-shift axis, description)."""
    if os.path.isdir(path):
        inten = pd.read_csv(os.path.join(path, "intensity.csv"))
        sp = shift_path or os.path.join(path, "raman_shift.csv")
        shift = pd.read_csv(sp).iloc[0, 1:].to_numpy(dtype=float)
        info = inten[["Test_No"]].copy() if "Test_No" in inten else pd.DataFrame(index=inten.index)
        main = os.path.join(path, "main.csv")
        if os.path.exists(main) and "Test_No" in inten:
            m = pd.read_csv(main, encoding="utf-8-sig")
            m.columns = [c.strip() for c in m.columns]
            if "Chemical_Name" in m:
                info = info.merge(m[["Test_No", "Chemical_Name"]], on="Test_No", how="left")
        X = inten[[c for c in inten.columns if c != "Test_No"]].to_numpy(dtype=float)
        return info, X, shift, f"session folder, axis from {sp}"

    df = pd.read_csv(path)
    icols = [c for c in df.columns if str(c).startswith("Intensity_")]
    if icols:                                                   # layout 1
        if shift_path:
            shift = pd.read_csv(shift_path).iloc[0, 1:].to_numpy(dtype=float)
            src = shift_path
        else:
            shift, src = default_shift(len(icols))
            if shift is None:
                raise SystemExit(f"{len(icols)} Intensity columns but no raw_data/*/raman_shift.csv "
                                 "with that many values: give --shift raman_shift.csv")
        if len(shift) != len(icols):
            raise SystemExit(f"{len(icols)} Intensity columns but the Raman-shift file has {len(shift)} values")
        info = df[[c for c in df.columns if c not in icols]]
        return info, df[icols].to_numpy(dtype=float), shift, f"Intensity columns, axis from {src}"

    ncols = [c for c in df.columns if _NUM.match(str(c))]
    if len(ncols) >= 50:                                        # layout 2
        info = df[[c for c in df.columns if c not in ncols]]
        return info, df[ncols].to_numpy(dtype=float), np.array([float(c) for c in ncols]), \
            "wavenumbers in the column headers"

    raw = pd.read_csv(path, header=None)                       # layout 3
    raw = raw.apply(pd.to_numeric, errors="coerce").dropna()
    if raw.shape[1] >= 2 and len(raw) >= 50:
        return pd.DataFrame(index=[0]), raw.iloc[:, 1].to_numpy(dtype=float)[None, :], \
            raw.iloc[:, 0].to_numpy(dtype=float), "two columns: Raman shift, intensity"
    raise SystemExit(f"{path}: layout not recognised (see python predict_public.py -h)")


def main():
    for stream in (sys.stdout, sys.stderr):   # chemical names with special letters
        try:
            stream.reconfigure(errors="replace")
        except AttributeError:
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="CSV file or session folder")
    ap.add_argument("--shift", help="raman_shift.csv for a CSV with Intensity_ columns "
                                    "(default: our instrument's, from raw_data/)")
    ap.add_argument("--test-no", type=int, nargs="*", help="only these Test_No")
    ap.add_argument("--out", help="output CSV (default results/predictions_<name>.csv)")
    args = ap.parse_args()

    info, X, shift, how = read_input(args.input, args.shift)
    info = info.reset_index(drop=True)
    if args.test_no:
        if "Test_No" not in info:
            ap.error("--test-no needs a Test_No column")
        keep = info["Test_No"].isin(args.test_no).to_numpy()
        if not keep.any():
            ap.error(f"Test_No {args.test_no} not found")
        info, X = info[keep].reset_index(drop=True), X[keep]
    good = np.isfinite(X).all(axis=1)
    if not good.all():
        print(f"skipped {int((~good).sum())} rows with empty or invalid values")
        info, X = info[good].reset_index(drop=True), X[good]
    print(f"{args.input}: {len(X)} spectra ({how})\n")

    model = PublicRamanModel()
    res = model.predict(X, shift)
    tcol = next((c for c in TRUTH_COLS if c in info.columns), None)
    rows = []
    for i, r in enumerate(res):
        top = ", ".join(f"{n} {p}%" for n, p in r["top"])
        lib = ", ".join(f"{n} ({s})" for n, s in r["library_top"])
        ident = " ".join(f"{c} {info.at[i, c]}" for c in ("session", "Test_No") if c in info) or f"row {i + 1}"
        truth = clean_truth(info.at[i, tcol]) if tcol and pd.notna(info.at[i, tcol]) else None
        tstr = f"  [true: {truth}]" if truth else ""
        note = f"   ({r['note']})" if r.get("note") else ""
        print(f"{ident}: {r['label']:<22s}{tstr}  top 3: {top}   | library search: {lib}{note}")
        row = {c: info.at[i, c] for c in ("session", "Test_No") if c in info}
        if truth:
            row["true_label"] = truth
        row.update({"prediction": r["label"], "confidence": r["confidence"], "similarity": r["similarity"],
                    "library_agrees": r["library_agrees"], "top3": top, "library_search_top3": lib,
                    "note": r["note"]})
        rows.append(row)
    out_df = pd.DataFrame(rows)

    if tcol:
        known = set(model.classes)
        t, p = out_df["true_label"], out_df["prediction"]
        inlib = t.isin(known) & (t != NO_SIGNAL)
        print("\nSUMMARY (true label from column '%s')" % tcol)
        if inlib.any():
            print(f"  chemicals the public model knows ({inlib.sum()} scans): correct "
                  f"{(p[inlib] == t[inlib]).mean():.0%}, Unknown {(p[inlib] == UNKNOWN).mean():.0%}, "
                  f"wrong {((p[inlib] != t[inlib]) & (p[inlib] != UNKNOWN)).mean():.0%}")
        other = ~t.isin(known)
        if other.any():
            print(f"  chemicals not in the public data ({other.sum()} scans; right answer Unknown): "
                  f"Unknown {(p[other] == UNKNOWN).mean():.0%}, No signal {(p[other] == NO_SIGNAL).mean():.0%}, "
                  f"wrongly named {(~p[other].isin([UNKNOWN, NO_SIGNAL])).mean():.0%}")
        if (t == NO_SIGNAL).any():
            ns = t == NO_SIGNAL
            print(f"  empty holder ({ns.sum()} scans): No signal {(p[ns] == NO_SIGNAL).mean():.0%}")
        per = out_df.assign(correct=p == t).groupby("true_label").agg(
            scans=("correct", "size"), correct=("correct", "mean"),
            unknown=("prediction", lambda s: (s == UNKNOWN).mean()))
        per["in_public_data"] = per.index.isin(known)
        print(per.to_string(float_format=lambda v: f"{v:.0%}"))

    name = os.path.splitext(os.path.basename(os.path.normpath(args.input)))[0]
    out = args.out or os.path.join(HERE, "results", f"predictions_{name}.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    out_df.to_csv(out, index=False)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
