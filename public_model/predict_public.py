"""Predict chemicals with the public-data model (no labels needed).

    python predict_public.py ../raw_data/08-12-2026
    python predict_public.py ../raw_data/08-12-2026 --test-no 13
    python predict_public.py my_intensity.csv --shift ../raw_data/08-12-2026/raman_shift.csv

The input is a session folder (uses its intensity.csv and raman_shift.csv) or
an intensity CSV (columns Test_No, Intensity_1..N) plus --shift, the
raman_shift.csv of the instrument. Results go to the screen and to
results/predictions_<name>.csv.
"""
import argparse
import os

import pandas as pd

from public_predictor import PublicRamanModel

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="session folder or intensity CSV")
    ap.add_argument("--shift", help="raman_shift.csv (needed when input is a CSV file)")
    ap.add_argument("--test-no", type=int, nargs="*", help="only these Test_No")
    ap.add_argument("--out", help="output CSV (default results/predictions_<name>.csv)")
    args = ap.parse_args()

    if os.path.isdir(args.input):
        inten_path = os.path.join(args.input, "intensity.csv")
        shift_path = args.shift or os.path.join(args.input, "raman_shift.csv")
    else:
        inten_path, shift_path = args.input, args.shift
        if not shift_path:
            ap.error("--shift raman_shift.csv is needed when the input is a CSV file")
    inten = pd.read_csv(inten_path)
    if "Test_No" in inten.columns:
        inten = inten.set_index("Test_No")
    if args.test_no:
        inten = inten.loc[args.test_no]
    shift = pd.read_csv(shift_path).iloc[0, 1:].to_numpy(dtype=float)
    if inten.shape[1] != len(shift):
        raise SystemExit(f"{inten_path} has {inten.shape[1]} intensity columns but "
                         f"{shift_path} has {len(shift)} Raman-shift values")

    model = PublicRamanModel()
    res = model.predict(inten.to_numpy(dtype=float), shift)
    rows = []
    for test_no, r in zip(inten.index, res):
        top = ", ".join(f"{n} {p}%" for n, p in r["top"])
        lib = ", ".join(f"{n} ({s})" for n, s in r["library_top"])
        note = f"   ({r['note']})" if r.get("note") else ""
        print(f"Test_No {test_no}: {r['label']:<22s} top 3: {top}   | library search: {lib}{note}")
        rows.append({"Test_No": test_no, "prediction": r["label"], "confidence": r["confidence"],
                     "similarity": r["similarity"], "library_agrees": r.get("library_agrees"),
                     "top3": top, "library_search_top3": lib, "note": r.get("note", "")})
    name = os.path.basename(os.path.normpath(args.input)).replace(".csv", "")
    out = args.out or os.path.join(HERE, "results", f"predictions_{name}.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
