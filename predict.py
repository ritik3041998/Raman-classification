"""Classify spectra with the trained ONNX model.

Usage:
  python predict.py <spectra.csv> [output.csv]     every row of a CSV
  python predict.py --test-no 13                   one row by Test_No (newest session)
  python predict.py --test-no 13 --file raw_data/2026-11-05/intensity.csv
  python predict.py --row-file one_row.txt         one pasted row of values

A spectra CSV needs Intensity_1..Intensity_3594 columns, in the same format as
intensity.csv (on the instrument's Raman shift axis); Test_No, session and
label columns are used when present. A row file holds the 3594 intensity values
separated by commas, tabs or spaces; a leading Test_No value is ignored.

To classify an array already in memory (e.g. a `spec` variable in another
program), use raman_predictor.RamanPredictor directly.
"""
import argparse
import re

import numpy as np
import pandas as pd

from preprocess import INTENSITY_COLS, N_POINTS, RAW_DIR, sessions
from raman_predictor import RamanPredictor

parser = argparse.ArgumentParser(description="Raman chemical classifier")
parser.add_argument("csv", nargs="?", help="CSV of spectra to classify")
parser.add_argument("output", nargs="?", default="results/predictions.csv")
parser.add_argument("--test-no", type=int, help="classify one row by Test_No")
parser.add_argument("--file", help="CSV used with --test-no (default: newest session's intensity.csv)")
parser.add_argument("--row-file", help="text file with one pasted row of intensities")
parser.add_argument("--model", default="models/raman_model.onnx")
args = parser.parse_args()

predictor = RamanPredictor(args.model)


def print_single(r):
    print(f"Predicted chemical : {r['label']}")
    print(f"Confidence         : {r['confidence']:.3f}")
    print(f"Similarity         : {r['similarity']:.3f}")
    print(f"Noise fraction     : {r['noise_fraction']:.3f}")
    print("Top 3              : " + RamanPredictor.top3_text(r))


if args.row_file:
    with open(args.row_file) as f:
        values = [float(v) for v in re.split(r"[,\s]+", f.read().strip()) if v]
    if len(values) == N_POINTS + 1:
        values = values[1:]
    if len(values) != N_POINTS:
        parser.error(f"row file has {len(values)} values, expected {N_POINTS}")
    print_single(predictor.predict(values))

elif args.test_no is not None:
    path = args.file or f"{RAW_DIR}/{sessions()[-1]}/intensity.csv"
    df = pd.read_csv(path)
    rows = df[df["Test_No"] == args.test_no]
    if rows.empty:
        parser.error(f"Test_No {args.test_no} not found in {path}")
    for _, row in rows.iterrows():
        where = f", session {row['session']}" if "session" in row else ""
        print(f"Test_No {args.test_no} from {path}{where}")
        if "label" in row:
            print(f"True label         : {row['label']}")
        print_single(predictor.predict(row[INTENSITY_COLS].to_numpy(dtype=float)))
        print()

elif args.csv:
    df = pd.read_csv(args.csv)
    results = predictor.predict(df[INTENSITY_COLS].to_numpy(dtype=float))
    out = pd.DataFrame({"predicted": [r["label"] for r in results],
                        "confidence": [round(r["confidence"], 3) for r in results],
                        "similarity": [round(r["similarity"], 3) for r in results],
                        "top3": [RamanPredictor.top3_text(r) for r in results]})
    for col in ["label", "Test_No", "session"]:
        if col in df.columns:
            out.insert(0, "true_label" if col == "label" else col, df[col].to_numpy())
    out.to_csv(args.output, index=False)
    print(out.to_string(index=False))
    if "true_label" in out:
        print(f"\nAccuracy: {np.mean(out.true_label == out.predicted):.3f}")
    print(f"Saved {args.output}")

else:
    parser.print_help()
