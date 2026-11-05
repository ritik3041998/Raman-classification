"""Classify spectra with the trained model.

Usage:
  python predict.py <spectra.csv> [output.csv]     every row of a CSV
  python predict.py --test-no 13                   one row of intensity.csv by Test_No
  python predict.py --test-no 13 --file data/test.csv
  python predict.py --row-file one_row.txt         one pasted row of values

A spectra CSV needs a Test_No column and Intensity_1..Intensity_3594 columns,
in the same format as intensity.csv (on the raman_shift.csv axis). A row file
holds the 3594 intensity values separated by commas, tabs or spaces; a leading
Test_No value (3595 values in total) is ignored.
"""
import argparse
import re

import joblib
import numpy as np
import pandas as pd

N_POINTS = 3594

parser = argparse.ArgumentParser(description="Raman chemical classifier")
parser.add_argument("csv", nargs="?", help="CSV of spectra to classify")
parser.add_argument("output", nargs="?", default="results/predictions.csv")
parser.add_argument("--test-no", type=int, help="classify one row by Test_No")
parser.add_argument("--file", default="intensity.csv", help="CSV used with --test-no")
parser.add_argument("--row-file", help="text file with one pasted row of intensities")
args = parser.parse_args()

bundle = joblib.load("models/raman_model.joblib")
prep = bundle["pipeline"].named_steps["prep"]
model = bundle["pipeline"].named_steps["model"]


def classify(X):
    Xp = prep.transform(X)
    pred = model.predict(Xp)
    proba = model.predict_proba(Xp).max(axis=1)
    sim = (Xp @ bundle["centroids"].T).max(axis=1)
    return np.where(sim < bundle["sim_threshold"], "Unknown", pred), proba, sim


def print_single(pred, proba, sim):
    print(f"Predicted chemical : {pred[0]}")
    print(f"Confidence         : {proba[0]:.3f}")
    print(f"Centroid similarity: {sim[0]:.3f}  (Unknown below {bundle['sim_threshold']:.3f})")


if args.row_file:
    with open(args.row_file) as f:
        values = [float(v) for v in re.split(r"[,\s]+", f.read().strip()) if v]
    if len(values) == N_POINTS + 1:
        values = values[1:]
    if len(values) != N_POINTS:
        parser.error(f"row file has {len(values)} values, expected {N_POINTS}")
    print_single(*classify(np.array([values])))

elif args.test_no is not None:
    df = pd.read_csv(args.file, index_col="Test_No")
    if args.test_no not in df.index:
        parser.error(f"Test_No {args.test_no} not found in {args.file}")
    row = df.loc[[args.test_no]]
    X = row[[c for c in df.columns if c.startswith("Intensity_")]].to_numpy(dtype=float)
    print(f"Test_No {args.test_no} from {args.file}")
    if "label" in row.columns:
        print(f"True label         : {row['label'].iloc[0]}")
    print_single(*classify(X))

elif args.csv:
    df = pd.read_csv(args.csv, index_col="Test_No")
    X = df[[c for c in df.columns if c.startswith("Intensity_")]].to_numpy(dtype=float)
    pred, proba, sim = classify(X)
    result = pd.DataFrame({"Test_No": df.index, "predicted": pred,
                           "confidence": proba.round(3), "centroid_similarity": sim.round(3)})
    if "label" in df.columns:
        result.insert(1, "true_label", df["label"].to_numpy())
    result.to_csv(args.output, index=False)
    print(result.to_string(index=False))
    print(f"\nSaved {args.output}")

else:
    parser.print_help()
