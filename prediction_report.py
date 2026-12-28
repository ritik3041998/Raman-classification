"""Prediction analysis: run the model on every scan in raw_data/ and summarise.

    python prediction_report.py                 current model vs models/previous/
    python prediction_report.py --no-compare    current model only

Every scan gets its split status from data/*.csv: train (seen in training, so
optimistic), test (held out: the honest figure) or rejected (left out by the
quality check; the reason is shown). Outputs:
  results/prediction_analysis.csv          one row per scan
  results/prediction_summary.csv           per chemical, split and session
Run make_split.py and train.py first (retrain.py does all of it).
"""
import argparse
import os
import re
import warnings

import numpy as np
import pandas as pd

from preprocess import INTENSITY_COLS, NO_SIGNAL, load_all
from raman_predictor import RamanPredictor

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--model", default="models/raman_model.onnx")
parser.add_argument("--previous", default="models/previous/raman_model.onnx")
parser.add_argument("--no-compare", action="store_true")
args = parser.parse_args()

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    df, _ = load_all()
status = pd.concat([pd.read_csv(f"data/{name}.csv", usecols=["session", "Test_No"]).assign(split=name)
                    for name in ("train", "test", "rejected")])
reasons = pd.read_csv("data/rejected.csv", usecols=["session", "Test_No", "reason"])
df = df.merge(status, on=["session", "Test_No"], how="left").merge(
    reasons, on=["session", "Test_No"], how="left")
df["split"] = df["split"].fillna("not in split (re-run make_split.py)")
X = df[INTENSITY_COLS].to_numpy(float)

model = RamanPredictor(args.model)
res = model.predict(X)
out = df[["session", "Test_No", "label", "split", "reason"]].copy()
out["predicted"] = [r["label"] for r in res]
out["confidence"] = [round(r["confidence"], 3) for r in res]
out["top3"] = [RamanPredictor.top3_text(r) for r in res]
in_model = out.label.isin(model.classes)
out["outcome"] = np.select(
    [~in_model, out.predicted == out.label, out.predicted == "Unknown"],
    ["not a model class", "correct", "unknown"], "WRONG")
compare = not args.no_compare and os.path.exists(args.previous)
if compare:
    prev = RamanPredictor(args.previous)
    out["previous_predicted"] = [r["label"] for r in prev.predict(X)]
    out["previous_knows"] = out.label.isin(prev.classes)
    out["previous_correct"] = out.previous_predicted == out.label
out.to_csv("results/prediction_analysis.csv", index=False)


def summarise(g):
    row = {"scans": len(g),
           "correct_pct": 100 * (g.outcome == "correct").mean(),
           "unknown_pct": 100 * (g.outcome == "unknown").mean(),
           "wrong_pct": 100 * (g.outcome == "WRONG").mean()}
    if compare:
        row["previous_correct_pct"] = (100 * g.previous_correct.mean()
                                       if g.previous_knows.all() else np.nan)
    wrong = g.predicted[g.outcome == "WRONG"].value_counts()
    row["wrong_as"] = ", ".join(f"{k} {v}" for k, v in wrong.items())
    return pd.Series(row)


pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 60)
known = out[in_model]
summary = (known.groupby(["label", "split", "session"]).apply(summarise, include_groups=False)
           .round(1).reset_index())
summary.to_csv("results/prediction_summary.csv", index=False)

print("HELD-OUT TEST SCANS (the honest accuracy; not used in training):")
test = known[known.split == "test"]
print(test.groupby("label").apply(summarise, include_groups=False).round(1).to_string())
print(f"  overall: {100 * (test.outcome == 'correct').mean():.1f}% correct, "
      f"{100 * (test.outcome == 'unknown').mean():.1f}% Unknown, "
      f"{100 * (test.outcome == 'WRONG').mean():.1f}% wrong chemical ({len(test)} scans)")
if compare:
    both = test[test.label.isin(prev.classes)]
    print(f"  chemicals in both models ({len(both)} scans): previous model "
          f"{100 * both.previous_correct.mean():.1f}% correct, "
          f"current {100 * (both.outcome == 'correct').mean():.1f}%")

print("\nTEST SCANS PER SESSION:")
print(test.groupby("session").apply(summarise, include_groups=False).round(1).to_string())

print("\nTRAINING SCANS (seen in training, optimistic):")
train = known[known.split == "train"]
print(f"  {100 * (train.outcome == 'correct').mean():.1f}% correct, "
      f"{100 * (train.outcome == 'unknown').mean():.1f}% Unknown, "
      f"{100 * (train.outcome == 'WRONG').mean():.1f}% wrong ({len(train)} scans)")

rej = out[out.split == "rejected"].copy()
# group by the kind of reason: first clause, numbers in brackets removed
rej["why"] = [re.sub(r"\s*\([^)]*\)", "", str(r)).split(";")[0].strip() for r in rej.reason]
print("\nREJECTED SCANS (left out by the quality check) - what the model answers:")
print(rej.groupby(["label", "why"]).predicted
      .agg(lambda p: ", ".join(f"{k} {v}" for k, v in p.value_counts().items()))
      .rename("model answer").reset_index()
      .assign(why=lambda d: d.why.str.slice(0, 70)).to_string(index=False))

wrong = out[(out.outcome == "WRONG") & (out.split != "rejected")]
print(f"\nWRONG CHEMICAL on accepted scans: {len(wrong)}")
if len(wrong):
    print(wrong[["session", "Test_No", "label", "split", "predicted", "top3"]].to_string(index=False))
print("\nSaved results/prediction_analysis.csv (per scan) and results/prediction_summary.csv")
