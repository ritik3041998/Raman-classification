"""List every chemical the public-data model was trained on, with its number of spectra.

    python training_chemicals.py          # -> output/training_chemicals.csv

Read from the trained model file itself (output/public_model.joblib), so the
counts are exactly the spectra the current model used. Columns:
  chemical        name as the model predicts it
  public_spectra  number of public spectra of that chemical used for training
  sources         public datasets they came from, with counts
  type            named chemical / unnamed DTU compound (always answered as
                  Unknown) / our empty-holder scans (the "No signal" class)
  our_scans       number of our own scans (raw_data/) of that chemical;
                  > 0 means the chemical is in both the public data and our data
train_public.py runs this automatically after saving a new model.
"""
import os
from collections import Counter

import pandas as pd

from decision import is_unnamed
from model_file import load as load_model
from own_data import NO_SIGNAL, load_own

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "output", "public_model.joblib")
OUT = os.path.join(HERE, "output", "training_chemicals.csv")


def build(model_path=MODEL, out=OUT, verbose=True):
    m = load_model(model_path)
    names = [str(n) for n in m["ref_name"]]
    sources = [str(s) for s in m["ref_source"]]
    per_chem = {}
    for n, s in zip(names, sources):
        per_chem.setdefault(n, Counter())[s] += 1

    try:
        meta, _ = load_own(verbose=False)
        ours = meta["truth"].value_counts().to_dict()
    except Exception as e:  # noqa: BLE001  (raw_data not there: leave our_scans empty)
        print(f"note: own scans not read ({e}); our_scans left empty")
        ours = None

    rows = []
    for chem, cnt in per_chem.items():
        rows.append({
            "chemical": chem,
            "public_spectra": sum(cnt.values()),
            "sources": ", ".join(f"{s} {k}" for s, k in sorted(cnt.items(), key=lambda x: (-x[1], x[0]))),
            "type": "unnamed DTU compound" if is_unnamed(chem) else "named chemical",
            "our_scans": None if ours is None else int(ours.get(chem, 0)),
        })
    if m.get("no_signal_label"):
        rows.append({"chemical": m["no_signal_label"], "public_spectra": 0,
                     "sources": "our empty-holder scans (instrument background)",
                     "type": "our empty-holder scans",
                     "our_scans": None if ours is None else int(ours.get(NO_SIGNAL, 0))})
    df = pd.DataFrame(rows)
    df = df.assign(_k=df["chemical"].str.lower()).sort_values("_k").drop(columns="_k")
    df.to_csv(out, index=False, encoding="utf-8-sig")   # utf-8-sig: Excel shows special letters
    if verbose:
        named = df[df["type"] == "named chemical"]
        both = named[named["our_scans"].fillna(0) > 0] if ours is not None else named.iloc[:0]
        print(f"Saved {out}")
        print(f"  {len(df)} classes: {len(named)} named chemicals, "
              f"{(df['type'] == 'unnamed DTU compound').sum()} unnamed DTU compounds"
              f"{', No signal' if m.get('no_signal_label') else ''}")
        print(f"  {df['public_spectra'].sum()} public spectra in total")
        if len(both):
            print("  in both the public data and our scans: " + ", ".join(
                f"{r.chemical} ({r.public_spectra} public / {r.our_scans} ours)" for r in both.itertuples()))
    return df


if __name__ == "__main__":
    build()
