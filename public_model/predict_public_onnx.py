"""Predict with the ONNX version of the public-data model (needs only numpy + onnxruntime).

    python predict_public_onnx.py ../intensity.csv
    python predict_public_onnx.py ../raw_data/2026-12-10            # a session folder (its intensity.csv)
    python predict_public_onnx.py ../data/test.csv --out my_results.csv

Input: a CSV with columns Intensity_1 ... Intensity_3594 (one scan per row) on our
instrument's Raman-shift axis, like a session's intensity.csv or ../data/test.csv.
Other columns (Test_No, label, ...) are copied to the output. Same answers as
predict_public.py, from output/public_model.onnx (made by export_public_onnx.py).
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
import onnxruntime as ort

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "output", "public_model.onnx")
TRUTH_COLS = ("label", "Chemical_Name", "truth", "true_label", "chemical")


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    header, body = rows[0], [r for r in rows[1:] if r]
    icols = [i for i, h in enumerate(header) if h.startswith("Intensity_")]
    if not icols:
        raise SystemExit(f"{path}: no Intensity_ columns")
    icols.sort(key=lambda i: int(header[i].split("_")[1]))
    X = np.array([[float(r[i]) for i in icols] for r in body], dtype=np.float32)
    other = [i for i in range(len(header)) if i not in set(icols)]
    meta = [{header[i]: r[i] for i in other} for r in body]
    return X, meta, [header[i] for i in other]


def main():
    for stream in (sys.stdout, sys.stderr):   # chemical names with special letters
        try:
            stream.reconfigure(errors="replace")
        except AttributeError:
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="CSV file with Intensity_ columns, or a session folder")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--out", help="output CSV (default results/predictions_onnx_<name>.csv)")
    args = ap.parse_args()

    path = args.input
    if os.path.isdir(path):
        path = os.path.join(path, "intensity.csv")
    X, meta, meta_cols = read_csv(path)
    sess = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
    info = {}
    for k, v in sess.get_modelmeta().custom_metadata_map.items():
        try:
            info[k] = json.loads(v)
        except ValueError:
            info[k] = v
    n_points = sess.get_inputs()[0].shape[1]
    if X.shape[1] != n_points:
        raise SystemExit(f"{path}: {X.shape[1]} intensity values per scan, the model needs {n_points} "
                         "(our instrument's axis)")
    names = [o.name for o in sess.get_outputs()]
    out = dict(zip(names, sess.run(None, {"spec": X})))
    print(f"{path}: {len(X)} scans")

    truth_col = next((c for c in TRUTH_COLS if c in meta_cols), None)
    rows = []
    for i in range(len(X)):
        ident = f"Test_No {meta[i]['Test_No']}" if "Test_No" in meta[i] else f"row {i + 1}"
        top = ", ".join(f"{str(lab)} {p:.1f}%" for lab, p in zip(out["top3_labels"][i], out["top3_percent"][i]))
        lib = ", ".join(f"{str(lab)} ({round(float(s), 3)})" for lab, s in
                        zip(out["library_top3_labels"][i], out["library_top3_similarity"][i]))
        truth = f"[true: {meta[i][truth_col]}]  " if truth_col else ""
        print(f"{ident}: {str(out['label'][i]):<22s}{truth}top 3: {top}   | library search: {lib}")
        sim = float(out["similarity"][i])
        rows.append({**meta[i], "prediction": str(out["label"][i]), "model_top1": str(out["model_top1"][i]),
                     "confidence": round(float(out["confidence"][i]), 4),
                     "similarity": "" if sim != sim else round(sim, 4),
                     "library_agrees": bool(out["library_agrees"][i]),
                     "top3": top, "library_search_top3": lib})
    dest = args.out or os.path.join(HERE, "results", "predictions_onnx_"
                                    + os.path.splitext(os.path.basename(args.input.rstrip("/\\")))[0] + ".csv")
    os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
    with open(dest, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved {dest}")
    if info.get("rule"):
        r = info["rule"]
        print(f"(rule: named if confidence >= {r['min_conf']}, similarity >= {r['min_sim']}, and library "
              f"search agrees or confidence >= {r['min_conf_alone']}; otherwise Unknown)")


if __name__ == "__main__":
    main()
