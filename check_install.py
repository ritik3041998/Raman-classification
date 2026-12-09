"""Check the model works on this machine (e.g. the Raspberry Pi).

Needs only numpy + onnxruntime and three files in the same folder:
  raman_predictor.py, raman_model.onnx, sample_spectra.csv

  python check_install.py [folder]     (default: models/ or the current folder)
"""
import csv
import os
import sys
import time

import numpy as np

from raman_predictor import RamanPredictor

folder = sys.argv[1] if len(sys.argv) > 1 else ("models" if os.path.isdir("models") else ".")
predictor = RamanPredictor(os.path.join(folder, "raman_model.onnx"))

with open(os.path.join(folder, "sample_spectra.csv"), newline="") as f:
    rows = list(csv.DictReader(f))

failed = 0
for row in rows:
    spec = [float(row[f"Intensity_{i}"]) for i in range(1, predictor.n_points + 1)]
    result = predictor.predict(spec)
    ok = result["label"] == row["expected"]
    failed += not ok
    print(f"{'OK  ' if ok else 'FAIL'} {row['name']:24s} expected {row['expected']:15s} "
          f"got {result['label']:15s} top 3: {RamanPredictor.top3_text(result)}")

start = time.perf_counter()
for _ in range(100):
    predictor.predict(spec)
print(f"\nPrediction time: {(time.perf_counter() - start) * 10:.2f} ms per spectrum")
print("PASS" if failed == 0 else f"{failed} FAILED")
sys.exit(1 if failed else 0)
