"""Example: classify a spectrum held in a variable, as the device software would.

On the Raspberry Pi only these files are needed:
  raman_predictor.py, raman_model.onnx   (pip install numpy onnxruntime)
"""
import pandas as pd

from raman_predictor import RamanPredictor

predictor = RamanPredictor("models/raman_model.onnx")  # load once at start-up

# In the device software `spec` comes from the spectrometer: the corrected
# intensity (sample - ambient), 3594 values. Here we take one from a file.
data = pd.read_csv("raw_data/2026-11-12/intensity.csv", index_col="Test_No")
spec = data.loc[100].tolist()  # a Napthalene scan

result = predictor.predict(spec)
print(result["label"])          # e.g. "PNBA", "Unknown" or "No signal"
print(result["confidence"])     # model probability for that chemical (0-1)
print(result["similarity"])     # match to that chemical's reference spectrum
print(result["probabilities"])  # probability for every class
for guess in result["top3"]:    # the 3 most likely, also when the label is Unknown
    print(f"  {guess['chemical']:15s} {guess['percent']:5.1f} %")
