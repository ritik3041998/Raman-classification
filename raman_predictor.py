"""Run the Raman ONNX model on a spectrum array. Needs only numpy + onnxruntime.

Copy this file and models/raman_model.onnx to the target system (e.g. the
Raspberry Pi), then:

    from raman_predictor import RamanPredictor
    predictor = RamanPredictor("raman_model.onnx")
    result = predictor.predict(spec)        # spec: 3594 intensity values
    print(result["label"], result["confidence"])
    for guess in result["top3"]:
        print(guess["chemical"], guess["percent"])

`spec` can be a Python list, tuple, numpy array, or a 2-D array of several
spectra (one per row); a 2-D input returns a list of results.
"""
import json

import numpy as np
import onnxruntime as ort

OUTPUTS = ["label", "class_index", "confidence", "similarity", "probabilities",
           "top3_labels", "top3_percent", "noise_fraction"]


class RamanPredictor:
    def __init__(self, model_path="models/raman_model.onnx"):
        self.session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        meta = self.session.get_modelmeta().custom_metadata_map
        self.classes = json.loads(meta["classes"])
        self.n_points = json.loads(meta["n_points"])
        self.thresholds = json.loads(meta["similarity_thresholds"])
        self.no_signal_label = json.loads(meta["no_signal_label"])

    def predict(self, spec):
        """Classify one spectrum (1-D) or several (2-D, one per row)."""
        X = np.asarray(spec, dtype=np.float32)
        single = X.ndim == 1
        X = X.reshape(1, -1) if single else X
        if X.ndim != 2 or X.shape[1] != self.n_points:
            raise ValueError(f"expected {self.n_points} intensity values per spectrum, "
                             f"got shape {np.shape(spec)}")
        if not np.isfinite(X).all():
            raise ValueError("spectrum contains NaN or infinite values")
        if len(X) == 0:
            return []
        label, index, conf, sim, proba, top_labels, top_percent, noise = \
            self.session.run(OUTPUTS, {"spec": X})
        results = [{"label": str(label[i]),
                    "class_index": int(index[i]),
                    "confidence": float(conf[i]),
                    "similarity": float(sim[i]),
                    "noise_fraction": float(noise[i]),
                    "probabilities": dict(zip(self.classes, proba[i].round(4).tolist())),
                    "top3": [{"chemical": str(n), "percent": round(float(p), 1)}
                             for n, p in zip(top_labels[i], top_percent[i])]}
                   for i in range(len(X))]
        return results[0] if single else results

    @staticmethod
    def top3_text(result):
        """e.g. 'RDX 92.1%, Paracetamol 4.0%, TNT 1.2%'"""
        return ", ".join(f"{g['chemical']} {g['percent']:.1f}%" for g in result["top3"])
