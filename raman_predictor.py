"""Run the Raman ONNX model on a spectrum array. Needs only numpy + onnxruntime.

Copy this file and models/raman_model.onnx to the target system (e.g. the
Raspberry Pi), then:

    from raman_predictor import RamanPredictor
    predictor = RamanPredictor("raman_model.onnx")
    result = predictor.predict(spec)        # spec: 3594 intensity values
    print(result["label"], result["confidence"])

`spec` can be a Python list, tuple, numpy array, or a 2-D array of several
spectra (one per row); a 2-D input returns a list of results.
"""
import json

import numpy as np
import onnxruntime as ort


class RamanPredictor:
    def __init__(self, model_path="models/raman_model.onnx"):
        self.session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        meta = self.session.get_modelmeta().custom_metadata_map
        self.classes = json.loads(meta["classes"])
        self.n_points = json.loads(meta["n_points"])
        self.thresholds = json.loads(meta["similarity_thresholds"])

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
        label, index, conf, sim, proba = self.session.run(None, {"spec": X})
        results = [{"label": str(label[i]),
                    "class_index": int(index[i]),
                    "confidence": float(conf[i]),
                    "similarity": float(sim[i]),
                    "probabilities": dict(zip(self.classes, proba[i].round(4).tolist()))}
                   for i in range(len(X))]
        return results[0] if single else results
