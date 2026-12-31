"""Use the public-data model on any spectra.

    from public_predictor import PublicRamanModel
    model = PublicRamanModel()                       # output/public_model.joblib
    results = model.predict(intensities, raman_shift)

intensities: (n, p) array (or one spectrum), raman_shift: the p Raman-shift
values (cm-1) of those columns; any instrument axis works, it is resampled.

Each result has two answers:
  model:          the ensemble of trained networks (label, confidence, top 3)
  library search: the most similar public spectra (cosine similarity of the
                  derivative features), like a classic library search
The final label follows the rule in decision.py ("Unknown" when the model is
not sure, or when its best match is an unnamed public compound).
"""
import os

import numpy as np

from common import resample
from decision import UNKNOWN, decide, is_unnamed
from features import features, remove_background, remove_holder
from model_file import load as load_model, net_proba

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL = os.path.join(HERE, "output", "public_model.joblib")


class PublicRamanModel:
    def __init__(self, path=DEFAULT_MODEL):
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} not found: run  python train_public.py  first")
        m = load_model(path)
        if "nets" in m:          # current format: plain weight arrays
            self.nets = m["nets"]
        else:                    # older files: scikit-learn networks
            mlps = m["mlps"] if "mlps" in m else [m["mlp"]]
            self.nets = None
            self.mlps = mlps
        self.n_networks = len(self.nets if self.nets is not None else self.mlps)
        self.classes = list(m["classes"])
        self.no_signal = m["no_signal_label"]
        self.rule = dict(m["rule"]) if "rule" in m else {
            "min_conf": m["min_confidence"], "min_sim": m["min_similarity"], "min_conf_alone": 0.0}
        self.public_only = m["public_only"]
        self.holder_template = m.get("holder_template")
        R = m["ref_X"].astype(np.float32)
        Mr = m["ref_mask"].astype(np.float32)
        names = np.asarray(m["ref_name"])
        order = np.argsort(names, kind="stable")
        self.ref_X, self.ref_M, self.ref_name = R[order], Mr[order], names[order]
        self.ref_source = np.asarray(m["ref_source"])[order]
        self.lib_classes, self.lib_start = np.unique(self.ref_name, return_index=True)
        self._lib_pos = {c: i for i, c in enumerate(self.lib_classes)}

    # ------------------------------------------------------------ features
    def features_from_raw(self, intensities, raman_shift):
        X = np.atleast_2d(np.asarray(intensities, dtype=float))
        Bs, Ms = [], []
        for x in X:
            y, mask = resample(raman_shift, x)
            Bs.append(remove_background(y, mask))
            Ms.append(mask)
        return self.finish_features(features(np.array(Bs), np.array(Ms)))

    def finish_features(self, F):
        """Remove our holder-background direction (as done in training)."""
        return remove_holder(F, self.holder_template)

    def similarity(self, F):
        """Cosine similarity of each scan to every public reference spectrum,
        computed only over the part of the axis that reference covers."""
        dot = F @ self.ref_X.T
        norm = np.sqrt(np.clip((F ** 2) @ self.ref_M.T, 1e-12, None))
        return dot / norm

    def proba(self, F):
        if self.nets is not None:
            return np.mean([net_proba(n, F) for n in self.nets], axis=0)
        return np.mean([m.predict_proba(F) for m in self.mlps], axis=0)

    # ------------------------------------------------------------ predict
    def predict(self, intensities, raman_shift, top=3):
        F = self.features_from_raw(intensities, raman_shift)
        out = []
        for s in range(0, len(F), 256):
            out += self.predict_features(F[s:s + 256], top)
        return out

    def predict_features(self, F, top=3):
        P = self.proba(F)
        S = self.similarity(F)
        S_cls = np.maximum.reduceat(S, self.lib_start, axis=1)   # best spectrum per chemical
        best_ref = S.argmax(axis=1)
        out = []
        for i in range(len(F)):
            order = np.argsort(-P[i], kind="stable")[:top]
            labs = [self.classes[k] for k in order]
            conf = float(P[i, order[0]])
            j = self._lib_pos.get(labs[0])
            sim = float(S_cls[i, j]) if j is not None else float("nan")
            lib_order = np.argsort(-S_cls[i], kind="stable")[:top]   # stable: same tie order on every numpy
            lib_top = [str(self.lib_classes[k]) for k in lib_order]
            agree = labs[0] in lib_top
            label = decide(labs[0], conf, sim, agree, self.rule, self.no_signal)
            note = ""
            if label == UNKNOWN and is_unnamed(labs[0]):
                note = f"closest: {labs[0]} (unnamed public compound)"
            out.append({
                "label": label,
                "model_top1": labs[0],
                "confidence": round(conf, 4),
                "similarity": round(sim, 4) if sim == sim else None,
                "library_agrees": bool(agree),
                "note": note,
                "top": [(lab, round(float(P[i, k]) * 100, 1)) for lab, k in zip(labs, order)],
                "library_top": [(str(self.lib_classes[k]), round(float(S_cls[i, k]), 3)) for k in lib_order],
                "library_best_source": str(self.ref_source[best_ref[i]]),
            })
        return out
