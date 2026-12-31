"""Save / load the model file compactly (small enough for GitHub, < 100 MB).

Saving keeps only what predicting needs: each network is stored as its plain
weight and bias arrays (no scikit-learn objects, no optimizer state, no numpy
random generator), names as plain Python strings, the coverage masks packed
into bits. So the file loads with any numpy (1.x or 2.x) and any scikit-learn
version, and predicting does not need scikit-learn at all. Predictions are the
same as with the scikit-learn networks.

    python model_file.py      # convert / shrink an existing output/public_model.joblib in place
"""
import os

import joblib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "output", "public_model.joblib")


FORMAT = 2   # 1: scikit-learn MLPClassifier objects; 2: plain arrays


def net_to_arrays(net):
    """A trained MLPClassifier as plain arrays (all that predict_proba uses)."""
    return {"coefs": [np.ascontiguousarray(c) for c in net.coefs_],
            "intercepts": [np.ascontiguousarray(b) for b in net.intercepts_],
            "activation": str(net.activation), "out_activation": str(net.out_activation_)}


def _activate(X, name):
    if name == "relu":
        return np.maximum(X, 0, out=X)
    if name == "tanh":
        return np.tanh(X, out=X)
    if name == "logistic":
        return np.divide(1.0, 1.0 + np.exp(-X), out=X)
    if name == "identity":
        return X
    raise ValueError(f"unknown activation {name}")


def net_proba(net, X):
    """Same as MLPClassifier.predict_proba, from the plain arrays."""
    A = np.asarray(X)
    if A.dtype not in (np.float32, np.float64):
        A = A.astype(np.float64)
    last = len(net["coefs"]) - 1
    for i, (W, b) in enumerate(zip(net["coefs"], net["intercepts"])):
        A = A @ W + b
        if i < last:
            A = _activate(A, net["activation"])
    if net["out_activation"] == "softmax":
        A = A - A.max(axis=1, keepdims=True)
        np.exp(A, out=A)
        A /= A.sum(axis=1, keepdims=True)
        return A
    p = _activate(A, net["out_activation"]).ravel()   # binary (logistic) output
    return np.column_stack([1 - p, p])


def _plain(v):
    """numpy scalars -> Python scalars, so no numpy-version-specific pickles."""
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if isinstance(v, np.generic):
        return v.item()
    return v


def slim(model):
    m = dict(model)
    if "mlps" in m:
        m["nets"] = [net_to_arrays(n) for n in m.pop("mlps")]
    elif "mlp" in m:
        m["nets"] = [net_to_arrays(m.pop("mlp"))]
    mask = m["ref_mask"]
    if mask.dtype == bool:
        m["ref_mask"] = np.packbits(mask, axis=1)
        m["ref_mask_width"] = mask.shape[1]
    for k in ("ref_name", "ref_source"):
        m[k] = [str(x) for x in m[k]]
    m["classes"] = [str(c) for c in m["classes"]]
    for k in ("no_signal_label", "rule", "public_only", "ref_mask_width"):
        if k in m:
            m[k] = _plain(m[k])
    m["format"] = FORMAT
    return m


GITHUB_LIMIT_MB = 100


def save(model, path=MODEL_PATH):
    joblib.dump(slim(model), path, compress=("xz", 6))
    size = os.path.getsize(path) / 1e6
    if size > 0.95 * GITHUB_LIMIT_MB:
        print(f"WARNING: {path} is {size:.0f} MB; GitHub refuses files over {GITHUB_LIMIT_MB} MB "
              "(fewer --members or --no-dtu make it smaller)")


def load(path=MODEL_PATH):
    try:
        m = joblib.load(path)
    except (ValueError, ModuleNotFoundError, AttributeError) as e:
        raise SystemExit(
            f"Could not read {path}:\n  {type(e).__name__}: {e}\n"
            "This model file was saved in the old format, which needs the same numpy and\n"
            "scikit-learn versions it was saved with. Run  git pull  to get the new model file,\n"
            "or install those versions:  pip install -r public_model/requirements.txt")
    if "ref_mask_width" in m:
        m["ref_mask"] = np.unpackbits(m["ref_mask"], axis=1, count=m["ref_mask_width"]).astype(bool)
    return m


if __name__ == "__main__":
    before = os.path.getsize(MODEL_PATH)
    save(load(MODEL_PATH))
    print(f"{MODEL_PATH}: {before / 1e6:.0f} MB -> {os.path.getsize(MODEL_PATH) / 1e6:.0f} MB")
