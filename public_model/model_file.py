"""Save / load the model file compactly (small enough for GitHub, < 100 MB).

Saving drops what is only needed to continue training (each network's Adam
optimizer state, twice the size of its weights), packs the coverage masks
into bits and stores the reference names compactly. Predictions are exactly
the same as with the full file.

    python model_file.py      # shrink an existing output/public_model.joblib in place
"""
import os

import joblib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "output", "public_model.joblib")


def slim(model):
    m = dict(model)
    for net in m["mlps"]:
        for attr in ("_optimizer", "_no_improvement_count", "best_loss_", "validation_scores_"):
            if hasattr(net, attr):
                setattr(net, attr, None)
    mask = m["ref_mask"]
    if mask.dtype == bool:
        m["ref_mask"] = np.packbits(mask, axis=1)
        m["ref_mask_width"] = mask.shape[1]
    for k in ("ref_name", "ref_source"):
        m[k] = np.asarray(m[k], dtype=object)
    return m


GITHUB_LIMIT_MB = 100


def save(model, path=MODEL_PATH):
    joblib.dump(slim(model), path, compress=("xz", 6))
    size = os.path.getsize(path) / 1e6
    if size > 0.95 * GITHUB_LIMIT_MB:
        print(f"WARNING: {path} is {size:.0f} MB; GitHub refuses files over {GITHUB_LIMIT_MB} MB "
              "(fewer --members or --no-dtu make it smaller)")


def load(path=MODEL_PATH):
    m = joblib.load(path)
    if "ref_mask_width" in m:
        m["ref_mask"] = np.unpackbits(m["ref_mask"], axis=1, count=m["ref_mask_width"]).astype(bool)
    return m


if __name__ == "__main__":
    before = os.path.getsize(MODEL_PATH)
    save(load(MODEL_PATH))
    print(f"{MODEL_PATH}: {before / 1e6:.0f} MB -> {os.path.getsize(MODEL_PATH) / 1e6:.0f} MB")
