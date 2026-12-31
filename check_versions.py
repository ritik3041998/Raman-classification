"""Compare this computer's Python packages with the versions the models were trained with.

    python check_versions.py

The versions are those in public_model/requirements.txt (the same as on the
lab computer: numpy 1.26.4, SciPy 1.15.3, scikit-learn 1.7.2, joblib 1.6.0).
Predicting works with other versions too; for retraining, the packages marked
"training" should match so that a model trained here is the same as one
trained on the other computer.
"""
import os
import platform
import re
import sys
from importlib import metadata

HERE = os.path.dirname(os.path.abspath(__file__))
REQ = os.path.join(HERE, "public_model", "requirements.txt")
TRAINING = {"numpy", "scipy", "scikit-learn", "joblib"}   # change the trained model if different


def pinned():
    out = {}
    with open(REQ, encoding="utf-8") as f:
        for line in f:
            m = re.match(r"\s*([A-Za-z0-9_.\-]+)\s*==\s*([^\s#;]+)", line)
            if m:
                out[m.group(1).lower()] = m.group(2)
    return out


def main():
    print(f"Python {platform.python_version()} ({sys.executable})")
    if sys.version_info[:2] != (3, 10):
        print("  note: the models were trained with Python 3.10")
    rows, bad_training, bad_other = [], [], []
    for name, want in pinned().items():
        try:
            have = metadata.version(name)
        except metadata.PackageNotFoundError:
            have = "not installed"
        ok = have == want
        role = "training" if name in TRAINING else "other"
        rows.append((name, want, have, "OK" if ok else "DIFFERENT", role))
        if not ok:
            (bad_training if role == "training" else bad_other).append(name)
    print(f"\n{'package':<15}{'trained with':<15}{'installed':<16}{'':<11}used for")
    for r in rows:
        print(f"{r[0]:<15}{r[1]:<15}{r[2]:<16}{r[3]:<11}{r[4]}")
    print()
    if not bad_training and not bad_other:
        print("ALL MATCH: training here gives the same model as on the other computer.")
    elif not bad_training:
        print("TRAINING PACKAGES MATCH (numpy, SciPy, scikit-learn, joblib). The others only read")
        print("files, draw plots or run the ONNX model; a different version there is fine.")
    else:
        print(f"DIFFERENT: {', '.join(bad_training)}. Predicting still works; a model retrained")
        print("here may differ slightly from one trained on the other computer. To match:")
        print("  pip install -r public_model/requirements.txt")
        print("(check first that other programs on this computer do not need the current versions)")


if __name__ == "__main__":
    main()
