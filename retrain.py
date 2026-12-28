"""Retrain the model from everything in raw_data/ with one command.

    python retrain.py

Add a new session first: raw_data/<date>/ with main.csv (true chemical names
in Chemical_Name), intensity.csv, raman_shift.csv and spectrum.csv. New
chemicals become new classes automatically; no code changes are needed.

Steps (stops at the first failure):
  1. back up the current model to models/previous/
  2. make_split.py      quality check, train/test split
  3. train.py           train, check, export models/raman_model.onnx
  4. signal_quality.py  signal quality per chemical and session
  5. check_install.py   load the exported model and check it on known spectra
  6. prediction_report.py  predictions on every scan, compared with the previous model
If step 2, 3 or 5 fails, the previous model is put back, so models/ always
holds a working model.
"""
import os
import shutil
import subprocess
import sys

MODEL_FILES = ["raman_model.onnx", "model_info.json", "sample_spectra.csv"]
BACKUP = os.path.join("models", "previous")


def run(script):
    print(f"\n{'=' * 70}\n{script}\n{'=' * 70}", flush=True)
    return subprocess.run([sys.executable, script]).returncode == 0


def backup():
    if not all(os.path.exists(os.path.join("models", f)) for f in MODEL_FILES):
        return False
    os.makedirs(BACKUP, exist_ok=True)
    for f in MODEL_FILES:
        shutil.copy2(os.path.join("models", f), os.path.join(BACKUP, f))
    return True


def restore(have_backup, step):
    print(f"\nFAILED at {step}.", end=" ")
    if have_backup:
        for f in MODEL_FILES:
            shutil.copy2(os.path.join(BACKUP, f), os.path.join("models", f))
        print("The previous model was put back in models/.")
    else:
        print("No previous model to put back.")
    print("Read the error above; most data problems name the session and Test_No.")
    sys.exit(1)


os.chdir(os.path.dirname(os.path.abspath(__file__)))
have_backup = backup()
for step in ["make_split.py", "train.py"]:
    if not run(step):
        restore(have_backup, step)
run("signal_quality.py")   # report only; a failure here does not affect the model
if not run("check_install.py"):
    restore(have_backup, "check_install.py")
run("prediction_report.py")   # report only

print(f"\n{'=' * 70}\nDONE. New model: models/raman_model.onnx (+ model_info.json, "
      "sample_spectra.csv).\nCopy these three files to the device and run check_install.py "
      f"there.\nPrevious model kept in {BACKUP}/.")
