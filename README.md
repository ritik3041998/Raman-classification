# Raman Chemical Classification

Classifies Raman spectra (785 nm instrument) into six chemicals:
**Napthalene, PNBA, Paracetamol, RDX, Sodium Nitrate, TNT**. Spectra that
match none of them are reported as **Unknown**.

The trained model is a single ONNX file, `models/raman_model.onnx`. It takes a
raw spectrum (3594 intensity values) and returns the chemical name. All
preprocessing is inside the model, so the device software only passes the array.

## Requirements

Python 3.10+:

```
pip install -r requirements.txt
```

On the Raspberry Pi (prediction only) you need just `numpy` and `onnxruntime` (1.14 or newer).

Run every command from the project folder:

```
cd "C:\Users\Ritik Madhasia\OneDrive\Desktop\Raman_classification"
```

## Project files

| File / folder | Purpose |
|---|---|
| `raw_data/<date>/` | One folder per measurement session: `main.csv` (labels), `main_original.csv` (instrument's own labels), `intensity.csv`, `raman_shift.csv`, `spectrum.csv`, `peaks.csv` |
| `preprocess.py` | Data loading, preprocessing, quality-check helpers |
| `make_split.py` | Quality check of all sessions, then train/test split |
| `train.py` | Trains, evaluates and exports the ONNX model |
| `export_onnx.py` | Builds the ONNX graph (used by `train.py`) |
| `raman_predictor.py` | `RamanPredictor` class: run the ONNX model on an array (copy to the device) |
| `predict.py` | Command-line prediction from CSV, Test_No or pasted row |
| `example_spec.py` | Example of predicting from a `spec` array variable |
| `check_install.py` | Checks the model on a device using `models/sample_spectra.csv` |
| `data/` | `train.csv`, `test.csv`, `rejected.csv` (rejected scans with the reason) |
| `models/raman_model.onnx` | Trained model |
| `models/model_info.json` | Input/output description, class list, Unknown thresholds |
| `models/sample_spectra.csv` | 7 known spectra for checking an installation |
| `results/` | Test predictions, model comparison, confusion matrix, model output on rejected scans |

## Full workflow (retraining)

```
python make_split.py   # 1. quality-check all sessions, write data/train.csv, test.csv, rejected.csv
python train.py        # 2. train, evaluate, export models/raman_model.onnx
```

### Adding a new measurement session

1. Create `raw_data/<date>/` with the instrument's `main.csv`, `intensity.csv`,
   `raman_shift.csv` (and optionally `spectrum.csv`, `peaks.csv`).
2. Keep a copy of the instrument's labels as `main_original.csv`, then in
   `main.csv` set `Chemical_Name` to the true chemical for every scan. Batches
   are separated by blank rows.
3. Re-run `make_split.py` and `train.py`. A new chemical becomes a new class
   automatically.

The quality check rejects a scan if its signal-to-noise ratio is below 5, if
its spectrum doesn't match the reference spectrum of its chemical (similarity
< 0.85), or if it matches another chemical better. Scans to exclude by hand go
in `BAD_SCANS` in `make_split.py`. Every rejected scan and its reason is listed
in `data/rejected.csv`.

## Predicting

### From a `spec` array (device software)

Full device setup: see [Integrating with another system](#integrating-with-another-system-raspberry-pi--qt). In short:

```python
from raman_predictor import RamanPredictor

predictor = RamanPredictor("raman_model.onnx")   # load once at start-up

result = predictor.predict(spec)   # spec: list / numpy array of 3594 values
print(result["label"])             # "RDX", "TNT", ... or "Unknown"
print(result["confidence"])        # model probability for that chemical (0-1)
print(result["similarity"])        # match to that chemical's reference spectrum
print(result["probabilities"])     # probability for every chemical
```

`spec` can also be a 2-D array (several spectra, one per row); then `predict`
returns a list of results. It raises `ValueError` if the length isn't 3594 or
the data contains NaN. See `example_spec.py` for a runnable example:

```
python example_spec.py
```

### From the command line

Classify every spectrum in a CSV (prints, and saves to the output CSV):

```
python predict.py new_spectra.csv results/new_predictions.csv
```

Classify one spectrum by Test_No (from the newest session's `intensity.csv`):

```
python predict.py --test-no 13
python predict.py --test-no 13 --file raw_data/2026-11-05/intensity.csv
python predict.py --test-no 5 --file data/test.csv
```

Classify one pasted row of values (3594 numbers in a text file, separated by
commas, tabs or spaces; a leading Test_No is ignored):

```
python predict.py --row-file one_row.txt
```

Show all options: `python predict.py --help`

`--test-no` is the `Test_No` value, not the line number. In `data/test.csv`
the same Test_No can appear once per session; all matches are shown.

### Input data requirements

- **Corrected intensity**: sample reading minus ambient reading, as the
  instrument exports in `intensity.csv` / "Corrected Intensity".
- **3594 values on the same Raman shift axis** as the training data
  (−2787.7 to 3799.7 cm⁻¹, same instrument and calibration). If the
  instrument is recalibrated, spectra must be resampled to the old axis or the
  model retrained.
- A CSV for `predict.py` needs columns `Intensity_1` … `Intensity_3594`;
  `Test_No`, `session` and `label` columns are optional and shown in the output.

### Reading the output

- **label**: one of the six chemicals, or `Unknown`.
- **confidence**: the model's probability for that chemical.
- **similarity**: cosine similarity between the spectrum and the average
  training spectrum of the predicted chemical. Below that chemical's threshold
  (in `models/model_info.json`) the result is `Unknown`: an empty or poor scan,
  a heavily fluorescent sample, or a chemical not in the training set.

## Integrating with another system (Raspberry Pi + Qt)

The model runs on the device that collects the spectra. The device software
passes each measured spectrum (`spec`) to the model and shows the result.
Training stays on the PC; only the trained model goes to the device.

```
Spectrometer ──► Qt software on Pi ──► spec (3594 floats) ──► raman_model.onnx ──► "RDX" / ... / "Unknown"
```

### Step 1: Files to copy to the device

| File | Needed for | Purpose |
|---|---|---|
| `models/raman_model.onnx` | always | The trained model, preprocessing included |
| `models/model_info.json` | reference | Input/output names, class list, thresholds (also stored inside the .onnx) |
| `raman_predictor.py` | Python apps | `RamanPredictor` class wrapping the model |
| `check_install.py` | testing | Verifies the model on the device |
| `models/sample_spectra.csv` | testing | 7 known spectra (one per chemical + one Unknown) used by `check_install.py` |

Nothing else is needed on the device: no training data, scikit-learn, scipy or pandas.

Suggested layout on the Pi:

```
/home/pi/raman/
├── raman_predictor.py
├── check_install.py
└── models/
    ├── raman_model.onnx
    ├── model_info.json
    └── sample_spectra.csv
```

Copy from the PC, for example with `scp` (replace the IP address), or with a USB stick:

```
scp raman_predictor.py check_install.py pi@192.168.1.50:/home/pi/raman/
scp models/raman_model.onnx models/model_info.json models/sample_spectra.csv pi@192.168.1.50:/home/pi/raman/models/
```

### Step 2: Install the runtime on the Pi

Requirements:

- **64-bit Raspberry Pi OS** (Pi 4 / Pi 5, or Pi 3 with the 64-bit OS). ONNX
  Runtime has no official package for the 32-bit OS. Check with `uname -m`:
  it must print `aarch64`.
- Python 3.10 or newer (Raspberry Pi OS Bookworm has 3.11).
- `numpy` and `onnxruntime` 1.14 or newer (the model uses ONNX opset 17).

Raspberry Pi OS Bookworm does not allow `pip install` into the system Python,
so use a virtual environment. `--system-site-packages` keeps access to
PyQt/PySide installed with `apt`:

```
sudo apt install python3-venv python3-pyqt5      # or python3-pyside6 if your app uses PySide
python3 -m venv --system-site-packages ~/raman-env
source ~/raman-env/bin/activate
pip install numpy onnxruntime
```

Run your Qt app with this environment's Python: `~/raman-env/bin/python your_app.py`.

### Step 3: Verify the model on the Pi

```
cd /home/pi/raman
~/raman-env/bin/python check_install.py
```

Expected output: 7 lines starting with `OK`, the prediction time, and `PASS`.
On the development PC a prediction takes about 0.3 ms; on the Pi expect a few
milliseconds (not measured yet; `check_install.py` prints the real figure).

### Step 4: Produce the `spec` array correctly

This is the most important part. The model only gives correct results if
`spec` is prepared exactly like the training data:

1. **3594 values, one per detector pixel, in pixel order.** `spec[0]` is
   pixel 1 (`Intensity_1`), `spec[3593]` is pixel 3594. This is the same order
   as the rows "Wavelength", "Raman Shift" and "Corrected Intensity" in the
   instrument's `spectrum.csv` export (wavelength increasing, 644 → 1118 nm).
2. **Corrected intensity = sample reading − ambient reading.** If your software
   gets the two readings separately, subtract them pixel by pixel:
   `spec[i] = sample[i] - ambient[i]`. Do not pass the raw sample reading.
3. **Same instrument calibration.** The Raman shift axis must be the training
   axis: −2787.75 cm⁻¹ at pixel 1 to 3799.75 cm⁻¹ at pixel 3594 (laser 785 nm).
   If your software has the shift array, check it at start-up:

   ```python
   assert abs(shift[0] - (-2787.75)) < 1 and abs(shift[-1] - 3799.75) < 1, "different calibration"
   ```

   If the instrument is recalibrated or replaced, the model must be retrained
   with data from the new calibration (or spectra resampled to the old axis).
4. **Same acquisition settings as the training measurements** (laser power,
   exposure time, averaging). The model normalises overall intensity, so
   moderate changes are fine, but the signal must not be saturated in the
   fingerprint region (480–1750 cm⁻¹). The laser line near 0 cm⁻¹ is always
   saturated; that is expected and ignored by the model.
5. **Plain numbers**: no NaN/inf, no header, no Test_No. A list, tuple or
   numpy array of any numeric type works (it is converted to float32).

Optional saturation check before predicting (480–1750 cm⁻¹ is
`spec[CROP_START:CROP_STOP]`, zero-based):

```python
CROP_START, CROP_STOP = 1227, 1930
if max(spec[CROP_START:CROP_STOP]) > 15000:
    show_warning("Signal saturated - reduce laser power or exposure time")
```

### Step 5a: Use it in a Python Qt app (PyQt / PySide)

Load the model **once** when the app starts, then call `predict` whenever a
new spectrum arrives. A prediction takes milliseconds, so it can run directly
in the GUI thread.

```python
from raman_predictor import RamanPredictor

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.predictor = RamanPredictor("/home/pi/raman/models/raman_model.onnx")
        ...

    def on_spectrum_acquired(self, spec):           # slot called by your acquisition code
        try:
            result = self.predictor.predict(spec)
        except ValueError as e:                     # wrong length, NaN, ...
            self.statusBar().showMessage(f"Invalid spectrum: {e}")
            return

        if result["label"] == "Unknown":
            self.resultLabel.setText("No match in library")
        else:
            self.resultLabel.setText(f"{result['label']}  ({result['confidence'] * 100:.0f}%)")
```

`result` is a dictionary:

| Key | Example | Meaning |
|---|---|---|
| `label` | `"RDX"` | Chemical name, or `"Unknown"` |
| `class_index` | `3` | Position in the class list, `-1` for Unknown |
| `confidence` | `0.92` | Model probability for that chemical (0–1) |
| `similarity` | `0.97` | Match to that chemical's reference spectrum |
| `probabilities` | `{"RDX": 0.92, ...}` | Probability for each of the six chemicals |

Suggested display rule: show the chemical when `label` is not `Unknown`; if
`confidence` is below about 0.6, also show "low confidence, re-measure".

Several spectra at once: pass a 2-D array (one spectrum per row); `predict`
returns a list of dictionaries.

### Step 5b: Use it in a C++ Qt app

1. Download the ONNX Runtime C++ package for **Linux aarch64** from
   https://github.com/microsoft/onnxruntime/releases
   (file named like `onnxruntime-linux-aarch64-<version>.tgz`) and unpack it,
   e.g. to `/home/pi/onnxruntime`.
2. Add it to the project.

   qmake (`.pro`):
   ```
   INCLUDEPATH += /home/pi/onnxruntime/include
   LIBS += -L/home/pi/onnxruntime/lib -lonnxruntime
   QMAKE_RPATHDIR += /home/pi/onnxruntime/lib
   ```

   CMake:
   ```cmake
   target_include_directories(app PRIVATE /home/pi/onnxruntime/include)
   target_link_directories(app PRIVATE /home/pi/onnxruntime/lib)
   target_link_libraries(app PRIVATE onnxruntime)
   set_target_properties(app PROPERTIES BUILD_RPATH /home/pi/onnxruntime/lib)
   ```
3. Create the session once (e.g. as a class member) and run it per spectrum.
   The `class_index` output (int64) is easier to read in C++ than the string
   `label` output. Sketch (not compiled or tested here):

   ```cpp
   #include <onnxruntime_cxx_api.h>

   // Same order as "classes" in models/model_info.json.
   static const char* CLASSES[] = {"Napthalene", "PNBA", "Paracetamol",
                                   "RDX", "Sodium Nitrate", "TNT"};

   // Once, at start-up (keep env and session alive for the app's lifetime):
   Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "raman");
   Ort::Session session(env, "/home/pi/raman/models/raman_model.onnx", Ort::SessionOptions{});

   // For each measurement:
   std::vector<float> spec(3594);            // fill with corrected intensity
   std::array<int64_t, 2> shape{1, 3594};
   auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
   Ort::Value input = Ort::Value::CreateTensor<float>(mem, spec.data(), spec.size(),
                                                      shape.data(), shape.size());
   const char* in_names[] = {"spec"};
   const char* out_names[] = {"class_index", "confidence", "similarity"};
   auto out = session.Run(Ort::RunOptions{nullptr}, in_names, &input, 1, out_names, 3);

   int64_t idx = out[0].GetTensorData<int64_t>()[0];
   float confidence = out[1].GetTensorData<float>()[0];
   QString chemical = idx < 0 ? QString("Unknown") : QString(CLASSES[idx]);
   ```

   If the model is retrained with a different set of chemicals, update
   `CLASSES` from the new `model_info.json`.

### Model interface (for any language)

Any ONNX Runtime binding (Python, C++, C#, Java, ...) can use the model directly:

| | Name | Type / shape | Meaning |
|---|---|---|---|
| Input | `spec` | float32 `[N, 3594]` | N spectra, corrected intensity |
| Output | `label` | string `[N]` | Chemical name or `Unknown` |
| Output | `class_index` | int64 `[N]` | Index into `classes`, `-1` = Unknown |
| Output | `confidence` | float32 `[N]` | Probability of the predicted class |
| Output | `similarity` | float32 `[N]` | Similarity to the predicted class |
| Output | `probabilities` | float32 `[N, 6]` | Probability per class, in `classes` order |

`classes`: `["Napthalene", "PNBA", "Paracetamol", "RDX", "Sodium Nitrate", "TNT"]`.
The model file also stores this information as metadata (`classes`,
`n_points`, `similarity_thresholds`, ...).

### Step 6: Updating the model later

1. On the PC: add the new session to `raw_data/`, run `make_split.py` and `train.py`.
2. Copy the new `models/raman_model.onnx`, `model_info.json` and
   `sample_spectra.csv` to the Pi, replacing the old ones.
3. Run `check_install.py` on the Pi.
4. Python apps pick up new chemicals automatically. C++ apps: update `CLASSES`
   if the chemical list changed.

### Integration checklist

- [ ] Pi runs 64-bit OS (`uname -m` → `aarch64`)
- [ ] `numpy` + `onnxruntime` installed (Python) or ONNX Runtime aarch64 library linked (C++)
- [ ] Model files copied; `check_install.py` prints `PASS`
- [ ] `spec` has 3594 values in pixel order
- [ ] `spec` is sample − ambient (corrected intensity)
- [ ] Raman shift axis matches (−2787.75 … 3799.75 cm⁻¹)
- [ ] Acquisition settings match the training measurements; fingerprint region not saturated
- [ ] Model loaded once at start-up, not per measurement
- [ ] UI handles `Unknown` and invalid-spectrum errors
- [ ] A few real measurements of known chemicals on the device give the right answer

### Troubleshooting

| Problem | Likely cause / fix |
|---|---|
| `pip install onnxruntime` finds no version | 32-bit OS or old Python. Use 64-bit Raspberry Pi OS and Python ≥ 3.10 |
| `error: externally-managed-environment` | Use the virtual environment from Step 2 |
| `ValueError: expected 3594 intensity values` | `spec` has the wrong length: header, Test_No or a cropped spectrum included |
| `ValueError: ... NaN or infinite` | Acquisition returned invalid values; re-measure |
| Everything comes out `Unknown` | Raw sample reading passed instead of sample − ambient; different calibration; saturated or empty scan |
| Wrong chemical with high confidence | Pixel order reversed or shifted; check `spec[0]` corresponds to 644 nm / −2787.75 cm⁻¹ |
| `check_install.py` passes but real scans fail | Acquisition settings or sample presentation (container, fluorescence) differ from training; measure a few known samples and add them to training |
| C++: `libonnxruntime.so: cannot open shared object file` | Set the rpath as in Step 5b, or `export LD_LIBRARY_PATH=/home/pi/onnxruntime/lib` |
| C++: Ort exception about opset or IR version | ONNX Runtime too old; use 1.14 or newer |

## How the model works

1. **Preprocessing (inside the ONNX model):** crop to 480–1750 cm⁻¹ (removes
   the saturated laser line and the filter-edge hump near 340 cm⁻¹),
   Savitzky–Golay 1st derivative (window 15, order 2; removes the fluorescence
   background), unit-length normalisation.
2. **Classifier:** logistic regression. Chosen because it scored 100% when
   trained on one measurement day and tested on the other, and because it is
   linear, so the whole pipeline exports to standard ONNX operations.
   `results/model_comparison.csv` compares it with linear SVM, kNN and random forest.
3. **Unknown detection:** cosine similarity between the spectrum and the
   average training spectrum of the predicted chemical, with a per-chemical
   threshold (1st percentile of training scans minus 0.05).

## Current results

Data: 2 sessions (2026-11-05, 2026-11-12), 291 scans. After the quality check
242 are used: 193 train, 49 test (up to 5 per batch); 49 rejected.

| Check | Result |
|---|---|
| Held-out test set (49 scans, ONNX model) | 49 / 49 correct |
| Trained on 2026-11-12, tested on 2026-11-05 (5 shared chemicals) | 100% |
| Trained on 2026-11-05, tested on 2026-11-12 (5 shared chemicals) | 100% |
| Rejected scans reported as Unknown | 36 / 49 |

Notes and limitations:

- **Sodium Nitrate** was measured in one session only, and its spectra are
  weak. Its accuracy across days is not yet tested; measure it again on
  another day.
- **PNBA** from 2026-11-12 has only 5 usable scans; tests 1–15 of that batch
  look different from all other PNBA (possibly measured through a container)
  and were rejected. The model calls them Unknown.
- **RDX** tests 11–24 from 2026-11-05 are dominated by fluorescence and were
  rejected; the model calls them Unknown.
- More sessions (different days, sample preparations, spots) will make the
  model more robust. Add them to `raw_data/` and retrain.
