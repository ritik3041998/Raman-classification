# Raman Chemical Classification

Classifies Raman spectra (785 nm instrument) into six chemicals:
**Napthalene, PNBA, Paracetamol, RDX, Sodium Nitrate, TNT**. Spectra that
match none of them, or are too weak to confirm, are reported as **Unknown**;
empty measurements (nothing under the laser) as **No signal**. Every result
also gives the **top 3** most likely classes with their probability in percent,
so an Unknown result still shows the best guesses.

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
| `models/sample_spectra.csv` | 8 known spectra for checking an installation (written by `train.py`) |
| `results/` | Test predictions, model comparison, confusion matrix, model output on rejected scans, robustness to weak/empty scans |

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

Empty measurements: label them `No signal` in `main.csv`. They skip the
quality check and are used for the "No signal" class together with the
synthetic empty scans (recommended: record 20-30 on the device, laser on and
nothing in the holder).

The quality check rejects a scan if its signal-to-noise ratio is below 5, if
its spectrum doesn't match the reference spectrum of its chemical (similarity
< 0.75), or if it matches another chemical better. Scans to exclude by hand go
in `BAD_SCANS` in `make_split.py`; scans checked by eye and kept regardless go
in `KEEP_SCANS` (currently PNBA 2026-11-12 tests 1-15). Every rejected scan and
its reason is listed in `data/rejected.csv`.

## Predicting

### From a `spec` array (device software)

Full device setup: see [Integrating with another system](#integrating-with-another-system-raspberry-pi--qt). In short:

```python
from raman_predictor import RamanPredictor

predictor = RamanPredictor("raman_model.onnx")   # load once at start-up

result = predictor.predict(spec)   # spec: list / numpy array of 3594 values
print(result["label"])             # "RDX", "TNT", ..., "Unknown" or "No signal"
print(result["confidence"])        # model probability for the top class (0-1)
print(result["similarity"])        # match to that chemical's reference spectra
print(result["probabilities"])     # probability for every class
print(result["top3"])              # [{"chemical": "RDX", "percent": 97.8}, ...]
print(predictor.top3_text(result)) # "RDX 97.8%, Sodium Nitrate 1.0%, Paracetamol 0.5%"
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

- **label**: one of the six chemicals, `Unknown` or `No signal`.
- **top3**: the three most likely classes with their probability in percent.
  Shown for every result, so for `Unknown` the first entry is the best guess.
- **confidence**: the model's probability for its top class.
- **similarity**: how well the spectrum matches the predicted chemical's
  reference spectra, corrected for noise. Below that chemical's threshold (in
  `models/model_info.json`) the result is `Unknown`: a chemical not in the
  training set, a heavily fluorescent sample, or a mixture.
- **noise_fraction**: share of the measured signal that is detector noise
  (0 = clean, 1 = only noise). Above 0.92 a chemical can't be confirmed and the
  result is `Unknown` ("weak signal, re-measure"); empty scans are close to 1.
- `No signal` is reported only when the scan is mostly noise
  (noise_fraction > 0.5).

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
| `models/sample_spectra.csv` | testing | 8 known spectra (one per chemical, one Unknown, one empty) used by `check_install.py` |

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

Expected output: 8 lines starting with `OK`, the prediction time, and `PASS`.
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

        if result["label"] == "No signal":
            self.resultLabel.setText("No signal - check the sample is under the laser")
        elif result["label"] == "Unknown":
            self.resultLabel.setText("No match in library")
        else:
            self.resultLabel.setText(f"{result['label']}  ({result['confidence'] * 100:.0f}%)")
        self.top3Label.setText("Top 3: " + self.predictor.top3_text(result))
```

`result` is a dictionary:

| Key | Example | Meaning |
|---|---|---|
| `label` | `"RDX"` | Chemical name, `"Unknown"` or `"No signal"` |
| `class_index` | `3` | Position in the class list, `-1` for Unknown (`6` = No signal) |
| `confidence` | `0.92` | Model probability for the top class (0–1) |
| `similarity` | `0.97` | Noise-corrected match to that chemical's reference spectra |
| `noise_fraction` | `0.25` | Share of the signal that is detector noise (0–1) |
| `probabilities` | `{"RDX": 0.92, ...}` | Probability for each class (six chemicals + No signal) |
| `top3` | `[{"chemical": "RDX", "percent": 92.0}, ...]` | Three most likely classes, highest first |

Suggested display rule: show the chemical when `label` is a chemical; always
show the top 3 line; for `Unknown` with `noise_fraction` above about 0.8, show
"weak signal, re-measure".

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
                                   "RDX", "Sodium Nitrate", "TNT", "No signal"};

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
   const char* out_names[] = {"class_index", "confidence", "top3_index", "top3_percent"};
   auto out = session.Run(Ort::RunOptions{nullptr}, in_names, &input, 1, out_names, 4);

   int64_t idx = out[0].GetTensorData<int64_t>()[0];
   float confidence = out[1].GetTensorData<float>()[0];
   QString chemical = idx < 0 ? QString("Unknown") : QString(CLASSES[idx]);

   const int64_t* top_idx = out[2].GetTensorData<int64_t>();   // 3 values, best first
   const float* top_pct = out[3].GetTensorData<float>();
   QStringList top3;
   for (int k = 0; k < 3; ++k)
       top3 << QString("%1 %2%").arg(CLASSES[top_idx[k]]).arg(top_pct[k], 0, 'f', 1);
   QString top3Text = top3.join(", ");   // "RDX 97.8%, Sodium Nitrate 1.0%, ..."
   ```

   If the model is retrained with a different set of chemicals, update
   `CLASSES` from the new `model_info.json`.

### Model interface (for any language)

Any ONNX Runtime binding (Python, C++, C#, Java, ...) can use the model directly:

| | Name | Type / shape | Meaning |
|---|---|---|---|
| Input | `spec` | float32 `[N, 3594]` | N spectra, corrected intensity |
| Output | `label` | string `[N]` | Chemical name, `Unknown` or `No signal` |
| Output | `class_index` | int64 `[N]` | Index into `classes`, `-1` = Unknown |
| Output | `confidence` | float32 `[N]` | Probability of the top class |
| Output | `similarity` | float32 `[N]` | Noise-corrected similarity to the predicted class |
| Output | `probabilities` | float32 `[N, 7]` | Probability per class, in `classes` order |
| Output | `top3_labels` | string `[N, 3]` | Three most likely classes, highest first |
| Output | `top3_percent` | float32 `[N, 3]` | Their probabilities in percent (0–100) |
| Output | `top3_index` | int64 `[N, 3]` | Their indices into `classes` |
| Output | `noise_fraction` | float32 `[N]` | Share of the signal that is detector noise (0–1) |

`classes`: `["Napthalene", "PNBA", "Paracetamol", "RDX", "Sodium Nitrate", "TNT", "No signal"]`.
The model file also stores this information as metadata (`classes`,
`n_points`, `similarity_thresholds`, ...). Request outputs by name; the list
may grow in later versions.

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
| Everything comes out `Unknown` | Raw sample reading passed instead of sample − ambient; different calibration; saturated scan |
| `No signal` with a sample present | Sample not in focus / laser not on it; check alignment and laser power |
| `Unknown` but the top-3 guess is right | Weak scan (`noise_fraction` high: re-measure, longer exposure) or a presentation not in training (container, fluorescence): add such scans to training |
| Wrong chemical with high confidence | Pixel order reversed or shifted; check `spec[0]` corresponds to 644 nm / −2787.75 cm⁻¹ |
| `check_install.py` passes but real scans fail | Acquisition settings or sample presentation (container, fluorescence) differ from training; measure a few known samples and add them to training |
| C++: `libonnxruntime.so: cannot open shared object file` | Set the rpath as in Step 5b, or `export LD_LIBRARY_PATH=/home/pi/onnxruntime/lib` |
| C++: Ort exception about opset or IR version | ONNX Runtime too old; use 1.14 or newer |

## How the model works

1. **Preprocessing (inside the ONNX model):** window 600–1750 cm⁻¹; background
   removal (Whittaker high-pass, λ = 10⁴, computed with 60 extra pixels each
   side so the window edges are handled); Savitzky–Golay 1st derivative
   (window 15, order 2); unit-length normalisation. All of it is one fixed
   matrix. Removing the background is essential: every scan sits on the same
   steep background, and without removing it weak scans of different
   chemicals (and empty scans) look alike.
2. **Classifier:** logistic regression (linear, so the whole pipeline exports to
   standard ONNX operations). Classes: the six chemicals plus **No signal**.
   Training data: the real scans, plus 3 weakened copies of each (8–60 % of
   the original strength plus real detector noise, taken as the difference of
   two ambient readings from `spectrum.csv`), plus 400 synthetic empty scans
   (detector noise only). `results/model_comparison.csv` compares it with
   linear SVM, kNN and random forest.
3. **Noise estimate:** the high-frequency residual of the spectrum gives the
   detector noise level, converted to `noise_fraction`, the share of the
   feature vector that is noise.
4. **Unknown detection:** cosine similarity between the spectrum and the
   reference spectra of the predicted chemical (one per measurement batch, so
   different presentations of a chemical are covered), divided by
   √(1 − noise_fraction). This is the similarity a noise-free copy would have,
   so weak-but-genuine scans pass while other chemicals don't. Per-chemical
   threshold: 1st percentile of training scans minus 0.15, kept within
   0.65–0.85. If `noise_fraction` > 0.92 the scan is too weak to confirm
   (Unknown). "No signal" is reported only for scans with
   `noise_fraction` > 0.5.

### Why the old model confused RDX with Sodium Nitrate

The earlier model (derivative features without background removal) learned
"weak spectrum = Sodium Nitrate": Sodium Nitrate scans are the weakest in the
data (SNR ~7 vs ~20 for the others), so they are mostly instrument background,
and the classifier gave that class a large bias. A weak RDX scan (also mostly
background, with RDX's 1061 cm⁻¹ peak close to nitrate's 1068 cm⁻¹) therefore
often came out as Sodium Nitrate, and an empty scan got 50–80 % Sodium
Nitrate probability. Background removal, weakened training copies and the
No signal class remove this: RDX 2026-11-12 test 74 (left out of training)
went from Sodium Nitrate 48 % to RDX 99.9 %, and empty scans now average 9 %
Sodium Nitrate probability with label No signal.

## Current results

Data: 2 sessions (2026-11-05, 2026-11-12), 291 scans. After the quality check
261 are used: 208 train, 53 test (up to 5 per batch); 30 rejected.

| Check | Result |
|---|---|
| Held-out test set (53 scans, ONNX model) | 51 / 53 correct, 2 Unknown (heavily fluorescent RDX, top-3 guess RDX), 0 wrong |
| Top-3 guess correct on the test set | 53 / 53 first place |
| Test scans weakened to 50 % / 30 % / 15 % strength | correct 76 % / 63 % / 35 %, rest Unknown; wrong chemical 0 % / 0.9 % / 0 %; right answer in top 3: 100 % / 99.5 % / 96 % |
| Empty scans (500, detector noise) | 94 % No signal, 6 % Unknown, never a chemical |
| Chemical left out of training (each in turn) | reported as Unknown / No signal 95–100 % of the time |

Full table: `results/robustness.csv`. The model comparison (CV and
cross-session) is in `results/model_comparison.csv`.

Notes and limitations:

- **Sodium Nitrate** was measured in one session only, and its spectra are
  weak. Its accuracy across days is not yet tested; measure it again on
  another day.
- **PNBA** 2026-11-12 tests 1–15 look different from other PNBA (weaker peaks
  on extra broad background, possibly measured through a container). They are
  now kept for training (`KEEP_SCANS`) and recognised as PNBA.
- **RDX** scans with very strong fluorescence (2026-11-05 tests 8, 11–24;
  2026-11-12 test 77) are reported Unknown with RDX as the top-3 guess
  (91–99 %). If the device often gives such scans for RDX, add more of them to
  training.
- **Paracetamol 2026-11-12 test 71** looks like RDX (model: RDX 99.8 %; the
  RDX batch starts at test 72). Check whether it is mislabelled in `main.csv`.
- The "No signal" class is trained on detector noise. Record 20–30 real empty
  scans on the device (laser on, empty holder), label them `No signal` and
  retrain to cover anything the holder itself contributes.
- More sessions (different days, sample preparations, spots) will make the
  model more robust. Add them to `raw_data/` and retrain.
