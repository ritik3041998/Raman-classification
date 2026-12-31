# Raman Chemical Classification

Classifies Raman spectra (785 nm instrument) into thirteen chemicals:
**Ammonium Nitrate, Camphor, DMSO, Napthalene, PNBA, Paracetamol, Potassium
Dichromate, Potassium Nitrate, RDX, Sodium Nitrate, TNB, TNT, Urea**. Spectra that
match none of them, or are too weak to confirm, are reported as **Unknown**;
empty measurements (nothing under the laser) as **No signal**. Every result
also gives the **top 3** most likely classes with their probability in percent,
so an Unknown result still shows the best guesses.

The trained model is a single ONNX file, `models/raman_model.onnx`. It takes a
raw spectrum (3594 intensity values) and returns the chemical name. All
preprocessing is inside the model, so the device software only passes the array.

A second, separate model in [`public_model/`](public_model/README.md) is
trained only on **public** Raman datasets (3,290 chemicals) and tested on our
scans; see [General model trained on public data](#general-model-trained-on-public-data-public_model).

## Quick reference: which command to run

Run in a terminal from the project folder (`cd "C:\Users\Ritik Madhasia\OneDrive\Desktop\Raman_classification"`).

**Main model (our 13 chemicals, ONNX; ready to use, no training needed):**

| Task | Command |
|---|---|
| Predict every scan of a session | `python predict.py raw_data/08-12-2026/intensity.csv results/predictions.csv` |
| Predict a CSV file (columns `Intensity_1` … `Intensity_3594`; a `label` column is shown as `true_label`) | `python predict.py data/test.csv results/csv_test_predictions.csv` |
| Predict one scan | `python predict.py --test-no 13 --file raw_data/08-12-2026/intensity.csv` |
| Predict on every scan, compared with the previous model | `python prediction_report.py` |
| Retrain after adding a session folder | `python retrain.py` |

**Public-data model (`public_model/`; the trained model is in the repository,
ready to use; run the commands from inside `public_model/`):**

| Task | Command |
|---|---|
| Predict every scan of a session | `cd public_model` then `python predict_public.py ../raw_data/08-12-2026` |
| Predict some scans | `python predict_public.py ../raw_data/08-12-2026 --test-no 13 14` |
| Predict a CSV file (our `Intensity_` layout, wavenumber headers, or 2 columns shift/intensity; prints accuracy if it has a `label` column) | `python predict_public.py ../data/test.csv` |
| Predict with the ONNX version (`output/public_model.onnx`; numpy + onnxruntime only, same answers) | `python predict_public_onnx.py ../intensity.csv` |
| Rebuild the ONNX version from the trained model (and check it) | `python export_public_onnx.py` |
| Test on all our labelled scans | `python test_on_own_data.py` |
| Retrain (only after adding public data; ~25 min, needs `public_raman_data/`) | `python train_public.py` |

The main model is the one to use for our chemicals (91 % correct on held-out
test scans, never a wrong chemical). The public-data model recognises
thousands of other chemicals, but of ours only the five listed in
[Common chemicals](#common-chemicals-public-training-data-and-our-test-data).

## Running on another computer

Everything needed to predict, and to retrain the main model, is in this
repository (tested on a fresh clone: same results as on the project PC).

```
git clone https://github.com/ritik3041998/Raman-classification.git
cd Raman-classification
python check_versions.py                           # compare installed packages with the training versions
pip install -r public_model/requirements.txt      # only if needed, see below
python check_install.py                            # must print PASS
python predict.py data/test.csv results/predictions.csv
cd public_model
python predict_public.py ../data/test.csv
```

| Works right after cloning | Needs extra files |
|---|---|
| Both models: predicting sessions, CSV files, single scans | Retraining the **public-data** model: needs the `public_raman_data/` dataset folders (1.9 GB, not in git), copied next to `public_model/` or into `public_model/data/` |
| Retraining the **main** model (`python retrain.py`): all session data is in `raw_data/` | |
| Testing both models on our labelled scans | |

**Package versions.** Both models were trained with Python 3.10 and exactly
the versions of the lab computer, pinned in `public_model/requirements.txt`:

| Package | Version | | Package | Version |
|---|---|---|---|---|
| numpy | 1.26.4 | | pandas | 2.3.3 |
| SciPy | 1.15.3 | | matplotlib | 3.10.9 |
| scikit-learn | 1.7.2 | | threadpoolctl | 3.6.0 |
| joblib | 1.6.0 | | onnx / onnxruntime | 1.23.2 |

`python check_versions.py` prints installed vs. pinned versions. If numpy,
SciPy, scikit-learn and joblib match, retraining on that computer gives the
same model. On a computer whose other programs need different versions, do
not run `pip install -r ...`: predicting does not need matching versions. The
public-data model file loads with any numpy (1.x or 2.x) and needs no
scikit-learn; the main ONNX model (IR 8, opset 17) runs on onnxruntime 1.10+.
If you see `MT19937 is not a known BitGenerator` or `Could not read ...
public_model.joblib`, that computer has the old model file: run `git pull`.

## Step by step: from new data to prediction

All commands are run in a terminal (PowerShell or Command Prompt) from the
project folder. Previous data stays in `raw_data/` and is reused every time:
you only add the new measurements, never re-measure old chemicals.

### Step 0 (once): install

Python 3.10+:

```
cd "C:\Users\Ritik Madhasia\OneDrive\Desktop\Raman_classification"
pip install -r requirements.txt
```

### Step 1: put the new measurements in `raw_data/`

Make one folder per measurement day, named by its date (`2027-01-15`;
`15-01-2027` also works), and copy the instrument's files into it:

```
raw_data/
  2026-11-05/   (existing sessions: leave them)
  2026-11-12/
  2026-12-10/
  2027-01-15/   <- new
      main.csv  intensity.csv  raman_shift.csv  spectrum.csv  (peaks.csv optional)
```

The new folder may contain only new chemicals (even just 1-2 scans each).
**Never delete or move the old folders**: the model is trained only on what
is in `raw_data/`, so chemicals whose folders are removed are forgotten (they
come out as Unknown). Without the old folders a model with just the new
chemicals is trained, without errors, but it knows nothing else.

### Step 2: write the true chemical names in `main.csv`

Keep the instrument's file as `main_original.csv`, then open `main.csv` and
write the true chemical in the `Chemical_Name` column for every scan:

```
Test_No,Date,Time,Chemical_Name
1,2027-01-15,10:02:11,Potassium Nitrate
2,2027-01-15,10:02:30,Potassium Nitrate
3,2027-01-15,10:05:12,No signal
4,2027-01-15,10:05:20,No signal
```

- **A new chemical can be added with just 1-2 scans.** It becomes a new class
  automatically. More scans make it more reliable (see "How many scans" below).
- Use exactly the same name for a chemical in every session. Upper/lower case
  and extra spaces don't matter (`urea`, `UREA ` and `Urea` are all `Urea`).
  Names that are nearly the same (`Napthalene` / `Naphthalene`) are NOT
  merged; a warning is printed.
- Empty-holder scans: `No signal` (also accepted: `No chemical`, `Empty`,
  `Blank`, `None`). Record 10-15 in every session if you can.
- Batches (one sample placement) start automatically wherever the chemical
  changes; a blank row in `main.csv` marks an extra break (e.g. after
  re-placing the same sample).

### Step 3: retrain

```
python retrain.py
```

This trains on all sessions (old + new) and takes a few minutes. It:

1. backs up the current model to `models/previous/`;
2. `make_split.py`: quality-checks every scan, splits into train/test;
3. `train.py`: trains, checks the ONNX export against the Python model, writes
   `models/raman_model.onnx`, `models/model_info.json`, `models/sample_spectra.csv`;
4. `signal_quality.py`: signal report per chemical and session;
5. `check_install.py`: loads the new model and checks it on known spectra.

If anything fails, the previous model is put back, so `models/` always holds a
working model. The steps can also be run one by one in that order:
`python make_split.py`, `python train.py`, `python signal_quality.py`,
`python check_install.py`.

### Step 4: read the output

Look for these lines:

| Output line | Meaning |
|---|---|
| `train ..., test ..., rejected ...` | scans used for training / testing / rejected |
| `NOTE: few scans, all used for training and not tested: X (2)` | X was added from few scans: it works, but measure more later |
| `WARNING: not trained, too few good scans: X (0)` | every scan of X failed the quality check (too weak, or doesn't look like the name); see `data/rejected.csv` |
| `WARNING: chemical names 'A' and 'B' are very similar` | probably a typo: use one spelling |
| `Test accuracy (ONNX): ...` | accuracy on the test scans |
| `Classes (N): ...` and `NEW compared with the previous model: ...` | the model's chemicals, and which were just added |
| `PASS` then `DONE` | the new model works |
| `ValueError: the same spectra are in more than one session folder` | a session was copied twice (e.g. once with corrected labels, once with the instrument's); keep the corrected one, move the other out of `raw_data/` |
| `UserWarning: session folder X: main.csv's Date column says ...` | the folder name and the dates inside `main.csv` differ; check the folder name |

The last part, `prediction_report.py`, prints how the model predicts every
scan: per chemical and per session on the held-out test scans (the honest
figure), compared with the previous model, plus what it answers for the
rejected scans. Run it on its own any time: `python prediction_report.py`.

Details: `data/rejected.csv` (each rejected scan and why),
`results/prediction_analysis.csv` (every scan: prediction, top 3, outcome),
`results/prediction_summary.csv`,
`results/test_predictions.csv`, `results/confusion_matrix.png`,
`results/signal_quality.csv` / `.png` (weak or noisy chemicals: re-measure
those not marked "good").

### Step 5: predict

On this PC, any CSV with columns `Intensity_1` ... `Intensity_3594` (for
example a session's `intensity.csv`):

```
python predict.py raw_data/2027-01-15/intensity.csv results/new_predictions.csv
```

One scan by its Test_No (default: the newest session's `intensity.csv`):

```
python predict.py --test-no 13
python predict.py --test-no 13 --file raw_data/2026-12-10/intensity.csv
```

Each result shows the chemical (or `Unknown` / `No signal`), the top 3 with
percentages, and the noise level. In Python, see "From a `spec` array" below
and `python example_spec.py`.

### Step 6: update the device

Copy the three files from `models/` (`raman_model.onnx`, `model_info.json`,
`sample_spectra.csv`) to the device, replacing the old ones, and run there:

```
python check_install.py
```

It must print `PASS`. Python apps pick up new chemicals automatically; a C++
app must update its `CLASSES` list from `model_info.json` (the `train.py`
output reminds you when the chemicals changed). Full device setup:
[Integrating with another system](#integrating-with-another-system-raspberry-pi--qt).

### How many scans per chemical

| Scans | What to expect |
|---|---|
| 1-2 (one day) | Added and usually recognised. In a test, chemicals learned from 2 scans were named correctly for 85-88 % of their other scans, the rest Unknown, never a wrong chemical; but only on the same day and spot. |
| 15 (one day, 3 placements) | Reliable on that day. |
| 45-60 (3 days, 3 placements each) | Reliable on new days. Recommended. |
| More, for look-alikes | Nitrates (Sodium / Ammonium / Potassium Nitrate), nitro-aromatics (TNT, TNB, PNBA, DNT) |

Chemicals with fewer than 30 training scans get extra varied copies
(strength 0.5-2x, peaks moved by up to 1 pixel, holder background, detector
noise) so the model learns them instead of treating them as rare. With fewer
than 6 scans all of them are used for training, so the chemical is not in the
test results.

### Quality check and manual overrides

The quality check rejects a scan if its signal-to-noise ratio is below 5, if
its spectrum doesn't match the reference spectrum of its chemical (similarity
< 0.75), or if it matches another chemical better. Every rejected scan and its
reason is listed in `data/rejected.csv`.

To exclude scans by hand, or keep scans the check rejects, add a row to
`scan_overrides.csv` (no code change):

```
session,first_test,last_test,action,reason
2026-12-10,61,75,exclude,"no nitrate peak, check the sample"
2026-12-10,1,15,keep,"RDX peak visible on holder background (checked by eye)"
```

The session can be written as `2026-12-10` or `10-12-2026`.

Other checks: Test_No in `main.csv` but not in `intensity.csv` (or the other
way round) and invalid values are skipped with a warning; a folder missing
`intensity.csv` or `raman_shift.csv` is skipped with a warning; a date or empty
cell in `Chemical_Name` stops with an error naming the file and Test_No; a
different Raman shift axis (instrument recalibrated) stops with an error,
since the model needs one axis.

## General model trained on public data (`public_model/`)

A separate model, kept apart from the main pipeline (it changes none of the
files above). It is trained **only on public Raman datasets**
(`public_raman_data/`: RRUFF, Raman Open Database, API compounds, excipients,
NIST drugs, biomolecules, ...; 32,330 spectra of 3,290 chemicals) and tested
on **all our scans**, none of which it saw in training. Full details:
[`public_model/README.md`](public_model/README.md).

The trained model (`public_model/output/public_model.joblib`, 62 MB) is in
the repository, so predicting works right after cloning. `public_raman_data/`
(1.9 GB) is not in git; it is only needed to retrain: download it again from
the sources listed in `public_model/README.md`, or copy the folder from the
project PC, then run `python train_public.py` in `public_model/`.
The dataset folders (`01_solvents_pharma_chemicals`, `03_minerals_inorganics`, ...)
can go in `public_raman_data/` next to `public_model/`, in `public_model/data/`,
or anywhere with `python train_public.py --data FOLDER`. Testing and predicting
(`python test_on_own_data.py`, `python predict_public.py ../data/test.csv`) need no training.

### Common chemicals (public training data and our test data)

Only these chemicals are in **both** the public data and our scans:

| # | Our chemical | Name in the public data | Public spectra (training) | Our scans (test) |
|---|---|---|---|---|
| 1 | Sodium Nitrate | Nitratine (RRUFF 9, Raman Open Database 4) | 13 | 88 |
| 2 | Potassium Nitrate | Niter / Saltpeter (RRUFF 4, Raman Open Database 3) | 7 | 74 |
| 3 | Potassium Dichromate | Lopezite (RRUFF) | 4 | 68 |
| 4 | Paracetamol | Paracetamol (RRUFF) | 4 | 50 |
| 5 | DMSO | Dimethyl Sulfoxide (API compounds, figshare) | 105 | 85 |
| (6) | Zinc Dust | Zinc (RRUFF) | 4 | 106 (metal, no Raman spectrum: not a fair test) |

**5 common chemicals** out of our 16. Not in any public dataset (the model
can only answer **Unknown** for them): TNT, RDX, TNB, DNT, PNBA, Urea,
Ammonium Nitrate, Napthalene, Camphor, Potassium Chlorate.

### Results on our scans (model of 2026-12-28)

| Chemical | First choice correct | In top 3 | Final answer: correct / Unknown / wrong |
|---|---|---|---|
| Potassium Dichromate | 100 % | 100 % | 99 / 1 / 0 % |
| Paracetamol | 94 % | 96 % | 94 / 6 / 0 % |
| Potassium Nitrate | 65 % | 85 % | 0 / 100 / 0 % |
| DMSO | 59 % | 78 % | 4 / 96 / 0 % |
| Sodium Nitrate | 2 % | 10 % | 0 / 100 / 0 % |
| **5 common chemicals (365 scans)** | **59 %** | **70 %** | **32 / 68 / 0 %** |
| **10 chemicals not in the public data (914 scans)** | | | **97 % Unknown (right), 3 % wrongly named** |

When it names a chemical it is right 81 % of the time (117 of 145). It names
only what it is sure of, so Potassium Nitrate and DMSO, usually its first
choice, end as Unknown (still shown in the top 3). `python test_on_own_data.py
--min-confidence 0.4` names more (41 % of the common chemicals correct) with
more wrong names (12 %). Sodium Nitrate is too weak in our scans to
recognise. The most useful improvement: more public or purchased reference
spectra of our chemicals, especially the explosives.

## Project files

| File / folder | Purpose |
|---|---|
| `public_model/` | Separate general model trained on public data ([its README](public_model/README.md)) |
| `public_raman_data/` | Downloaded public Raman datasets (not in git, 1.9 GB) |
| `raw_data/<date>/` | One folder per measurement session: `main.csv` (labels), `main_original.csv` (instrument's own labels), `intensity.csv`, `raman_shift.csv`, `spectrum.csv`, `peaks.csv` |
| `retrain.py` | One command: back up, quality check, train, export, check |
| `make_split.py` | Quality check of all sessions, then train/test split |
| `scan_overrides.csv` | Scans excluded or kept by hand (session, Test_No range, reason) |
| `prediction_report.py` | Predictions on every scan, per chemical and session, vs the previous model |
| `excluded_data/` | Session folders deliberately not used (see `excluded_data/README.txt`) |
| `train.py` | Trains, evaluates and exports the ONNX model |
| `signal_quality.py` | Signal quality per chemical and session (`results/signal_quality.csv`, `.png`) |
| `preprocess.py` | Data loading, preprocessing, quality-check helpers |
| `export_onnx.py` | Builds the ONNX graph (used by `train.py`) |
| `raman_predictor.py` | `RamanPredictor` class: run the ONNX model on an array (copy to the device) |
| `predict.py` | Command-line prediction from CSV, Test_No or pasted row |
| `example_spec.py` | Example of predicting from a `spec` array variable |
| `check_install.py` | Checks the model on a device using `models/sample_spectra.csv` |
| `check_versions.py` | Compares installed package versions with the ones both models were trained with |
| `data/` | `train.csv`, `test.csv`, `rejected.csv` (rejected scans with the reason) |
| `models/raman_model.onnx` | Trained model |
| `models/model_info.json` | Input/output description, class list, Unknown thresholds |
| `models/sample_spectra.csv` | Known spectra for checking an installation (written by `train.py`) |
| `models/previous/` | The model before the last `retrain.py` |
| `results/` | Test predictions, model comparison, confusion matrix, model output on rejected scans, robustness, signal quality |

On the Raspberry Pi (prediction only) you need just `numpy` and `onnxruntime` (1.14 or newer).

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

- **label**: one of the chemicals, `Unknown` or `No signal`.
- **top3**: the three most likely classes with their probability in percent.
  Shown for every result, so for `Unknown` the first entry is the best guess.
- **confidence**: the model's probability for its top class. A chemical is
  reported only if this is at least 0.95; below that the result is `Unknown`
  (the top 3 still shows the guesses).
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
| `class_index` | `6` | Position in the class list, `-1` for Unknown (`11` = No signal) |
| `confidence` | `0.92` | Model probability for the top class (0–1) |
| `similarity` | `0.97` | Noise-corrected match to that chemical's reference spectra |
| `noise_fraction` | `0.25` | Share of the signal that is detector noise (0–1) |
| `probabilities` | `{"RDX": 0.92, ...}` | Probability for each class (the chemicals + No signal) |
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
   static const char* CLASSES[] = {"Ammonium Nitrate", "Camphor", "DMSO", "Napthalene",
                                   "PNBA", "Paracetamol", "Potassium Dichromate",
                                   "Potassium Nitrate", "RDX", "Sodium Nitrate", "TNB",
                                   "TNT", "Urea", "No signal"};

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
| Output | `probabilities` | float32 `[N, 14]` | Probability per class, in `classes` order |
| Output | `top3_labels` | string `[N, 3]` | Three most likely classes, highest first |
| Output | `top3_percent` | float32 `[N, 3]` | Their probabilities in percent (0–100) |
| Output | `top3_index` | int64 `[N, 3]` | Their indices into `classes` |
| Output | `noise_fraction` | float32 `[N]` | Share of the signal that is detector noise (0–1) |

`classes`: `["Ammonium Nitrate", "Camphor", "DMSO", "Napthalene", "PNBA", "Paracetamol",
"Potassium Dichromate", "Potassium Nitrate", "RDX", "Sodium Nitrate", "TNB", "TNT",
"Urea", "No signal"]`.
The model file also stores this information as metadata (`classes`,
`n_points`, `similarity_thresholds`, ...). Request outputs by name; the list
may grow in later versions.

### Step 6: Updating the model later

1. On the PC: add the new session to `raw_data/`, run `python retrain.py`.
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
| A newly added chemical is often `Unknown` | It was added from 1-2 scans on one day. Add a few scans from another day (new folder, retrain); check `results/signal_quality.csv` for a weak signal |
| An old chemical became `Unknown` after retraining | Its session folder was removed or renamed out of `raw_data/`, or its name is spelled differently now. Put the folder back / fix the name and retrain; the previous model is in `models/previous/` |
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
   standard ONNX operations). Classes: the chemicals plus **No signal**.
   Training data: the real scans, plus 3 weakened copies of each (8–60 % of
   the original strength plus real detector noise, taken as the difference of
   two ambient readings from `spectrum.csv`), plus 30 copies of each real
   empty scan (30–1000 % strength plus detector noise: the holder's own peaks
   at 692, 664 and ~1057 cm⁻¹), plus 400 synthetic empty scans (detector
   noise only), plus varied copies of any chemical with fewer than 30
   training scans (see "How many scans per chemical"). `results/model_comparison.csv` compares it with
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
   (Unknown). A chemical also needs a top probability of at least 0.95:
   empty-holder scans can give one chemical up to ~90 %; real scans almost
   always give > 95 %. Together with the empty-scan training this means an
   empty holder is answered `No signal` or `Unknown`, never a chemical. "No signal" is reported only for scans with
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

Data: 6 session folders (2026-11-05, 2026-11-12, 2026-12-10, 07-12-2026,
08-12-2026, 11-12-2026), 1452 scans. After the quality check 1023 are used:
823 train, 200 test (up to 5 per batch); 429 rejected (reasons in
`data/rejected.csv`). `python prediction_report.py` reproduces the tables below.

Held-out test scans (ONNX model, not used in training):

| Chemical | Test scans | Correct | Unknown | Wrong chemical |
|---|---|---|---|---|
| Camphor, Napthalene, PNBA, Paracetamol, Potassium Dichromate, Potassium Nitrate, RDX, TNB, TNT, Urea | 139 | 100 % | 0 % | 0 |
| Ammonium Nitrate | 20 | 90 % | 10 % | 0 |
| DMSO | 16 | 87.5 % | 12.5 % | 0 |
| Sodium Nitrate | 5 | 40 % | 60 % | 0 |
| No signal (real empty holder) | 20 | 45 % | 55 % | 0 |
| **All** | **200** | **91.0 %** | **9.0 %** | **0** |

| Check | Result |
|---|---|
| Accepted scans named as a wrong chemical (train + test, 1023 scans) | 0 |
| Cross-session (logistic regression trained on the other sessions, tested on each session) | 100 % for every session |
| Test scans weakened to 50 % / 30 % / 15 % strength | correct 64 % / 42 % / 20 %, rest Unknown; wrong chemical 0 %; right answer in top 3: 99 % / 97 % / 83 % |
| Real empty scans at 0.5–8× strength; synthetic empty scans | never a chemical (46–60 % / 78 % No signal, rest Unknown) |
| Excluded DNT, Zinc Dust, Potassium Chlorate scans (308) | 6 named as a chemical (2 %), the rest Unknown or No signal |
| Previous model on the same test scans (its 12 classes, 180 scans) | 93.3 % correct; current model 90.0 % on those (3 Ammonium Nitrate/DMSO, 2 No signal and 1 Sodium Nitrate scan more go to Unknown, never wrong), and adds Camphor and Potassium Nitrate at 100 % |
| Previous model on the new sessions (07/08/11-12-2026), chemicals it knew (238 scans) | 86.6 % correct; Sodium Nitrate 08-12-2026 0 / 21 (those scans are not sodium nitrate, see below) |

Full tables: `results/prediction_summary.csv`, `results/robustness.csv`,
`results/model_comparison.csv`.

Notes and limitations:

- **Left out of training (2026-12-28), in `scan_overrides.csv`:**
  - **DNT** (07-12-2026 tests 1–21, 08-12-2026 tests 286–343): no Raman peaks
    (DNT's strong ~1350 cm⁻¹ band is missing); the scans look like the empty
    holder. Trained as a class, only 24 % were recognised on another session and
    empty scans started to be called DNT. Re-measure DNT (focus, laser power,
    enough sample) and remove these lines when new scans show its peaks.
  - **Zinc Dust** (07-12-2026 tests 73–108, 08-12-2026 tests 1–70): a metal
    has no Raman spectrum, so it cannot be identified by Raman; the scans are
    the empty-holder background. The model answers Unknown or No signal.
  - **Potassium Chlorate** (07-12-2026 tests 22–48 and 109–136, 08-12-2026
    tests 415–482): no chlorate peak at 933 cm⁻¹, only the holder background at
    about twice the strength. As a class it took probability from empty scans
    (one empty scan was called Potassium Chlorate at 97 %) and pushed RDX, DMSO
    and Ammonium Nitrate below the confidence limit: test accuracy fell from
    91 % to 83 % with it. Re-measure; a good scan shows a sharp peak at ~933 cm⁻¹.
  - **"Sodium Nitrate" 08-12-2026 tests 344–364 and 2026-12-10 tests 61–75, 156**:
    no 1068 cm⁻¹ nitrate peak; peaks at 828 and 1329 cm⁻¹ instead, which are
    the bands of **sodium nitrite (NaNO₂)**. Check the bottle. If it is sodium
    nitrite, rename these scans "Sodium Nitrite" in `main.csv` and remove the
    lines from `scan_overrides.csv` (36 scans, two sessions: enough for a class).
    Sodium Nitrate training data is therefore still one session (2026-11-12).
  - **Paracetamol 2026-11-12 test 71**: the spectrum is RDX (scanned after the
    sample was changed; the RDX batch starts at test 72).
- **raw_data/10-12-2026** was an exact copy of `2026-12-10` (all 424 spectra
  identical) with the instrument's uncorrected labels; it was moved to
  `excluded_data/`. `load_all()` now stops with an error if the same spectra
  appear in two session folders.
- **"Not in lib"** in 08-12-2026 (tests 483–500) and 11-12-2026 (tests 1–10)
  are empty-holder scans and were relabelled **No signal** (originals kept in
  `main_original.csv`).
- **Session dates**: `main.csv` in folders 07-12-2026 and 08-12-2026 says
  11-12-2026 (as does 11-12-2026). If all three were measured on the same day,
  the cross-session results for them are within one day, not across days.
- **Empty scans** are often Unknown rather than No signal (55 %): the empty-holder
  background resembles weak chemical scans. They are never named as a chemical.
  Removing the holder shape from the features was tried and made this worse.
- **Sodium Nitrate** is the weakest class (one session, weak peak): its test
  scans reach 93–94 % confidence, just under the 95 % limit, so 3 of 5 are
  Unknown (Sodium Nitrate first in the top 3). Measure a real sodium nitrate
  sample on another day.
- **PNBA** 2026-11-12 tests 1–15 (weaker peaks on extra background) and
  **RDX** 2026-12-10 tests 1–15 (strong holder background) are kept by hand
  (`scan_overrides.csv`) and recognised.
- **Signal quality** (`python signal_quality.py`, `results/signal_quality.csv`):
  re-measure the chemicals not marked "good" with longer exposure / better focus.
- More sessions (different days, sample preparations, spots) will make the
  model more robust. Add them to `raw_data/` and run `python retrain.py`.
