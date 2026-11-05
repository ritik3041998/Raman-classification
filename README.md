# Raman Chemical Classification

Classifies Raman spectra (785 nm instrument) into five chemicals:
**RDX, Paracetamol, TNT, PNBA, Napthalene**. Spectra that match none of them
are reported as **Unknown**.

## Requirements

Python 3.10+ with:

```
pip install numpy pandas scipy scikit-learn joblib matplotlib
```

Run every command from the project folder:

```
cd "C:\Users\Ritik Madhasia\OneDrive\Desktop\Raman_classification"
```

## Project files

| File / folder | Purpose |
|---|---|
| `main.csv` | Test_No and chemical label for each scan (blank rows separate the 5 batches) |
| `main_original.csv` | Original labels from the instrument, before correction |
| `intensity.csv` | Corrected intensity per scan: `Test_No`, `Intensity_1` … `Intensity_3594` |
| `raman_shift.csv` | Raman shift axis (cm⁻¹) for the intensity columns |
| `spectrum.csv`, `peaks.csv` | Raw instrument exports (not used by the model) |
| `preprocess.py` | Data loading and spectral preprocessing |
| `make_split.py` | Creates the train / test / rejected files |
| `train.py` | Trains and evaluates the models, saves the best one |
| `predict.py` | Classifies new spectra with the saved model |
| `data/` | `train.csv`, `test.csv` (5 scans per batch), `rejected.csv` (near-empty scans) |
| `models/raman_model.joblib` | Trained model |
| `results/` | Test predictions, model comparison, confusion matrix |

## Full workflow

```
python make_split.py    # 1. build data/train.csv, data/test.csv, data/rejected.csv
python train.py         # 2. train, report test accuracy, save models/raman_model.joblib
python predict.py data/test.csv results/test_check.csv   # 3. check predictions on the test file
```

Steps 1–2 only need re-running when `main.csv` or `intensity.csv` change.
The saved model is already included, so to classify new data you can go
straight to the next section.

## Testing on new data

### Data format

New spectra must be a CSV in the same layout as `intensity.csv`:

```
Test_No,Intensity_1,Intensity_2,...,Intensity_3594
1,312.5,298.0,...,41.25
```

- `Test_No` – any ID per spectrum, one row per spectrum.
- `Intensity_1` … `Intensity_3594` – exactly 3594 values.
- `label` (optional) – the true chemical name; if present, it is shown next to the prediction.

The data must be:

1. **Corrected intensity** (sample reading − ambient reading), as exported by the instrument.
2. **From the same instrument and calibration**, so the values sit on the same
   Raman shift axis as `raman_shift.csv`. Spectra from a recalibrated or
   different instrument must be resampled onto that axis first.

### Commands

Classify every spectrum in a file (results are printed and saved to the output CSV):

```
python predict.py new_spectra.csv results/new_predictions.csv
```

Classify one spectrum by its `Test_No` (from `intensity.csv` by default):

```
python predict.py --test-no 13
```

Classify one spectrum by `Test_No` from another file:

```
python predict.py --test-no 89 --file data/test.csv
python predict.py --test-no 5 --file new_spectra.csv
```

Classify one pasted row of values: paste the 3594 intensity values into a text
file (comma-, tab- or space-separated; a leading Test_No is ignored), then:

```
python predict.py --row-file one_row.txt
```

Show all options:

```
python predict.py --help
```

`--test-no` is the `Test_No` value, not the line number in the file
(some numbers, e.g. 46, 59, 88, 117, are missing).

### Reading the output

```
Predicted chemical : RDX
Confidence         : 0.993
Centroid similarity: 0.895  (Unknown below 0.772)
```

- **Predicted chemical** – one of the five classes, or `Unknown`.
- **Confidence** – the model's probability for the predicted class (0–1).
- **Centroid similarity** – how closely the spectrum matches the average
  training spectrum of its closest class. Below the threshold the result is
  `Unknown` (no match, empty/poor scan, or a chemical not in the training set).

## How the model works

1. **Preprocessing:** crop to 480–1750 cm⁻¹ (removes the saturated laser line and
   the filter-edge hump near 340 cm⁻¹), Savitzky–Golay smoothing, asymmetric
   least squares baseline removal (fluorescence), unit-length normalisation.
2. **Models compared** with 5-fold cross-validation on the training set: PCA + SVM,
   logistic regression, cosine kNN, random forest. The best CV score is selected
   (currently random forest).
3. **Unknown detection:** cosine similarity to each class's mean spectrum; below
   the threshold learned from training data, the spectrum is labelled `Unknown`.

## Current results and limitations

- Held-out test set (25 scans, 5 per chemical): **25/25 correct**.
  The 3 near-empty scans (36, 56, 57) are correctly reported as `Unknown`.
- Each batch is repeated scans of **one physical sample**, so the test scans are
  very similar to the training scans and this accuracy is optimistic.
  Confirm performance on freshly measured samples (different preparation, spot
  or day) before relying on it.
- To improve the model, add newly measured, correctly labelled scans to
  `intensity.csv` / `main.csv`, then re-run `make_split.py` and `train.py`.
- TNT and RDX give the weakest signals (low Raman intensity / strong
  fluorescence); these benefit most from extra training data.
