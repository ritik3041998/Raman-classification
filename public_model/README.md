# General Raman model trained on public data

A second, separate model: it is trained **only on public Raman datasets**
(`public_raman_data/`) and tested on **our own instrument's scans**
(`raw_data/`). It does not use or change anything of the main project
(`preprocess.py`, `train.py`, `models/`, `data/`, `results/` ...); everything
lives in this folder.

The main model knows only our chemicals, learned from our scans. This model
knows **3,290 chemicals** from public libraries (minerals, solvents, drugs,
excipients, biomolecules, organics) and has never seen one of our chemical
scans, so testing it on our data shows how well a model built from other
people's instruments transfers to ours.

## Commands

Run from this folder (`cd public_model`), Python 3.10+ with the main
project's `requirements.txt` (no extra packages). The model was trained with
the versions in `requirements.txt` here (numpy 1.26.4, SciPy 1.15.3,
scikit-learn 1.7.2, joblib 1.6.0, as on the lab computer); check a computer
with `python ../check_versions.py`. The trained model
(`output/public_model.joblib`, 62 MB) is in the repository, so predicting
works right after cloning. **Testing and predicting do not need training**:
run `python test_on_own_data.py` or `python predict_public.py ...` straight away.

Only retraining (`python train_public.py`) needs the public data (not in
git). Put the dataset folders, with their original names
(`01_solvents_pharma_chemicals`, `03_minerals_inorganics`, `nist_ecsers_drugs`, `public_datasets`, ...), in any one of:

| Where | Example |
|---|---|
| `public_raman_data/` next to `public_model/` | `Raman_classification/public_raman_data/03_minerals_inorganics/...` |
| `public_model/public_raman_data/` | `Raman_classification/public_model/public_raman_data/03_minerals_inorganics/...` |
| `public_model/data/` | `Raman_classification/public_model/data/03_minerals_inorganics/...` |
| anywhere, given with `--data` | `python train_public.py --data D:/raman/public_raman_data` |

One extra folder level in between is found too, for example
`public_model/data/public_raman_data/03_minerals_inorganics/...`. If no datasets are found,
training stops with a message listing the folders it looked in. If far
fewer spectra are found than the current model used (32,330), it warns that
some datasets are missing. Before saving a new model, the current one is
copied to `output/previous/`; copy it back to undo a retrain.

**To predict, run exactly:**

```
cd public_model
python predict_public.py ../raw_data/08-12-2026                 # all scans of a session folder
python predict_public.py ../raw_data/08-12-2026 --test-no 13    # one scan
python predict_public.py ../data/test.csv                       # a CSV file
python predict_public.py my_scans.csv --shift my_raman_shift.csv
```

**ONNX version** (`output/public_model.onnx`, 80 MB): the same model as one ONNX
file, raw spectrum in, chemical name out. It needs only numpy + onnxruntime
(no SciPy, no scikit-learn), for devices or other programs:

```
cd public_model
python predict_public_onnx.py ../intensity.csv                  # a CSV with Intensity_ columns
python predict_public_onnx.py ../raw_data/2026-12-10            # a session folder
python export_public_onnx.py                                    # rebuild the ONNX file and check it
```

Input `spec`: float32 `[N, 3594]`, the `Intensity_1..Intensity_3594` values of
our instrument (its Raman-shift axis; other instruments: use `predict_public.py`).
Outputs: `label`, `class_index` (-1 = Unknown), `model_top1`, `confidence`,
`similarity` (NaN for No signal), `library_agrees`, `top3_labels`, `top3_percent`,
`top3_index`, `library_top3_labels`, `library_top3_similarity`, `probabilities`
(3,290 classes). Details: `output/public_model_onnx_info.json`.

The whole pipeline is inside the graph (standard ONNX ops, opset 17, IR 8):
interpolation onto 480-1750 cm-1, the ALS background (its banded linear system
solved exactly by two `Scan` loops per round, in float64), derivative, holder
removal, the 3 networks, the library search over the 32,330 public spectra and
the Unknown rule. Checked on all 1,452 of our scans: the same answer, top 3 and
library top 3 as the Python model for every scan (confidence within 0.0001),
with onnxruntime 1.23 + numpy 2.2 and with onnxruntime 1.16 + numpy 1.26; about
4x faster (2 s for all scans). `train_public.py` re-exports and checks it after
every retrain.

A CSV can have any of these layouts:

| Layout | Example | Raman-shift axis from |
|---|---|---|
| `Intensity_1` … `Intensity_3594` columns, one scan per row (other columns such as `Test_No`, `session`, `label` are kept) | a session's `intensity.csv`, `../data/test.csv` | `--shift`, else our instrument's `raw_data/*/raman_shift.csv` |
| Wavenumbers as column headers (`150.0, 151.0, …`), one spectrum per row | spectra from other instruments or public data | the headers |
| One spectrum in two columns: Raman shift, intensity | an exported single spectrum | the first column |

Each line shows the answer (a chemical, `Unknown` or `No signal`), the top 3
with percentages and the library-search matches; the table is saved as
`results/predictions_<name>.csv`. If the CSV has a true-label column
(`label`, `Chemical_Name`, `truth`, `true_label` or `chemical`), the true
chemical is shown too, with a correct / Unknown / wrong summary at the end.
Example, `python predict_public.py ../data/test.csv` (200 held-out scans):
chemicals in the public data 41 % correct, 59 % Unknown, 0 % wrong; chemicals
not in the public data 94 % Unknown (right), 6 % wrongly named.

All commands:

```
python train_public.py           # ~25 min (4 networks in parallel); first run also reads the public data (~6 min)
python test_on_own_data.py       # test on all our sessions in raw_data/
python training_chemicals.py     # list of trained chemicals and their spectra -> output/training_chemicals.csv
python predict_public.py ../raw_data/08-12-2026            # predict a session (no labels needed)
python predict_public.py ../raw_data/08-12-2026 --test-no 13
```

Options:

| Command | Option | Effect |
|---|---|---|
| `train_public.py` | `--public-only` | use nothing at all from our instrument (see "What comes from where") |
| `train_public.py` | `--members 5` | networks in the ensemble (default 3) |
| `train_public.py` | `--no-dtu` | leave out the 377 unnamed DTU organic compounds |
| `train_public.py` | `--epochs N` | training length (default 100) |
| `train_public.py` | `--data FOLDER` | folder holding the public dataset folders |
| `test_on_own_data.py` | `--sessions 08-12-2026 2026-12-10` | test only these folders |
| `test_on_own_data.py` | `--min-confidence 0.4` | looser Unknown rule: more names, more of them wrong (see trade-off table) |

After adding new public data, delete `cache/` (or run `python public_data.py`)
so the library is read again, then retrain.

## Common chemicals (in both the public data and our scans)

| Our chemical | Name in public data | Public spectra (training) | Our scans (test) |
|---|---|---|---|
| Sodium Nitrate | Nitratine (RRUFF 9, ROD 4) | 13 | 88 |
| Potassium Nitrate | Niter / Saltpeter (RRUFF 4, ROD 3) | 7 | 74 |
| Potassium Dichromate | Lopezite (RRUFF) | 4 | 68 |
| Paracetamol | Paracetamol (RRUFF) | 4 | 50 |
| DMSO | Dimethyl Sulfoxide (API compounds) | 105 | 85 |
| *Zinc (Zinc Dust)* | *Zinc (RRUFF)* | *4* | *106*, metal, no Raman spectrum: not a fair test |

**5 common chemicals** (6 with Zinc), out of our 16. Not in any public dataset:
TNT, RDX, TNB, DNT, PNBA, Urea, Ammonium Nitrate, Napthalene, Camphor,
Potassium Chlorate. For those the right answer is **Unknown**.

## What comes from where

| Used for | Data |
|---|---|
| Chemical classes and all chemical spectra | public datasets only |
| Instrument background (optional, default on) | our **empty-holder ("No signal") scans** only: no chemical in them |
| Unknown rule (thresholds) | public data only (chemicals hidden from a calibration network) |
| Test | all our chemical scans (never used in training or calibration) |

Every scan from our instrument carries the holder's own features (a peak near
700 cm⁻¹ and a broad hump near 1060 cm⁻¹, visible even in Zinc Dust scans) on
a steep background. Public spectra have none of this. The empty-holder scans
teach the model what the instrument adds, so it ignores that, and they form
the "No signal" class. `--public-only` leaves them out.

## Public data used (32,330 spectra, 3,290 chemicals)

| Source | Spectra | Our chemicals in it |
|---|---|---|
| RRUFF (minerals) | 21,920 | Sodium Nitrate, Potassium Nitrate, Potassium Dichromate, Paracetamol, Zinc |
| DTU organic compounds | 5,278 | (377 compounds, numbers only, no names) |
| API compounds (figshare) | 3,510 | DMSO |
| Raman Open Database | 1,117 | Sodium Nitrate, Potassium Nitrate |
| RamanBioLib biomolecules | 202 | - |
| Pharma excipients (785 nm + FT-Raman) | 150 | - |
| NIST EC-SERS drugs (fentanyls, cocaine, heroin, ... 32 drugs) | 131 | - |
| Drug adulterants (MISA SERS + FT-Raman) | 22 | - |

Duplicates read only once: `27931131/` and `pharmaceutical_ingredients/`
(same data as the API compounds CSV, checked value by value),
`public_datasets/nist_ecsers_drugs` (same as `nist_ecsers_drugs/`), and the
other `public_datasets/` copies. In `public_datasets/illicit_adulterants_ft_raman`
the labels 0-10 are the 11 compound names in alphabetical order (checked
against the named `.spc` spectra). Not used: chlorinated samples (mixtures),
hair dyes and pigments (labels are brands/colours, not chemicals), MLRaman
(spectra only as pictures). Spectra covering less than 55 % of
480-1750 cm⁻¹ are skipped (279). Different names of one chemical are merged
in `common.py` (`SYNONYMS`); add a line there if a new source uses another name.

## How it works

1. **Same preprocessing for public and our spectra** (`common.py`, `features.py`):
   resample to 480-1750 cm⁻¹ every 2 cm⁻¹ → remove background (asymmetric
   least squares) → 600-1750 cm⁻¹ → Savitzky-Golay 1st derivative → unit
   length → remove the empty-holder direction. The derivative keeps sharp
   Raman peaks and drops broad humps, which is what transfers between
   instruments.
2. **Augmentation** (fresh every epoch) makes clean public spectra look like
   our scans: peaks shifted ±4 cm⁻¹ (calibration), broadened (resolution),
   relative intensities changed ×0.5-2 (other laser/detector), empty-holder
   background up to 5× the strongest peak, noise, and part of the high
   wavenumbers missing.
3. **Ensemble of 3 neural networks** (MLP, one hidden layer of 768, different
   random seeds) trained on all public spectra; their probabilities are
   averaged.
4. **Final answer** (`decision.py`): a chemical is named only if the
   ensemble's confidence ≥ 0.80 and (library search also has it in its top 3,
   or confidence ≥ 0.95). Otherwise **Unknown**, still with the top 3 guesses.
   A match to an unnamed public compound ("DTU organic #94") is Unknown too:
   it identifies nothing. The thresholds come from a separate **calibration
   network** trained with 15 % of the public chemicals hidden: the rule is the
   one that names the most known public chemicals correctly while giving at
   most 10 % of the hidden chemicals a name.
5. Every result also gives a **library search** answer (most similar public
   spectra) as a second opinion.

## Results on our scans

`python test_on_own_data.py`, 2026-12-28 model (v2), all 6 sessions in
`raw_data/`, 1,452 scans. "Top 1" = the ensemble's first choice among all
3,290 chemicals (random guessing: 0.03 %). v1 = first model (one network,
simple thresholds), results kept in `results/previous_v1/`.

**Chemicals in the public library**: the model should name them

| Chemical | Scans | Top 1 | Top 3 | Library search top 1 | Final: correct / Unknown / wrong |
|---|---|---|---|---|---|
| Potassium Dichromate | 68 | 100 % | 100 % | 87 % | 99 / 1 / 0 % |
| Paracetamol | 50 | 94 % | 96 % | 94 % | 94 / 6 / 0 % |
| Potassium Nitrate | 74 | 65 % (v1 49 %) | 85 % (v1 78 %) | 64 % | 0 / 100 / 0 % |
| DMSO | 85 | 59 % | 78 % | 0 % | 4 / 96 / 0 % |
| Sodium Nitrate | 88 | 2 % | 10 % | 27 % | 0 / 100 / 0 % |
| All 365 | | **59 %** (v1 56 %) | **70 %** (v1 67 %) | 48 % | **32 / 68 / 0 %** (v1 53 / 35 / 13 %) |

**Chemicals not in the public library**: right answer Unknown

| | v1 | v2 |
|---|---|---|
| Unknown (right) | 42 % | **97 %** |
| Wrongly named | 58 % | **3 %** (Ammonium Nitrate → Rouaite, a nitrate, 13×; Napthalene → a solvent 10×; 4 others) |

Per chemical (v2, Unknown): DNT, Potassium Chlorate, TNB, Urea 100 %;
Camphor, PNBA, RDX 99 %; TNT 98 %; Napthalene 88 %; Ammonium Nitrate 85 %.
Zinc Dust: 100 % Unknown. Empty holder: 99 % "No signal" (these scans were
used in training).

**Can a named answer be trusted?** v2 gave a chemical name 145 times and
117 were right (**81 %**). v1 gave a name 772 times and 192 were right (25 %).

**Trade-off.** The strict default names only what it is sure of: Potassium
Nitrate and DMSO are usually the first choice (65 %, 59 %) but end as Unknown,
because they are not confident enough (Potassium Nitrate is split with other
nitrates/carbonates) or library search does not agree (DMSO). The top 3 still
shows them. A looser threshold names more, with more wrong names
(`results/own_threshold_sweep.csv`; even the loosest v2 setting is better
than v1):

| min confidence | library chemicals named correctly | non-library chemicals wrongly named |
|---|---|---|
| 0.10 | 46 % | 26 % |
| 0.40 | 41 % | 12 % |
| 0.50 | 37 % | 9 % |
| **0.80 (default)** | **32 %** | **3 %** |
| 0.95 | 19 % | 1 % |

On held-out **public** spectra the calibration network gets 55 % top 1 and
70 % top 5 (made instrument-like by the augmentation), 68 % / 80 % on the
clean spectra.

**Honest notes**
- The model never saw one of our chemical scans, and the Unknown rule was set
  on public data only. The preprocessing choices (600 cm⁻¹ start, 1st
  derivative, holder removal) were picked in v1 by comparing a few options on
  how well our scans of the 5 library chemicals matched the public library,
  so the results are slightly optimistic.
- Sodium Nitrate cannot be recognised: its 1068 cm⁻¹ peak is very weak in our
  scans and sits on the holder's 1060 cm⁻¹ hump (the main model also finds it
  the weakest chemical).
- Most of our chemicals have only 4-13 public spectra (DMSO: 105, all from
  one liquid sample). **The most useful next step is more reference spectra
  of our chemicals, especially the explosives**: each new chemical with
  reference spectra simply becomes a new class.

## Files

| File | Purpose |
|---|---|
| `common.py` | axis, background removal, chemical-name synonyms |
| `public_data.py` | readers for every public dataset → `cache/public_library.npz` |
| `own_data.py` | reads our sessions (read only); skips duplicate folders |
| `features.py` | model features, holder removal, augmentation |
| `decision.py` | the final-answer / Unknown rule and its calibration |
| `train_public.py` | trains → `output/public_model.joblib`, `model_summary.json`, `validation_public.csv`, `calibration_grid.csv`, `training_chemicals.csv`, `logs/` |
| `training_chemicals.py` | `output/training_chemicals.csv`: every trained chemical with its number of public spectra, their datasets, and how many of our scans it has (3,290 rows; open in Excel) |
| `public_predictor.py` | `PublicRamanModel` class: predict any spectra on any axis |
| `test_on_own_data.py` | test on our scans → `results/` (with comparison to `results/previous_v1/`) |
| `predict_public.py` | predict a session folder or CSV without labels |
| `export_public_onnx.py` | builds `output/public_model.onnx` (+ `public_model_onnx_info.json`) from the trained model, then compares it with the Python model on every scan |
| `predict_public_onnx.py` | predict a CSV or session folder with the ONNX file (numpy + onnxruntime only) |
| `model_file.py` | portable save/load of the model file (`python model_file.py` converts an old-format file) |

`output/public_model.joblib` (62 MB) is in git. It is saved compactly and
portably (`model_file.py`): each network as plain weight arrays, names as plain
strings, masks packed into bits, no scikit-learn objects. So it loads with any
numpy (tested with 1.26 and 2.2, identical output) and predicting needs no
scikit-learn. Predictions are exactly the same as with the full 168 MB
scikit-learn file. `python model_file.py` converts an old-format file;
`train_public.py` warns if a bigger future model nears GitHub's 100 MB limit.
`cache/` (≈180 MB) is rebuilt by `train_public.py` and is not in git.

## Running on another computer (from the GitHub ZIP)

On GitHub: **Code → Download ZIP**, right-click → **Extract All**, open a
terminal in the extracted `Raman-classification-main` folder (the one with
`README.md` and `predict.py`), then:

```
python check_versions.py                                 # installed vs. training versions
python check_install.py                                  # main model, must print PASS
python predict.py data/test.csv results/predictions.csv  # main model
cd public_model
python predict_public.py ../intensity.csv                # public-data model
```

The public datasets are not in the ZIP: to retrain the public model there,
copy the dataset folders into `public_model/data/`.
