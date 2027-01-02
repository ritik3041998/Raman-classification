# Signal analysis: why our scans are harder to identify than the public spectra

```
cd signal_analysis
python analyze_signal.py        # about 1 minute; -> results/*.csv, figures/*.png
```

The script reads our scans (`raw_data/*/spectrum.csv` holds the raw detector
readings: Ambient, Sample, Corrected = Sample − Ambient), the public library and
the trained public model. It changes nothing in the project. It covers the five
chemicals that are in both datasets: Potassium Dichromate, Paracetamol, DMSO,
Potassium Nitrate and Sodium Nitrate (Zinc has no Raman spectrum).

## Summary

1. **The detector's range is used up by the laser line, not by the Raman signal.**
   The laser line (0 cm⁻¹) is saturated (16,383 counts, 14-bit) in **all 1,452
   scans**. In the Raman window (480–1750 cm⁻¹) the highest reading is only
   **841 counts (median), about 5 % of full scale**, on a dark/ambient level of
   307. So the exposure cannot simply be made longer: the laser line would
   saturate even more. A strong laser tail also rises towards low shifts
   (figure 1), which adds background and noise below ~750 cm⁻¹.
2. **Our signal-to-noise ratio (SNR) is 20–500× lower than in the public spectra.**
   Our main Raman peaks are only 60–140 counts above the background (Potassium
   Dichromate: 950), with 6–9 counts of noise. The median SNR is 8–19 (Dichromate
   103), against 390–5,550 for the public spectra. Our peaks also sit on a much
   larger background: peak/background is 0.2–3.5 for ours and 7–73 for public.
3. **More signal fixes most of it.** Averaging scans of the same sample (the same
   as collecting signal for longer) makes the model's first choice right for
   DMSO and Potassium Nitrate: from 50 % and 70 % (1 scan) to **100 % with 8
   scans averaged**. Averaging 32 DMSO scans raises "named correctly" from 3 %
   to **90 %**. Paracetamol and Potassium Dichromate already have enough signal.
4. **The sample holder contributes as much as the sample for DMSO and Sodium
   Nitrate.** The empty holder has bands near 700, 1060 and 1340 cm⁻¹ of 20–30
   counts (figure 2). Our DMSO and Sodium Nitrate peaks are only 40–60 counts. So
   a large part of those scans is holder. 22 % of a Potassium Nitrate scan's
   features lie along the holder background (public: 1 %). That is why its first
   choice becomes right with averaging, but its confidence stays near 0.55 (the
   threshold is 0.8), and it ends as Unknown.
5. **Sodium Nitrate is a measurement problem, not a signal-level problem.** Even
   the average of 51 scans (SNR 42) is not recognised. Its sharp 1068 cm⁻¹
   nitrate peak (7 cm⁻¹ wide in public spectra) is missing. What remains is a
   35 cm⁻¹-wide hump, which is the holder's 1060 band (figure 2).
6. **What is fine:**
   - **Wavenumber calibration:** our peaks sit within 3 cm⁻¹ of the public ones (0.1–2.9).
   - **Resolution:** peak widths are about the same as public (Potassium Nitrate 7.7 vs 8.7 cm⁻¹, Dichromate 9.7 vs 10.7).
   - **Relative peak heights:** no sign of a detector-response problem.

   So the instrument itself is fine. What is missing is **signal**, and there is too much **background** (laser tail, holder, room light).

## Numbers by chemical

| | Potassium Dichromate | Paracetamol | DMSO | Potassium Nitrate | Sodium Nitrate |
|---|---|---|---|---|---|
| Our scans / public spectra | 68 / 4 | 50 / 4 | 85 / 105 | 74 / 7 | 88 / 13 |
| Main peak (cm⁻¹) | 910 | 858 | 670 | 1050 | 1068 |
| Our peak height (counts) | 951 | 78 | 67 | 136 | 60 |
| Our noise (counts) | 8.9 | 8.2 | 6.7 | 7.0 | 6.1 |
| **SNR: ours / public** (median) | **103 / 2,458** | **10 / 391** | **10 / 1,829** | **19 / 3,873** | **8 / 5,551** |
| Peak/background: ours / public | 3.5 / 42 | 0.22 / 28 | 1.2 / 6.8 | 0.97 / 73 | 0.45 / 71 |
| Detector fill in Raman window | 11 % | 13 % | 4 % | 6 % | 4 % |
| Shape similarity, our average vs public | 0.95 | 0.65 | 0.59 | 0.52 | 0.30 |
| Holder share of our features (public) | 0.2 % (0.5 %) | 5 % (0.3 %) | 5 % (2 %) | **22 %** (1 %) | **12 %** (0.2 %) |
| Peak shift / width ours vs public (cm⁻¹) | +0.8 / 9.7 vs 10.7 | +0.4 / 11.7 vs 10.7 | +2.9 / 20 vs 13 | +0.1 / 7.7 vs 8.7 | −0.9 / **35 vs 7** |
| Public model, single scans: first choice / named | 100 / 99 % | 94 / 94 % | 59 / 4 % | 65 / 0 % | 2 / 0 % |
| Average of all scans predicted as | Dichromate (0.94) | Paracetamol (1.00) | **DMSO (0.97)** | Unknown (K nitrate 0.55) | Unknown |

Public SNR caveat: some public spectra were smoothed or processed by their
authors, which raises their measured SNR. Even at 10× less, ours is still far
lower.

## Figures

| | |
|---|---|
| `figures/1_detector_budget.png` | A typical scan in raw counts: the laser line fills the detector; the Raman window uses ~5 % |
| `figures/2_spectra_ours_vs_public.png` | Our average vs public average vs empty holder, in counts: where the holder dominates |
| `figures/3_snr_ours_vs_public.png` | SNR of every scan and public spectrum (log scale) |
| `figures/4_result_by_snr.png` | Public model result by SNR: right first choice rises from 38 % (SNR 5–10) to 94–100 % (SNR > 20) |
| `figures/5_averaging_test.png` | Averaging 1–32 scans of the same sample: first choice and final answer |

## What to do, in order

**First: measurement (no code, biggest effect)**

1. **Block the laser line.** Put a 785 nm long-pass (edge, e.g. ≥ 800 nm cut-on)
   or notch filter in the collection path, or check that the one fitted is in
   place and aligned. Without it the laser saturates the detector, limits the
   exposure, and its tail adds background and noise below ~750 cm⁻¹.
2. **Then raise the exposure** until the strongest Raman peak of a good sample
   reaches about 50–70 % of full scale (8,000–11,000 counts). Today it is
   ~5–10 %, so about 10× more signal is available. Do not let any pixel in
   the Raman window saturate.
3. **If the laser line cannot be blocked, average frames.** Take many short
   frames (each below saturation) and average them (the spectrometer's
   "scans to average" or in the software). SNR grows with √frames. The test
   above shows 8 averaged scans already make the first choice right for DMSO
   and Potassium Nitrate. **Goal: SNR ≥ 20–40 on the main peak.**
4. **Reduce the holder and room-light background.**
   - **Focus:** put the laser focus inside the sample, not on the container wall.
   - **Sample size:** use a full, thick sample (powder pressed in the holder, or a full vial for liquids).
   - **Holder material:** use one with little Raman/fluorescence, such as quartz or an aluminium well, instead of glass or plastic.
   - **Room light:** measure with the sample compartment closed. The ambient reading shows room-light lines at ~820, 870 and 1330 cm⁻¹ that leak in.
5. **Re-measure Sodium Nitrate.** Its scans show the holder, not sodium
   nitrate: check focus, sample amount, and that the powder is in the laser spot.
6. **Record the settings for every scan in `main.csv`** (exposure time, frames
   averaged, laser power), so signal levels can be compared between sessions.
   For energetic samples (TNT, RDX, TNB, …) raise the exposure time or the
   number of frames rather than the laser power.

**Then: software (can be done with the data we have)**

7. **Predict per sample, not per scan:** average the repeated scans of one
   sample before predicting. On today's data this alone makes DMSO correct.
8. **Check scan quality before predicting:** warn when the SNR of a scan is
   below ~20 ("re-measure or average more").
9. **Remove the holder better:** subtract the scaled empty-holder spectrum
   instead of only one holder direction, and train the public model with
   stronger holder contamination. Or add our own labelled scans of the common
   chemicals to its training, as the main model does.

## Files

| File | Content |
|---|---|
| `analyze_signal.py` | the whole analysis (reads only) |
| `results/own_signal_per_scan.csv` | every scan: saturation, ambient/sample counts, detector fill, noise, main peak height, SNR, peak/background, holder share, public-model result |
| `results/public_signal_per_spectrum.csv` | every public spectrum of the 5 chemicals: source, laser, peak height, noise, SNR, peak/background |
| `results/comparison_by_chemical.csv` | the table above |
| `results/result_by_snr.csv` | public model result by SNR group |
| `results/averaging_test.csv`, `averaging_summary.csv` | the averaging test, every draw and by chemical × scans averaged |
| `results/console_summary.txt` | everything the script prints |
