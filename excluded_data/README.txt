Folders here are NOT used for training (make_split.py only reads raw_data/).

10-12-2026/  Exact copy of raw_data/2026-12-10/: all 424 spectra are identical,
             but main.csv here has the instrument's own library guesses (e.g. 290
             scans called "Sodium Nitrate" that are Urea, DMSO, Ammonium Nitrate...)
             instead of the corrected labels. Training on both would give the same
             spectra two different labels. Moved out on 2026-12-28.
