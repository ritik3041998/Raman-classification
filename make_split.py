"""Split spectra into train/test files, holding out 5 scans per batch.

Scans that are nearly empty (low SNR) are written to data/rejected.csv and
used for neither training nor testing.
"""
import os

import numpy as np

from preprocess import load_labels, load_spectra, signal_to_noise

N_TEST_PER_BATCH = 5
MIN_SNR = 5
# Scans marked "x" in main.csv (near-empty measurements).
BAD_SCANS = [56, 57]

labels = load_labels()
intensity, shift = load_spectra()
df = labels.join(intensity, how="inner")
df.insert(2, "snr", signal_to_noise(intensity.loc[df.index].values, shift).round(1))

bad = (df.snr < MIN_SNR) | df.index.isin(BAD_SCANS)
rejected = df[bad]
good = df[~bad]

# Test scans are spread evenly through each batch so they cover the different
# measurement spots/conditions within it (e.g. RDX tests 1-10 vs 11-24).
test_ids = []
for _, g in good.groupby("batch"):
    idx = np.linspace(0, len(g) - 1, N_TEST_PER_BATCH + 2)[1:-1].round().astype(int)
    test_ids.extend(g.index[idx])

test = good.loc[test_ids]
train = good.drop(index=test_ids)

os.makedirs("data", exist_ok=True)
train.to_csv("data/train.csv")
test.to_csv("data/test.csv")
rejected.to_csv("data/rejected.csv")

print(f"train {len(train)}, test {len(test)}, rejected {len(rejected)} (SNR < {MIN_SNR} or marked bad)")
print("rejected:", rejected[["label", "snr"]].to_dict("index"))
print("test scans per class:")
print(test.reset_index().groupby("label").Test_No.apply(list).to_string())
