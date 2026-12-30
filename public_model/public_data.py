"""Read the public Raman datasets in public_raman_data/ into one library.

Each spectrum becomes one row with: name (canonical chemical name), source,
laser (nm, if known), sample (id used to keep a sample's spectra together in
validation) and its own wavenumber axis + intensities. build_library() then
resamples and preprocesses everything onto the common axis (common.py) and
caches the result in public_model/cache/public_library.npz.

Sources used (see public_raman_data/README.md):
  01 API compounds (figshare)    32 solvents/reagents, incl. Dimethyl Sulfoxide
  02 pharma excipients (Zenodo)  85 excipients, 785 nm and FT-Raman (.spc)
  03 RRUFF                        minerals, incl. Nitratine (NaNO3), Niter (KNO3),
                                  Lopezite (K2Cr2O7), Paracetamol, Zinc
  03 ROD                          inorganic crystals, incl. Nitratine, Saltpeter
  05 DTU organic compounds        377 organics, numeric ids only (no names)
  06 drug adulterants (Mendeley)  11 compounds, MISA .spc files
  07 biomolecules (RamanBioLib)   141 biomolecules
  NIST EC-SERS drugs              32 drugs (fentanyls, cocaine, heroin, ...), 131 SERS spectra
  public_datasets/illicit_adulterants_ft_raman
                                  the 11 drug adulterants again, FT-Raman (labels 0-10 =
                                  the compound names in alphabetical order, checked
                                  against the named .spc files)
Duplicates, read only once: 27931131/ and pharmaceutical_ingredients/ (= the
API compounds CSV), public_datasets/pharmaceutical_ingredients,
public_datasets/nist_ecsers_drugs, public_datasets/organic_compounds_raw,
public_datasets/synthetic_organic_pigments_raw.
Not used: chlorinated samples (mixtures), hair dyes / pigments (brand or
colour labels, not chemicals), MLRaman (spectra only as images in .docx),
Bruker OPUS .0 files (same compounds as the .spc files).
"""
import glob
import os
import re
import struct
import warnings
import zipfile

import numpy as np
import pandas as pd

from common import AXIS, MIN_COVERAGE, canonical, preprocess_one, resample

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "cache", "public_library.npz")

# Where the public datasets are looked for (the first folder that holds them):
#   1. train_public.py --data DIR, or the PUBLIC_RAMAN_DIR environment variable
#   2. public_raman_data/ next to public_model/ (as on the project PC)
#   3. public_model/public_raman_data/
#   4. public_model/data/
# Inside it the dataset folders keep their names, e.g. 03_minerals_inorganics/rruff/.
DEFAULT_DIRS = [os.path.join(HERE, "..", "public_raman_data"),
                os.path.join(HERE, "public_raman_data"),
                os.path.join(HERE, "data")]
DATASET_FOLDERS = ("01_solvents_pharma_chemicals", "02_pharma_excipients", "03_minerals_inorganics",
                   "05_organic_compounds", "06_drug_adulterants", "07_biomolecules_pigments_dyes",
                   "nist_ecsers_drugs", "27931131", "pharmaceutical_ingredients", "public_datasets")
PUBLIC_DIR = os.environ.get("PUBLIC_RAMAN_DIR", DEFAULT_DIRS[0])


def _has_datasets(folder):
    return os.path.isdir(folder) and any(os.path.isdir(os.path.join(folder, d)) for d in DATASET_FOLDERS)


def find_public_dir(explicit=None):
    """The folder holding the public datasets; clear error if there is none."""
    if explicit:
        tried = [explicit]
    elif os.environ.get("PUBLIC_RAMAN_DIR"):
        tried = [os.environ["PUBLIC_RAMAN_DIR"]]
    else:
        tried = DEFAULT_DIRS
    for folder in tried:
        # also accept the datasets one level down, e.g. data/public_raman_data/
        for cand in [folder] + sorted(glob.glob(os.path.join(folder, "*"))):
            if _has_datasets(cand):
                return os.path.abspath(cand)
    lines = ["No public Raman datasets found. Looked in:"]
    for folder in tried:
        inside = sorted(os.listdir(folder))[:12] if os.path.isdir(folder) else None
        lines.append(f"  {os.path.abspath(folder)}  "
                     + (f"(contains: {', '.join(inside) or 'nothing'})" if inside is not None else "(does not exist)"))
    lines += ["The folder must contain the dataset folders with their original names, e.g.",
              "  " + ", ".join(DATASET_FOLDERS[:7]),
              "Copy the project PC's public_raman_data folder next to public_model/, or run",
              "  python train_public.py --data PATH_TO_THE_FOLDER",
              "(Predicting and testing do NOT need this data: the trained model is in output/.)"]
    raise SystemExit("\n".join(lines))


def _rec(name, source, wn, y, laser=None, sample=None, named=True):
    return {"name": canonical(name), "source": source, "laser": laser,
            "sample": sample or f"{source}:{name}", "named": named,
            "wn": np.asarray(wn, dtype=float), "y": np.asarray(y, dtype=float)}


# ------------------------------------------------------------ 01 figshare API
def read_api_compounds():
    # same data is in three places; use the first that exists
    for path, label_col in (
            (os.path.join(PUBLIC_DIR, "01_solvents_pharma_chemicals", "api_compounds_figshare",
                          "raman_spectra_api_compounds.csv"), "label"),
            (os.path.join(PUBLIC_DIR, "27931131", "raman_spectra_api_compounds.csv"), "label"),
            (os.path.join(PUBLIC_DIR, "pharmaceutical_ingredients", "pharmaceutical_ingredients.csv"),
             "chemical")):
        if os.path.exists(path):
            break
    else:
        return []
    df = pd.read_csv(path).rename(columns={label_col: "label"})
    wn_cols = [c for c in df.columns if c not in ("label", "spectrum_id")]
    wn = np.array([float(c) for c in wn_cols])
    Y = df[wn_cols].to_numpy(dtype=float)
    out = []
    for i, (lab, y) in enumerate(zip(df["label"], Y)):
        lab = re.sub(r"\s*-\s*", "-", re.sub(r"\s*,\s*", ",", str(lab))).strip()
        lab = {"N,N-Dimethylformahide": "N,N-Dimethylformamide"}.get(lab, lab)
        # ~100 replicate scans per compound; split them into 5 "samples" so a
        # validation split can hold some replicates out
        out.append(_rec(lab, "API_figshare", wn, y, laser=785,
                        sample=f"API:{lab}:{i % 5}"))
    return out


# ------------------------------------------------------------ SPC (Galactic)
def read_spc(data):
    """Minimal reader for single-spectrum Galactic SPC (new format, 0x4B)."""
    ftflg, fversn, _, fexp, fnpts, ffirst, flast, _ = struct.unpack("<BBBbIddI", data[:28])
    if fversn != 0x4B:
        raise ValueError(f"unsupported SPC version {fversn:#x}")
    off = 512
    if ftflg & 0x80:                      # explicit x values
        x = np.frombuffer(data, "<f4", fnpts, off).astype(float)
        off += 4 * fnpts
    else:
        x = np.linspace(ffirst, flast, fnpts)
    off += 32                             # subfile header
    if fexp == -128:                      # IEEE float y
        y = np.frombuffer(data, "<f4", fnpts, off).astype(float)
    else:
        raw = np.frombuffer(data, "<i4", fnpts, off).astype(float)
        y = raw * 2.0 ** (fexp - 32)
    return x, y


def read_excipients():
    out = []
    folder = os.path.join(PUBLIC_DIR, "02_pharma_excipients", "zenodo_3614035")
    for zname, tag, laser in (("LF-785_spc_file_format.zip", "LF-785", 785),
                              ("FT-Raman_spc_file_format.zip", "FT-Raman", 1064)):
        path = os.path.join(folder, zname)
        if not os.path.exists(path):
            continue
        with zipfile.ZipFile(path) as zf:
            for n in zf.namelist():
                if not n.lower().endswith(".spc"):
                    continue
                stem = os.path.basename(n)[:-4]
                parts = stem.split("_")
                # "<no>_<name words>_<supplier>_<instrument>"
                name = " ".join(parts[1:-2])
                try:
                    x, y = read_spc(zf.read(n))
                except Exception as e:  # noqa: BLE001
                    warnings.warn(f"{n}: {e}")
                    continue
                out.append(_rec(name, f"Excipients_{tag}", x, y, laser=laser,
                                sample=f"EXC:{parts[0]}:{tag}"))
    return out


# alphabetical order = label 0..10 of public_datasets/illicit_adulterants_ft_raman
ADULTERANTS = ["Acetildenafil", "Fluoxetine hydrochloride", "Homo sildenafil", "Melatonin",
               "Phenethylamine", "Piperin", "Sildenafil citrate", "Synephrine", "Thiosildenafil",
               "Vardenafil", "Vinpocetine"]


def _read_table(folder):
    """spectra.csv (spectrum_id, label column, one column per wavenumber)."""
    path = os.path.join(PUBLIC_DIR, folder, "spectra.csv")
    if not os.path.exists(path):
        return None, None, None
    df = pd.read_csv(path)
    lab_col = df.columns[1]
    wn = df.columns[2:].astype(float).to_numpy()
    return df[lab_col].tolist(), wn, df.iloc[:, 2:].to_numpy(dtype=float)


def read_nist_ecsers():
    labels, wn, Y = _read_table("nist_ecsers_drugs")
    if labels is None:
        return []
    return [_rec(str(lab).replace("_", " "), "NIST_ECSERS", wn, y, laser=785,
                 sample=f"NIST:{lab}:{i % 3}") for i, (lab, y) in enumerate(zip(labels, Y))]


def read_adulterants_ft():
    labels, wn, Y = _read_table(os.path.join("public_datasets", "illicit_adulterants_ft_raman"))
    if labels is None:
        return []
    return [_rec(ADULTERANTS[int(lab)], "Adulterants_FT", wn, y, laser=1064,
                 sample=f"ADUFT:{lab}") for lab, y in zip(labels, Y)]


def read_adulterants():
    out = []
    for f in glob.glob(os.path.join(PUBLIC_DIR, "06_drug_adulterants", "*", "*.spc")):
        name = re.sub(r"_MISA$", "", os.path.basename(f)[:-4])
        try:
            x, y = read_spc(open(f, "rb").read())
        except Exception as e:  # noqa: BLE001
            warnings.warn(f"{f}: {e}")
            continue
        out.append(_rec(name, "Adulterants_MISA", x, y, laser=785, sample=f"ADU:{name}"))
    return out


# ------------------------------------------------------------ RRUFF
_NUM = re.compile(r"^\s*-?\d")


def _xy_text(text):
    rows = []
    for line in text.splitlines():
        if _NUM.match(line):
            vals = re.split(r"[,\s]+", line.strip())
            if len(vals) >= 2:
                try:
                    rows.append((float(vals[0]), float(vals[1])))
                except ValueError:
                    pass
    return np.array(rows) if rows else np.zeros((0, 2))


def read_rruff():
    """One spectrum per RRUFF measurement (Processed preferred over RAW)."""
    out = []
    for path in sorted(glob.glob(os.path.join(PUBLIC_DIR, "03_minerals_inorganics", "rruff", "*.zip"))):
        with zipfile.ZipFile(path) as zf:
            groups = {}
            for n in zf.namelist():
                if not n.endswith(".txt"):
                    continue
                f = n.split("__")
                if len(f) < 5:
                    continue
                kind = "proc" if "processed" in n.lower() else "raw"
                key = re.sub(r"__Raman_Data_(Processed|RAW|Raw)__.*$", "", n)
                groups.setdefault(key, {})[kind] = n
            for key, files in groups.items():
                n = files.get("proc") or files.get("raw")
                f = n.split("__")
                species, rid = f[0], f[1]
                laser = int(f[3]) if f[3].isdigit() else None
                a = _xy_text(zf.read(n).decode("utf-8", "replace"))
                if len(a) < 50:
                    continue
                out.append(_rec(species.replace("_", " "), "RRUFF", a[:, 0], a[:, 1],
                                laser=laser, sample=f"RRUFF:{rid.split('-')[0]}"))
    return out


# ------------------------------------------------------------ ROD
def _cif_value(text, tag):
    m = re.search(r"^_" + re.escape(tag) + r"[ \t]+(.+)$", text, re.M)
    if m:
        return m.group(1).strip().strip("'\"")
    m = re.search(r"^_" + re.escape(tag) + r"\s*\n;\s*\n?(.*?)\n;", text, re.M | re.S)
    return " ".join(m.group(1).split()) if m else ""


def read_rod():
    path = os.path.join(PUBLIC_DIR, "03_minerals_inorganics", "raman_open_database",
                        "rod_all_entries.zip")
    if not os.path.exists(path):
        return []
    out = []
    with zipfile.ZipFile(path) as zf:
        for n in zf.namelist():
            t = zf.read(n).decode("utf-8", "replace")
            if _cif_value(t, "raman_determination_method").lower().startswith("theor"):
                continue
            m = re.search(r"loop_\s*\n((?:_raman_spectrum\.[^\n]*\n)+)", t)
            if not m:
                continue
            cols = [c.strip() for c in m.group(1).split("\n") if c.strip()]
            rows = []
            for line in t[m.end():].splitlines():
                if not _NUM.match(line):
                    break
                vals = line.split()
                if len(vals) >= len(cols):
                    try:
                        rows.append([float(v) for v in vals[:len(cols)]])
                    except ValueError:
                        break
            if len(rows) < 50:
                continue
            a = np.array(rows)
            yi = cols.index("_raman_spectrum.intensity") if "_raman_spectrum.intensity" in cols else 1
            name = (_cif_value(t, "chemical_name_mineral") or _cif_value(t, "chemical_name_common")
                    or _cif_value(t, "chemical_name_systematic") or _cif_value(t, "chemical_formula_sum"))
            if not name or name in ("?", "."):
                continue
            laser = _cif_value(t, "raman_measurement_device.excitation_laser_wavelength")
            laser = int(float(laser)) if re.fullmatch(r"[\d.]+", laser or "") else None
            # entries of one mineral share a name: use name as sample id, so all
            # its lasers stay together in validation
            out.append(_rec(name, "ROD", a[:, 0], a[:, yi], laser=laser, sample=f"ROD:{name.lower()}"))
    return out


# ------------------------------------------------------------ raman-data package
def _read_ramandata(folder, source, named=True, prefix=""):
    d = os.path.join(PUBLIC_DIR, folder)
    if not os.path.exists(os.path.join(d, "spec.csv")):
        return []
    S = pd.read_csv(os.path.join(d, "spec.csv"), header=None).to_numpy(dtype=float)
    wn = pd.read_csv(os.path.join(d, "wnums.csv"), header=None).to_numpy(dtype=float).ravel()
    lab = pd.read_csv(os.path.join(d, "labels.csv"))
    names = lab["class_name"].astype(str).tolist()
    out = []
    for i, (name, y) in enumerate(zip(names, S)):
        full = f"{prefix}{name}"
        out.append(_rec(full, source, wn, y, named=named, sample=f"{source}:{name}:{i % 3}"))
    return out


def read_biomolecules():
    return _read_ramandata(os.path.join("07_biomolecules_pigments_dyes", "biomolecules_reference"),
                           "RamanBioLib")


def read_dtu_organics():
    # Names are not published, only numeric ids. Kept as extra "other compound"
    # classes: they teach the model what organic spectra that are NOT one of the
    # named chemicals look like.
    return _read_ramandata(os.path.join("05_organic_compounds", "organic_compounds_preprocess"),
                           "DTU_organics", named=False, prefix="DTU organic #")


READERS = [read_api_compounds, read_excipients, read_rruff, read_rod, read_adulterants,
           read_adulterants_ft, read_nist_ecsers, read_biomolecules, read_dtu_organics]


def read_all(verbose=True):
    recs = []
    for reader in READERS:
        r = reader()
        if verbose:
            print(f"  {reader.__name__:22s} {len(r):6d} spectra")
        recs += r
    return recs


def build_library(force=False, verbose=True, data_dir=None):
    """Preprocessed public library on the common axis (cached in cache/).

    Returns dict with X (n, N_AXIS), mask (n, N_AXIS) bool, Xraw (resampled,
    not preprocessed), name, source, laser, sample, named. An empty or broken
    cache is ignored and rebuilt; an empty library is never cached.
    """
    global PUBLIC_DIR
    if os.path.exists(CACHE) and not force and not data_dir:
        try:
            z = np.load(CACHE, allow_pickle=True)
            lib = {k: z[k] for k in z.files}
            if len(lib.get("name", [])) > 0:
                return lib
        except Exception:  # noqa: BLE001  (half-written cache: rebuild)
            pass
        if verbose:
            print(f"Ignoring empty or broken cache {CACHE}")
    PUBLIC_DIR = find_public_dir(data_dir)
    if verbose:
        print(f"Reading public data from {PUBLIC_DIR}")
    recs = read_all(verbose)
    X, M, R, keep = [], [], [], []
    skipped = 0
    for r in recs:
        y, mask = resample(r["wn"], r["y"])
        if mask.mean() < MIN_COVERAGE or not np.isfinite(y).all() or np.ptp(y[mask]) <= 0:
            skipped += 1
            continue
        x = preprocess_one(y, mask)
        if not np.any(x):
            skipped += 1
            continue
        X.append(x.astype(np.float32))
        M.append(mask)
        R.append(y.astype(np.float32))
        keep.append(r)
    lib = {
        "X": np.array(X), "mask": np.array(M), "Xraw": np.array(R),
        "name": np.array([r["name"] for r in keep]),
        "source": np.array([r["source"] for r in keep]),
        "laser": np.array([r["laser"] if r["laser"] else 0 for r in keep]),
        "sample": np.array([r["sample"] for r in keep]),
        "named": np.array([r["named"] for r in keep]),
    }
    if verbose:
        print(f"  kept {len(keep)} spectra of {len(set(lib['name']))} chemicals "
              f"(skipped {skipped}: cover < {MIN_COVERAGE:.0%} of {AXIS[0]:.0f}-{AXIS[-1]:.0f} cm-1 "
              "or empty)")
    if not keep:
        raise SystemExit(f"No usable spectra in {PUBLIC_DIR}: the dataset folders are there but "
                         "their files were not found or could not be read (see the counts above; "
                         "the files must keep their original names and places).")
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    np.savez_compressed(CACHE, **lib)
    return lib


if __name__ == "__main__":
    import sys
    lib = build_library(force=True, data_dir=sys.argv[1] if len(sys.argv) > 1 else None)
    s = pd.Series(lib["source"]).value_counts()
    print(s.to_string())
