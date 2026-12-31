"""Train a general Raman classifier on PUBLIC data only.

    python train_public.py                 # default: public spectra + our empty-holder scans
    python train_public.py --public-only   # strictly public spectra, nothing from our instrument
    python train_public.py --members 5     # bigger ensemble (slower)
    python train_public.py --data D:/public_raman_data   # public datasets somewhere else

Only needed to REBUILD the model: predicting and testing use the trained model
in output/ (python predict_public.py ..., python test_on_own_data.py).
Needs the public datasets: public_raman_data/ next to public_model/, or
public_model/data/, or --data (see public_data.find_public_dir).

What is learned from where:
  * every chemical class and every chemical spectrum: public datasets only
    (public_raman_data/, read by public_data.py)
  * optional (default on): our "No signal" scans (empty holder, no chemical)
    from raw_data/. They contain no chemical; they show the model what our
    instrument adds to every scan (holder peaks near 700 cm-1, broad hump near
    1060 cm-1, detector noise), so it learns to ignore that, and they form the
    "No signal" class. Use --public-only to leave them out.

How (all networks are trained at the same time, one process each):
  * an ENSEMBLE of --members networks with different random seeds, each on
    ALL public spectra; their probabilities are averaged (more stable than one)
  * one CALIBRATION network trained with part of the public spectra held out
    and 15 % of the chemicals hidden completely. On it the Unknown rule
    (decision.py) is tuned so it rejects the hidden chemicals but names the
    others. It also gives the validation accuracy. It is not used for
    predictions.

Outputs (public_model/output/):
  public_model.joblib       the model (networks + reference spectra + Unknown rule)
  model_summary.json        classes, settings, validation and calibration results
  validation_public.csv     calibration network on held-out PUBLIC spectra
  calibration_grid.csv      every Unknown rule tried, with its public results
  logs/                     training progress of each network
"""
import argparse
import json
import os
import shutil
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.neural_network import MLPClassifier
from threadpoolctl import threadpool_limits

from common import AXIS
from decision import calibrate, is_unnamed, named_mask
from features import (FEAT_MIN, _broaden, augment, augment_blanks, features, holder_template,
                      remove_background, remove_background_many, remove_holder)
from model_file import save as save_model
from own_data import NO_SIGNAL, load_own
from public_data import build_library

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")
CACHE_B = os.path.join(HERE, "cache", "library_background.npz")
SEED = 0
HIDDEN_FRACTION = 0.15        # chemicals hidden from the calibration network
TARGET_UNSEEN = 0.10          # at most this share of hidden chemicals may get a name


def library_background(lib):
    """Background-removed library spectra (cached)."""
    n = len(lib["name"])
    if os.path.exists(CACHE_B):
        try:
            z = np.load(CACHE_B)
            if z["B"].ndim == 2 and z["B"].shape[0] == n:
                return z["B"]
        except Exception:  # noqa: BLE001  (half-written cache: rebuild)
            pass
    print(f"Removing background from {n} public spectra (once, then cached) ...")
    B = remove_background_many(lib["Xraw"], lib["mask"])
    np.savez_compressed(CACHE_B, B=B)
    return B


def split_validation(names, samples, rng):
    """Hold out one sample (all its spectra) per class that has >= 2 samples."""
    val = np.zeros(len(names), dtype=bool)
    df = pd.DataFrame({"name": names, "sample": samples})
    for _, g in df.groupby("name"):
        groups = g["sample"].unique()
        if len(groups) >= 2:
            val[g.index[g["sample"] == rng.choice(groups)]] = True
    return val


def ref_features(B, M, template):
    """Clean public spectra as features, for the similarity / library search."""
    return remove_holder(features(_broaden(np.clip(B, 0, None), np.full(len(B), 3.0)), M), template)


def train_network(D, train_rows, seed, epochs, per_class, hidden, n_threads, log_path):
    """One network on the given public spectra (fresh augmentation every epoch)."""
    rng = np.random.default_rng(seed)
    y_all, n_cls, blanks, template = D["y"], len(D["classes"]), D["blanks"], D["template"]
    n_lib = n_cls - (blanks is not None)
    by_class = [r for r in (train_rows[y_all[train_rows] == c] for c in range(n_lib))]
    active = [c for c in range(n_lib) if len(by_class[c])]
    if not active:
        raise ValueError("no public training spectra (is the public data folder empty?)")
    n_blank = 3 * per_class if blanks is not None else 0
    clf = MLPClassifier(hidden_layer_sizes=(hidden,), alpha=1e-4, batch_size=512,
                        learning_rate_init=1e-3, random_state=seed)
    t0 = time.time()
    with threadpool_limits(n_threads), open(log_path, "w") as log:
        for ep in range(1, epochs + 1):
            rows = np.concatenate([rng.choice(by_class[c], per_class) for c in active])
            y = y_all[rows]
            Ba, Ma = augment(D["B"][rows], D["M"][rows], blanks, rng)
            X = remove_holder(features(Ba, Ma), template)
            if n_blank:
                bb, bm = augment_blanks(blanks, n_blank, rng)
                X = np.vstack([X, remove_holder(features(bb, bm), template)])
                y = np.concatenate([y, np.full(n_blank, n_cls - 1)])
            if ep == 1:
                clf.partial_fit(X, y, classes=np.arange(n_cls))
            else:
                clf.partial_fit(X, y)
            log.write(f"epoch {ep:3d}  loss {clf.loss_:.3f}  ({time.time() - t0:.0f}s)\n")
            log.flush()
    return clf


def library_scores(F, P, R, Rm, ref_cls, n_cls, k=3, chunk=1000):
    """For each scan: similarity to the references of its top-1 class and whether
    top-1 is among the k best classes of a library search over R."""
    top1 = P.argmax(1)
    sim = np.full(len(F), np.nan)
    agree = np.zeros(len(F), dtype=bool)
    order = np.argsort(ref_cls, kind="stable")
    R, Rm, rc = R[order].astype(np.float32), Rm[order].astype(np.float32), ref_cls[order]
    cls_present, start = np.unique(rc, return_index=True)
    pos = np.full(n_cls, -1)
    pos[cls_present] = np.arange(len(cls_present))
    for s in range(0, len(F), chunk):
        f = F[s:s + chunk]
        S = (f @ R.T) / np.sqrt(np.clip((f ** 2) @ Rm.T, 1e-12, None))
        C = np.maximum.reduceat(S, start, axis=1)
        topk = cls_present[np.argsort(-C, axis=1)[:, :k]]
        for i in range(len(f)):
            t = top1[s + i]
            if pos[t] >= 0:
                sim[s + i] = C[i, pos[t]]
            agree[s + i] = t in topk[i]
    return sim, agree


def topk_acc(proba, y, k):
    top = np.argsort(-proba, axis=1)[:, :k]
    return float(np.mean([yi in t for yi, t in zip(y, top)]))


def main():
    for stream in (sys.stdout, sys.stderr):   # chemical names with special letters
        try:
            stream.reconfigure(errors="replace")
        except AttributeError:
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--public-only", action="store_true",
                    help="do not use our empty-holder scans (no 'No signal' class)")
    ap.add_argument("--members", type=int, default=3, help="networks in the ensemble")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--per-class", type=int, default=6, help="augmented copies per class per epoch")
    ap.add_argument("--hidden", type=int, default=768)
    ap.add_argument("--no-dtu", action="store_true",
                    help="leave out the 377 unnamed DTU organic compounds")
    ap.add_argument("--data", help="folder with the public datasets (default: public_raman_data/ "
                                   "next to public_model/, or public_model/data/)")
    args = ap.parse_args()
    rng = np.random.default_rng(SEED)
    os.makedirs(os.path.join(OUT, "logs"), exist_ok=True)
    t0 = time.time()

    # ------------------------------------------------------------ data
    lib = build_library(data_dir=args.data)
    B = library_background(lib)
    keep = np.ones(len(lib["name"]), dtype=bool)
    if args.no_dtu:
        keep &= lib["source"] != "DTU_organics"
    B, M = B[keep], lib["mask"][keep]
    names, samples, sources = lib["name"][keep], lib["sample"][keep], lib["source"][keep]

    blanks, template = None, None
    if not args.public_only:
        meta, Xres = load_own(verbose=True)
        sel = (meta["truth"] == NO_SIGNAL).to_numpy()
        full = np.ones(len(AXIS), dtype=bool)
        blanks = np.array([remove_background(x, full) for x in Xres[sel]])
        template = holder_template(blanks)
        print(f"Empty-holder scans used as instrument background: {len(blanks)} "
              f"(sessions: {', '.join(sorted(meta.loc[sel, 'session'].unique()))})")

    classes = sorted(set(names)) + ([NO_SIGNAL] if blanks is not None else [])
    cindex = {c: i for i, c in enumerate(classes)}
    y_all = np.array([cindex[n] for n in names])
    n_lib = len(classes) - (blanks is not None)
    print(f"Public spectra: {len(names)}, classes: {len(classes)} "
          f"({sum(is_unnamed(c) for c in classes)} of them unnamed DTU compounds)")
    try:   # warn when far less public data was found than the current model used
        with open(os.path.join(OUT, "model_summary.json")) as f:
            prev_n = int(json.load(f).get("n_public_spectra", 0))
    except (OSError, ValueError):
        prev_n = 0
    if prev_n and len(names) < 0.9 * prev_n:
        print(f"\nWARNING: only {len(names)} public spectra found, but the current model was "
              f"trained on {prev_n}.\n  Some dataset folders are probably missing, so the new model "
              f"will know fewer chemicals.\n  The current model will be kept in "
              f"{os.path.join(OUT, 'previous')} (copy it back to undo).\n")
    D = {"B": B, "M": M, "y": y_all, "classes": classes, "blanks": blanks, "template": template}

    # ------------------------------------------------------------ calibration split
    val = split_validation(names, samples, rng)
    hidden_cls = rng.choice(n_lib, int(HIDDEN_FRACTION * n_lib), replace=False)
    hidden = np.isin(y_all, hidden_cls)
    calib_train = np.where(~val & ~hidden)[0]
    print(f"Calibration network: trains on {len(calib_train)} spectra; held out: "
          f"{int((val & ~hidden).sum())} spectra of trained chemicals, "
          f"{len(hidden_cls)} chemicals hidden completely")

    # ------------------------------------------------------------ train all networks in parallel
    jobs = [("calibration", calib_train, SEED + 100)] + \
           [(f"member{k + 1}", np.arange(len(names)), SEED + k) for k in range(args.members)]
    n_threads = max(1, (os.cpu_count() or 4) // len(jobs))
    print(f"Training {len(jobs)} networks in parallel ({args.epochs} epochs each, "
          f"{n_threads} threads each); progress in {os.path.join(OUT, 'logs')}", flush=True)
    nets = Parallel(n_jobs=len(jobs))(
        delayed(train_network)(D, rows, seed, args.epochs, args.per_class, args.hidden, n_threads,
                               os.path.join(OUT, "logs", f"{name}.log"))
        for name, rows, seed in jobs)
    calib_net, members = nets[0], nets[1:]
    print(f"  trained ({time.time() - t0:.0f}s)")

    # ------------------------------------------------------------ calibration on public data
    ref_X = ref_features(B, M, template)
    ref_m = M[:, AXIS >= FEAT_MIN]
    vrng = np.random.default_rng(SEED + 1)
    kv = np.where(val & ~hidden)[0]
    # hidden chemicals: up to 3 spectra each
    uv = np.concatenate([vrng.permutation(np.where(y_all == c)[0])[:3] for c in hidden_cls])

    def instrument_like(rows):
        Ba, Ma = augment(B[rows], M[rows], blanks, vrng)
        return remove_holder(features(Ba, Ma), template)

    Xk, Xu = instrument_like(kv), instrument_like(uv)
    Pk, Pu = calib_net.predict_proba(Xk), calib_net.predict_proba(Xu)
    sk, ak = library_scores(Xk, Pk, ref_X[calib_train], ref_m[calib_train], y_all[calib_train], len(classes))
    su, au = library_scores(Xu, Pu, ref_X[calib_train], ref_m[calib_train], y_all[calib_train], len(classes))
    cls_arr = np.array(classes)
    known = {"top1": cls_arr[Pk.argmax(1)], "true": cls_arr[y_all[kv]], "p1": Pk.max(1), "sim": sk, "agree": ak}
    unseen = {"top1": cls_arr[Pu.argmax(1)], "p1": Pu.max(1), "sim": su, "agree": au}
    rule, grid = calibrate(known, unseen, TARGET_UNSEEN)
    pd.DataFrame(grid).to_csv(os.path.join(OUT, "calibration_grid.csv"), index=False, float_format="%.4f")
    Xk_clean = ref_X[kv]
    res = {
        "val_instrument_like_top1": topk_acc(Pk, y_all[kv], 1),
        "val_instrument_like_top5": topk_acc(Pk, y_all[kv], 5),
        "val_clean_top1": topk_acc(calib_net.predict_proba(Xk_clean), y_all[kv], 1),
        "val_clean_top5": topk_acc(calib_net.predict_proba(Xk_clean), y_all[kv], 5),
        "calibrated_known_correct": rule["known_correct"], "calibrated_known_wrong": rule["known_wrong"],
        "calibrated_unseen_named": rule["unseen_named"],
    }
    print("Public validation (calibration network):",
          {k: round(v, 3) for k, v in res.items()})
    print(f"Unknown rule: confidence >= {rule['min_conf']}, similarity >= {rule['min_sim']}, and "
          f"(library search agrees or confidence >= {rule['min_conf_alone']})")
    kn = named_mask(known["top1"], known["p1"], known["sim"], known["agree"], rule)
    pd.DataFrame({"name": known["true"], "source": sources[kv], "predicted": known["top1"],
                  "confidence": known["p1"].round(4), "similarity": np.round(sk, 4),
                  "library_agrees": ak, "named": kn, "correct": known["top1"] == known["true"]}).to_csv(
        os.path.join(OUT, "validation_public.csv"), index=False)

    # ------------------------------------------------------------ save
    model = {
        "mlps": members, "classes": classes, "no_signal_label": NO_SIGNAL if blanks is not None else None,
        "ref_X": ref_X.astype(np.float16), "ref_mask": ref_m, "ref_name": names, "ref_source": sources,
        "rule": {k: rule[k] for k in ("min_conf", "min_sim", "min_conf_alone")},
        "public_only": blanks is None, "holder_template": template,
    }
    prev_dir = os.path.join(OUT, "previous")   # keep the current model before replacing it
    for fn in ("public_model.joblib", "model_summary.json"):
        if os.path.exists(os.path.join(OUT, fn)):
            os.makedirs(prev_dir, exist_ok=True)
            shutil.copy2(os.path.join(OUT, fn), os.path.join(prev_dir, fn))
    if os.path.isdir(prev_dir):
        print(f"Previous model kept in {prev_dir}")
    save_model(model, os.path.join(OUT, "public_model.joblib"))   # compact, < 100 MB
    summary = {
        "trained_on": "public Raman datasets" + ("" if blanks is None else
                                                 " + our empty-holder scans (instrument background only)"),
        "n_public_spectra": int(len(names)), "n_classes": len(classes), "ensemble_members": len(members),
        "spectra_per_source": pd.Series(sources).value_counts().to_dict(),
        "classes_with_source": pd.Series(sources).groupby(names).agg(lambda s: sorted(set(s))).to_dict(),
        "settings": vars(args), "validation": res, "rule": model["rule"],
        "hidden_chemicals_for_calibration": [classes[c] for c in hidden_cls],
        "train_seconds": round(time.time() - t0),
    }
    with open(os.path.join(OUT, "model_summary.json"), "w") as f:
        json.dump(summary, f, indent=1, default=str)
    print(f"Saved {os.path.join(OUT, 'public_model.joblib')}  ({time.time() - t0:.0f}s)")
    try:   # list of trained chemicals with their number of spectra
        from training_chemicals import build as list_chemicals
        list_chemicals(verbose=False)
        print(f"Saved {os.path.join(OUT, 'training_chemicals.csv')}")
    except Exception as e:  # noqa: BLE001  (a report only: never fail training for it)
        print(f"note: training_chemicals.csv not written ({e})")
    try:   # ONNX version of the new model (same answers; needs only onnxruntime to run)
        from export_public_onnx import build as export_onnx, check as check_onnx
        m_onnx, axis = export_onnx(verbose=True)
        if not check_onnx(m_onnx, axis):
            print("WARNING: the ONNX model differs from the Python model (see above)")
    except (Exception, SystemExit) as e:  # noqa: BLE001  (never fail training for it)
        print(f"note: ONNX model not exported ({e}); run  python export_public_onnx.py")


if __name__ == "__main__":
    main()
