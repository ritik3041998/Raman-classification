"""Test the public-data model on OUR OWN scans (raw_data/).

    python test_on_own_data.py
    python test_on_own_data.py --sessions 08-12-2026 2026-12-10
    python test_on_own_data.py --min-confidence 0.9     # stricter Unknown rule

None of our chemical scans were used for training, so this is a true
cross-instrument test. Our chemicals fall in three groups:

  in the public library      the model knows them from public spectra (e.g.
                             Potassium Nitrate = RRUFF "Niter"): it should NAME them
  not in the public library  (TNT, RDX, Urea, ...): the model cannot know them;
                             the right answer is "Unknown", any chemical name is wrong
  no Raman spectrum          metals (Zinc Dust): nothing to identify, and the public
                             "Zinc" spectra are flat noise; shown separately

Outputs (public_model/results/):
  own_predictions.csv      every scan: truth, prediction, confidence, top 3, library search
  own_summary.csv          per chemical: accuracy / Unknown / wrong
  own_threshold_sweep.csv  correct vs wrongly-named rate for other confidence thresholds
  own_confusion.png        chemicals in the library: truth vs prediction
"""
import argparse
import os
import sys

import matplotlib
import numpy as np
import pandas as pd

from common import AXIS
from features import features, remove_background
from own_data import NO_SIGNAL, load_own
from decision import UNKNOWN, is_unnamed, named_mask
from public_predictor import PublicRamanModel

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
# Metals have no Raman spectrum: not a fair test of naming, reported separately.
NO_RAMAN = {"Zinc"}
IN_LIB, NOT_IN_LIB, NO_RAMAN_GROUP = "in public library", "not in public library", "no Raman spectrum"


def pct(v):
    return f"{100 * v:.0f}%" if v == v else "-"


def predict_all(model, meta, Xres):
    full = np.ones(len(AXIS), dtype=bool)
    F = model.finish_features(features(np.array([remove_background(x, full) for x in Xres])))
    res = []
    for s in range(0, len(F), 256):
        res += model.predict_features(F[s:s + 256])
    df = meta.copy()
    known = set(model.classes)
    df["group"] = np.where(df.truth.isin(NO_RAMAN), NO_RAMAN_GROUP,
                           np.where(df.truth.isin(known), IN_LIB, NOT_IN_LIB))
    df["prediction"] = [r["label"] for r in res]
    df["model_top1"] = [r["model_top1"] for r in res]
    df["confidence"] = [r["confidence"] for r in res]
    df["similarity"] = [r["similarity"] for r in res]
    df["library_agrees"] = [r["library_agrees"] for r in res]
    df["note"] = [r["note"] for r in res]
    df["top3"] = ["; ".join(f"{n} {p}%" for n, p in r["top"]) for r in res]
    df["top3_names"] = [[n for n, _ in r["top"]] for r in res]
    df["library_search_top1"] = [r["library_top"][0][0] for r in res]
    df["library_search_top3"] = ["; ".join(f"{n} ({s})" for n, s in r["library_top"]) for r in res]
    df["library_top3_names"] = [[n for n, _ in r["library_top"]] for r in res]
    df["outcome"] = np.where(df.prediction == df.truth, "correct",
                             np.where(df.prediction == UNKNOWN, "unknown", "wrong"))
    if not model.public_only:
        df.loc[df.truth == NO_SIGNAL, "note"] = "empty-holder scans were used in training"
    return df


def summarise(df):
    rows = []
    for chem, g in df.groupby("truth"):
        grp = g.group.iloc[0]
        r = {"chemical": chem, "group": grp, "scans": len(g)}
        if grp == IN_LIB:
            r["model_top1_acc"] = (g.model_top1 == chem).mean()
            r["model_top3_acc"] = g.top3_names.apply(lambda n: chem in n).mean()
            r["library_search_top1_acc"] = (g.library_search_top1 == chem).mean()
            r["library_search_top3_acc"] = g.library_top3_names.apply(lambda n: chem in n).mean()
            r["final_correct"] = (g.outcome == "correct").mean()
            r["final_unknown"] = (g.outcome == "unknown").mean()
            r["final_wrong"] = (g.outcome == "wrong").mean()
        else:
            r["final_unknown"] = (g.prediction == UNKNOWN).mean()
            r["final_no_signal"] = (g.prediction == NO_SIGNAL).mean()
            r["final_wrong"] = (~g.prediction.isin([UNKNOWN, NO_SIGNAL])).mean()
        other = g.loc[~g.prediction.isin([chem, UNKNOWN]), "prediction"].value_counts().head(3)
        r["most_common_other_answers"] = "; ".join(f"{k} ({v})" for k, v in other.items())
        rows.append(r)
    order = {IN_LIB: 0, NOT_IN_LIB: 1, NO_RAMAN_GROUP: 2}
    s = pd.DataFrame(rows)
    return s.sort_values(["group", "chemical"], key=lambda c: c.map(order) if c.name == "group" else c)


def print_report(df, summ, model):
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.max_colwidth", 70)
    print(f"\nModel: {len(model.classes)} classes, trained on "
          f"{'public data only' if model.public_only else 'public data + our empty-holder scans'}")
    r = model.rule
    print(f"{model.n_networks} network(s). A chemical is named if confidence >= {r['min_conf']:.2f}, "
          f"similarity >= {r['min_sim']:.2f} and (library search agrees or confidence >= "
          f"{r['min_conf_alone']:.2f}); unnamed public compounds -> Unknown\n")

    inl = summ[summ.group == IN_LIB]
    if len(inl):
        print("CHEMICALS IN THE PUBLIC LIBRARY (the model should name them)")
        t = inl[["chemical", "scans", "model_top1_acc", "model_top3_acc", "library_search_top1_acc",
                 "library_search_top3_acc", "final_correct", "final_unknown", "final_wrong",
                 "most_common_other_answers"]].copy()
        for c in t.columns[2:9]:
            t[c] = t[c].map(pct)
        t.columns = ["chemical", "scans", "model top1", "model top3", "libsearch top1", "libsearch top3",
                     "final correct", "final Unknown", "final wrong", "other answers"]
        print(t.to_string(index=False))
        ev = df[(df.group == IN_LIB) & (df.truth != NO_SIGNAL)]
        if len(ev):
            print(f"\n  all {len(ev)} chemical scans (No signal not counted): model top1 "
                  f"{pct((ev.model_top1 == ev.truth).mean())}, top3 "
                  f"{pct(ev.apply(lambda x: x.truth in x.top3_names, axis=1).mean())}, "
                  f"library search top1 {pct((ev.library_search_top1 == ev.truth).mean())}; final answer: "
                  f"correct {pct((ev.outcome == 'correct').mean())}, Unknown "
                  f"{pct((ev.outcome == 'unknown').mean())}, wrong {pct((ev.outcome == 'wrong').mean())}")

    out = summ[summ.group == NOT_IN_LIB]
    if len(out):
        print("\nCHEMICALS NOT IN THE PUBLIC LIBRARY (right answer: Unknown)")
        t = out[["chemical", "scans", "final_unknown", "final_no_signal", "final_wrong",
                 "most_common_other_answers"]].copy()
        for c in ["final_unknown", "final_no_signal", "final_wrong"]:
            t[c] = t[c].map(pct)
        t.columns = ["chemical", "scans", "Unknown", "No signal", "named (wrong)", "names given"]
        print(t.to_string(index=False))
        nl = df[df.group == NOT_IN_LIB]
        print(f"\n  all {len(nl)} scans: Unknown {pct((nl.prediction == UNKNOWN).mean())}, "
              f"No signal {pct((nl.prediction == NO_SIGNAL).mean())}, "
              f"wrongly named {pct((~nl.prediction.isin([UNKNOWN, NO_SIGNAL])).mean())}")

    nr = df[df.group == NO_RAMAN_GROUP]
    if len(nr):
        print("\nNO RAMAN SPECTRUM (metals; expected answer: No signal or Unknown)")
        for chem, g in nr.groupby("truth"):
            vc = g.prediction.value_counts()
            print(f"  {chem}: {len(g)} scans -> " + ", ".join(f"{k} {100 * v / len(g):.0f}%" for k, v in vc.items()))


def threshold_sweep(df, model):
    ev = df[(df.group == IN_LIB) & (df.truth != NO_SIGNAL)]
    nl = df[df.group == NOT_IN_LIB]
    if not len(ev) or not len(nl):
        return
    print(f"\nTHRESHOLD TRADE-OFF (other confidence thresholds; similarity threshold kept at "
          f"{model.rule['min_sim']:.2f}; confidence needed without library agreement: "
          f"max(threshold, {model.rule['min_conf_alone']:.2f}))")
    print("  min confidence | library chemicals named correctly | non-library chemicals wrongly named")
    sweep = []
    base = model.rule["min_conf"]
    for thr in sorted({0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, round(base, 2)}):
        rule = {**model.rule, "min_conf": thr, "min_conf_alone": max(thr, model.rule["min_conf_alone"])}

        def named(g):
            return named_mask(g.model_top1, g.confidence, g.similarity, g.library_agrees, rule) & \
                ~g.model_top1.map(is_unnamed) & (g.model_top1 != NO_SIGNAL)
        c = ((ev.model_top1 == ev.truth) & named(ev)).mean()
        w = named(nl).mean()
        sweep.append({"min_confidence": thr, "library_correct": c, "nonlibrary_wrongly_named": w})
        mark = "   <- model setting" if abs(thr - base) < 0.005 else ""
        print(f"  {thr:14.2f} | {100 * c:32.0f}% | {100 * w:33.0f}%{mark}")
    pd.DataFrame(sweep).to_csv(os.path.join(RES, "own_threshold_sweep.csv"), index=False, float_format="%.3f")


def compare_previous(summ):
    """Side by side with the summary of the first model, if saved."""
    prev_path = os.path.join(RES, "previous_v1", "own_summary.csv")
    if not os.path.exists(prev_path):
        return
    prev = pd.read_csv(prev_path).set_index("chemical")
    print("\nCOMPARED WITH THE FIRST MODEL (results/previous_v1): old -> new")
    print(f"  {'chemical':22s} {'final correct':>16s} {'Unknown':>16s} {'wrongly named':>16s}")
    for _, r in summ.iterrows():
        c = r.chemical
        if c not in prev.index or c == NO_SIGNAL:
            continue
        p = prev.loc[c]
        corr = f"{pct(p.get('final_correct', float('nan')))} -> {pct(r.get('final_correct', float('nan')))}" \
            if r.group == IN_LIB else ""
        print(f"  {c:22s} {corr:>16s} {pct(p.final_unknown) + ' -> ' + pct(r.final_unknown):>16s} "
              f"{pct(p.final_wrong) + ' -> ' + pct(r.final_wrong):>16s}")


def confusion_plot(df):
    ev = df[df.group == IN_LIB]
    if not len(ev):
        return
    truths = sorted(ev.truth.unique())
    preds = truths + [UNKNOWN, "other chemical"]
    mat = np.zeros((len(truths), len(preds)), dtype=int)
    for t_, p_ in zip(ev.truth, ev.prediction):
        mat[truths.index(t_), preds.index(p_ if p_ in preds else "other chemical")] += 1
    fig, ax = plt.subplots(figsize=(1.3 * len(preds) + 3, 0.7 * len(truths) + 2.5))
    ax.imshow(mat / mat.sum(1, keepdims=True).clip(1), cmap="Blues", vmin=0, vmax=1)
    for i in range(len(truths)):
        for j in range(len(preds)):
            if mat[i, j]:
                ax.text(j, i, mat[i, j], ha="center", va="center",
                        color="white" if mat[i, j] > 0.6 * mat[i].sum() else "black")
    ax.set_xticks(range(len(preds)), preds, rotation=35, ha="right")
    ax.set_yticks(range(len(truths)), truths)
    ax.set_xlabel("final answer of the public-data model")
    ax.set_ylabel("true chemical (our scans)")
    ax.set_title("Our scans of chemicals that are in the public library")
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "own_confusion.png"), dpi=120)


def main():
    for stream in (sys.stdout, sys.stderr):   # chemical names with special letters
        try:
            stream.reconfigure(errors="replace")
        except AttributeError:
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sessions", nargs="*", help="only these raw_data folders")
    ap.add_argument("--model", default=None, help="model file (default output/public_model.joblib)")
    ap.add_argument("--min-confidence", type=float, help="override the model's Unknown threshold")
    ap.add_argument("--min-similarity", type=float, help="override the model's Unknown threshold")
    args = ap.parse_args()
    os.makedirs(RES, exist_ok=True)

    model = PublicRamanModel(args.model) if args.model else PublicRamanModel()
    if args.min_confidence is not None:
        model.rule["min_conf"] = args.min_confidence
        model.rule["min_conf_alone"] = max(args.min_confidence, model.rule["min_conf_alone"])
    if args.min_similarity is not None:
        model.rule["min_sim"] = args.min_similarity
    meta, Xres = load_own(args.sessions)
    df = predict_all(model, meta, Xres)
    summ = summarise(df)

    cols = ["session", "Test_No", "truth", "group", "prediction", "outcome", "confidence",
            "similarity", "library_agrees", "top3", "library_search_top3", "note"]
    df[cols].to_csv(os.path.join(RES, "own_predictions.csv"), index=False)
    summ.to_csv(os.path.join(RES, "own_summary.csv"), index=False, float_format="%.3f")
    print_report(df, summ, model)
    threshold_sweep(df, model)
    confusion_plot(df)
    compare_previous(summ)
    print(f"\nSaved in {RES}: own_predictions.csv, own_summary.csv, own_threshold_sweep.csv, "
          "own_confusion.png")


if __name__ == "__main__":
    main()
