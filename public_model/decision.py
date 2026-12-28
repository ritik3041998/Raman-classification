"""The rule that turns the model's scores into the final answer.

For each scan the model gives
  top1   the chemical with the highest (ensemble-averaged) probability
  p1     that probability
  sim    similarity of the scan to the public spectra of top1 (0-1)
  agree  True if top1 is also among the 3 best library-search matches

Answer:
  "No signal"  if top1 is the empty-holder class
  "Unknown"    if top1 is an unnamed public compound (e.g. "DTU organic #94":
               the source publishes no chemical names, so it identifies nothing)
  top1         if p1 >= min_conf and sim >= min_sim and
               (agree or p1 >= min_conf_alone)
  "Unknown"    otherwise

The thresholds are calibrated on PUBLIC data only (train_public.py): a model
trained with 15 % of the public chemicals hidden must reject those hidden
chemicals, while naming the others.
"""
import numpy as np

UNKNOWN = "Unknown"
UNNAMED_PREFIX = "DTU organic #"


def is_unnamed(name):
    return str(name).startswith(UNNAMED_PREFIX)


def named_mask(top1, p1, sim, agree, rule):
    """Vectorised: True where the rule accepts top1 as the answer
    (top1 assumed to be a named chemical, not No signal)."""
    p1, sim, agree = np.asarray(p1), np.nan_to_num(np.asarray(sim, dtype=float)), np.asarray(agree)
    return (p1 >= rule["min_conf"]) & (sim >= rule["min_sim"]) & (agree | (p1 >= rule["min_conf_alone"]))


def decide(top1, p1, sim, agree, rule, no_signal):
    if no_signal is not None and top1 == no_signal:
        return no_signal
    if is_unnamed(top1):
        return UNKNOWN
    return top1 if bool(named_mask([top1], [p1], [sim], [agree], rule)[0]) else UNKNOWN


def calibrate(known, unseen, target_unseen=0.10):
    """Choose the rule on public validation data.

    known:  dict of arrays top1, true, p1, sim, agree  (held-out spectra of trained chemicals)
    unseen: dict of arrays top1, p1, sim, agree        (spectra of chemicals hidden in training)
    Maximises the share of known spectra named correctly, with at most
    `target_unseen` of the unseen spectra given a (necessarily wrong) name.
    """
    k_named_ok = ~np.array([is_unnamed(t) for t in known["top1"]])
    u_named_ok = ~np.array([is_unnamed(t) for t in unseen["top1"]])
    k_correct = np.asarray(known["top1"]) == np.asarray(known["true"])
    best, rows = None, []
    for mc in np.round(np.arange(0.05, 0.96, 0.05), 2):
        for ms in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6):
            for mca in sorted({mc, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.01}):
                if mca < mc:
                    continue
                rule = {"min_conf": float(mc), "min_sim": float(ms), "min_conf_alone": float(mca)}
                kn = named_mask(known["top1"], known["p1"], known["sim"], known["agree"], rule) & k_named_ok
                un = named_mask(unseen["top1"], unseen["p1"], unseen["sim"], unseen["agree"], rule) & u_named_ok
                r = {**rule, "known_correct": float(np.mean(kn & k_correct)),
                     "known_wrong": float(np.mean(kn & ~k_correct)), "unseen_named": float(np.mean(un))}
                rows.append(r)
                ok = r["unseen_named"] <= target_unseen
                key = (ok, r["known_correct"] if ok else -r["unseen_named"])
                if best is None or key > best[0]:
                    best = (key, r)
    return best[1], rows
