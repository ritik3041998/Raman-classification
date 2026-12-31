"""Export the public-data model to ONNX: raw spectrum in, chemical name out.

    python export_public_onnx.py            # -> output/public_model.onnx (+ public_model_onnx_info.json), then checks it
    python export_public_onnx.py --no-check

Gives the same answers as public_predictor.py / predict_public.py for scans of
our instrument (input on its 3594-point Raman-shift axis, the same values as
intensity.csv). Running it needs only numpy + onnxruntime (no SciPy, no
scikit-learn): see predict_public_onnx.py.

Graph (standard ONNX ops, opset 17, IR 8 = ONNX Runtime 1.10+):
  spec [N, 3594] float32
   -> linear interpolation onto 480-1750 cm-1 in 2 cm-1 steps (636 points), float64
   -> ALS background removal (lambda 1e4, p 0.01, 10 rounds). Each round solves the
      banded system (W + lambda D'D) z = W y exactly with two Scan loops
      (LDL' factorisation + forward substitution, then back substitution)
   -> Savitzky-Golay 1st derivative (MatMul), 600-1750 cm-1, unit L2 norm, float32
   -> remove our holder-background direction, renormalise
   -> 3 networks (MatMul, Relu, MatMul, Softmax), averaged           -> probabilities
   -> library search: cosine similarity to the 32,330 public spectra, each over
      the part of the axis it covers; best spectrum per chemical (top 3)
   -> the rule of decision.py                                        -> label
"""
import argparse
import glob
import json
import os
import time

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from scipy.signal import savgol_filter

from common import ALS_ITER, AXIS
from decision import UNKNOWN, is_unnamed
from features import BASE_LAMBDA, FEAT_IDX, SG_ORDER, SG_WINDOW
from public_predictor import PublicRamanModel

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")
ONNX_PATH = os.path.join(OUT, "public_model.onnx")
INFO_PATH = os.path.join(OUT, "public_model_onnx_info.json")
RAW_DIR = os.environ.get("RAMAN_RAW_DIR", os.path.join(HERE, "..", "raw_data"))
ALS_P_BG = 0.01           # asymmetry used by features.remove_background
OPSET = 17
TOP = 3
D, F, I64, I32, B, S = (TensorProto.DOUBLE, TensorProto.FLOAT, TensorProto.INT64,
                        TensorProto.INT32, TensorProto.BOOL, TensorProto.STRING)
node = helper.make_node


def instrument_axis():
    """Raman-shift axis of our instrument (all sessions share it)."""
    for path in sorted(glob.glob(os.path.join(RAW_DIR, "*", "raman_shift.csv"))):
        with open(path, encoding="utf-8") as f:
            header = f.readline().strip().split(",")
            row = f.readline().strip().split(",")
        cols = [i for i, h in enumerate(header) if h.startswith("RamanShift")]
        if cols:
            return np.array([float(row[i]) for i in cols])
    raise SystemExit(f"no raman_shift.csv found in {RAW_DIR}")


def f32_at_least(t):
    """Smallest float32 >= t, so float32 'x >= t' gives the same result as in float64."""
    v = np.float32(t)
    return np.nextafter(v, np.float32(np.inf)) if float(v) < t else v


# ------------------------------------------------------------------ Scan bodies
def _prefixed(graph, prefix):
    """Give every name inside a Scan body a prefix (ONNX needs names unique with the outer graph)."""
    ren = lambda n: prefix + n if n else n
    for x in list(graph.input) + list(graph.output):
        x.name = ren(x.name)
    for nd in graph.node:
        nd.input[:] = [ren(n) for n in nd.input]
        nd.output[:] = [ren(n) for n in nd.output]
    return graph


def _forward_body():
    """One step of LDL' + forward substitution for a symmetric pentadiagonal matrix.
    states: d[i-1], d[i-2], l1[i-1], u[i-1], u[i-2]; inputs: diag a_i, rhs r_i,
    off-diagonals b_i = A[i,i-1], c_i = A[i,i-2]."""
    v = lambda n: helper.make_tensor_value_info(n, D, None)
    nodes = [
        node("Div", ["c", "dp2"], ["l2"]),
        node("Mul", ["c", "l1p"], ["cl"]), node("Sub", ["b", "cl"], ["bn"]),
        node("Div", ["bn", "dp1"], ["l1"]),
        node("Mul", ["l2", "c"], ["t1"]), node("Mul", ["l1", "l1"], ["t2"]),
        node("Mul", ["t2", "dp1"], ["t3"]), node("Sub", ["a", "t1"], ["d0"]),
        node("Sub", ["d0", "t3"], ["d"]),
        node("Mul", ["l1", "up1"], ["s1"]), node("Mul", ["l2", "up2"], ["s2"]),
        node("Sub", ["r", "s1"], ["u0"]), node("Sub", ["u0", "s2"], ["u"]),
    ]
    outs = [("d", "dp1_n"), ("dp1", "dp2_n"), ("l1", "l1p_n"), ("u", "up1_n"), ("up1", "up2_n"),
            ("d", "d_o"), ("l1", "l1_o"), ("l2", "l2_o"), ("u", "u_o")]
    nodes += [node("Identity", [a], [b]) for a, b in outs]
    return helper.make_graph(nodes, "als_forward",
                             [v(n) for n in ("dp1", "dp2", "l1p", "up1", "up2", "a", "r", "b", "c")],
                             [v(b) for _, b in outs])


def _backward_body():
    """One step of back substitution z_i = v_i - l1[i+1] z[i+1] - l2[i+2] z[i+2]."""
    v = lambda n: helper.make_tensor_value_info(n, D, None)
    nodes = [node("Mul", ["l1n", "z1"], ["p1"]), node("Mul", ["l2n", "z2"], ["p2"]),
             node("Sub", ["vv", "p1"], ["q"]), node("Sub", ["q", "p2"], ["z"])]
    outs = [("z", "z1_n"), ("z1", "z2_n"), ("z", "z_o")]
    nodes += [node("Identity", [a], [b]) for a, b in outs]
    return helper.make_graph(nodes, "als_backward", [v(n) for n in ("z1", "z2", "vv", "l1n", "l2n")],
                             [v(b) for _, b in outs])


# ------------------------------------------------------------------ export
def build(model_path=None, onnx_path=ONNX_PATH, info_path=INFO_PATH, verbose=True):
    m = PublicRamanModel(model_path) if model_path else PublicRamanModel()
    if m.nets is None:
        raise SystemExit("old model format: run  python model_file.py  first")
    shift = instrument_axis()
    if not (np.all(np.diff(shift) > 0) and shift[0] <= AXIS[0] and shift[-1] >= AXIS[-1]):
        raise SystemExit("instrument axis must be increasing and cover 480-1750 cm-1")
    n_pts, n_ax, n_cls = len(shift), len(AXIS), len(m.classes)
    lib = list(m.lib_classes)
    n_lib = len(lib)
    if lib != m.classes[:n_lib] or (m.no_signal and m.classes[-1] != m.no_signal):
        raise SystemExit("unexpected class order")
    init = []
    add = lambda name, arr: init.append(numpy_helper.from_array(np.asarray(arr), name)) or name
    nodes = []

    # --- interpolation onto AXIS, exactly as np.interp: slope * (x - xp[j]) + fp[j]
    j = np.clip(np.searchsorted(shift, AXIS, side="right") - 1, 0, n_pts - 2)
    add("j0", j.astype(np.int64)); add("j1", (j + 1).astype(np.int64))
    add("dx", (shift[j + 1] - shift[j]).astype(np.float64))
    add("tx", (AXIS - shift[j]).astype(np.float64))
    nodes += [
        node("Cast", ["spec"], ["x64"], to=D),
        node("Gather", ["x64", "j0"], ["f0"], axis=1), node("Gather", ["x64", "j1"], ["f1"], axis=1),
        node("Sub", ["f1", "f0"], ["df"]), node("Div", ["df", "dx"], ["slope"]),
        node("Mul", ["slope", "tx"], ["st"]), node("Add", ["st", "f0"], ["y"]),
    ]

    # --- ALS background: P = lambda D'D (pentadiagonal), 10 rounds of z = (W + P)^-1 W y
    d2 = np.diff(np.eye(n_ax), 2, axis=0)
    P = BASE_LAMBDA * (d2.T @ d2)
    bdiag = np.zeros(n_ax); bdiag[1:] = np.diag(P, -1)
    cdiag = np.zeros(n_ax); cdiag[2:] = np.diag(P, -2)
    add("p_diag", np.diag(P).copy()); add("p_off1", bdiag); add("p_off2", cdiag)
    add("als_p", np.array(ALS_P_BG)); add("als_1mp", np.array(1 - ALS_P_BG))
    add("zero_d", np.array(0.0)); add("one_d", np.array(1.0))
    add("idx0", np.array(0, dtype=np.int64)); add("ax1", np.array([1], dtype=np.int64))
    add("s1", np.array([1], dtype=np.int64)); add("s2", np.array([2], dtype=np.int64))
    add("send", np.array([n_ax], dtype=np.int64))
    nodes += [
        node("Gather", ["y", "idx0"], ["y_first"], axis=1),
        node("Mul", ["y_first", "zero_d"], ["zeros_n"]), node("Add", ["zeros_n", "one_d"], ["ones_n"]),
        node("Unsqueeze", ["zeros_n", "ax1"], ["zero_col"]),
        node("Mul", ["y", "zero_d"], ["y0"]), node("Add", ["y0", "one_d"], ["w_0"]),
    ]
    fwd, bwd = _prefixed(_forward_body(), "alsf_"), _prefixed(_backward_body(), "alsb_")
    for k in range(ALS_ITER):
        w, s = f"w_{k}", f"_{k}"
        nodes += [
            node("Add", [w, "p_diag"], ["a" + s]), node("Mul", [w, "y"], ["r" + s]),
            node("Scan", ["ones_n", "ones_n", "zeros_n", "zeros_n", "zeros_n",
                          "a" + s, "r" + s, "p_off1", "p_off2"],
                 [f"fs{i}{s}" for i in range(5)] + ["dd" + s, "l1" + s, "l2" + s, "u" + s],
                 body=fwd, num_scan_inputs=4, scan_input_axes=[1, 1, 0, 0],
                 scan_output_axes=[1, 1, 1, 1]),
            node("Div", ["u" + s, "dd" + s], ["v" + s]),
            node("Slice", ["l1" + s, "s1", "send", "ax1"], ["l1t" + s]),
            node("Concat", ["l1t" + s, "zero_col"], ["l1n" + s], axis=1),
            node("Slice", ["l2" + s, "s2", "send", "ax1"], ["l2t" + s]),
            node("Concat", ["l2t" + s, "zero_col", "zero_col"], ["l2n" + s], axis=1),
            node("Scan", ["zeros_n", "zeros_n", "v" + s, "l1n" + s, "l2n" + s],
                 ["bs0" + s, "bs1" + s, "z" + s],
                 body=bwd, num_scan_inputs=3, scan_input_axes=[1, 1, 1],
                 scan_input_directions=[1, 1, 1], scan_output_axes=[1], scan_output_directions=[1]),
            node("Greater", ["y", "z" + s], ["above" + s]),
            node("Where", ["above" + s, "als_p", "als_1mp"], [f"w_{k + 1}"]),
        ]
    nodes += [node("Sub", ["y", f"z_{ALS_ITER - 1}"], ["bg64"]),
              node("Cast", ["bg64"], ["bg32"], to=F)]       # remove_background returns float32

    # --- Savitzky-Golay derivative as a matrix (mode 'interp'), crop to 600-1750 cm-1.
    # features() zeroes EDGE points only next to an uncovered part of the axis; our
    # instrument covers all of 480-1750 cm-1, so nothing is zeroed here.
    T = savgol_filter(np.eye(n_ax), SG_WINDOW, SG_ORDER, deriv=1, axis=1)
    add("sg_op", T[:, FEAT_IDX].astype(np.float64))
    add("eps", np.array([1e-12], dtype=np.float32))
    nodes += [
        node("Cast", ["bg32"], ["bgd"], to=D), node("MatMul", ["bgd", "sg_op"], ["der64"]),
        node("Cast", ["der64"], ["der"], to=F),
        node("ReduceL2", ["der"], ["dn"], axes=[1], keepdims=1), node("Max", ["dn", "eps"], ["dn_s"]),
        node("Div", ["der", "dn_s"], ["feat0"]),
    ]
    if m.holder_template is not None:
        Th = np.atleast_2d(m.holder_template).astype(np.float32)
        add("holder_t", Th.T.copy()); add("holder", Th)
        nodes += [
            node("MatMul", ["feat0", "holder_t"], ["hp"]), node("MatMul", ["hp", "holder"], ["hv"]),
            node("Sub", ["feat0", "hv"], ["fh"]),
            node("ReduceL2", ["fh"], ["hn"], axes=[1], keepdims=1), node("Max", ["hn", "eps"], ["hn_s"]),
            node("Div", ["fh", "hn_s"], ["feat"]),
        ]
    else:
        nodes.append(node("Identity", ["feat0"], ["feat"]))

    # --- ensemble of networks
    probs = []
    for i, net in enumerate(m.nets):
        h = "feat"
        for k, (W, b) in enumerate(zip(net["coefs"], net["intercepts"])):
            add(f"W{i}_{k}", W.astype(np.float32)); add(f"b{i}_{k}", b.astype(np.float32))
            nodes += [node("MatMul", [h, f"W{i}_{k}"], [f"mm{i}_{k}"]),
                      node("Add", [f"mm{i}_{k}", f"b{i}_{k}"], [f"z{i}_{k}"])]
            h = f"z{i}_{k}"
            if k < len(net["coefs"]) - 1:
                if net["activation"] != "relu":
                    raise SystemExit(f"activation {net['activation']} not supported")
                nodes.append(node("Relu", [h], [f"h{i}_{k}"])); h = f"h{i}_{k}"
        if net["out_activation"] != "softmax":
            raise SystemExit("only softmax output supported")
        nodes.append(node("Softmax", [h], [f"p{i}"], axis=1)); probs.append(f"p{i}")
    add("n_nets", np.array([len(probs)], dtype=np.float32))
    add("top_k", np.array([TOP], dtype=np.int64))
    nodes += [node("Sum", probs, ["psum"]), node("Div", ["psum", "n_nets"], ["probabilities"]),
              node("TopK", ["probabilities", "top_k"], ["top3_prob", "top3_index"], axis=1,
                   largest=1, sorted=1)]

    # --- library search: S = F . R / sqrt(sum of F^2 over R's coverage)
    R16 = m.ref_X.astype(np.float16)          # exact: stored as float16 in the model file
    if not np.array_equal(R16.astype(np.float32), m.ref_X):
        raise SystemExit("reference spectra are not float16-exact")
    Mk = m.ref_M > 0
    first = Mk.argmax(1)
    last = Mk.shape[1] - 1 - Mk[:, ::-1].argmax(1)
    if not all(Mk[r].sum() == last[r] - first[r] + 1 for r in range(len(Mk))):
        raise SystemExit("reference coverage is not one continuous range")
    n_ref = len(R16)
    ref_class = np.searchsorted(m.lib_classes, m.ref_name)
    sizes = np.bincount(ref_class, minlength=n_lib)
    kmax = int(sizes.max())
    pad = np.full((n_cls, kmax), n_ref, dtype=np.int32)      # index n_ref = padding column
    for c in range(n_lib):
        pad[c, :sizes[c]] = np.arange(m.lib_start[c], m.lib_start[c] + sizes[c])
    k_lib = min(n_ref, int(np.sort(sizes)[-1] + np.sort(sizes)[-2] + 1))  # >= 3 chemicals
    add("ref_t16", R16.T.copy())
    add("cov_end", (last + 1).astype(np.int64)); add("cov_start", first.astype(np.int64))
    add("eps_d", np.array([1e-12], dtype=np.float32))
    add("pad_rows", pad); add("ref_class", ref_class.astype(np.int64))
    add("pad_value", np.array([[-2.0]], dtype=np.float32))
    add("k_lib", np.array([k_lib], dtype=np.int64))
    add("s0", np.array([0], dtype=np.int64)); add("e1", np.array([1], dtype=np.int64))
    add("zero_f", np.array([[0.0]], dtype=np.float32))
    nodes += [
        node("Cast", ["ref_t16"], ["ref_t"], to=F), node("MatMul", ["feat", "ref_t"], ["dot"]),
        node("Mul", ["feat", "feat"], ["f2"]), node("Cast", ["f2"], ["f2d"], to=D),
        node("CumSum", ["f2d", "e1"], ["csum"]),
        node("Slice", ["f2d", "s0", "e1", "ax1"], ["f2first"]),
        node("Mul", ["f2first", "zero_d"], ["zero_cold"]),
        node("Concat", ["zero_cold", "csum"], ["csum0"], axis=1),
        node("Gather", ["csum0", "cov_end"], ["ce"], axis=1),
        node("Gather", ["csum0", "cov_start"], ["cs"], axis=1),
        node("Sub", ["ce", "cs"], ["nsq_d"]), node("Cast", ["nsq_d"], ["nsq"], to=F),
        node("Max", ["nsq", "eps_d"], ["nsq_s"]), node("Sqrt", ["nsq_s"], ["nrm"]),
        node("Div", ["dot", "nrm"], ["sim_ref"]),
        # similarity of the model's top chemical: best of its reference spectra
        node("Slice", ["top3_index", "s0", "e1", "ax1"], ["top1_col"]),
        node("Squeeze", ["top1_col", "ax1"], ["top1"]),
        node("Gather", ["pad_rows", "top1"], ["rows"], axis=0),
        node("Slice", ["sim_ref", "s0", "e1", "ax1"], ["sim_first"]),
        node("Mul", ["sim_first", "zero_f"], ["zcol_f"]), node("Add", ["zcol_f", "pad_value"], ["padcol"]),
        node("Concat", ["sim_ref", "padcol"], ["sim_pad"], axis=1),
        node("GatherElements", ["sim_pad", "rows"], ["sim_rows"], axis=1),
        node("ReduceMax", ["sim_rows"], ["sim_top1"], axes=[1], keepdims=0),
        # library search top 3 chemicals: first 3 different chemicals among the best spectra
        node("TopK", ["sim_ref", "k_lib"], ["lv", "li"], axis=1, largest=1, sorted=1),
        node("Gather", ["ref_class", "li"], ["lc"], axis=0),
        node("Slice", ["lc", "s0", "e1", "ax1"], ["c1"]),
        node("Equal", ["lc", "c1"], ["eq1"]), node("Not", ["eq1"], ["ne1"]),
        node("Cast", ["ne1"], ["ne1i"], to=I32),
        node("ArgMax", ["ne1i"], ["pos2"], axis=1, keepdims=1),
        node("GatherElements", ["lc", "pos2"], ["c2"], axis=1),
        node("Equal", ["lc", "c2"], ["eq2"]), node("Not", ["eq2"], ["ne2"]),
        node("And", ["ne1", "ne2"], ["ne12"]), node("Cast", ["ne12"], ["ne12i"], to=I32),
        node("ArgMax", ["ne12i"], ["pos3"], axis=1, keepdims=1),
        node("GatherElements", ["lc", "pos3"], ["c3"], axis=1),
        node("Concat", ["c1", "c2", "c3"], ["library_top3_index"], axis=1),
        node("Slice", ["lv", "s0", "e1", "ax1"], ["v1"]),
        node("GatherElements", ["lv", "pos2"], ["v2"], axis=1),
        node("GatherElements", ["lv", "pos3"], ["v3"], axis=1),
        node("Concat", ["v1", "v2", "v3"], ["library_top3_similarity"], axis=1),
        node("Equal", ["library_top3_index", "top1_col"], ["agree3"]),
        node("Cast", ["agree3"], ["agree3i"], to=I32),
        node("ReduceMax", ["agree3i"], ["agree_i"], axes=[1], keepdims=0),
        node("Cast", ["agree_i"], ["library_agrees"], to=B),
    ]

    # --- decision rule (decision.py), thresholds as the smallest float32 >= the float64 value
    rule = m.rule
    add("min_conf", np.array([f32_at_least(rule["min_conf"])], dtype=np.float32))
    add("min_sim", np.array([f32_at_least(rule["min_sim"])], dtype=np.float32))
    add("min_conf_alone", np.array([f32_at_least(rule["min_conf_alone"])], dtype=np.float32))
    add("unnamed", np.array([is_unnamed(c) for c in m.classes], dtype=bool))
    ns_index = n_cls - 1 if m.no_signal else -2
    add("ns_index", np.array([ns_index], dtype=np.int64))
    add("unknown_index", np.array([-1], dtype=np.int64))
    add("nan_f", np.array([np.nan], dtype=np.float32))
    add("hundred", np.array([100.0], dtype=np.float32))
    init += [helper.make_tensor("class_names", S, [n_cls], [c.encode("utf-8") for c in m.classes]),
             helper.make_tensor("unknown_name", S, [1], [UNKNOWN.encode()])]
    nodes += [
        node("Slice", ["top3_prob", "s0", "e1", "ax1"], ["conf_col"]),
        node("Squeeze", ["conf_col", "ax1"], ["confidence"]),
        node("GreaterOrEqual", ["confidence", "min_conf"], ["ok_conf"]),
        node("GreaterOrEqual", ["sim_top1", "min_sim"], ["ok_sim"]),
        node("GreaterOrEqual", ["confidence", "min_conf_alone"], ["ok_alone"]),
        node("Or", ["library_agrees", "ok_alone"], ["ok_support"]),
        node("And", ["ok_conf", "ok_sim"], ["ok_cs"]), node("And", ["ok_cs", "ok_support"], ["accepted"]),
        node("Gather", ["unnamed", "top1"], ["top_unnamed"], axis=0),
        node("Not", ["accepted"], ["rejected"]), node("Or", ["rejected", "top_unnamed"], ["unk0"]),
        node("Equal", ["top1", "ns_index"], ["is_no_signal"]), node("Not", ["is_no_signal"], ["is_chem"]),
        node("And", ["unk0", "is_chem"], ["is_unknown"]),
        node("Gather", ["class_names", "top1"], ["model_top1"], axis=0),
        node("Where", ["is_unknown", "unknown_name", "model_top1"], ["label"]),
        node("Where", ["is_unknown", "unknown_index", "top1"], ["class_index"]),
        node("Where", ["is_no_signal", "nan_f", "sim_top1"], ["similarity"]),
        node("Gather", ["class_names", "top3_index"], ["top3_labels"], axis=0),
        node("Mul", ["top3_prob", "hundred"], ["top3_percent"]),
        node("Gather", ["class_names", "library_top3_index"], ["library_top3_labels"], axis=0),
    ]
    outputs = [
        ("label", S, ["N"]), ("class_index", I64, ["N"]), ("model_top1", S, ["N"]),
        ("confidence", F, ["N"]), ("similarity", F, ["N"]), ("library_agrees", B, ["N"]),
        ("top3_labels", S, ["N", TOP]), ("top3_percent", F, ["N", TOP]), ("top3_index", I64, ["N", TOP]),
        ("library_top3_labels", S, ["N", TOP]), ("library_top3_similarity", F, ["N", TOP]),
        ("probabilities", F, ["N", n_cls]),
    ]
    graph = helper.make_graph(nodes, "public_raman_classifier",
                              [helper.make_tensor_value_info("spec", F, ["N", n_pts])],
                              [helper.make_tensor_value_info(n, t, s) for n, t, s in outputs], init)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)],
                              producer_name="raman_classification public_model")
    model.ir_version = 8   # readable by ONNX Runtime 1.10+
    info = {
        "input_name": "spec", "input_shape": ["N", n_pts],
        "input_description": "intensity on our instrument's Raman-shift axis, float32 "
                             "(the Intensity_1..Intensity_3594 values of intensity.csv)",
        "n_points": n_pts, "raman_shift_first": float(shift[0]), "raman_shift_last": float(shift[-1]),
        "n_classes": n_cls, "no_signal_label": m.no_signal, "no_signal_class_index": int(ns_index),
        "unknown_label": UNKNOWN, "unknown_class_index": -1,
        "rule": {k: float(v) for k, v in rule.items()},
        "unnamed_prefix": "DTU organic #",
        "n_reference_spectra": int(n_ref), "n_networks": len(m.nets),
        "outputs": {n: s for n, _, s in outputs},
        "notes": "similarity is NaN for 'No signal'. class_index -1 = Unknown. "
                 "Class names: output/training_chemicals.csv or the class_names metadata.",
    }
    for k, val in info.items():
        model.metadata_props.append(onnx.StringStringEntryProto(key=k, value=json.dumps(val)))
    model.metadata_props.append(onnx.StringStringEntryProto(key="class_names", value=json.dumps(m.classes)))
    onnx.checker.check_model(model)
    onnx.save(model, onnx_path)
    with open(info_path, "w", encoding="utf-8") as f:
        json.dump({**info, "classes": m.classes}, f, indent=1, ensure_ascii=False)
    if verbose:
        print(f"Saved {onnx_path} ({os.path.getsize(onnx_path) / 1e6:.0f} MB) and {info_path}")
    return m, shift


# ------------------------------------------------------------------ check
def check(m, shift, onnx_path=ONNX_PATH):
    """Compare the ONNX model with the Python predictor on every scan in raw_data/."""
    import onnxruntime as ort
    import pandas as pd
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    tot = same = 0
    worst_conf = worst_sim = 0.0
    diffs = []
    t_onnx = t_py = 0.0
    for path in sorted(glob.glob(os.path.join(RAW_DIR, "*", "intensity.csv"))):
        X = pd.read_csv(path)
        cols = [c for c in X.columns if c.startswith("Intensity_")]
        if len(cols) != len(shift):
            continue
        X32 = X[cols].to_numpy(np.float32)
        t = time.time()
        o = dict(zip([x.name for x in sess.get_outputs()], sess.run(None, {"spec": X32})))
        t_onnx += time.time() - t
        t = time.time()
        py = m.predict(X32.astype(np.float64), shift)
        t_py += time.time() - t
        for i, r in enumerate(py):
            a = (r["label"], r["model_top1"], [x[0] for x in r["top"]], [x[0] for x in r["library_top"]],
                 r["library_agrees"])
            b = (str(o["label"][i]), str(o["model_top1"][i]), [str(x) for x in o["top3_labels"][i]],
                 [str(x) for x in o["library_top3_labels"][i]], bool(o["library_agrees"][i]))
            tot += 1
            if a == b:
                same += 1
            else:
                diffs.append((os.path.basename(os.path.dirname(path)), i, a, b))
            worst_conf = max(worst_conf, abs(r["confidence"] - float(o["confidence"][i])))
            if r["similarity"] is not None:
                worst_sim = max(worst_sim, abs(r["similarity"] - float(o["similarity"][i])))
    print(f"ONNX vs Python on {tot} scans: same answer, top 3 and library top 3 for {same} "
          f"({100 * same / max(tot, 1):.1f} %); largest difference: confidence {worst_conf:.4f}, "
          f"similarity {worst_sim:.4f} (Python values are rounded to 4 decimals)")
    print(f"time: ONNX {t_onnx:.1f} s, Python {t_py:.1f} s")
    for d in diffs[:10]:
        print("  differs:", d)
    return same == tot


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-check", action="store_true", help="do not compare with the Python model")
    args = ap.parse_args()
    model, axis = build()
    if not args.no_check:
        ok = check(model, axis)
        print("PASS" if ok else "DIFFERENCES FOUND (see above)")
