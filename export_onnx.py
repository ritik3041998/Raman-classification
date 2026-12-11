"""Build the end-to-end ONNX model: raw spectrum in, chemical name out.

Graph (all standard ONNX ops, opset 17):
  spec [N, 3594] float32
    -> Slice to the model window (plus context for the background filter)
    -> MatMul with the background-removal + derivative operator, L2 normalise
    -> logistic regression (MatMul + Add + Softmax)               -> probabilities
    -> TopK(3)                                     -> top3_labels, top3_percent, top3_index
    -> noise estimate (MatMul with high-pass operator)             -> noise_fraction
    -> best cosine similarity to the predicted class's reference spectra,
       corrected for noise: sim / sqrt(1 - noise_fraction)         -> similarity
    -> "Unknown" when similarity < that class's threshold, the
       signal is too weak to confirm (noise_fraction > max), or the
       top probability is below min_confidence                     -> label, class_index
The last class is "No signal" (empty measurement). It is reported only when the
scan is mostly noise (noise_fraction > min_blank_noise); otherwise Unknown.
"""
import json

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

OPSET = 17
TOP_K = 3


def build_onnx(shift, start, stop, feat_op, noise_op, noise_ratio, coef, intercept, classes,
               no_signal_index, prototypes, prototype_class, thresholds, max_noise,
               min_blank_noise, min_confidence, path, info_path):
    """classes: all class names, model order; thresholds: one per class (ignored for
    no_signal_index); prototypes: [P, n_features] unit vectors, prototype_class: [P]."""
    n_points = len(shift)
    n_classes = len(classes)
    f32 = lambda a: np.asarray(a, dtype=np.float32)
    i64 = lambda a: np.asarray(a, dtype=np.int64)
    init = [
        numpy_helper.from_array(i64([start]), "crop_start"),
        numpy_helper.from_array(i64([stop]), "crop_stop"),
        numpy_helper.from_array(i64([1]), "crop_axis"),
        numpy_helper.from_array(f32(feat_op), "feature_operator"),
        numpy_helper.from_array(f32(noise_op), "noise_operator"),
        numpy_helper.from_array(f32([noise_ratio]), "noise_ratio"),
        numpy_helper.from_array(f32([1e-12]), "eps"),
        numpy_helper.from_array(f32([0.0]), "zero"),
        numpy_helper.from_array(f32([1.0]), "one"),
        numpy_helper.from_array(np.float32(0.0).reshape(()), "zero_scalar"),   # Clip bounds
        numpy_helper.from_array(np.float32(1.0).reshape(()), "one_scalar"),    # must be 0-d
        numpy_helper.from_array(np.float32(-1.0).reshape(()), "minus_one_scalar"),
        numpy_helper.from_array(f32([0.99]), "noise_cap"),
        numpy_helper.from_array(f32([100.0]), "hundred"),
        numpy_helper.from_array(f32([-2.0]), "no_match"),
        numpy_helper.from_array(f32([max_noise]), "max_noise"),
        numpy_helper.from_array(f32([min_blank_noise]), "min_blank_noise"),
        numpy_helper.from_array(f32([min_confidence]), "min_confidence"),
        numpy_helper.from_array(f32(coef.T), "coef"),
        numpy_helper.from_array(f32(intercept), "intercept"),
        numpy_helper.from_array(f32(np.asarray(prototypes).T), "prototypes_t"),
        numpy_helper.from_array(i64(prototype_class), "prototype_class"),
        numpy_helper.from_array(f32(thresholds), "thresholds"),
        numpy_helper.from_array(i64([no_signal_index]), "no_signal_index"),
        numpy_helper.from_array(i64([1]), "axis1"),
        numpy_helper.from_array(i64([TOP_K]), "top_k"),
        helper.make_tensor("class_names", TensorProto.STRING, [n_classes],
                           [c.encode() for c in classes]),
        helper.make_tensor("unknown_name", TensorProto.STRING, [1], [b"Unknown"]),
        numpy_helper.from_array(i64([-1]), "unknown_index"),
    ]

    node = helper.make_node
    nodes = [
        # features
        node("Slice", ["spec", "crop_start", "crop_stop", "crop_axis"], ["window"]),
        node("MatMul", ["window", "feature_operator"], ["deriv"]),
        node("ReduceL2", ["deriv"], ["norm"], axes=[1], keepdims=1),
        node("Max", ["norm", "eps"], ["norm_safe"]),
        node("Div", ["deriv", "norm_safe"], ["feat"]),
        # noise fraction = ratio * |window @ H|^2 / |deriv|^2, clipped to [0, 1]
        node("MatMul", ["window", "noise_operator"], ["residual"]),
        node("ReduceSumSquare", ["residual"], ["noise_energy"], axes=[1], keepdims=0),
        node("ReduceSumSquare", ["deriv"], ["signal_energy"], axes=[1], keepdims=0),
        node("Max", ["signal_energy", "eps"], ["signal_safe"]),
        node("Div", ["noise_energy", "signal_safe"], ["noise_rel"]),
        node("Mul", ["noise_rel", "noise_ratio"], ["noise_scaled"]),
        node("Clip", ["noise_scaled", "zero_scalar", "one_scalar"], ["noise_fraction"]),
        # classifier
        node("MatMul", ["feat", "coef"], ["logits_raw"]),
        node("Add", ["logits_raw", "intercept"], ["logits"]),
        node("Softmax", ["logits"], ["probabilities"], axis=1),
        node("ReduceMax", ["probabilities"], ["confidence"], axes=[1], keepdims=0),
        node("ArgMax", ["probabilities"], ["best_index"], axis=1, keepdims=0),
        node("Gather", ["class_names", "best_index"], ["best_label"], axis=0),
        # top 3
        node("TopK", ["probabilities", "top_k"], ["top3_prob", "top3_index"], axis=1,
             largest=1, sorted=1),
        node("Gather", ["class_names", "top3_index"], ["top3_labels"], axis=0),
        node("Mul", ["top3_prob", "hundred"], ["top3_percent"]),
        # best similarity among the predicted class's reference spectra
        node("MatMul", ["feat", "prototypes_t"], ["proto_sim"]),
        node("Unsqueeze", ["best_index", "axis1"], ["best_index_col"]),
        node("Equal", ["best_index_col", "prototype_class"], ["proto_mask"]),
        node("Where", ["proto_mask", "proto_sim", "no_match"], ["proto_sim_masked"]),
        node("ReduceMax", ["proto_sim_masked"], ["raw_similarity"], axes=[1], keepdims=0),
        # correct for noise: a clean copy of a noisy scan would match this much
        node("Min", ["noise_fraction", "noise_cap"], ["noise_capped"]),
        node("Sub", ["one", "noise_capped"], ["clean_share"]),
        node("Sqrt", ["clean_share"], ["clean_amp"]),
        node("Div", ["raw_similarity", "clean_amp"], ["corrected_similarity"]),
        # Unknown decision
        node("Gather", ["thresholds", "best_index"], ["threshold"], axis=0),
        node("Less", ["corrected_similarity", "threshold"], ["too_different"]),
        node("Greater", ["noise_fraction", "max_noise"], ["too_weak"]),
        node("Less", ["confidence", "min_confidence"], ["unsure"]),
        node("Or", ["too_different", "too_weak"], ["not_confirmed_shape"]),
        node("Or", ["not_confirmed_shape", "unsure"], ["not_confirmed"]),
        node("Equal", ["best_index", "no_signal_index"], ["is_no_signal"]),
        node("Not", ["is_no_signal"], ["is_chemical"]),
        node("And", ["not_confirmed", "is_chemical"], ["chemical_unknown"]),
        # "No signal" only if the scan really is mostly noise; a noise-like shape
        # with little noise (e.g. strong fluorescence ripple) is Unknown instead
        node("Greater", ["noise_fraction", "min_blank_noise"], ["mostly_noise"]),
        node("Not", ["mostly_noise"], ["not_mostly_noise"]),
        node("And", ["is_no_signal", "not_mostly_noise"], ["blank_unknown"]),
        node("Or", ["chemical_unknown", "blank_unknown"], ["is_unknown"]),
        node("Where", ["is_unknown", "unknown_name", "best_label"], ["label"]),
        node("Where", ["is_unknown", "unknown_index", "best_index"], ["class_index"]),
        # reported similarity: corrected, limited to [-1, 1]; 0 for "No signal"
        node("Clip", ["corrected_similarity", "minus_one_scalar", "one_scalar"],
             ["similarity_clipped"]),
        node("Where", ["is_no_signal", "zero", "similarity_clipped"], ["similarity"]),
    ]
    outputs = [
        ("label", TensorProto.STRING, ["N"]),
        ("class_index", TensorProto.INT64, ["N"]),
        ("confidence", TensorProto.FLOAT, ["N"]),
        ("similarity", TensorProto.FLOAT, ["N"]),
        ("probabilities", TensorProto.FLOAT, ["N", n_classes]),
        ("top3_labels", TensorProto.STRING, ["N", TOP_K]),
        ("top3_percent", TensorProto.FLOAT, ["N", TOP_K]),
        ("top3_index", TensorProto.INT64, ["N", TOP_K]),
        ("noise_fraction", TensorProto.FLOAT, ["N"]),
    ]
    graph = helper.make_graph(
        nodes, "raman_classifier",
        [helper.make_tensor_value_info("spec", TensorProto.FLOAT, ["N", n_points])],
        [helper.make_tensor_value_info(n, t, s) for n, t, s in outputs],
        init)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)],
                              producer_name="raman_classification")
    model.ir_version = 8  # readable by ONNX Runtime 1.10+

    chemicals = [c for i, c in enumerate(classes) if i != no_signal_index]
    info = {
        "input_name": "spec",
        "input_shape": ["N", n_points],
        "input_description": "corrected intensity (sample - ambient), float32, "
                             "on the instrument's Raman shift axis",
        "n_points": n_points,
        "raman_shift_first": float(shift[0]),
        "raman_shift_last": float(shift[-1]),
        "classes": list(classes),
        "no_signal_label": classes[no_signal_index],
        "no_signal_class_index": int(no_signal_index),
        "unknown_label": "Unknown",
        "unknown_class_index": -1,
        "similarity_thresholds": {c: float(thresholds[i]) for i, c in enumerate(classes)
                                  if c in chemicals},
        "max_noise_fraction": float(max_noise),
        "no_signal_min_noise_fraction": float(min_blank_noise),
        "min_confidence": float(min_confidence),
        "outputs": [n for n, _, _ in outputs],
    }
    for k, v in info.items():
        model.metadata_props.append(onnx.StringStringEntryProto(key=k, value=json.dumps(v)))
    onnx.checker.check_model(model)
    onnx.save(model, path)
    with open(info_path, "w") as f:
        json.dump(info, f, indent=2)
