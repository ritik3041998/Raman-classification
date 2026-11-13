"""Build the end-to-end ONNX model: raw spectrum in, chemical name out.

Graph (all standard ONNX ops, opset 17):
  spec [N, 3594] float32
    -> Slice to the fingerprint window
    -> MatMul with the Savitzky-Golay 1st-derivative operator
    -> L2 normalise
    -> logistic regression (MatMul + Add + Softmax)          -> probabilities
    -> cosine similarity to the predicted class's centroid    -> similarity
    -> "Unknown" when similarity < that class's threshold    -> label, class_index
"""
import json

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

OPSET = 17


def build_onnx(shift, start, stop, sg_matrix, coef, intercept, classes, centroids,
               thresholds, path, info_path):
    n_points = len(shift)
    n_classes = len(classes)
    f32 = lambda a: np.asarray(a, dtype=np.float32)
    init = [
        numpy_helper.from_array(np.array([start], np.int64), "crop_start"),
        numpy_helper.from_array(np.array([stop], np.int64), "crop_stop"),
        numpy_helper.from_array(np.array([1], np.int64), "crop_axis"),
        numpy_helper.from_array(f32(sg_matrix), "sg_operator"),
        numpy_helper.from_array(f32([1e-12]), "eps"),
        numpy_helper.from_array(f32(coef.T), "coef"),
        numpy_helper.from_array(f32(intercept), "intercept"),
        numpy_helper.from_array(f32(centroids), "centroids"),
        numpy_helper.from_array(f32(thresholds), "thresholds"),
        numpy_helper.from_array(np.array([1], np.int64), "feature_axis"),
        helper.make_tensor("class_names", TensorProto.STRING, [n_classes],
                           [c.encode() for c in classes]),
        helper.make_tensor("unknown_name", TensorProto.STRING, [1], [b"Unknown"]),
        numpy_helper.from_array(np.array([-1], np.int64), "unknown_index"),
    ]

    nodes = [
        helper.make_node("Slice", ["spec", "crop_start", "crop_stop", "crop_axis"], ["crop"]),
        helper.make_node("MatMul", ["crop", "sg_operator"], ["deriv"]),
        helper.make_node("ReduceL2", ["deriv"], ["norm"], axes=[1], keepdims=1),
        helper.make_node("Max", ["norm", "eps"], ["norm_safe"]),
        helper.make_node("Div", ["deriv", "norm_safe"], ["feat"]),
        helper.make_node("MatMul", ["feat", "coef"], ["logits_raw"]),
        helper.make_node("Add", ["logits_raw", "intercept"], ["logits"]),
        helper.make_node("Softmax", ["logits"], ["probabilities"], axis=1),
        helper.make_node("ReduceMax", ["probabilities"], ["confidence"], axes=[1], keepdims=0),
        helper.make_node("ArgMax", ["probabilities"], ["best_index"], axis=1, keepdims=0),
        helper.make_node("Gather", ["class_names", "best_index"], ["best_label"], axis=0),
        helper.make_node("Gather", ["centroids", "best_index"], ["best_centroid"], axis=0),
        helper.make_node("Mul", ["feat", "best_centroid"], ["sim_terms"]),
        helper.make_node("ReduceSum", ["sim_terms", "feature_axis"], ["similarity"], keepdims=0),
        helper.make_node("Gather", ["thresholds", "best_index"], ["threshold"], axis=0),
        helper.make_node("Less", ["similarity", "threshold"], ["is_unknown"]),
        helper.make_node("Where", ["is_unknown", "unknown_name", "best_label"], ["label"]),
        helper.make_node("Where", ["is_unknown", "unknown_index", "best_index"], ["class_index"]),
    ]
    graph = helper.make_graph(
        nodes, "raman_classifier",
        [helper.make_tensor_value_info("spec", TensorProto.FLOAT, ["N", n_points])],
        [helper.make_tensor_value_info("label", TensorProto.STRING, ["N"]),
         helper.make_tensor_value_info("class_index", TensorProto.INT64, ["N"]),
         helper.make_tensor_value_info("confidence", TensorProto.FLOAT, ["N"]),
         helper.make_tensor_value_info("similarity", TensorProto.FLOAT, ["N"]),
         helper.make_tensor_value_info("probabilities", TensorProto.FLOAT, ["N", n_classes])],
        init)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)],
                              producer_name="raman_classification")
    model.ir_version = 8  # readable by ONNX Runtime 1.10+

    info = {
        "input_name": "spec",
        "input_shape": ["N", n_points],
        "input_description": "corrected intensity (sample - ambient), float32, "
                             "on the instrument's Raman shift axis",
        "n_points": n_points,
        "raman_shift_first": float(shift[0]),
        "raman_shift_last": float(shift[-1]),
        "classes": list(classes),
        "unknown_label": "Unknown",
        "unknown_class_index": -1,
        "similarity_thresholds": dict(zip(classes, map(float, thresholds))),
        "outputs": ["label", "class_index", "confidence", "similarity", "probabilities"],
    }
    for k, v in info.items():
        model.metadata_props.append(onnx.StringStringEntryProto(key=k, value=json.dumps(v)))
    onnx.checker.check_model(model)
    onnx.save(model, path)
    with open(info_path, "w") as f:
        json.dump(info, f, indent=2)
