#!/usr/bin/env python3
"""conform_ops.py — check individual ONNX operators against ONNX Runtime.

test_onnx_exec checks our CPU and GPU kernels against each other and hand
computed values; this is the external reference for the tricky operator
semantics: axes, broadcasting, negative indices and steps, quantization
boundaries, conv padding/dilation. Each case builds a small single-op graph
from fixed initializers, dumps the ORT result with onnx_dump.py and runs the
same graph through our interpreter with onnx_run.

    conform_ops.py [NAME ...] [--tol 1e-4] [--keep]

Without arguments all cases run. ONNX Runtime and the onnx helper package are
test-only dependencies; without them the script reports a skip and exits 0.
"""
import argparse
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DUMP = os.path.join(ROOT, "tools", "onnx_dump.py")
RUN = os.path.join(ROOT, "tools", "onnx_run")


def have_ort():
    try:
        import numpy  # noqa: F401
        import onnx  # noqa: F401
        import onnxruntime  # noqa: F401
        return True
    except ImportError:
        return False


def build_cases(h, np, rng):
    """Return {name: (nodes, initializers, outputs)} for the op suite."""
    F = h.TensorProto.FLOAT
    I64 = h.TensorProto.INT64
    I32 = h.TensorProto.INT32
    U8 = h.TensorProto.UINT8
    I8 = h.TensorProto.INT8
    B = h.TensorProto.BOOL
    cases = {}

    from onnx import numpy_helper

    def init(name, arr):
        return numpy_helper.from_array(arr, name)

    def add(name, nodes, inits, outs):
        cases[name] = (nodes, [init(k, v) for k, v in inits.items()], outs)

    x3 = rng.standard_normal((2, 4, 3)).astype(np.float32)
    add("softmax_axis1", [h.make_node("Softmax", ["x"], ["y"], axis=1)],
        {"x": x3}, ["y"])
    add("logsoftmax_neg_axis", [h.make_node("LogSoftmax", ["x"], ["y"], axis=-1)],
        {"x": x3}, ["y"])
    add("softmax_scalar", [h.make_node("Softmax", ["x"], ["y"], axis=-1)],
        {"x": np.array([1.5, -0.5, 2.0], dtype=np.float32)}, ["y"])

    x4 = rng.standard_normal((2, 3, 4, 5)).astype(np.float32)
    add("reduce_mean_axes", [h.make_node("ReduceMean", ["x"], ["y"],
                                         axes=[1, 3], keepdims=0)],
        {"x": x4}, ["y"])
    add("reduce_sum_axes_input", [h.make_node("ReduceSum", ["x", "axes"], ["y"],
                                              keepdims=1)],
        {"x": x4, "axes": np.array([-1, 0], dtype=np.int64)}, ["y"])
    add("reduce_max_neg_axes", [h.make_node("ReduceMax", ["x"], ["y"],
                                            axes=[-2], keepdims=0)],
        {"x": x4}, ["y"])
    add("reduce_min_default", [h.make_node("ReduceMin", ["x"], ["y"])],
        {"x": x4}, ["y"])
    add("reduce_l2_neg", [h.make_node("ReduceL2", ["x"], ["y"],
                                      axes=[-1], keepdims=0)],
        {"x": x4}, ["y"])

    xs = np.arange(5 * 6, dtype=np.float32).reshape(5, 6)
    add("slice_neg_steps", [h.make_node(
        "Slice", ["x", "starts", "ends", "axes", "steps"], ["y"])],
        {"x": xs,
         "starts": np.array([-2, 4], dtype=np.int64),
         "ends": np.array([-6, 0], dtype=np.int64),
         "axes": np.array([0, 1], dtype=np.int64),
         "steps": np.array([-2, -2], dtype=np.int64)}, ["y"])
    add("slice_clamp", [h.make_node(
        "Slice", ["x", "starts", "ends"], ["y"])],
        {"x": xs,
         "starts": np.array([3, 0], dtype=np.int64),
         "ends": np.array([99, 99], dtype=np.int64)}, ["y"])

    data = np.arange(2 * 3 * 2, dtype=np.float32).reshape(2, 3, 2)
    idx = np.array([[2, 1], [0, 2]], dtype=np.int64)
    add("gather_neg_axis", [h.make_node("Gather", ["x", "i"], ["y"], axis=-2)],
        {"x": data, "i": idx}, ["y"])
    add("gather_elements_axis1", [h.make_node("GatherElements", ["x", "i"],
                                              ["y"], axis=1)],
        {"x": np.arange(2 * 4, dtype=np.float32).reshape(2, 4),
         "i": np.array([[3, 0, 1], [2, 2, 0]], dtype=np.int64)}, ["y"])
    add("gather_nd", [h.make_node("GatherND", ["x", "i"], ["y"])],
        {"x": np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4),
         "i": np.array([[0, 1], [1, 2]], dtype=np.int64)}, ["y"])

    add("scatter_nd_axis0", [h.make_node("ScatterND", ["x", "i", "u"], ["y"])],
        {"x": np.zeros((3, 4), dtype=np.float32),
         "i": np.array([[1], [0]], dtype=np.int64),
         "u": np.array([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=np.float32)}, ["y"])
    add("scatter_nd_add", [h.make_node("ScatterND", ["x", "i", "u"], ["y"],
                                       reduction="add")],
        {"x": np.ones((3, 2), dtype=np.float32),
         "i": np.array([[1], [1]], dtype=np.int64),
         "u": np.array([[1, 2], [3, 4]], dtype=np.float32)}, ["y"])

    add("concat_neg_axis", [h.make_node("Concat", ["a", "b"], ["y"], axis=-2)],
        {"a": np.ones((2, 3, 2), dtype=np.float32),
         "b": np.full((2, 1, 2), 2.0, dtype=np.float32)}, ["y"])
    add("split_sizes", [h.make_node("Split", ["x", "sizes"], ["a", "b"],
                                    axis=-1)],
        {"x": np.arange(2 * 5, dtype=np.float32).reshape(2, 5),
         "sizes": np.array([2, 3], dtype=np.int64)}, ["a", "b"])
    add("pad_const", [h.make_node("Pad", ["x", "pads", "val"], ["y"],
                                  mode="constant")],
        {"x": np.arange(6, dtype=np.float32).reshape(2, 3),
         "pads": np.array([1, 2, 0, 1], dtype=np.int64),
         "val": np.array(7.5, dtype=np.float32)}, ["y"])
    add("transpose_default", [h.make_node("Transpose", ["x"], ["y"])],
        {"x": np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)}, ["y"])
    add("transpose_perm", [h.make_node("Transpose", ["x"], ["y"], perm=[2, 0, 1])],
        {"x": np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)}, ["y"])
    add("reshape_infer", [h.make_node("Reshape", ["x", "s"], ["y"])],
        {"x": np.arange(24, dtype=np.float32).reshape(2, 3, 4),
         "s": np.array([0, -1], dtype=np.int64)}, ["y"])
    add("reshape_zero_copy", [h.make_node("Reshape", ["x", "s"], ["y"])],
        {"x": np.arange(24, dtype=np.float32).reshape(2, 3, 4),
         "s": np.array([0, 3, 2, 2], dtype=np.int64)}, ["y"])
    add("squeeze_axes", [h.make_node("Squeeze", ["x", "ax"], ["y"])],
        {"x": np.ones((1, 3, 1, 2), dtype=np.float32),
         "ax": np.array([0, -2], dtype=np.int64)}, ["y"])
    add("unsqueeze_axes", [h.make_node("Unsqueeze", ["x", "ax"], ["y"])],
        {"x": np.arange(6, dtype=np.float32).reshape(2, 3),
         "ax": np.array([0, 2], dtype=np.int64)}, ["y"])
    add("expand_broadcast", [h.make_node("Expand", ["x", "s"], ["y"])],
        {"x": np.arange(3, dtype=np.float32).reshape(1, 3),
         "s": np.array([2, 4, 3], dtype=np.int64)}, ["y"])
    add("clip_minmax", [h.make_node("Clip", ["x", "lo", "hi"], ["y"])],
        {"x": np.array([-2.0, -0.5, 0.25, 3.0], dtype=np.float32),
         "lo": np.array(0.0, dtype=np.float32),
         "hi": np.array(1.5, dtype=np.float32)}, ["y"])

    # Conv / ConvTranspose with stride, dilation, asymmetric pads and groups.
    add("conv1d_group_dil", [h.make_node(
        "Conv", ["x", "w", "b"], ["y"], strides=[2], pads=[1, 2],
        dilations=[2], group=2, kernel_shape=[3])],
        {"x": rng.standard_normal((1, 4, 9)).astype(np.float32),
         "w": rng.standard_normal((6, 2, 3)).astype(np.float32),
         "b": rng.standard_normal((6,)).astype(np.float32)}, ["y"])
    add("convtranspose1d", [h.make_node(
        "ConvTranspose", ["x", "w", "b"], ["y"], strides=[2], pads=[1, 2],
        output_padding=[1], group=1, kernel_shape=[4])],
        {"x": rng.standard_normal((1, 3, 5)).astype(np.float32),
         "w": rng.standard_normal((3, 2, 4)).astype(np.float32),
         "b": rng.standard_normal((2,)).astype(np.float32)}, ["y"])
    add("matmul_batch_broadcast", [h.make_node("MatMul", ["a", "b"], ["y"])],
        {"a": rng.standard_normal((2, 1, 3, 4)).astype(np.float32),
         "b": rng.standard_normal((1, 2, 4, 5)).astype(np.float32)}, ["y"])
    add("matmulinteger_u8_s8", [h.make_node(
        "MatMulInteger", ["a", "b", "za", "zb"], ["y"])],
        {"a": rng.integers(0, 256, (4, 6), dtype=np.uint8),
         "b": rng.integers(-128, 128, (6, 5), dtype=np.int8),
         "za": np.array(123, dtype=np.uint8),
         "zb": np.array([-7, 3, 0, 11, -20], dtype=np.int8)}, ["y"])
    add("dynamic_quantize", [h.make_node(
        "DynamicQuantizeLinear", ["x"], ["y", "scale", "zp"])],
        {"x": np.array([-3.0, 0.0, 0.1, 0.12, 0.25, 8.0],
                       dtype=np.float32)}, ["y", "scale", "zp"])
    add("layernorm_axis1", [h.make_node(
        "LayerNormalization", ["x", "s", "b"], ["y"],
        axis=1, epsilon=1e-5)],
        {"x": rng.standard_normal((2, 4, 3)).astype(np.float32),
         "s": rng.standard_normal((4, 3)).astype(np.float32),
         "b": rng.standard_normal((4, 3)).astype(np.float32)}, ["y"])
    add("cast_to_i64", [h.make_node("Cast", ["x"], ["y"], to=I64)],
        {"x": np.array([-2.9, -0.1, 0.9, 3.5], dtype=np.float32)}, ["y"])
    add("cast_to_bool", [h.make_node("Cast", ["x"], ["y"], to=B)],
        {"x": np.array([0.0, 2.0, -1.0], dtype=np.float32)}, ["y"])

    cond = np.array([[1, 0, 1], [0, 1, 0]], dtype=bool)
    add("where_broadcast", [h.make_node("Where", ["c", "a", "b"], ["y"])],
        {"c": cond,
         "a": np.array([10.0, 20.0, 30.0], dtype=np.float32),
         "b": np.array(5.0, dtype=np.float32)}, ["y"])
    add("compare_mixed", [h.make_node("GreaterOrEqual", ["a", "b"], ["y"])],
        {"a": np.array([1.0, 2.0, 3.0], dtype=np.float32),
         "b": np.array([1.0, 2.5, 2.0], dtype=np.float32)}, ["y"])
    add("logical_and", [h.make_node("And", ["a", "b"], ["y"])],
        {"a": cond, "b": np.array([1, 1, 0], dtype=bool)}, ["y"])
    add("pow_broadcast", [h.make_node("Pow", ["a", "b"], ["y"])],
        {"a": np.array([1.0, 2.0, 3.0], dtype=np.float32),
         "b": np.array([[2.0], [3.0]], dtype=np.float32)}, ["y"])

    add("cumsum_reverse_exclusive", [h.make_node(
        "CumSum", ["x", "axis"], ["y"], exclusive=1, reverse=1)],
        {"x": np.arange(6, dtype=np.float32).reshape(2, 3),
         "axis": np.array(1, dtype=np.int32)}, ["y"])
    add("nonzero_2d", [h.make_node("NonZero", ["x"], ["y"])],
        {"x": np.array([[0.0, 2.0], [-1.0, 0.0]], dtype=np.float32)}, ["y"])
    add("constant_of_shape", [h.make_node(
        "ConstantOfShape", ["s"], ["y"], value=numpy_helper.from_array(
            np.array([3.25], dtype=np.float32)))],
        {"s": np.array([2, 3], dtype=np.int64)}, ["y"])
    add("range_int", [h.make_node("Range", ["start", "limit", "delta"], ["y"])],
        {"start": np.array(5, dtype=np.int64),
         "limit": np.array(-5, dtype=np.int64),
         "delta": np.array(-3, dtype=np.int64)}, ["y"])
    add("erf_softplus", [
        h.make_node("Erf", ["x"], ["e"]),
        h.make_node("Softplus", ["x"], ["s"])],
        {"x": np.array([-2.0, -0.5, 0.0, 0.5, 2.0], dtype=np.float32)},
        ["e", "s"])
    add("leaky_relu", [h.make_node("LeakyRelu", ["x"], ["y"], alpha=0.2)],
        {"x": np.array([-2.0, 0.0, 3.0], dtype=np.float32)}, ["y"])
    add("equal_int64", [h.make_node("Equal", ["a", "b"], ["y"])],
        {"a": np.array([1, 2, 3], dtype=np.int64),
         "b": np.array([1, 5, 3], dtype=np.int64)}, ["y"])

    # --- broader operator coverage -----------------------------------------
    # Arithmetic broadcasting and integer dtypes.
    xa = rng.standard_normal((2, 3, 1)).astype(np.float32)
    xb = np.array([0.5, -1.25, 2.0, 3.5], dtype=np.float32)
    add("ew_broadcast_f32", [
        h.make_node("Add", ["a", "b"], ["add"]),
        h.make_node("Sub", ["a", "b"], ["sub"]),
        h.make_node("Mul", ["a", "b"], ["mul"]),
        h.make_node("Div", ["a", "b"], ["div"])],
        {"a": xa, "b": xb}, ["add", "sub", "mul", "div"])
    ia = np.arange(-6, 6, dtype=np.int32).reshape(3, 4)
    ib = np.array([1, 2, 3, 4], dtype=np.int32)
    add("ew_int32", [
        h.make_node("Add", ["a", "b"], ["add"]),
        h.make_node("Sub", ["a", "b"], ["sub"]),
        h.make_node("Mul", ["a", "b"], ["mul"]),
        h.make_node("Div", ["a", "b"], ["div"])],
        {"a": ia, "b": ib}, ["add", "sub", "mul", "div"])
    ca = np.array([1.0, 2.0, 3.0, 2.0], dtype=np.float32)
    cb = np.array([1.0, 2.5, 2.0, 2.0], dtype=np.float32)
    add("compare_ops", [
        h.make_node("Less", ["a", "b"], ["lt"]),
        h.make_node("LessOrEqual", ["a", "b"], ["le"]),
        h.make_node("Greater", ["a", "b"], ["gt"])],
        {"a": ca, "b": cb}, ["lt", "le", "gt"])
    add("logical_or", [h.make_node("Or", ["a", "b"], ["y"])],
        {"a": cond, "b": np.array([0, 0, 1], dtype=bool)}, ["y"])

    # Unary kernels not covered by the model graphs.
    xu = np.array([0.25, 1.0, 2.5, 4.0], dtype=np.float32)
    add("unary_float", [
        h.make_node("Sqrt", ["x"], ["sqrt"]),
        h.make_node("Reciprocal", ["x"], ["recip"]),
        h.make_node("Sigmoid", ["x"], ["sigmoid"]),
        h.make_node("Tanh", ["x"], ["tanh"]),
        h.make_node("Exp", ["x"], ["exp"]),
        h.make_node("Neg", ["x"], ["neg"]),
        h.make_node("Ceil", ["x"], ["ceil"]),
        h.make_node("Relu", ["x"], ["relu"])],
        {"x": xu}, ["sqrt", "recip", "sigmoid", "tanh", "exp", "neg",
                     "ceil", "relu"])
    add("isnan_values", [h.make_node("IsNaN", ["x"], ["y"])],
        {"x": np.array([0.0, np.nan, np.inf, -np.inf], dtype=np.float32)},
        ["y"])
    add("not_bool", [h.make_node("Not", ["x"], ["y"])],
        {"x": np.array([1, 0, 1], dtype=bool)}, ["y"])

    # Reductions on integer data and with omitted axes attributes.
    xi = np.array([[1, -2, 3], [4, 5, -6]], dtype=np.int64)
    add("reduce_sum_i64", [h.make_node("ReduceSum", ["x", "axes"], ["y"],
                                       keepdims=0)],
        {"x": xi, "axes": np.array([1], dtype=np.int64)}, ["y"])
    add("reduce_mean_default", [h.make_node("ReduceMean", ["x"], ["y"],
                                           keepdims=0)],
        {"x": x4}, ["y"])

    # Shape / movement edge cases.
    add("shape_slice", [h.make_node("Shape", ["x"], ["y"], start=1, end=-1)],
        {"x": np.zeros((2, 3, 4, 5), dtype=np.float32)}, ["y"])
    add("squeeze_default", [h.make_node("Squeeze", ["x"], ["y"])],
        {"x": np.arange(6, dtype=np.float32).reshape(1, 3, 1, 2)}, ["y"])
    add("concat_axis0", [h.make_node("Concat", ["a", "b"], ["y"], axis=0)],
        {"a": np.ones((1, 3), dtype=np.float32),
         "b": np.full((2, 3), 2.0, dtype=np.float32)}, ["y"])
    add("gather_scalar_index", [h.make_node("Gather", ["x", "i"], ["y"],
                                            axis=0)],
        {"x": np.arange(6, dtype=np.float32).reshape(3, 2),
         "i": np.array(1, dtype=np.int64)}, ["y"])
    add("gather_elements_neg", [h.make_node("GatherElements", ["x", "i"],
                                            ["y"], axis=-1)],
        {"x": np.arange(2 * 4, dtype=np.float32).reshape(2, 4),
         "i": np.array([[-1, 0], [1, -2]], dtype=np.int64)}, ["y"])
    add("gather_nd_neg", [h.make_node("GatherND", ["x", "i"], ["y"])],
        {"x": np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4),
         "i": np.array([[-1, -2]], dtype=np.int64)}, ["y"])
    add("slice_positive_step", [h.make_node(
        "Slice", ["x", "starts", "ends", "axes", "steps"], ["y"])],
        {"x": np.arange(5 * 6, dtype=np.float32).reshape(5, 6),
         "starts": np.array([0, 1], dtype=np.int64),
         "ends": np.array([5, 6], dtype=np.int64),
         "axes": np.array([0, 1], dtype=np.int64),
         "steps": np.array([2, 1], dtype=np.int64)}, ["y"])
    add("split_equal", [h.make_node("Split", ["x"], ["a", "b"], axis=-1)],
        {"x": np.arange(8, dtype=np.float32).reshape(2, 4)}, ["a", "b"])
    add("pad_zero_default", [h.make_node("Pad", ["x", "pads"], ["y"],
                                         mode="constant")],
        {"x": np.arange(6, dtype=np.float32).reshape(2, 3),
         "pads": np.array([0, 1, 1, 0], dtype=np.int64)}, ["y"])
    add("expand_scalar", [h.make_node("Expand", ["x", "s"], ["y"])],
        {"x": np.array(2.5, dtype=np.float32),
         "s": np.array([2, 3], dtype=np.int64)}, ["y"])
    add("range_float", [h.make_node("Range", ["start", "limit", "delta"],
                                    ["y"])],
        {"start": np.array(0.5, dtype=np.float32),
         "limit": np.array(2.0, dtype=np.float32),
         "delta": np.array(0.5, dtype=np.float32)}, ["y"])
    add("range_int64_large", [h.make_node("Range", ["start", "limit", "delta"],
                                          ["y"])],
        {"start": np.array(1 << 60, dtype=np.int64),
         "limit": np.array((1 << 60) + 3, dtype=np.int64),
         "delta": np.array(1, dtype=np.int64)}, ["y"])
    add("range_int32", [h.make_node("Range", ["start", "limit", "delta"],
                                    ["y"])],
        {"start": np.array(7, dtype=np.int32),
         "limit": np.array(-2, dtype=np.int32),
         "delta": np.array(-2, dtype=np.int32)}, ["y"])
    add("clip_int32", [h.make_node("Clip", ["x", "lo", "hi"], ["y"])],
        {"x": np.array([-5, 0, 7, 12], dtype=np.int32),
         "lo": np.array(-2, dtype=np.int32),
         "hi": np.array(8, dtype=np.int32)}, ["y"])

    # Mod integer/float, including negative operands and fmod.
    ma = np.array([-7, -7, 7, 7], dtype=np.int32)
    mb = np.array([3, -3, 3, -3], dtype=np.int32)
    add("mod_int32_floor", [h.make_node("Mod", ["a", "b"], ["y"], fmod=0)],
        {"a": ma, "b": mb}, ["y"])
    add("mod_int32_fmod", [h.make_node("Mod", ["a", "b"], ["y"], fmod=1)],
        {"a": ma, "b": mb}, ["y"])
    mfa = np.array([-5.5, 5.5, -5.5, 5.5], dtype=np.float32)
    mfb = np.array([2.0, 2.0, -2.0, -2.0], dtype=np.float32)
    add("mod_float_fmod", [h.make_node("Mod", ["a", "b"], ["y"], fmod=1)],
        {"a": mfa, "b": mfb}, ["y"])

    # Cast matrix: float to int/uint/bool, bool to float, i64 to i32.
    add("cast_float_targets", [
        h.make_node("Cast", ["x"], ["to_i32"], to=I32),
        h.make_node("Cast", ["x"], ["to_u8"], to=U8),
        h.make_node("Cast", ["x"], ["to_i8"], to=I8),
        h.make_node("Cast", ["x"], ["to_bool"], to=B)],
        {"x": np.array([0.0, 1.9, 2.1], dtype=np.float32)},
        ["to_i32", "to_u8", "to_i8", "to_bool"])
    add("cast_bool_float", [h.make_node("Cast", ["x"], ["y"], to=F)],
        {"x": np.array([True, False, True], dtype=bool)}, ["y"])
    add("cast_i64_i32", [h.make_node("Cast", ["x"], ["y"], to=I32)],
        {"x": np.array([-3, 0, 7], dtype=np.int64)}, ["y"])

    # LayerNormalization default axis and scale-only form.
    add("layernorm_default_axis", [h.make_node(
        "LayerNormalization", ["x", "s", "b"], ["y"], epsilon=1e-5)],
        {"x": rng.standard_normal((2, 4, 3)).astype(np.float32),
         "s": rng.standard_normal((3,)).astype(np.float32),
         "b": rng.standard_normal((3,)).astype(np.float32)}, ["y"])
    add("layernorm_no_bias", [h.make_node(
        "LayerNormalization", ["x", "s"], ["y"], axis=1, epsilon=1e-5)],
        {"x": rng.standard_normal((2, 3)).astype(np.float32),
         "s": rng.standard_normal((3,)).astype(np.float32)}, ["y"])

    # ScatterND remaining reductions and int32 data.
    sd_base = np.ones((3, 2), dtype=np.float32)
    add("scatter_nd_reductions", [
        h.make_node("ScatterND", ["x", "i", "u"], ["mul"], reduction="mul"),
        h.make_node("ScatterND", ["x", "i", "u"], ["mn"], reduction="min"),
        h.make_node("ScatterND", ["x", "i", "u"], ["mx"], reduction="max")],
        {"x": sd_base,
         "i": np.array([[1], [1]], dtype=np.int64),
         "u": np.array([[2, 3], [4, 5]], dtype=np.float32)},
        ["mul", "mn", "mx"])
    add("scatter_nd_int32", [h.make_node(
        "ScatterND", ["x", "i", "u"], ["y"])],
        {"x": np.zeros((2, 3), dtype=np.int32),
         "i": np.array([[1]], dtype=np.int64),
         "u": np.array([[7, 8, 9]], dtype=np.int32)}, ["y"])

    # Conv / ConvTranspose without optional bias.
    add("conv1d_no_bias", [h.make_node("Conv", ["x", "w"], ["y"])],
        {"x": rng.standard_normal((1, 2, 5)).astype(np.float32),
         "w": rng.standard_normal((3, 2, 2)).astype(np.float32)}, ["y"])
    add("convtranspose1d_basic", [h.make_node(
        "ConvTranspose", ["x", "w"], ["y"])],
        {"x": rng.standard_normal((1, 2, 3)).astype(np.float32),
         "w": rng.standard_normal((2, 3, 2)).astype(np.float32)}, ["y"])

    # MatMul 1-D operands: ONNX promotes a vector to [1,K] or [K,1] and
    # removes the added dimension from the output.
    v3 = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    m32 = np.arange(6, dtype=np.float32).reshape(3, 2)
    m23 = np.arange(6, dtype=np.float32).reshape(2, 3)
    add("matmul_1d_2d", [h.make_node("MatMul", ["a", "b"], ["y"])],
        {"a": v3, "b": m32}, ["y"])
    add("matmul_2d_1d", [h.make_node("MatMul", ["a", "b"], ["y"])],
        {"a": m23, "b": np.array([2.0, -1.0, 0.5], dtype=np.float32)}, ["y"])
    add("matmul_1d_1d", [h.make_node("MatMul", ["a", "b"], ["y"])],
        {"a": v3, "b": np.array([0.5, -1.0, 2.0], dtype=np.float32)}, ["y"])

    # com.microsoft::DynamicQuantizeLSTM, the decoder of GigaAM-v4 RNN-T:
    # transposed quantized weights, per-column scales, partial sequence_lens,
    # optional empty inputs for P/sequence_lens.
    H = 2
    dl_inits = {
        "X": rng.standard_normal((2, 2, 3)).astype(np.float32),
        "Wq": rng.integers(-40, 40, size=(1, 3, 4 * H)).astype(np.int8),
        "Rq": rng.integers(-40, 40, size=(1, H, 4 * H)).astype(np.int8),
        "B": (rng.standard_normal((1, 8 * H)) * 0.1).astype(np.float32),
        "lens": np.array([2, 1], dtype=np.int32),
        "h0": (rng.standard_normal((1, 2, H)) * 0.1).astype(np.float32),
        "c0": (rng.standard_normal((1, 2, H)) * 0.1).astype(np.float32),
        "ws": (rng.random((1, 4 * H)) * 0.02 + 0.005).astype(np.float32),
        "wz": np.zeros((1, 4 * H), dtype=np.int8),
        "rs": (rng.random((1, 4 * H)) * 0.02 + 0.005).astype(np.float32),
        "rz": np.zeros((1, 4 * H), dtype=np.int8),
    }
    add("dynamic_quantize_lstm", [h.make_node(
        "DynamicQuantizeLSTM",
        ["X", "Wq", "Rq", "B", "lens", "h0", "c0", "", "ws", "wz",
         "rs", "rz"], ["Y", "Yh", "Yc"], domain="com.microsoft",
        direction="forward", hidden_size=H,
        input_forget=0)], dl_inits, ["Y", "Yh", "Yc"])
    return cases


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*", help="case names (default: all)")
    ap.add_argument("--tol", type=float, default=1e-4)
    ap.add_argument("--keep", action="store_true",
                    help="keep the generated graphs and dumps")
    a = ap.parse_args()

    if not os.access(RUN, os.X_OK):
        raise SystemExit("conform_ops: build tools/onnx_run first")
    if not have_ort():
        print("conform_ops: onnxruntime/onnx/numpy not installed, skipped")
        print("  (pip install onnxruntime onnx numpy to enable this check)")
        return 0

    import numpy as np
    import onnx
    from onnx import helper as h

    rng = np.random.default_rng(20261215)
    cases = build_cases(h, np, rng)
    wanted = a.names or list(cases)
    unknown = [n for n in wanted if n not in cases]
    if unknown:
        raise SystemExit("conform_ops: unknown case(s): " + ", ".join(unknown))

    tmp = tempfile.mkdtemp(prefix="kepler-conform-ops-")
    bad = 0
    for name in wanted:
        nodes, inits, outs = cases[name]
        graph = h.make_graph(
            nodes, name, [], [onnx.ValueInfoProto(name=o) for o in outs],
            initializer=inits)
        model = h.make_model(graph, opset_imports=[
            h.make_opsetid("", 17), h.make_opsetid("com.microsoft", 1)],
            producer_name="kepler-conform-ops")
        model.ir_version = 8          # accepted by ORT 1.x and all tooling
        d = os.path.join(tmp, name)
        os.makedirs(d, exist_ok=True)
        mp = os.path.join(d, "model.onnx")
        onnx.save(model, mp)
        p = subprocess.run([sys.executable, DUMP, mp, d + "/dump"],
                           cwd=ROOT, capture_output=True, text=True)
        if p.returncode != 0:
            sys.stderr.write(p.stdout + p.stderr)
            print("%-26s FAIL dump" % name)
            bad += 1
            continue
        p = subprocess.run([RUN, mp, d + "/dump", "--tol", str(a.tol)],
                           cwd=ROOT, capture_output=True, text=True)
        tail = [ln for ln in (p.stdout + p.stderr).splitlines()
                if ln.startswith("compared ") or ln.startswith("ok   all")
                or ln.startswith("FAIL")]
        ok = p.returncode == 0 and any(ln.startswith("compared ") for ln in tail)
        print("%-26s %s  %s" % (name, "ok" if ok else "FAIL",
                                tail[0] if tail else ""))
        if not ok:
            for ln in tail[1:8]:
                print("  " + ln)
            print("  graph/dump: %s" % d)
            bad += 1

    if a.keep or bad:
        print("conform_ops: kept %s" % tmp)
    else:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)
    print("conform_ops: %d case(s), %d failed" % (len(wanted), bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
