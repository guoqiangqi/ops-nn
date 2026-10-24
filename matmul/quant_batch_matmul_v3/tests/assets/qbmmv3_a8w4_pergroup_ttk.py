# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under CANN Open Software License Agreement Version 2.0.
"""Context-based A8W4/A8W8 per-group adapter for register_input/register_golden TTK.

Installed next to qbmmv3_a8w4_pergroup_golden.py in user_defined_modules/op.
Do not pack or convert weights here: TTK owns device layout conversion.
"""
import numpy as np

try:
    from .qbmmv3_a8w4_pergroup_golden import encode_scale, reference
except ImportError:
    # Also allow independent CPU tests outside the TTK package.
    from qbmmv3_a8w4_pergroup_golden import encode_scale, reference


def matches(context):
    dtypes = context.stc_input_dtypes
    return (dtypes[0] == "int8" and dtypes[1] in ("int4", "int8") and
            dtypes[2] == "uint64" and
            context.output_dtypes[0] == "float16" and
            int(context.other_compilation_params.get("group_size", 0)) != 0)


def weight_dtype(context):
    dtype = context.stc_input_dtypes[1]
    if dtype not in ("int4", "int8"):
        raise ValueError(f"per-group weight must be INT4 or INT8, got {dtype}")
    return dtype


def options(context):
    attrs = context.other_compilation_params
    encoded = int(attrs["group_size"])
    gm, gn, gk = (encoded >> 32) & 65535, (encoded >> 16) & 65535, encoded & 65535
    if gm not in (0, 1) or gn not in (0, 1) or gk < 64 or gk > 65472 or gk % 64:
        raise ValueError("per-group requires [1,1,G], G multiple of 64 in [64,65472]")
    if attrs.get("transpose_x1", False):
        raise ValueError("current per-group kernel requires transpose_x1=False")
    return gk, bool(attrs.get("transpose_x2", False))


def _check_inputs(arrays):
    if len(arrays) != 6 or arrays[3] is not None or arrays[5] is not None:
        raise ValueError("six input slots are required; offset/pertoken_scale must be None")


def customize(context):
    """Return (device inputs, original logical inputs), as register_input expects.

    Preserve TTK-generated matrices and bias, replacing only the scale in BOTH
    tuples. These random inputs are not the standalone generator's .bin data.
    """
    options(context)
    device = list(context.input_arrays)
    original = list(context.original_input_arrays)
    _check_inputs(device)
    _check_inputs(original)
    if device[2].shape != original[2].shape:
        raise ValueError("scale must be ND with the same device/original shape")
    rng = np.random.default_rng(20261012)
    raw = rng.uniform(0.0005, 0.02, device[2].shape).astype(np.float32)
    scale = encode_scale(raw)
    device[2] = scale
    original[2] = scale.copy()
    bits = 4 if weight_dtype(context) == "int4" else 8
    print(f"[A8W{bits}_PERGROUP_INPUT] UINT64 scale; preserve TTK matrices/layout")
    return tuple(device), tuple(original)


def golden(context):
    """Return one FP16 ndarray, not the TestSpec interface's list."""
    gk, trans_b = options(context)
    weight = weight_dtype(context)
    arrays = context.original_input_arrays
    _check_inputs(arrays)
    a, b, scale, _, bias, _ = arrays
    # The original array must be logical ND, not packed bytes or physical NZ.
    for index in (0, 1):
        expected = tuple(context.stc_ori_inputs[index])
        if tuple(arrays[index].shape) != expected:
            raise ValueError(f"original input {index} must be logical ND {expected}, "
                             f"got {arrays[index].shape}")
    if bias is not None and context.stc_input_dtypes[4] != "float16":
        raise ValueError("per-group bias must be FLOAT16")
    result = reference(np.asarray(a, dtype=np.int8), np.asarray(b, dtype=np.int8),
                       np.asarray(scale), gk, trans_b,
                       None if bias is None else np.asarray(bias, dtype=np.float16),
                       weight_dtype=weight)
    bits = 4 if weight == "int4" else 8
    print(f"[A8W{bits}_PERGROUP_GOLDEN] "
          "group INT32 -> FP16 -> FP32 sum + FP16 bias -> FP16")
    return result
