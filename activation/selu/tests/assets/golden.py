#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""Golden reference for the Selu operator.

Selu: y = scale * (max(0, x) + min(0, alpha * (exp(x) - 1))), with
alpha = 1.6732632423543772 and scale = 1.0507009873554805.

All golden() paths delegate to _benchmark_selu (oracle: torch.selu);
int32/int8 inputs are computed in float32 and cast back per device Cast
semantics (int32 saturates on overflow, int8 wraps).
"""

__spec__ = {
    "selu": "SeluKernelTestSpec",
    "Selu": "SeluKernelTestSpec",
    "aclnnSelu": "AclnnSeluTestSpec",
    "aclnnInplaceSelu": "AclnnInplaceSeluTestSpec",
    "tf.nn.selu": "SeluTensorFlowSpec",
    "tf.raw_ops.Selu": "SeluTensorFlowSpec",
    # torch path not registered: F.selu dispatches to builtin Elu on NPU
}

ALPHA = 1.6732632423543772
SCALE = 1.0507009873554805

# Tolerance: cross_check for float dtypes, binary_equal for int dtypes.
_TOLERANCE = {
    "float32": {"standard": "cross_check", "level": "L2"},
    "float16": {"standard": "cross_check", "level": "L2"},
    "bfloat16": {"standard": "cross_check", "level": "L2"},
    "int32": {"standard": "binary_equal"},
    "int8": {"standard": "binary_equal"},
}

# Same table plus float64: isclose, since cross_check is unavailable for f64.
_TOLERANCE_F64 = {
    "float32": {"standard": "cross_check", "level": "L2"},
    "float16": {"standard": "cross_check", "level": "L2"},
    "bfloat16": {"standard": "cross_check", "level": "L2"},
    "int32": {"standard": "binary_equal"},
    "int8": {"standard": "binary_equal"},
    "float64": {"standard": "isclose"},
}
_TOLERANCE_FLOAT = {k: _TOLERANCE[k] for k in ("float32", "float16", "bfloat16")}


def _np_to_torch(x):
    """numpy ndarray -> torch tensor, bit-exact (bfloat16 via int16 bit view)."""
    import torch

    if x.dtype.name == "bfloat16":
        return torch.from_numpy(x.view("int16")).view(torch.bfloat16)
    return torch.from_numpy(x)


def _torch_to_np(t):
    """torch tensor -> numpy ndarray, bit-exact (bfloat16 via int16 bit view)."""
    import torch

    if t.dtype == torch.bfloat16:
        import ml_dtypes

        return t.view(torch.int16).numpy().view(ml_dtypes.bfloat16)
    return t.numpy()


def _tf_to_np(t):
    """tf tensor -> numpy ndarray (bfloat16 viewed as ml_dtypes)."""
    import numpy as np

    x = np.asarray(t.numpy())
    if x.dtype.name == "bfloat16":  # tf bf16 and ml_dtypes share the storage
        import ml_dtypes

        x = x.view(ml_dtypes.bfloat16)
    return x


def _is_tf_tensor(x):
    """Detect a tf tensor via its module name, without importing tensorflow."""
    return type(x).__module__.split(".", 1)[0] == "tensorflow"


def _selu_torch_composed(t):
    """SELU via basic torch ops for int32/int8 (torch.selu rejects ints):
    compute in float32, cast back per device Cast (int32 saturates, int8 wraps)."""
    import torch

    xf = t.to(torch.float32)
    yt = SCALE * (
        torch.clamp(xf, min=0.0) + torch.clamp(ALPHA * torch.expm1(xf), max=0.0)
    )
    if t.dtype is torch.int32:
        yt = _saturate_to_int32_range(yt)
    return yt.to(t.dtype)


def _saturate_to_int32_range(y):
    """Clamp to the int32 range in float64: torch ``.to(int32)`` yields
    INT_MIN on out-of-range floats while the device saturates, and float32
    cannot represent INT32_MAX."""
    import torch

    info = torch.iinfo(torch.int32)
    return y.to(torch.float64).clamp(float(info.min), float(info.max))


def _benchmark_selu(x):
    """Shared SELU benchmark (oracle: torch.selu). Normalizes the input
    carrier (torch/tf/numpy) to torch, computes, and casts back."""
    import numpy as np
    import torch

    is_torch = isinstance(x, torch.Tensor)
    if is_torch:
        t = x.detach().cpu()
    else:
        if _is_tf_tensor(x):
            x = _tf_to_np(x)
        t = _np_to_torch(np.asarray(x))
    if t.dtype in (torch.int8, torch.int32):
        # torch.selu does not support integer dtypes -> torch basic-op composition
        y = _selu_torch_composed(t)
    else:
        y = torch.selu(t)
    return y if is_torch else _torch_to_np(y)


class _TorchSelu:
    """torch.selu wrapper (class form: the aclnn ``self``-named input cannot
    bind a string API); int legs compute in float32 per device Cast semantics."""

    def __call__(instance, *args, **kwargs):
        import torch

        x = next((arg for arg in args if isinstance(arg, torch.Tensor)), None)
        if x is None:
            for name in ("x", "self", "selfRef", "features", "input", "input_x"):
                x = kwargs.get(name)
                if x is not None:
                    break
        if x is None:
            raise ValueError(
                "Missing Selu input: x/self/selfRef/features/input/input_x"
            )
        if x.dtype in (torch.int8, torch.int32):
            # torch.selu rejects ints -> bridge via float32, cast back per device Cast
            y = torch.selu(x.to(torch.float32))
            if x.dtype is torch.int32:
                y = _saturate_to_int32_range(y)
            return [y.to(x.dtype)]
        return [torch.selu(x)]


class _TfSelu:
    """tf.raw_ops.Selu wrapper with integer bridging (TF Selu accepts float
    dtypes only): ints compute in float32, cast back per device Cast."""

    def __call__(instance, *args, **kwargs):
        import tensorflow as tf

        x = next(
            (arg for arg in args if isinstance(arg, (tf.Tensor, tf.Variable))),
            None,
        )
        if x is None:
            for name in ("x", "self", "selfRef", "features", "input", "input_x"):
                x = kwargs.get(name)
                if x is not None:
                    break
        if x is None:
            raise ValueError(
                "Missing Selu input: x/self/selfRef/features/input/input_x"
            )
        if x.dtype in (tf.int8, tf.int32):
            y = tf.raw_ops.Selu(features=tf.cast(x, tf.float32))
            if x.dtype is tf.int32:
                y = tf.cast(y, tf.float64)
                y = tf.clip_by_value(y, -2147483648.0, 2147483647.0)
            else:
                # int8: |selu(x)| < 135, so the int32 cast cannot overflow; wrap to int8
                y = tf.cast(y, tf.int32)
                y = (y + 128) % 256 - 128
            return [tf.cast(y, x.dtype)]
        return [tf.raw_ops.Selu(features=x)]


# Per-path third_party: the framework-agnostic kernel/GEIR entry lists both
# wrappers (they bridge int legs); the TF spec binds the string API directly.
_TP_ALL = {"torch": _TorchSelu, "tf": _TfSelu}
_TP_TORCH = {"torch": _TorchSelu}


class SeluKernelTestSpec:
    """Kernel/GEIR spec (CSV ``op_name`` "selu"/"Selu", numpy input);
    tolerance adds float64=isclose because the GEIR lane accepts float64."""

    def golden(x, **kwargs):
        return [_benchmark_selu(x)]

    third_party = _TP_ALL
    tolerance = _TOLERANCE_F64


class AclnnSeluTestSpec:
    """ACLNN spec (CSV ``api_name``, torch input); the ``self``-named first
    tensor arg is taken as ``selfT``, third_party goes through _TorchSelu."""

    def golden(selfT, out=None, **kwargs):
        result = _benchmark_selu(selfT)
        if out is not None:
            out.copy_(result)
            return [out]
        return [result]

    third_party = {"torch": _TorchSelu}
    tolerance = _TOLERANCE


class AclnnInplaceSeluTestSpec:
    """ACLNN inplace spec (CSV ``api_name``, torch input; first arg ``selfRef``)."""

    def golden(selfRef, **kwargs):
        return [_benchmark_selu(selfRef)]

    third_party = _TP_TORCH
    tolerance = _TOLERANCE


class TorchSeluTestSpec:
    """Torch spec kept for cross-validation, not registered (F.selu
    dispatches to aclnnElu on NPU); tolerance covers float dtypes only."""

    def golden(input, inplace=False, **kwargs):
        return [_benchmark_selu(input)]

    third_party = _TP_TORCH
    tolerance = _TOLERANCE_FLOAT


class SeluTensorFlowSpec:
    """TF spec (CSV ``api_name`` "tf.nn.selu"/"tf.raw_ops.Selu"); third_party
    binds the float-only string API, tolerance adds float64=isclose."""

    def golden(features, **kwargs):
        return [_benchmark_selu(features)]

    third_party = {"tf": "tf.raw_ops.Selu"}
    tolerance = _TOLERANCE_F64
