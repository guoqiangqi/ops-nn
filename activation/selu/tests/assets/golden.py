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
"""TestSpec definitions for Selu raw op, ACLNN, Torch, and TensorFlow paths.

Selu: y = scale * (max(0, x) + min(0, alpha * (exp(x) - 1)))
      alpha = 1.6732632423543772
      scale = 1.0507009873554805

Registered names:
  - "selu" / "Selu"            <- CSV op_name (Kernel / GEIR path, numpy input;
                                  "selu" = legacy lowercase dialect,
                                  "Selu" = ascendc-st-design generated dialect)
  - "aclnnSelu"                <- CSV api_name (ACLNN path, torch input; first
                                  tensor arg is named ``self``)
  - "aclnnInplaceSelu"         <- CSV api_name (ACLNN inplace path; first tensor
                                  arg is named ``selfRef``)
  - "tf.nn.selu" / "tf.raw_ops.Selu" <- CSV api_name (TensorFlow path; both
                                  keys point to SeluTensorFlowSpec, per OA)

Numerics — f32-domain formula, NOT direct torch.selu (Phase 0 decision
KEEP-FORMULA, checks/torch_selu_equivalence.md): torch.selu deviates from the
clamp/expm1 formula on the float32 negative half-axis (fused implementation,
7359/28672 sampled points 1-ULP class) and is not even CPU/GPU bitwise
self-consistent (591/28672); a direct call would break the NPU bitwise
baseline (T04: NPU output == f32-domain formula + RNE cast-back, 100% bitwise
over 19.6M points). torch.selu stays declarative via third_party only.

Integer dtype note: torch.selu does not support int8/int32 (NotImplementedError).
  INT32/INT8 golden is computed in float32 then truncated back to the integer
  dtype, matching spec dtype_policy (Cast-FP32 + CAST_TRUNC / Int8-HalfPath).
  Overflow follows the device cast semantics: int8 wraps (torch .to(int8)
  truncation, bit-exact vs numpy astype(int8) over the full int8 domain) and
  int32 saturates (device Cast saturates on overflow; clamped in float64
  because float32 cannot represent INT32_MAX).

Third-party declarations (all-competitor, torch.selu + tf.raw_ops.Selu):
  string declarations are preferred; only AclnnSeluTestSpec — whose ACLNN
  first tensor arg is named ``self``, a name the remote server cannot bind to
  string APIs on either endpoint (probe: checks/probes/test_thirdparty_string_binding.out)
  — dispatches through wrapper classes.

Import discipline: torch is imported lazily inside function bodies only —
TTK loads this file inside the aclnn process where aclrt is already
initialized, and a module-level competitor-framework import risks SIGSEGV.
"""

__spec__ = {
    "selu": "SeluKernelTestSpec",
    "Selu": "SeluKernelTestSpec",
    "aclnnSelu": "AclnnSeluTestSpec",
    "aclnnInplaceSelu": "AclnnInplaceSeluTestSpec",
    "tf.nn.selu": "SeluTensorFlowSpec",
    "tf.raw_ops.Selu": "SeluTensorFlowSpec",
    # torch.selu / torch.nn.functional.selu 不注册: torch 路经复合分解走 aclnnElu(aclnn built-in),不经本算子(T7.1)
}

ALPHA = 1.6732632423543772
SCALE = 1.0507009873554805

# Tolerance per the LT baseline: floats use the cross_check standard (third-
# party comparison; LT level L2, OA repo uses L1) with no in-file numeric
# two-way tolerances; int32/int8 binary_equal. Without a competitor runtime,
# TTK is invoked with the CLI-level `--compare mixed` flag so the two-way
# comparison uses TTK's built-in default tolerances; that flag belongs to
# the execution layer and is intentionally not encoded here.
_TOLERANCE = {
    "float32": {"standard": "cross_check", "level": "L2"},
    "float16": {"standard": "cross_check", "level": "L2"},
    "bfloat16": {"standard": "cross_check", "level": "L2"},
    "int32": {"standard": "binary_equal"},
    "int8": {"standard": "binary_equal"},
}
_TOLERANCE_FLOAT = {k: _TOLERANCE[k] for k in ("float32", "float16", "bfloat16")}

# All-competitor string declarations (torch.selu + tf.raw_ops.Selu), shared by
# every spec whose carrier input name is bindable on the remote endpoints.
_TP_STRING = {"torch": "torch.selu", "tf": "tf.raw_ops.Selu"}


def _selu_numpy(x):
    """SELU (elementwise) computed with torch on numpy inputs, returns an
    array of the same dtype as ``x``.

    Integer inputs follow spec dtype_policy: compute in float32 then
    truncate back to the integer dtype (torch tensor cast semantics).
    bfloat16 arrives as an ml_dtypes numpy array (TTK kernel/GEIR input
    convention); torch has no numpy interop for that dtype, so it
    round-trips through float32 (exact widening, ml_dtypes RNE cast back).
    """
    import torch

    if x.dtype.name == "bfloat16":
        xf = torch.as_tensor(x.astype("float32"))
        yt = SCALE * (
            torch.clamp(xf, min=0.0) + torch.clamp(ALPHA * torch.expm1(xf), max=0.0)
        )
        return yt.numpy().astype(x.dtype)
    xt = torch.as_tensor(x)
    xf = xt.to(torch.float32)
    yt = SCALE * (
        torch.clamp(xf, min=0.0) + torch.clamp(ALPHA * torch.expm1(xf), max=0.0)
    )
    if xt.dtype is torch.int32:
        yt = _saturate_to_int32_range(yt)
    return yt.to(xt.dtype).numpy()


def _saturate_to_int32_range(y):
    """int32 overflow conversion guard (device Cast saturates on overflow).

    torch ``.to(int32)`` yields INT_MIN on out-of-range floats (x86 cvttss2si
    "integer indefinite"), while the device saturates — T6.3 int32 overflow
    cases (data_range 2147483647) are bit-exact vs saturation. Clamp runs in
    float64: float32 cannot represent INT32_MAX (rounds up to 2147483648.0),
    which would push the bound past the valid range.
    """
    import torch

    info = torch.iinfo(torch.int32)
    return y.to(torch.float64).clamp(float(info.min), float(info.max))


def _compute(x):
    """Unified carrier entry: normalize the input carrier (torch/tf tensor -> numpy),
    compute SELU in the float32 domain via torch, and return the result in
    the carrier's original form."""
    import torch

    is_torch = isinstance(x, torch.Tensor)
    if is_torch:
        from ttk.utilities.dtypes import numpy_to_torch_tensor, torch_to_numpy_tensor

        x = torch_to_numpy_tensor(x.detach().cpu())
    else:
        try:
            import tensorflow as tf
        except ImportError:
            tf = None
        if tf is not None and tf.is_tensor(x):
            x = x.numpy()
            # TF 2.6 and ml_dtypes use distinct NumPy BF16 types with the same storage.
            if x.dtype.name == "bfloat16":
                x = x.view(tf.bfloat16.as_numpy_dtype)
    result = _selu_numpy(x)
    return numpy_to_torch_tensor(result) if is_torch else result


class _TensorFlowSelu:
    """tf.raw_ops.Selu third-party wrapper (spec-mode class form).

    The ACLNN first tensor arg is named ``self``; the remote server cannot
    bind a ``self``-named input to the string API "tf.raw_ops.Selu"
    (binding probe: checks/probes/test_thirdparty_string_binding.out), so
    AclnnSeluTestSpec dispatches through this class instead.
    """

    def __call__(instance, *args, **kwargs):
        import tensorflow as tf

        x = next((arg for arg in args if tf.is_tensor(arg)), None)
        if x is None:
            for name in ("x", "self", "selfRef", "features", "input", "input_x"):
                x = kwargs.get(name)
                if x is not None:
                    break
        if x is None:
            raise ValueError(
                "Missing Selu input: x/self/selfRef/features/input/input_x"
            )
        return [tf.raw_ops.Selu(features=x)]


class _TorchSelu:
    """torch.selu third-party wrapper (spec-mode class form).

    Same reason as _TensorFlowSelu: the ``self``-named ACLNN input cannot be
    bound to the string API "torch.selu" on the remote endpoint (binding
    probe: checks/probes/test_thirdparty_string_binding.out).
    """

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
        return [torch.selu(x)]


class SeluKernelTestSpec:
    """Shared GEIR/Kernel spec registered by CSV ``op_name`` "selu"/"Selu"
    (numpy input)."""

    def golden(x, **kwargs):
        return [_compute(x)]

    third_party = _TP_STRING
    tolerance = _TOLERANCE


class AclnnSeluTestSpec:
    """ACLNN spec registered by CSV ``api_name`` (torch input).

    The first tensor argument follows the ACLNN name ``self`` — a name the
    remote server cannot bind to string third-party APIs (see _TensorFlowSelu
    / _TorchSelu notes), so third_party uses wrapper classes for both
    providers.
    """

    def golden(self, out=None, **kwargs):
        result = _compute(self)
        if out is not None:
            out.copy_(result)
            return [out]
        return [result]

    third_party = {"torch": _TorchSelu, "tf": _TensorFlowSelu}
    tolerance = _TOLERANCE


class AclnnInplaceSeluTestSpec:
    """ACLNN inplace spec registered by CSV ``api_name`` "aclnnInplaceSelu"
    (torch input; first tensor arg named ``selfRef`` — bindable as a string)."""

    def golden(selfRef, **kwargs):
        return [_compute(selfRef)]

    third_party = _TP_STRING
    tolerance = _TOLERANCE


class TorchSeluTestSpec:
    """Torch Single/Graph spec (not registered in ``__spec__``; kept for spec
    cross-validation — E2E dispatches F.selu to aclnnElu, not this operator)."""

    def golden(input, inplace=False, **kwargs):
        return [_compute(input)]

    third_party = _TP_STRING
    tolerance = _TOLERANCE_FLOAT


class SeluTensorFlowSpec:
    """TF raw-op spec registered by CSV ``api_name`` "tf.raw_ops.Selu".

    golden keeps the torch formula implementation (independent reference);
    the TF counterpart is referenced declaratively via third_party.
    """

    def golden(features, **kwargs):
        return [_compute(features)]

    third_party = _TP_STRING
    tolerance = _TOLERANCE
