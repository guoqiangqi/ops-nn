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
"""TestSpec for Selu (Kernel / GEIR / ACLNN / E2E paths).

Selu: y = scale * (max(0, x) + min(0, alpha * (exp(x) - 1)))
      alpha = 1.6732632423543772
      scale = 1.0507009873554805

Registered names:
  - "selu" / "Selu"             <- CSV op_name  (Kernel / GEIR path, numpy input;
                                      "selu" = legacy lowercase dialect,
                                      "Selu" = ascendc-st-design generated dialect)
  - "aclnnSelu"                <- CSV api_name (ACLNN path, torch input)
  - "aclnnInplaceSelu"         <- CSV api_name (ACLNN inplace, torch input)
  - "torch.nn.functional.selu" <- CSV api_name (E2E torch path, torch input)

dtype policy (ops/Selu/spec.yaml dtype_policy):
  float16 / bfloat16 : compute in float32, cast back to origin dtype (RNE)
  int32              : promote to float32, compute, CAST_TRUNC back to int32
  int8               : half intermediate type; positive branch multiplies by
                       the fp16 representation of scale in fp32 precision and
                       truncates (RTZ) back to fp16; negative branch is
                       rounded with ceil; the final fp16 -> int8 conversion
                       wraps on overflow like numpy astype(int8)
  float64            : TTK Promote contract (golden_mode_override=Promote for
                       mix_tolerance): float32 testcase inputs are promoted
                       to float64 and the golden must compute — and return —
                       at the promoted precision; mix_tolerance then promotes
                       the float32 NPU output for comparison against the
                       float64 true value.

Reference oracle (spec reference_oracle): torch / torch.selu, available for
float16/float32/bfloat16; integer dtypes have no torch counterpart and follow
the numpy truncation/wrap semantics mandated by the spec.

Import discipline: torch is imported lazily inside function bodies only —
TTK loads this file inside the aclnn process where aclrt is already
initialized, and a module-level competitor-framework import risks SIGSEGV.
numpy has no such conflict and is imported globally.
"""

import numpy as np

__spec__ = {
    "selu": "SeluKernelTestSpec",
    "Selu": "SeluKernelTestSpec",
    "aclnnSelu": "AclnnSeluTestSpec",
    "aclnnInplaceSelu": "AclnnInplaceSeluTestSpec",
    "torch.nn.functional.selu": "TorchSeluTestSpec",
}

ALPHA = 1.6732632423543772
SCALE = 1.0507009873554805

# int8 path constants (spec dtype_policy: half intermediate type), mirroring
# the fixed device-side constants: fp16(SCALE) promoted to fp32 = 1.05078125,
# and fp16(scale * alpha) = fp16(1.75809934085) = 1.7578125.
SCALE_F16_AS_F32 = np.float32(np.float16(SCALE))
SCALE_ALPHA_PRODUCT_F16 = np.float16(np.float32(1.75809934085))

# Tolerance aligned with ops/Selu/spec.yaml numerical_tolerance.per_dtype:
# float32 rtol/atol 1e-4, float16 1e-3, bfloat16 4e-3 (max_relative metric);
# int32/int8 bitwise_equal. mix_tolerance evaluates |a-g| <= atol + rtol*|g|
# elementwise with exactly these rtol/atol values.
_TOLERANCE = {
    "float32": {"standard": "mix_tolerance", "rtol": 1.0e-4, "atol": 1.0e-4},
    "float16": {"standard": "mix_tolerance", "rtol": 1.0e-3, "atol": 1.0e-3},
    "bfloat16": {"standard": "mix_tolerance", "rtol": 4.0e-3, "atol": 4.0e-3},
    "int32": {"standard": "binary_equal"},
    "int8": {"standard": "binary_equal"},
}
_TOLERANCE_FLOAT = {k: _TOLERANCE[k] for k in ("float32", "float16", "bfloat16")}


def _selu_f32(x):
    """SELU core computed in float32 (positive branch needs no expm1).

    y = scale * (max(0, x) + min(0, alpha * expm1(min(x, 0))))
    expm1 is taken on min(x, 0) so the positive half-axis never overflows
    (spec math_semantics.branch_semantics / numerical_stability).
    NaN propagates: numpy minimum/maximum propagate NaN, matching the spec
    special_values table.
    """
    x = np.asarray(x, dtype=np.float32)
    alpha = np.float32(ALPHA)
    scale = np.float32(SCALE)
    neg = np.minimum(alpha * np.expm1(np.minimum(x, np.float32(0.0))), np.float32(0.0))
    pos = np.maximum(x, np.float32(0.0))
    # np.asarray: ufuncs on 0-d inputs yield numpy scalars; keep ndarray outputs
    return np.asarray(scale * (pos + neg), dtype=np.float32)


def _selu_f64(x):
    """SELU core computed in float64 (TTK Promote golden contract).

    golden_mode=Promote lifts float32 testcase inputs to float64 and expects
    the golden at the promoted precision; the float64 result is returned as-is
    (mix_tolerance promotes the float32 NPU output for comparison). Same
    branch semantics as _selu_f32: expm1 on min(x, 0) keeps the positive
    half-axis overflow-free; NaN propagates through minimum/maximum.
    """
    x = np.asarray(x, dtype=np.float64)
    neg = np.minimum(ALPHA * np.expm1(np.minimum(x, 0.0)), 0.0)
    pos = np.maximum(x, 0.0)
    return np.asarray(SCALE * (pos + neg), dtype=np.float64)


def _cast_trunc_to_f16(v):
    """float32 -> float16 round-toward-zero (device RoundMode::CAST_TRUNC).

    RNE cast first; wherever RNE rounded away from zero, step one fp16 ULP
    back toward zero (numpy nextafter supports float16).
    """
    v = np.asarray(v, dtype=np.float32)
    r = v.astype(np.float16)
    rounded_up = r.astype(np.float32) > v
    if np.any(rounded_up):
        r = np.where(rounded_up, np.nextafter(r, np.float16(0)), r).astype(np.float16)
    return r


def _selu_int32(x):
    """INT32 path: promote to fp32, compute, CAST_TRUNC back (spec dtype_policy).

    The device Cast saturates on overflow, so clamp to the int32 range before
    the final truncation. The clamp runs in float64: np.float32 cannot
    represent INT32_MAX (rounds up to 2147483648.0), which would push the
    clamp bound past the valid range and turn the final cast into an
    undefined overflow instead of saturation.
    """
    y = _selu_f32(x)
    info = np.iinfo(x.dtype)
    t = np.clip(np.trunc(y.astype(np.float64)), float(info.min), float(info.max))
    return np.asarray(t, dtype=x.dtype)


def _selu_int8(x):
    """INT8 path (spec dtype_policy: half intermediate + fp32 exact multiply).

    int8 -> half (exact); positive branch: fp32 product with fp16(SCALE) then
    RTZ back to half; negative branch: half-precision expm1 times
    fp16(scale*alpha), rounded with ceil; merge in half; final half -> int8
    truncates then wraps on overflow (t - 256*(t >= 128)), aligned with
    numpy astype(int8).
    """
    xh = np.asarray(x).astype(np.float16)
    pos_f32 = np.maximum(xh.astype(np.float32), np.float32(0.0)) * SCALE_F16_AS_F32
    pos = _cast_trunc_to_f16(pos_f32)
    neg_x = np.minimum(xh, np.float16(0.0))
    neg = np.ceil((np.exp(neg_x) - np.float16(1.0)) * SCALE_ALPHA_PRODUCT_F16)
    y = (pos + neg).astype(np.float16)
    t = np.trunc(y).astype(np.int32)
    t = t - np.int32(256) * (t >= np.int32(128))
    return np.asarray(t, dtype=x.dtype)


def _selu_numpy(x):
    """SELU on a numpy input, dtype-preserving (Kernel / GEIR path).

    float64 arrives only under the TTK Promote contract (float32 testcase
    promoted); it is computed and returned at float64 precision.
    """
    x = np.asarray(x)
    name = x.dtype.name
    if name == "float64":
        return _selu_f64(x)
    if name in ("float32", "float16", "bfloat16"):
        return _selu_f32(x).astype(x.dtype)
    if name == "int32":
        return _selu_int32(x)
    if name == "int8":
        return _selu_int8(x)
    raise TypeError("Selu golden: unsupported numpy dtype %r" % (x.dtype,))


def _selu_torch(x):
    """SELU on a torch.Tensor input, dtype-preserving (ACLNN / E2E path).

    torch is imported lazily (never at module top level). bfloat16 round-trips
    through torch float32 casts, which are exact on widening and RNE on
    narrowing — identical to the device cast policy.
    """
    import torch

    if not isinstance(x, torch.Tensor):
        raise TypeError("Selu golden: expected torch.Tensor, got %r" % (type(x),))
    cpu = x.detach().cpu()
    if x.dtype is torch.bfloat16:
        y = _selu_f32(cpu.to(torch.float32).numpy())
        return torch.from_numpy(y).to(torch.bfloat16)
    if x.dtype is torch.float16:
        y = _selu_f32(cpu.numpy())
        return torch.from_numpy(y).to(torch.float16)
    if x.dtype is torch.float64:
        return torch.from_numpy(_selu_f64(cpu.numpy()))
    if x.dtype is torch.float32:
        return torch.from_numpy(_selu_f32(cpu.numpy()))
    if x.dtype is torch.int32:
        return torch.from_numpy(_selu_int32(cpu.numpy()))
    if x.dtype is torch.int8:
        return torch.from_numpy(_selu_int8(cpu.numpy()))
    raise TypeError("Selu golden: unsupported torch dtype %r" % (x.dtype,))


class SeluKernelTestSpec:
    """Kernel / GEIR path spec, registered by CSV ``op_name`` "selu"/"Selu"."""

    def golden(x, **kwargs):
        return [_selu_numpy(x)]

    third_party = {"torch": "torch.selu"}
    tolerance = _TOLERANCE


class AclnnSeluTestSpec:
    """ACLNN path spec, registered by CSV ``api_name`` "aclnnSelu".

    Parameters follow aclnnSeluGetWorkspaceSize(self, out) minus
    workspaceSize/executor; ``self`` is a Python reserved word, so the first
    positional parameter is renamed ``selfT`` (positional binding).
    """

    def golden(selfT, out=None, **kwargs):
        result = _selu_torch(selfT)
        if out is not None:
            out.copy_(result)
            return [out]
        return [result]

    third_party = {"torch": "torch.selu"}
    tolerance = _TOLERANCE


class AclnnInplaceSeluTestSpec:
    """ACLNN inplace spec, registered by CSV ``api_name`` "aclnnInplaceSelu"."""

    def golden(selfRef, **kwargs):
        return [_selu_torch(selfRef)]

    third_party = {"torch": "torch.selu"}
    tolerance = _TOLERANCE


class TorchSeluTestSpec:
    """E2E torch spec, registered by CSV ``api_name`` "torch.nn.functional.selu".

    torch.selu supports float dtypes only (spec reference_oracle
    available_for_dtype), hence the float-only tolerance table.
    """

    def golden(input, inplace=False, **kwargs):
        result = _selu_torch(input)
        if inplace:
            input.copy_(result)
            return [input]
        return [result]

    third_party = {"torch": "torch.selu"}
    tolerance = _TOLERANCE_FLOAT
