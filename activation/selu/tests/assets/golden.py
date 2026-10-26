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

Benchmark cascade (v3): every spec golden() funnels into the module-level
``_benchmark_selu`` — one shared benchmark function owned by no spec. It
normalizes the carrier to numpy (bit-exact local recipes) and degrades level
by level, catching ImportError / TypeError / NotImplementedError per level:

  (1) torch.selu direct call — torch importable and dtype supported;
  (2) tf.raw_ops.Selu direct call — tf importable and dtype supported
      (int32/int8 pre-gated out: TF Selu allows half/bfloat16/float/double
      only, probe evidence in checks/probes/test_elevated_truth_arbiter.out);
  (3) torch basic-op composition — dtypes without a direct benchmark API
      (int32/int8), or any dtype when (1)/(2) are unavailable while torch
      imports: f32-domain clamp/expm1 + int truncate/saturate/wrap;
  (4) pure-numpy math fallback — no torch/tf at all: f32 domain + single
      RNE round-back (bf16 via ml_dtypes), int32 saturate / int8 wrap.

Cascade arbitration (Phase A elevated-truth decision — evidence:
checks/elevated_truth_arbiter.md + checks/probes/test_elevated_truth_arbiter
.{py,out}; truth = one-level-up computation + single RNE round-back: f32 from
the f64 domain, f16/bf16 from the f32 domain): torch.selu is closer to truth
than the f32-domain formula on the f32 negative half-axis (71.50% vs 65.33%
bitwise over 40960 points; 5412:3444 on the 8870 deviation points; tf
70.28%), and bitwise-equal to it for f16/bf16 (100% over 43873 points incl.
the exhaustive bf16 zero-cancellation zone). No dtype shows NPU(formula)
closer to truth than the benchmark APIs, so the cascade is adopted (R-C
special-scenario stop not triggered). Recorded consequence: with level (1)
serving f32, the NPU-vs-golden bitwise baseline (T04: NPU == f32-domain
formula, 19.6M points) is lost on the f32 negative half-axis (~30% of
points, 1-2 ULP class) — absorbed by cross_check L2 tolerances with three
orders of magnitude margin; f16/bf16 keep the bitwise baseline unchanged;
int32/int8 ride level (3) with unchanged numerics.

Integer dtype note: torch.selu does not support int8/int32 (NotImplemented-
Error) and tf.raw_ops.Selu rejects them, so INT32/INT8 always evaluate on
level (3): computed in float32 then truncated back to the integer dtype,
matching spec dtype_policy (Cast-FP32 + CAST_TRUNC / Int8-Half-Path).
Overflow follows the device cast semantics: int8 wraps (torch .to(int8)
truncation, bit-exact vs numpy astype(int8) over the full int8 domain) and
int32 saturates (device Cast saturates on overflow; clamped in float64
because float32 cannot represent INT32_MAX).

Third-party declarations (all-competitor, torch.selu + tf.raw_ops.Selu):
  string declarations are preferred; only AclnnSeluTestSpec — whose ACLNN
  first tensor arg is named ``self``, a name the remote server cannot bind to
  string APIs on either endpoint (probe: checks/probes/test_thirdparty_string_binding.out)
  — dispatches through wrapper classes.

Import discipline: torch / tensorflow / ml_dtypes are imported lazily inside
function bodies only — TTK loads this file inside the aclnn process where
aclrt is already initialized, and a module-level competitor-framework import
risks SIGSEGV; lazy imports also keep the module loadable on torch-only /
TF-only remote spec servers. Carrier conversions are implemented locally
with bit-exact int16/bfloat16 view recipes; this module takes no import
from the test kit.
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


def _np_to_torch(x):
    """numpy ndarray -> torch tensor, bit-exact (R-B recipe: bf16 via int16
    bit view; other dtypes via from_numpy)."""
    import torch

    if x.dtype.name == "bfloat16":
        return torch.from_numpy(x.view("int16")).view(torch.bfloat16)
    return torch.from_numpy(x)


def _torch_to_np(t):
    """torch tensor -> numpy ndarray, bit-exact (R-B recipe: bf16 via int16
    bit view; other dtypes via .numpy())."""
    import torch

    if t.dtype == torch.bfloat16:
        import ml_dtypes

        return t.view(torch.int16).numpy().view(ml_dtypes.bfloat16)
    return t.numpy()


def _tf_to_np(t):
    """tf tensor -> numpy ndarray (R-B recipe: bf16 viewed as ml_dtypes)."""
    import numpy as np

    x = np.asarray(t.numpy())
    if x.dtype.name == "bfloat16":  # TF 2.6-era and ml_dtypes bf16 share storage
        import ml_dtypes

        x = x.view(ml_dtypes.bfloat16)
    return x


def _is_torch_tensor(x):
    """Carrier probe that stays numpy/tf-friendly when torch is absent."""
    try:
        import torch
    except ImportError:
        return False
    return isinstance(x, torch.Tensor)


def _selu_torch_direct(x):
    """Cascade level 1: direct torch.selu call (benchmark API)."""
    import torch

    return _torch_to_np(torch.selu(_np_to_torch(x)))


def _selu_tf_direct(x):
    """Cascade level 2: direct tf.raw_ops.Selu call (benchmark API).

    int32/int8 are pre-gated out: TF Selu only allows half / bfloat16 /
    float / double and raises InvalidArgumentError — outside the cascade's
    catchable set — so unsupported dtypes raise TypeError here and degrade
    to level 3 (probe: checks/probes/test_elevated_truth_arbiter.out).
    """
    import numpy as np
    import tensorflow as tf

    if x.dtype.name not in ("float16", "bfloat16", "float32", "float64"):
        raise TypeError(f"tf.raw_ops.Selu does not support dtype {x.dtype.name}")
    if x.dtype.name == "bfloat16":
        t = tf.convert_to_tensor(x.view(tf.bfloat16.as_numpy_dtype))
    else:
        t = tf.convert_to_tensor(x)
    y = np.asarray(tf.raw_ops.Selu(features=t).numpy())
    if y.dtype.name == "bfloat16":
        import ml_dtypes

        y = y.view(ml_dtypes.bfloat16)
    return y


def _selu_torch_composed(x):
    """SELU (elementwise) via torch basic-op composition — cascade level 3.

    Serves dtypes without a direct benchmark API (int32/int8) and any dtype
    when levels 1/2 are unavailable while torch imports. Integer inputs
    follow spec dtype_policy: compute in float32 then truncate back to the
    integer dtype (torch tensor cast semantics). bfloat16 arrives as an
    ml_dtypes numpy array (TTK kernel/GEIR input convention); torch has no
    numpy interop for that dtype, so it round-trips through float32 (exact
    widening, ml_dtypes RNE cast back).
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


def _selu_numpy(x):
    """SELU (elementwise) with pure numpy — cascade level 4 (final fallback).

    Same numerics contract as level 3 without requiring torch/tf: f32-domain
    clamp/expm1 + single RNE round-back (bfloat16 via ml_dtypes astype);
    integer path truncates back with int32 saturation / int8 wrap (device
    cast semantics; numpy astype(int8) wrap is bit-exact vs torch .to(int8)
    over the full int8 domain).
    """
    import numpy as np

    is_int32 = x.dtype == np.int32
    xf = x.astype("float32")  # exact widening (f16/bf16/int -> f32; f32 no-op)
    with np.errstate(over="ignore"):  # positive-branch expm1 overflow clamps to 0
        y = np.float32(SCALE) * (
            np.maximum(xf, np.float32(0))
            + np.minimum(np.float32(ALPHA) * np.expm1(xf), np.float32(0))
        )
    if is_int32:
        y = np.clip(
            y.astype(np.float64), np.iinfo(np.int32).min, np.iinfo(np.int32).max
        )
    return y.astype(x.dtype)


def _benchmark_selu(x):
    """Shared cascading benchmark SELU — module-level, owned by no spec.

    Carrier normalization (torch/tf tensor -> numpy, bit-exact local recipes)
    -> four-level degradation chain (see module docstring) -> cast back to
    the input carrier (torch in -> torch out; tf/numpy in -> numpy out).
    """
    import numpy as np

    is_torch = _is_torch_tensor(x)
    if is_torch:
        x = _torch_to_np(x.detach().cpu())
    else:
        try:
            import tensorflow as tf
        except ImportError:
            tf = None
        if tf is not None and tf.is_tensor(x):
            x = _tf_to_np(x)
    x = np.asarray(x)
    for level in (
        _selu_torch_direct,
        _selu_tf_direct,
        _selu_torch_composed,
        _selu_numpy,
    ):
        try:
            y = level(x)
            break
        except (ImportError, TypeError, NotImplementedError):
            continue
    else:
        raise RuntimeError("SELU benchmark cascade exhausted (level 4 is numpy-only)")
    return _np_to_torch(y) if is_torch else y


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
        return [_benchmark_selu(x)]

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
        result = _benchmark_selu(self)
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
        return [_benchmark_selu(selfRef)]

    third_party = _TP_STRING
    tolerance = _TOLERANCE


class TorchSeluTestSpec:
    """Torch Single/Graph spec (not registered in ``__spec__``; kept for spec
    cross-validation — E2E dispatches F.selu to aclnnElu, not this operator)."""

    def golden(input, inplace=False, **kwargs):
        return [_benchmark_selu(input)]

    third_party = _TP_STRING
    tolerance = _TOLERANCE_FLOAT


class SeluTensorFlowSpec:
    """TF raw-op spec registered by CSV ``api_name`` "tf.raw_ops.Selu".

    golden evaluates the shared cascade benchmark (see ``_benchmark_selu``);
    the TF counterpart is referenced declaratively via third_party.
    """

    def golden(features, **kwargs):
        return [_benchmark_selu(features)]

    third_party = _TP_STRING
    tolerance = _TOLERANCE
