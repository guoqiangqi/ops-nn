#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""TTK TestSpec golden for in_training_update_v2 (canndev OpDef INTrainingUpdateV2).

Sole fact source: ``$WORK_DIR/spec/spec.yaml`` (``math_semantics.formula`` +
``math_semantics.reference_oracle`` + ``numerical_tolerance`` + the top-level
``cross_check`` block).  This file imports nothing from ``$WORK_DIR/op/`` — it is
a self-contained CPU oracle.

Reference math (spec.yaml ``math_semantics.formula``, canonical NCHW / NCDHW):

    num            = prod(x.shape[2:])                       # H*W  or D*H*W
    cur_mean       = sum / num
    cur_var        = square_sum / num - cur_mean * cur_mean
    cur_var        = max(cur_var, 0)
    y_norm         = (x - cur_mean) / sqrt(cur_var + epsilon)
    y              = y_norm * gamma + beta                   # only when gamma & beta given
    batch_var_scal = num/(num-1) if num > 1 else 0
    batch_var_ub   = cur_var * batch_var_scal
    batch_mean     = momentum*cur_mean     + (1-momentum)*mean      # only when mean & variance given
    batch_variance = momentum*batch_var_ub + (1-momentum)*variance  # only when mean & variance given

Optional-input pairing follows the canndev golden
(``references/cann/canndev/.../in_training_update_v2_golden.py``): the affine
branch is taken only when both ``gamma`` and ``beta`` are present, and the
running-statistic (momentum) update only when both ``mean`` and ``variance``
are present; otherwise ``batch_mean``/``batch_variance`` are the current batch
statistics.  ``y`` never depends on ``mean``/``variance``.

Float64 accumulation rule (workflow-mandated): every input is lifted with
``astype(np.float64)`` before any arithmetic, all intermediate math is float64,
and only the final results are cast once to the target output dtype
(``y -> x.dtype``, ``batch_mean``/``batch_variance -> float32``).  This operator's
reference math performs **no element reduction** — ``sum``/``square_sum`` are
*inputs* (produced by the upstream INTrainingReduceV2 op) — so there is no
accumulation over fp16/fp32 anywhere; any summation performed by the harness or
by the third-party path is likewise done in float64.

Tolerance derivation (source: spec.yaml, never the operator name):
  * op.paradigms = [Broadcast, NumericalStable] are compute paradigms with float
    output, so the default classification is ``stat_rel_err``;
  * the spec's top-level ``cross_check`` block (standard: cross_check, level: L1)
    overrides every float16/bfloat16/float32 output dtype to
    ``{"standard": "cross_check", "level": "L1"}``.  This op only outputs
    float16/float32, so both carry the cross_check override.

``third_party``: ``cross_check`` requires an independent competitor.  The spec's
``reference_oracle`` API is ``torch.nn.functional.instance_norm``; because that
API returns only ``y`` (and takes no ``sum``/``square_sum``), the competitor
below composes it for ``y`` and computes the batch statistics with torch.  The
class is executed by the framework/xpu-server in an isolated process — it is
never imported in-process next to the aclnn runtime.  Its ``__init__``/``__call__``
parameter names are the op's attribute/input names verbatim (``momentum``,
``epsilon``, ``x``, ``sum``, ``square_sum``, ``gamma``, ``beta``, ``mean``,
``variance``): the xpu-server binds by name, so e.g. naming the parameter ``eps``
would silently leave ``epsilon`` at its default.
"""

# Explicit registration.  The same spec class serves every test path:
#   "in_training_update_v2"      : Kernel / GEIR  (CSV op_name / raw op type, snake)
#   "INTrainingUpdateV2"         : raw REG_OP / OP_ADD type from canndev
#   "InTrainingUpdateV2"         : PascalCase convention
#   "aclnnINTrainingUpdateV2"    : ACLNN (CSV api_name, canndev-derived)
#   "aclnnInTrainingUpdateV2"    : ACLNN (CSV api_name, convention-derived)
__spec__ = {
    "in_training_update_v2": "InTrainingUpdateV2TestSpec",
    "INTrainingUpdateV2": "InTrainingUpdateV2TestSpec",
    "InTrainingUpdateV2": "InTrainingUpdateV2TestSpec",
    "aclnnINTrainingUpdateV2": "InTrainingUpdateV2TestSpec",
    "aclnnInTrainingUpdateV2": "InTrainingUpdateV2TestSpec",
}

import numpy as np


def _is_torch_tensor(obj):
    """Duck-type torch.Tensor without importing torch at module load."""
    return (
        obj is not None
        and type(obj).__module__.split(".")[0] == "torch"
        and hasattr(obj, "detach")
    )


def _to_numpy(obj):
    """Normalize one optional/required input to numpy (no precision narrowing)."""
    if obj is None:
        return None
    if isinstance(obj, np.ndarray):
        return obj
    if _is_torch_tensor(obj):
        return obj.detach().cpu().numpy()
    return np.asarray(obj)


def _dtype_name(dtype):
    """Normalize a dtype (numpy dtype / torch dtype / string) to its bare name."""
    if dtype is None:
        return None
    name = str(dtype)
    if "." in name:  # torch.float32 -> float32
        name = name.split(".")[-1]
    return name.strip().strip("'\"")


def _resolve_out_dtype(kwargs, idx, fallback):
    """Target output dtype for output ``idx``.

    Kernel flow passes ``kwargs['output_dtypes']`` (native case dtype, promoted
    dtype in cross_check runs); ACLNN / direct calls fall back to the spec
    ``dtype_rule`` (y follows x; batch stats are float32).
    """
    out_dtypes = kwargs.get("output_dtypes") or ()
    name = _dtype_name(out_dtypes[idx]) if idx < len(out_dtypes) else None
    if name:
        try:
            return np.dtype(name)
        except TypeError:
            pass
    return fallback


def _reference_math(x, sum, square_sum, gamma, beta, mean, variance, momentum, epsilon):
    """spec.yaml math_semantics.formula, all arithmetic in float64.

    Returns (y64, batch_mean64, batch_variance64, x_dtype).
    """
    x_arr = _to_numpy(x)
    x_dtype = x_arr.dtype
    x64 = x_arr.astype(np.float64)
    s64 = _to_numpy(sum).astype(np.float64)
    ss64 = _to_numpy(square_sum).astype(np.float64)
    g_arr = _to_numpy(gamma)
    b_arr = _to_numpy(beta)
    m_arr = _to_numpy(mean)
    v_arr = _to_numpy(variance)

    # num = number of spatial elements per (N, C) instance channel.
    num = 1
    for dim in x_arr.shape[2:]:
        num *= int(dim)
    num = float(num)

    cur_mean = s64 / num
    cur_var = ss64 / num - cur_mean * cur_mean
    cur_var = np.maximum(cur_var, 0.0)

    y64 = (x64 - cur_mean) / np.sqrt(cur_var + float(epsilon))
    if g_arr is not None and b_arr is not None:
        y64 = y64 * g_arr.astype(np.float64) + b_arr.astype(np.float64)

    # Unbiased (Bessel-corrected) batch variance; guard num == 1.
    batch_var_scalar = (num / (num - 1.0)) if num > 1.0 else 0.0
    batch_var_unbiased = cur_var * batch_var_scalar

    if m_arr is not None and v_arr is not None:
        mom = float(momentum)
        batch_mean64 = mom * cur_mean + (1.0 - mom) * m_arr.astype(np.float64)
        batch_variance64 = mom * batch_var_unbiased + (1.0 - mom) * v_arr.astype(
            np.float64
        )
    else:
        batch_mean64 = cur_mean
        batch_variance64 = batch_var_unbiased

    return y64, batch_mean64, batch_variance64, x_dtype


class InTrainingUpdateV2TestSpec:
    """in_training_update_v2 TestSpec: golden + third_party + tolerance."""

    def golden(
        x,
        sum,
        square_sum,
        gamma=None,
        beta=None,
        mean=None,
        variance=None,
        momentum=0.1,
        epsilon=1e-5,
        **kwargs,
    ):
        """CPU golden — parameter names/order mirror the OpDef inputs, then attrs.

        Required inputs: ``x``, ``sum``, ``square_sum``.
        Optional pairs : ``gamma``/``beta`` (affine), ``mean``/``variance`` (momentum).
        Attributes     : ``momentum`` (default 0.1), ``epsilon`` (default 1e-5).
        """
        y64, bm64, bv64, x_dtype = _reference_math(
            x, sum, square_sum, gamma, beta, mean, variance, momentum, epsilon
        )

        y_dtype = _resolve_out_dtype(kwargs, 0, x_dtype)
        bm_dtype = _resolve_out_dtype(kwargs, 1, np.dtype(np.float32))
        bv_dtype = _resolve_out_dtype(kwargs, 2, np.dtype(np.float32))

        # Cast the float64 results once, back to the target output dtypes.
        y = y64.astype(y_dtype)
        batch_mean = bm64.astype(bm_dtype)
        batch_variance = bv64.astype(bv_dtype)

        if _is_torch_tensor(x):
            import torch

            return [
                torch.from_numpy(y),
                torch.from_numpy(batch_mean),
                torch.from_numpy(batch_variance),
            ]
        return [y, batch_mean, batch_variance]

    class TorchInstanceNormOracle:
        """Competitor benchmark for cross_check (spec reference_oracle = torch F.instance_norm).

        ``y`` is produced by the declared reference_oracle API
        ``torch.nn.functional.instance_norm`` (reshaping (N,C,spatial) to
        (1, N*C, spatial) so each (n, c) instance channel gets its own weight/bias).
        The batch statistics and their momentum update are composed on top, in
        float64, then cast back to the output dtypes.  Executed in an isolated
        remote torch process by the framework — never imported in-process.

        Parameter-binding contract: ``__init__``/``__call__`` parameter names are
        the op's attribute/input names verbatim.  ``epsilon`` maps to the
        instance_norm ``eps`` positional argument only inside this call.
        """

        def __init__(self, momentum=0.1, epsilon=1e-5, **kwargs):
            self.momentum = float(momentum)
            self.epsilon = float(epsilon)

        def __call__(
            self,
            x,
            sum,
            square_sum,
            gamma=None,
            beta=None,
            mean=None,
            variance=None,
            **kwargs,
        ):
            import torch

            n = int(x.shape[0])
            c = int(x.shape[1])
            spatial = tuple(int(d) for d in x.shape[2:])
            x_r = x.reshape(1, n * c, *spatial)
            weight = gamma.reshape(n * c) if gamma is not None else None
            bias = beta.reshape(n * c) if beta is not None else None

            # Declared reference_oracle API.
            y = (
                torch.nn.functional.instance_norm(
                    x_r, None, None, weight, bias, True, self.momentum, self.epsilon
                )
                .reshape(x.shape)
                .to(x.dtype)
            )

            # Batch statistics: float64 accumulation, cast back to output dtype.
            num = 1
            for d in spatial:
                num *= int(d)
            num = float(num)
            s64 = sum.to(torch.float64)
            ss64 = square_sum.to(torch.float64)
            cur_mean = s64 / num
            cur_var = torch.clamp(ss64 / num - cur_mean * cur_mean, min=0.0)
            batch_var_scalar = (num / (num - 1.0)) if num > 1.0 else 0.0
            batch_var_unbiased = cur_var * batch_var_scalar
            if mean is not None and variance is not None:
                batch_mean = self.momentum * cur_mean + (1.0 - self.momentum) * mean.to(
                    torch.float64
                )
                batch_variance = self.momentum * batch_var_unbiased + (
                    1.0 - self.momentum
                ) * variance.to(torch.float64)
            else:
                batch_mean = cur_mean
                batch_variance = batch_var_unbiased
            return [y, batch_mean.to(torch.float32), batch_variance.to(torch.float32)]

    # cross_check requires third_party; the competitor is reached through this
    # declaration and run in isolation by the framework/xpu-server.
    third_party = {"torch": TorchInstanceNormOracle}

    # spec.yaml top-level cross_check {standard: cross_check, level: L1}
    # overrides the stat_rel_err default for every float output dtype declared.
    tolerance = {
        "float16": {"standard": "cross_check", "level": "L1"},
        "float32": {"standard": "cross_check", "level": "L1"},
    }
