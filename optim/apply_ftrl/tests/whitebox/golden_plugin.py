# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
"""TTK kernel-mode golden plugin for apply_ftrl.

apply_ftrl is a pure element-wise FTRL-proximal optimizer that updates `var`
in place. Although the RegBase kernel writes back accum/linear as well, the
op registers ONLY ONE output (`var`, apply_ftrl_def.cpp:55). Therefore this
golden returns a single-element list `[var_new]` matching CSV output_dtypes.

Compute chain mirrors the RegBase kernel (apply_ftrl_regbase.h), carried in
float32 to match in-VF FP32 accumulation. Power is decomposed as
Exp((-lr_power)*Ln(x)) so degenerate Inf/NaN inputs (accum=0, lr=0,
grad=NaN/Inf) propagate identically to the kernel. Source of truth:
tests/st/scripts/golden.py compute_golden().
"""
import numpy as np


def __golden_apply_ftrl(*input_arrays, **kwargs):
    # input_arrays order == CSV input_shapes order:
    #   var, accum, linear, grad, lr, l1, l2, lr_power
    var, accum, linear, grad, lr, l1, l2, lr_power = input_arrays

    out_dtypes = kwargs.get("output_dtypes")
    out_dtype = None
    if out_dtypes:
        out_dtype = out_dtypes[0]

    var_f = np.asarray(var).astype(np.float32)
    accum_f = np.asarray(accum).astype(np.float32)
    linear_f = np.asarray(linear).astype(np.float32)
    grad_f = np.asarray(grad).astype(np.float32)
    # Scalars arrive as shape (1,) arrays; reduce to python-broadcastable float32.
    lr_f = np.asarray(lr).astype(np.float32).reshape(-1)[0]
    l1_f = np.asarray(l1).astype(np.float32).reshape(-1)[0]
    l2_f = np.asarray(l2).astype(np.float32).reshape(-1)[0]
    lr_power_f = np.asarray(lr_power).astype(np.float32).reshape(-1)[0]

    neg_lr_power = np.float32(-lr_power_f)

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        accum_new = accum_f + grad_f * grad_f
        # Power via Exp((-lr_power) * Ln(x)) — same identity as the RegBase VF chain.
        accum_new_pow = np.exp(neg_lr_power * np.log(accum_new))
        accum_pow = np.exp(neg_lr_power * np.log(accum_f))

        dpow = accum_new_pow - accum_pow
        linear_new = linear_f + grad_f - (dpow / lr_f) * var_f

        quadratic = accum_new_pow / lr_f + np.float32(2.0) * l2_f

        sign = (linear_new > 0).astype(np.float32) - (linear_new < 0).astype(np.float32)

        abs_linear = np.abs(linear_new)
        var_true = (sign * l1_f - linear_new) / quadratic
        var_new = np.where(abs_linear > l1_f, var_true, np.float32(0.0)).astype(np.float32)

    if out_dtype is not None:
        np_out = np.dtype(out_dtype) if out_dtype != "bfloat16" else np.float32
        # bfloat16 has no direct numpy dtype here; TTK handles the final cast.
        if out_dtype == "bfloat16":
            var_out = var_new.astype(np.float32)
        else:
            var_out = var_new.astype(np_out)
    else:
        var_out = var_new.astype(np.float32)

    return [var_out]


__golden__ = {
    "kernel": {
        "apply_ftrl": "__golden_apply_ftrl"
    }
}
