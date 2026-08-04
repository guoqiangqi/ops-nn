# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

# ============================================================================
# CPU Golden — ApplyFtrl full compute chain (FTRL-proximal in-place update).
# ----------------------------------------------------------------------------
#   Mirrors the RegBase kernel compute chain exactly (apply_ftrl_regbase.h):
#     accum_new     = accum + grad * grad
#     accum_new_pow = accum_new ** (-lr_power)   [= exp(-lr_power * ln(accum_new))]
#     accum_pow     = accum     ** (-lr_power)
#     dpow          = accum_new_pow - accum_pow
#     linear_new    = linear + grad - (dpow / lr) * var
#     quadratic     = accum_new_pow / lr + 2 * l2
#     sign          = (linear_new > 0) - (linear_new < 0)         [sign(0) = 0]
#     var_new       = |linear_new| > l1 ? (sign*l1 - linear_new)/quadratic : 0
#     accum_out     = accum_new   (three-way in-place writeback)
#     linear_out    = linear_new
#
#   All math is carried in float32 to match the kernel's in-VF FP32 accumulation
#   (bf16/fp16 inputs are cast up to fp32 on load, results cast back on store).
#   Power via Exp((-lr_power)*Ln(x)) — same identity as the RegBase VF chain, so
#   degenerate inputs (accum=0, lr=0, grad=NaN/Inf) propagate Inf/NaN identically.
# ============================================================================

import numpy as np


def compute_golden(var, accum, linear, grad, lr, l1, l2, lr_power, **kwargs):
    """Return (var_out, accum_out, linear_out) as float32, computed in fp32.

    Uses the Exp/Ln Power decomposition (NOT np.power) so that degenerate
    Inf/NaN propagation matches the RegBase VF kernel bit-for-branch:
      * accum == 0  -> Ln(0) = -inf -> Exp(neg_lr_power * -inf) = +inf/0  (BND_010)
      * lr    == 0  -> dpow / 0 -> +-inf / NaN                            (BND_009)
      * grad  == NaN/Inf -> grad*grad propagates                          (EXT_001/002)
    """
    var = var.astype(np.float32)
    accum = accum.astype(np.float32)
    linear = linear.astype(np.float32)
    grad = grad.astype(np.float32)
    lr = np.float32(lr)
    l1 = np.float32(l1)
    l2 = np.float32(l2)
    lr_power = np.float32(lr_power)

    neg_lr_power = -lr_power

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        accum_new = accum + grad * grad
        # Power via Exp((-lr_power) * Ln(x)) — same identity as the RegBase VF chain.
        accum_new_pow = np.exp(neg_lr_power * np.log(accum_new))
        accum_pow = np.exp(neg_lr_power * np.log(accum))

        dpow = accum_new_pow - accum_pow
        linear_new = linear + grad - (dpow / lr) * var

        quadratic = accum_new_pow / lr + np.float32(2.0) * l2

        sign = (linear_new > 0).astype(np.float32) - (linear_new < 0).astype(np.float32)

        abs_linear = np.abs(linear_new)
        var_true = (sign * l1 - linear_new) / quadratic
        var_new = np.where(abs_linear > l1, var_true, np.float32(0.0)).astype(
            np.float32
        )

    return (
        var_new.astype(np.float32),
        accum_new.astype(np.float32),
        linear_new.astype(np.float32),
    )


# TTK plugin registration — expose compute_golden as the kernel-level golden for apply_ftrl.
__golden__ = {"kernel": {"apply_ftrl": "compute_golden"}}
