#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import numpy as np
import torch

__spec__ = {"fused_mul_apply_momentum_extern": "FusedMulApplyMomentumExternTestSpec"}


class ThirdPartyImpl:
    """Third-party reference implementation (no precision promotion).

    Computes the fused Mul+ApplyMomentum formula directly in the original dtype.
    var is always FP32; accum/lr/x1/momentum/x2/var_copy stay in their original dtype.
    """

    def __call__(self, var, accum, lr, x1, momentum, x2, var_copy,
                 use_nesterov=False, use_locking=False, **kwargs):
        var_t = torch.as_tensor(var)
        accum_t = torch.as_tensor(accum)
        x1_t = torch.as_tensor(x1)
        var_copy_t = torch.as_tensor(var_copy)
        lr_val = float(np.asarray(lr).flat[0])
        momentum_val = float(np.asarray(momentum).flat[0])
        x2_val = float(np.asarray(x2).flat[0])

        grad = x1_t * x2_val
        accum_new = accum_t * momentum_val + grad

        if use_nesterov:
            var_delta = grad * lr_val + accum_new * momentum_val * lr_val
        else:
            var_delta = accum_new * lr_val

        var_out = var_t - var_delta
        var_copy_delta = var_delta.to(var_copy_t.dtype)
        var_copy_out = var_copy_t - var_copy_delta
        accum_out = accum_new.to(accum_t.dtype)

        return [var_out.to(var_t.dtype),
                var_copy_out.to(var_copy_t.dtype),
                accum_out.to(accum_t.dtype)]


class FusedMulApplyMomentumExternTestSpec:
    """TestSpec for fused_mul_apply_momentum_extern (kernel mode).

    Formula:
        grad = x1 * x2
        accum_t = accum * momentum + grad
        var_delta = accum_t * lr                          (standard)
        var_delta = grad * lr + accum_t * momentum * lr   (Nesterov)
        var_out = var - var_delta
        var_copy_out = var_copy - var_delta               (independent update)
        accum_out = accum_t

    dtype policy: var is always FP32; accum/lr/x1/momentum/x2 in {FP16,BF16,FP32};
    var_copy in {FP16,BF16}.
    For FP16/BF16 inputs: ALL low-precision inputs are promoted to FP32 BEFORE
    any computation, then results are cast back to original dtypes.
    """

    def golden(var, accum, lr, x1, momentum, x2, var_copy,
               use_nesterov=False, use_locking=False, **kwargs):
        var_dtype = var.dtype
        accum_dtype = accum.dtype
        var_copy_dtype = var_copy.dtype

        if "float16" in str(accum_dtype) or "bfloat16" in str(accum_dtype):
            accum = accum.astype(np.float32)
            lr = lr.astype(np.float32)
            x1 = x1.astype(np.float32)
            momentum = momentum.astype(np.float32)
            x2 = x2.astype(np.float32)
            var_copy = var_copy.astype(np.float32)

        var_f32 = var.astype(np.float32)

        lr_val = float(np.asarray(lr).flat[0])
        momentum_val = float(np.asarray(momentum).flat[0])
        x2_val = float(np.asarray(x2).flat[0])

        grad = x1 * x2_val
        accum_t = accum * momentum_val + grad

        if use_nesterov:
            var_delta = grad * lr_val + accum_t * momentum_val * lr_val
        else:
            var_delta = accum_t * lr_val

        var_out = var_f32 - var_delta
        var_delta_cast = var_delta.astype(var_copy_dtype)
        var_copy_orig = var_copy.astype(var_copy_dtype) if "float16" in str(var_copy_dtype) or "bfloat16" in str(var_copy_dtype) else var_copy
        var_copy_out = var_copy_orig - var_delta_cast
        accum_out = accum_t

        return [var_out.astype(var_dtype, copy=False),
                var_copy_out.astype(var_copy_dtype, copy=False),
                accum_out.astype(accum_dtype, copy=False)]

    third_party = ThirdPartyImpl

    tolerance = {
        "float16": {"standard": "stat_rel_err"},
        "bfloat16": {"standard": "stat_rel_err"},
        "float32": {"standard": "stat_rel_err"},
    }
