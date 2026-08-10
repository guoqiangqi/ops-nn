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

__spec__ = {"fused_mul_apply_keras_momentum": "FusedMulApplyKerasMomentumTestSpec"}


class ThirdPartyImpl:
    """Third-party reference implementation (no precision promotion).

    Computes the Keras Momentum formula directly in the original dtype.
    For FP16 inputs, computation stays in FP16 without promotion.
    """

    def __call__(self, var, accum, lr, x1, momentum, x2,
                 use_locking=False, use_nesterov=False, **kwargs):
        var_t = torch.as_tensor(var)
        accum_t = torch.as_tensor(accum)
        x1_t = torch.as_tensor(x1)
        lr_val = float(np.asarray(lr).flat[0])
        momentum_val = float(np.asarray(momentum).flat[0])
        x2_val = float(np.asarray(x2).flat[0])

        grad = x1_t * x2_val
        accum_new = accum_t * momentum_val - grad * lr_val

        if use_nesterov:
            var_new = var_t + accum_new * momentum_val - grad * lr_val
        else:
            var_new = var_t + accum_new

        out_dtype = var_t.dtype
        return [var_new.to(out_dtype), accum_new.to(out_dtype)]


class FusedMulApplyKerasMomentumTestSpec:
    """TestSpec for fused_mul_apply_keras_momentum (kernel mode).

    Formula:
        grad = x1 * x2
        accum' = accum * momentum - grad * lr
        var' = var + accum'                         (standard)
        var' = var + accum' * momentum - grad * lr  (Nesterov)

    For FP16 inputs: ALL inputs are promoted to FP32 BEFORE any computation,
    then results are cast back to the original dtype.
    """

    def golden(var, accum, lr, x1, momentum, x2,
               use_locking=False, use_nesterov=False, **kwargs):
        input_dtype = var.dtype

        if "float16" in str(input_dtype):
            var = var.astype(np.float32)
            accum = accum.astype(np.float32)
            lr = lr.astype(np.float32)
            x1 = x1.astype(np.float32)
            momentum = momentum.astype(np.float32)
            x2 = x2.astype(np.float32)

        lr_val = float(np.asarray(lr).flat[0])
        momentum_val = float(np.asarray(momentum).flat[0])
        x2_val = float(np.asarray(x2).flat[0])

        grad = x1 * x2_val
        accum_new = accum * momentum_val - grad * lr_val

        if use_nesterov:
            var_new = var + accum_new * momentum_val - grad * lr_val
        else:
            var_new = var + accum_new

        return [var_new.astype(input_dtype, copy=False),
                accum_new.astype(input_dtype, copy=False)]

    third_party = ThirdPartyImpl

    tolerance = {
        "float16": {"standard": "stat_rel_err"},
        "float32": {"standard": "stat_rel_err"},
    }
