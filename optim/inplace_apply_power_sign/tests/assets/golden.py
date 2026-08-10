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

__spec__ = {"inplace_apply_power_sign": "InplaceApplyPowerSignTestSpec"}


class ThirdPartyImpl:
    """Third-party reference implementation (no precision promotion).

    Computes the PowerSign formula directly in the original dtype.
    For FP16/BF16 inputs, computation stays in the original low-precision dtype.
    """

    def __call__(self, var, m, lr, logbase, sign_decay, beta, grad,
                 use_locking=False, **kwargs):
        var_t = torch.as_tensor(var)
        m_t = torch.as_tensor(m)
        grad_t = torch.as_tensor(grad)
        lr_val = float(np.asarray(lr).flat[0])
        logbase_val = float(np.asarray(logbase).flat[0])
        sign_decay_val = float(np.asarray(sign_decay).flat[0])
        beta_val = float(np.asarray(beta).flat[0])

        m_new = beta_val * m_t + (1.0 - beta_val) * grad_t
        sign_gm = torch.sign(grad_t) * torch.sign(m_new)
        grad_scale = torch.exp(logbase_val * sign_decay_val * sign_gm)
        var_new = var_t - lr_val * grad_scale * grad_t

        out_dtype = var_t.dtype
        return [var_new.to(out_dtype), m_new.to(out_dtype)]


class InplaceApplyPowerSignTestSpec:
    """TestSpec for inplace_apply_power_sign (kernel mode).

    Formula:
        m_out = beta * m + (1 - beta) * grad
        sign_gm = sign(grad) * sign(m_out)
        grad_scale = exp(logbase * sign_decay * sign_gm)
        var_out = var - lr * grad_scale * grad

    For FP16/BF16 inputs: ALL inputs are promoted to FP32 BEFORE any computation,
    then results are cast back to the original dtype.
    """

    def golden(var, m, lr, logbase, sign_decay, beta, grad,
               use_locking=False, **kwargs):
        input_dtype = var.dtype

        if "float16" in str(input_dtype) or "bfloat16" in str(input_dtype):
            var = var.astype(np.float32)
            m = m.astype(np.float32)
            lr = lr.astype(np.float32)
            logbase = logbase.astype(np.float32)
            sign_decay = sign_decay.astype(np.float32)
            beta = beta.astype(np.float32)
            grad = grad.astype(np.float32)

        lr_val = float(np.asarray(lr).flat[0])
        logbase_val = float(np.asarray(logbase).flat[0])
        sign_decay_val = float(np.asarray(sign_decay).flat[0])
        beta_val = float(np.asarray(beta).flat[0])

        m_new = beta_val * m + (1.0 - beta_val) * grad
        sign_gm = np.sign(grad) * np.sign(m_new)
        grad_scale = np.exp(logbase_val * sign_decay_val * sign_gm)
        var_new = var - lr_val * grad_scale * grad

        return [var_new.astype(input_dtype, copy=False),
                m_new.astype(input_dtype, copy=False)]

    third_party = ThirdPartyImpl

    tolerance = {
        "float16": {"standard": "stat_rel_err"},
        "bfloat16": {"standard": "stat_rel_err"},
        "float32": {"standard": "stat_rel_err"},
    }
