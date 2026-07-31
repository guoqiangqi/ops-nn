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

import numpy as np

__golden__ = {
    "kernel": {
        "sync_batch_norm_backward_elemt": "sync_batch_norm_backward_elemt_golden"
    }
}


def sync_batch_norm_backward_elemt_golden(
    grad_out, save_input, mean, invstd, weight, mean_dy, mean_dy_xmu, **kwargs
):
    ori_dtype = grad_out.dtype

    grad_out_fp32 = grad_out.astype(np.float32)
    save_input_fp32 = save_input.astype(np.float32)
    mean_fp32 = mean.astype(np.float32)
    invstd_fp32 = invstd.astype(np.float32)
    weight_fp32 = weight.astype(np.float32)
    mean_dy_fp32 = mean_dy.astype(np.float32)
    mean_dy_xmu_fp32 = mean_dy_xmu.astype(np.float32)

    sub1 = grad_out_fp32 - mean_dy_fp32
    sub2 = save_input_fp32 - mean_fp32
    invstd_sq = invstd_fp32 * invstd_fp32
    invstd_dy_xmu = invstd_sq * mean_dy_xmu_fp32
    sub3 = sub1 - sub2 * invstd_dy_xmu
    invstd_w = invstd_fp32 * weight_fp32
    grad_input_res = sub3 * invstd_w

    return grad_input_res.astype(ori_dtype, copy=False)
