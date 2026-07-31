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
        "sync_batch_norm_backward_reduce": "sync_batch_norm_backward_reduce_golden"
    }
}


def sync_batch_norm_backward_reduce_golden(
    sum_dy, sum_dy_dx_pad, mean, invert_std, **kwargs
):
    ori_dtype = sum_dy.dtype

    sum_dy_fp32 = sum_dy.astype(np.float32)
    sum_dy_dx_pad_fp32 = sum_dy_dx_pad.astype(np.float32)
    mean_fp32 = mean.astype(np.float32)
    invert_std_fp32 = invert_std.astype(np.float32)

    dy_mean = np.multiply(mean_fp32, sum_dy_fp32)
    sum_dy_xmu = np.subtract(sum_dy_dx_pad_fp32, dy_mean)
    grad_weight_res = np.multiply(sum_dy_xmu, invert_std_fp32)

    return sum_dy_xmu.astype(ori_dtype, copy=False), grad_weight_res.astype(
        ori_dtype, copy=False
    )
