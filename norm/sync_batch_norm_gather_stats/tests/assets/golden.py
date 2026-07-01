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

__golden__ = {"kernel": {"sync_batch_norm_gather_stats": "sync_batch_norm_gather_stats_golden"}}


def sync_batch_norm_gather_stats_golden(total_sum, total_square_sum, sample_count, running_mean, running_var, *, momentum=0.01, eps=0.01, **kwargs):
    axes = [0,]

    total_sum_fp32 = total_sum.astype(np.float32)
    total_square_sum_fp32 = total_square_sum.astype(np.float32)
    sample_count_int = sample_count.astype(np.int64)
    running_mean_fp32 = running_mean.astype(np.float32)
    running_var_fp32 = running_var.astype(np.float32)

    count_all = np.sum(sample_count_int, axis=tuple(axes), keepdims=False).astype(np.float32)
    count_all_inv = 1.0 / count_all
    sum_all = np.sum(total_sum_fp32, axis=tuple(axes), keepdims=False)
    square_sum_all = np.sum(total_square_sum_fp32, axis=tuple(axes), keepdims=False)
    batch_mean = np.multiply(sum_all, count_all_inv)

    temp0 = np.multiply(square_sum_all, count_all_inv)
    temp1 = np.multiply(batch_mean, momentum)
    temp2 = np.multiply(running_mean_fp32, 1.0 - momentum)
    running_mean_update = np.add(temp1, temp2)

    temp3 = np.multiply(batch_mean, batch_mean)
    batch_var = np.subtract(temp0, temp3)
    temp4 = np.add(batch_var, eps)
    temp5 = np.sqrt(temp4)
    batch_invstd = np.divide(1.0, temp5)

    temp6 = np.multiply(batch_var, count_all / (count_all - 1.0))
    temp7 = np.multiply(temp6, momentum)
    temp8 = np.multiply(running_var_fp32, 1.0 - momentum)
    running_var_update = np.add(temp7, temp8)

    return batch_mean, batch_invstd, running_mean_update, running_var_update
