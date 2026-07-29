#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import numpy as np

__golden__ = {
    "kernel": {
        "sync_batch_norm_gather_stats": "sync_batch_norm_gather_stats_golden"
    }
}


def sync_batch_norm_gather_stats_golden(total_sum, total_square_sum, sample_count, mean, variance,
                                        momentum=0.01, eps=0.01, **kwargs):
    '''Golden for sync_batch_norm_gather_stats.
    All the parameters (names and order) follow @sync_batch_norm_gather_stats_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.

    Args:
        total_sum: sum of input data across devices, shape (num_devices, C)
        total_square_sum: sum of squares across devices, shape (num_devices, C)
        sample_count: sample count per device, shape (num_devices,)
        mean: running mean, shape (C,)
        variance: running variance, shape (C,)
        momentum: momentum factor for running stats update
        eps: epsilon for numerical stability in invstd

        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        [batch_mean, batch_invstd, mean_update, variance_update]
    '''
    axes = [0]
    data_total_sum_tmp = total_sum.astype(np.float32)
    data_total_square_sum_tmp = total_square_sum.astype(np.float32)
    data_sample_count_tmp = sample_count.astype(np.int64)
    data_running_mean_tmp = mean.astype(np.float32)
    data_running_var_tmp = variance.astype(np.float32)

    count_all = np.sum(data_sample_count_tmp, axis=tuple(axes), keepdims=False)
    sum_all = np.sum(data_total_sum_tmp, axis=tuple(axes), keepdims=False)

    count_all = count_all.astype(np.float32)
    count_all_inv = 1 / count_all

    square_sum_all = np.sum(data_total_square_sum_tmp, axis=tuple(axes), keepdims=False)
    batch_mean = np.multiply(sum_all, count_all_inv)

    temp0 = np.multiply(square_sum_all, count_all_inv)
    temp1 = np.multiply(batch_mean, momentum)
    temp2 = np.multiply(data_running_mean_tmp, 1 - momentum)
    running_mean_update = np.add(temp1, temp2)
    temp3 = np.multiply(batch_mean, batch_mean)
    batch_var = np.subtract(temp0, temp3)
    temp4 = np.add(batch_var, eps)
    temp5 = np.sqrt(temp4)
    batch_invstd = np.divide(1, temp5)
    temp6 = np.multiply(batch_var, count_all / (count_all - 1))
    temp7 = np.multiply(temp6, momentum)
    temp8 = np.multiply(data_running_var_tmp, 1 - momentum)
    running_var_update = np.add(temp7, temp8)

    output_dtypes = kwargs.get("output_dtypes", ["float32"] * 4)
    batch_mean = batch_mean.astype(output_dtypes[0])
    batch_invstd = batch_invstd.astype(output_dtypes[1])
    running_mean_update = running_mean_update.astype(output_dtypes[2])
    running_var_update = running_var_update.astype(output_dtypes[3])

    return [batch_mean, batch_invstd, running_mean_update, running_var_update]
