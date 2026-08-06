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
import torch
from ml_dtypes import bfloat16

__golden__ = {"kernel": {"bn3_d_training_update": "bn3_d_training_update_golden"}}

_FORMAT_CH_AXIS = {'NCHW': 1, 'NCDHW': 1, 'NHWC': 3, 'NDHWC': 4}


def _channel_axis(x_rank, **kwargs):
    fmts = kwargs.get('input_formats')
    if fmts and len(fmts) > 0 and fmts[0] in _FORMAT_CH_AXIS:
        return _FORMAT_CH_AXIS[fmts[0]]
    raise ValueError("unsupported x format")


def bn3_d_training_update_golden(*input_arrays, **kwargs):
    # attributes from kwargs (TTK CSV attributes column)
    output_dtypes = kwargs.get('output_dtypes')
    y_dtype = output_dtypes[0]

    factor   = float(kwargs.get('factor', 0.1))
    epsilon  = float(kwargs.get('epsilon', 1.0e-5))

    x_t = torch.from_numpy(np.asarray(input_arrays[0], dtype=np.float32))
    sum_t = torch.from_numpy(np.asarray(input_arrays[1], dtype=np.float32))
    sq_t = torch.from_numpy(np.asarray(input_arrays[2], dtype=np.float32))
    scale_t = torch.from_numpy(np.asarray(input_arrays[3], dtype=np.float32))
    offset_t = torch.from_numpy(np.asarray(input_arrays[4], dtype=np.float32))
    mean_t = torch.from_numpy(np.asarray(input_arrays[5], dtype=np.float32))
    var_t = torch.from_numpy(np.asarray(input_arrays[6], dtype=np.float32))

    C = sum_t.shape[0]
    num = x_t.numel() // C
    num_rec = 1.0 / num

    batch_mean = sum_t * num_rec
    save_variance = sq_t * num_rec - batch_mean * batch_mean

    inv_std = 1.0 / torch.sqrt(save_variance + epsilon)
    multiplier = scale_t * inv_std
    addend = offset_t - multiplier * batch_mean

    ch = _channel_axis(x_t.dim(), **kwargs)
    stat_shape = [1] * x_t.dim()
    stat_shape[ch] = C
    y_f32 = x_t * multiplier.reshape(stat_shape) + addend.reshape(stat_shape)

    if num == 1:
        unbiased_batch_var = torch.zeros_like(save_variance)
    else:
        unbiased_batch_var = save_variance * (float(num) / float(num - 1))

    mean_out = mean_t * (1.0 - factor) + batch_mean * factor
    variance_out = var_t * (1.0 - factor) + unbiased_batch_var * factor

    y_np = y_f32.numpy()
    if y_dtype == 'bfloat16':
        y_np = y_np.astype(bfloat16)
    elif y_dtype == 'float16':
        y_np = y_np.astype(np.float16)

    return [y_np,
            mean_out.numpy().astype(np.float32),
            variance_out.numpy().astype(np.float32),
            batch_mean.numpy().astype(np.float32),
            save_variance.numpy().astype(np.float32)]
