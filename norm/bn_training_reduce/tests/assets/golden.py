# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import numpy as np

__golden__ = {"kernel": {"bn_training_reduce": "bn_training_reduce_golden"}}


def bn_training_reduce_golden(x, **kwargs):
    '''
    Golden function for bn_training_reduce.
    Computes sum and square_sum along all axes except the channel axis.
    
    Args:
        x: Input tensor (numpy.ndarray)
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name
    
    Returns:
        Tuple of (sum, square_sum) tensors
    '''
    # Convert to float32 for computation
    x_fp32 = x.astype(np.float32)
    
    # Determine channel axis based on format
    input_format = kwargs.get('input_formats', ['NCHW'])[0]
    rank = len(x.shape)
    
    if input_format == 'NCHW':
        # Channel is at axis 1, reduce over axes [0, 2, 3, ...]
        reduce_axes = tuple(i for i in range(rank) if i != 1)
    elif input_format == 'NHWC':
        # Channel is at axis 3 (for 4D) or last axis
        channel_axis = rank - 1 if rank == 4 else 3
        reduce_axes = tuple(i for i in range(rank) if i != channel_axis)
    elif input_format == 'NCDHW':
        # Channel is at axis 1, reduce over axes [0, 2, 3, 4]
        reduce_axes = tuple(i for i in range(rank) if i != 1)
    else:
        # Default to NCHW behavior
        reduce_axes = tuple(i for i in range(rank) if i != 1)
    
    # Compute sum and square_sum
    sum_out = np.sum(x_fp32, axis=reduce_axes)
    square_sum_out = np.sum(x_fp32 ** 2, axis=reduce_axes)
    
    return sum_out, square_sum_out
