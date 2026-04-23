#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to License for details. You may not use this file except in compliance with License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FIT FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import numpy as np

__input__ = {
    "kernel": {
        "deformable_offsets": "deformable_offsets_input"
    }
}


def deformable_offsets_input(x, offsets,
                              *,  # keyword-only separator
                              strides, pads, ksize,  # required attributes (no defaults)
                              dilations=None, data_format="NHWC",  # optional attributes
                              deformable_groups=1, modulated=True,  # optional attributes
                              **kwargs):
    '''
    Input function for deformable_offsets operator.
    All parameters follow @deformable_offsets_def.cpp without outputs.
    All input Tensors are numpy.ndarray.

    Args:
        x: Input feature map tensor (NHWC format)
        offsets: Offset tensor for deformable convolution
        strides: Stride values [n, h, w, c] - REQUIRED
        pads: Padding values [top, bottom, left, right] - REQUIRED
        ksize: Kernel size [kh, kw] - REQUIRED
        dilations: Dilation values [n, h, w, c], default [1, 1, 1, 1]
        data_format: Data format, default "NHWC"
        deformable_groups: Number of deformable groups, default 1
        modulated: Whether to use modulated deformable convolution, default True
        **kwargs: Extended context including input_dtypes, input_ranges, etc.

    Returns:
        List of input tensors: [x, offsets]
    '''
    if dilations is None:
        dilations = [1, 1, 1, 1]
    
    # Get input ranges from kwargs
    input_ranges = kwargs.get('input_ranges', [])
    
    # Apply input ranges if available
    if input_ranges and len(input_ranges) >= 2:
        x_range = input_ranges[0] if input_ranges[0] else (-10, 10)
        offsets_range = input_ranges[1] if input_ranges[1] else (-1, 1)
        
        low, high = x_range
        x = np.random.uniform(low, high, x.shape).astype(x.dtype)
        
        low, high = offsets_range
        offsets = np.random.uniform(low, high, offsets.shape).astype(offsets.dtype)
    
    return [x, offsets]
