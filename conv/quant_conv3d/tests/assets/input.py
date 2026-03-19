#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to License for details. You may not use this file except in compliance with License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in免 root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import numpy as np

__input__ = {
    "kernel": {
        "quant_conv3d": "quant_conv3d_input"
    }
}


def quant_conv3d_input(inputs, attrs, **kwargs):
    """
    Input function for quant_conv3d.
    All the parameters (names and order) follow @quant_conv3d_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.

    Args:
        inputs: List of input tensors [x, filter, scale, bias, offset]
        attrs: Dict of attributes (unused for this op)
        **kwargs: Extended context including:
            - dyn_inputs: List of dynamic input shapes
            - stc_inputs: List of static input shapes
            - input_dtypes: List of input data types
            - full_soc_version: Full SoC version (e.g., 'Ascend910B2')
            - short_soc_version: Short SoC version (e.g., 'Ascend910B')
            - testcase_name: Name of the test case

    Returns:
        List of processed inputs for dynamic case
    """
    x, filter, scale, bias, offset = inputs

    is_gpu = kwargs.get('is_gpu', False)
    if is_gpu:
        return [x, filter, scale, bias, offset]
    else:
        x_input = x
        filter_input = filter
        scale_input = scale
        bias_input = bias
        offset_input = offset

        scale_input = np.bitwise_and(scale_input.astype(np.float32).view(np.uint32), 0xffffe000).view(np.float32)
        scale_input = scale_input.view(np.uint32).astype(np.uint64)

        return [x_input, filter_input, scale_input, bias_input, offset_input]
