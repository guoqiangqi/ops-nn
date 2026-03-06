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
        "adaptive_max_pool3d": "adaptive_max_pool3d_golden"
    }
}


def adaptive_max_pool3d_golden(x, # input
                               output_size: list, # attribute
                               **kwargs):
    '''
    Kernel golden for adaptive_max_pool3d.
    All the parameters follow @adaptive_max_pool3d_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.
    kwargs may contain: short_soc_version, input_ori_shapes, output_ori_shapes, 
        input_formats, output_formats, input_ori_formats, output_ori_formats,
        input_dtypes, output_dtypes.
    '''
    import torch
    import torch.nn as nn

    xDtype = x.dtype
    m = nn.AdaptiveMaxPool3d(output_size, True)

    if xDtype.name in ("float16", "bfloat16"):
        ## torch cpu does not support fp16, bf16不支持from_numpy
        x = x.astype(np.float32)
    x_tensor = torch.from_numpy(x)
    
    output, indices = m(x_tensor)
    output = output.numpy().astype(xDtype)
    indices = indices.to(torch.int32).numpy()

    return output, indices
