#!/usr/bin/env python3
# -*- coding: utf-8 -*-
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
    "kernel": {"add_row_ranges": "add_row_ranges_golden"}
}


def add_row_ranges_golden(x, start, end, weight, **kwargs):
    '''
    Golden function for add_row_ranges.
    All the parameters (names and order) follow SE doc prototype definition without outputs.
    All the input Tensors are numpy.ndarray.

    Args:
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        Output tensor
    '''
    import torch

    # 保存原始 dtype
    orig_dtype = x.dtype

    # bf16/fp16 兼容：转 float32 计算
    need_cast = orig_dtype.name in ('bfloat16', 'float16')
    if need_cast:
        x = x.astype(np.float32)
        weight = weight.astype(np.float32)

    x_torch = torch.from_numpy(x)
    weight_torch = torch.from_numpy(weight)

    # 输出初始化为 x 的拷贝（未被覆盖的行保持原值）
    y = x_torch.clone()

    K = start.shape[0]
    for i in range(K):
        s = int(start[i])
        e = int(end[i])
        # 空范围跳过
        if s >= e:
            continue
        # 加权累加：将标量 weight[i] 加到 [s, e) 行的所有元素
        y[s:e, :] = y[s:e, :] + weight_torch[i]

    result = y.numpy()

    # 还原 dtype
    if need_cast:
        result = result.astype(orig_dtype, copy=False)

    return result
