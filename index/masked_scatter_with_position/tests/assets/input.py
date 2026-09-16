#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software and you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import numpy as np

__input__ = {"kernel": {"masked_scatter_with_position": "masked_scatter_with_position_input"}}


def masked_scatter_with_position_input(x, mask, position, updates, **kwargs):
    """
    Input function for masked_scatter_with_position.
    All the parameters (names and order) follow @masked_scatter_with_position_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.

    Args:
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  input_ranges, full_soc_version, short_soc_version, testcase_name

    Returns:
        List of input tensors (length must match Input count in _def.cpp)
    """
    # position 必须是 mask 的 inclusive 前缀和（按展平后行优先顺序），
    # 随机生成的 position 会违反算子输入约束，导致 kernel 提前返回或索引下溢越界
    if x.size * mask.size * updates.size == 0:
        return [x, mask, position, updates]
    position = np.cumsum(mask.reshape(-1).astype(np.int64)).reshape(mask.shape)
    return [x, mask, position, updates]
