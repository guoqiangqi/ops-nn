#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# This program is free software, you can redistribute it and/or modify.
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import sys
import numpy as np
import torch


def do_clipped_swiglu(x, group_index, dim, alpha, limit, bias, interleaved):
    """Compute ClippedSwiglu golden output."""
    shape = x.shape
    x_dtype = x.dtype

    if len(shape) == 1:
        first_dim = 1
        second_dim = int(shape[0])
    else:
        first_dim = int(np.prod(shape[:dim]))
        second_dim = int(np.prod(shape[dim:]))
    x_reshaped = x.reshape(first_dim, second_dim)

    group = x_reshaped.shape[0]
    if group_index is not None:
        group = min(int(group_index.sum()), x_reshaped.shape[0])

    x_tensor = x_reshaped[:group]
    if interleaved:
        x_glu = x_tensor[..., ::2]
        x_linear = x_tensor[..., 1::2]
    else:
        x_glu = x_tensor[..., : second_dim // 2]
        x_linear = x_tensor[..., second_dim // 2 :]

    x_glu = x_glu.clamp(min=None, max=limit)
    x_linear = x_linear.clamp(min=-limit, max=limit)
    sigmoid_part = torch.sigmoid(alpha * x_glu)
    result = x_glu * sigmoid_part * (x_linear + bias)
    result = result.to(x_dtype)

    y = torch.zeros((x_reshaped.shape[0], x_reshaped.shape[1] // 2), dtype=x_dtype)
    y[:group] = result
    out_shape = list(shape)
    out_shape[-1] = out_shape[-1] // 2
    res = y.reshape(out_shape)
    return res


def gen_golden_data(shape_str, dtype_str, alpha, limit, bias, is_interleaved, is_group, group_num):
    dtype_map = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    torch_dtype = dtype_map[dtype_str]

    shape_list = [int(x) for x in shape_str.strip("(").strip(")").split(",")]
    shape = tuple(shape_list)

    data_x = torch.randn(shape, dtype=torch.float32)
    group_index = torch.randint(low=1, high=11, size=(group_num,)) if is_group else None

    golden = do_clipped_swiglu(data_x, group_index, -1, alpha, limit, bias, bool(is_interleaved))

    if dtype_str == "bfloat16":
        data_x = data_x.to(torch.bfloat16)
    elif dtype_str == "float16":
        data_x = data_x.to(torch.float16)
    else:
        data_x = data_x.to(torch.float32)

    data_x.numpy().tofile("./input_x.bin")
    golden.numpy().tofile("./golden.bin")
    if group_index is not None:
        group_index.numpy().tofile("./input_group_index.bin")


if __name__ == "__main__":
    if len(sys.argv) != 9:
        print("Usage: python gen_data.py <shape> <dtype> <alpha> <limit> <bias> "
              "<is_interleaved> <is_group> <group_num>")
        sys.exit(1)
    gen_golden_data(
        sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]),
        float(sys.argv[5]), int(sys.argv[6]), int(sys.argv[7]), int(sys.argv[8]))
