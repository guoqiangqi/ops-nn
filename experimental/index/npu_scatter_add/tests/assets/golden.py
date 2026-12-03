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

__golden__ = {
    "aclnn": {
        "aclnnNpuScatterAdd": "aclnn_npu_scatter_add_golden",
    },
    "kernel": {"npu_scatter_add": "npu_scatter_add_golden"},
}


def _to_float32(tensor):
    return tensor.astype("float32")


def _scatter_add_reference(x, y, s, indices, sort_idx, valid_rows):
    """按索引做fp32累加的高精度基准，返回fp32结果。"""
    result = _to_float32(y)
    x_f = _to_float32(x)
    for i in range(valid_rows):
        src_idx = int(sort_idx[i])
        dst = int(indices[src_idx])
        if s is None:
            result[dst, :] += x_f[src_idx, :]
        else:
            result[dst, :] += x_f[src_idx, :] * float(s[src_idx])
    return result


def npu_scatter_add_golden(
    x, y, s, indices, sort_idx, valid_token_num, *, use_high_precision=False, **kwargs
):
    """
    Golden function for npu_scatter_add.
    All the parameters (names and order) follow @npu_scatter_add_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.

    Args:
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        Output tensor (same shape/dtype as y)
    """
    y_dtype = y.dtype
    valid_rows = x.shape[0] if valid_token_num is None else min(max(int(valid_token_num), 0), x.shape[0])
    result = _scatter_add_reference(x, y, s, indices, sort_idx, valid_rows)
    return result.astype(y_dtype, copy=False)


def aclnn_npu_scatter_add_golden(
    x, y, s, indices, sortIdx, validTokenNum, useHighPrecision, **kwargs
):
    """
    Aclnn golden for aclnnNpuScatterAdd.
    Parameters follow @aclnnNpuScatterAddGetWorkspaceSize without workspaceSize & executor.
    All the input Tensors are torch.Tensor.
    """
    import torch

    if s is None:
        s = torch.ones_like(indices, dtype=x.dtype)
    valid_rows = x.shape[0] if validTokenNum is None else min(max(int(validTokenNum.item()), 0), x.shape[0])

    result = y.clone().float()
    x_f = x.float()
    s_f = s.float()
    for i in range(valid_rows):
        src_idx = int(sortIdx[i].item())
        dst = int(indices[src_idx].item())
        result[dst, :] += x_f[src_idx, :] * s_f[src_idx]
    return result.to(y.dtype)


def test_golden_sorted_scaled_valid_prefix():
    import numpy as np
    import torch

    x = np.array([[1], [2], [4]], dtype=np.float32)
    y = np.array([[7], [7]], dtype=np.float32)
    scale = np.array([2, 3, 5], dtype=np.float32)
    indices = np.array([1, 0, 0], dtype=np.int32)
    sorted_indices = np.array([1, 2, 0], dtype=np.int32)
    args = (x, y, scale, indices, sorted_indices)
    torch_args = tuple(torch.from_numpy(array.copy()) for array in args)

    for valid, expected in ((2, [[33], [7]]), (0, [[7], [7]]), (-1, [[7], [7]]), (4, [[33], [9]])):
        kernel_result = npu_scatter_add_golden(*args, np.int32(valid))
        aclnn_result = aclnn_npu_scatter_add_golden(*torch_args, torch.tensor([valid]), False)
        np.testing.assert_array_equal(kernel_result, expected)
        np.testing.assert_array_equal(aclnn_result.numpy(), expected)
        np.testing.assert_array_equal(y, [[7], [7]])
        np.testing.assert_array_equal(torch_args[1].numpy(), [[7], [7]])
