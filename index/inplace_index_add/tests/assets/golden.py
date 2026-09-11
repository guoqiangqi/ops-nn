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
    "kernel": {"inplace_index_add": "inplace_index_add_golden"},
    "aclnn": {"aclnnIndexAdd": "aclnnIndexAdd_golden"},
}


def inplace_index_add_golden(x, index, src, alpha=None, *, axis=0, **kwargs):
    """
    Golden function for inplace_index_add.
    All the parameters (names and order) follow @inplace_index_add_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.

    Args:
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        Output tensor
    """
    import torch

    tensor_x = torch.from_numpy(x).clone()
    tensor_index = torch.from_numpy(index)
    tensor_src = torch.from_numpy(src)
    alpha_value = 1
    if alpha is not None:
        tensor_alpha = torch.from_numpy(alpha)
        alpha_value = tensor_alpha.item()
    tensor_x.index_add_(axis, tensor_index, tensor_src, alpha=alpha_value)
    return tensor_x.numpy()


def aclnnIndexAdd_golden(selfT, dim, index, source, alphaTensor, out=None, **kwargs):
    """
    Golden function for aclnnIndexAdd.
    All the parameters (names and order) follow function 'aclnnIndexAddGetWorkSpace' in \
        @aclnn_index_add.h.
    All the input Tensors are torch.Tensor.

    Args:
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        Output tensor
    """
    import torch

    dim = int(dim)
    alpha_value = alphaTensor.item() if alphaTensor is not None else 1
    idx = index.to(torch.int64).reshape(-1) if isinstance(index, torch.Tensor) else index

    # out-of-place 计算：先升 fp32 累加再降回原 dtype，避免低精度逐步累加的舍入误差；
    # 同时 .to(fp32) 会把 stride-0（broadcast）输入实体化为连续内存，避免原地写别名报错。
    result = selfT.to(torch.float32).clone()
    result.index_add_(dim, idx, source.to(torch.float32), alpha=alpha_value)
    return result.to(selfT.dtype)
